//! Weight packing is offline. Input quantization happens on every forward pass.
use super::H;
use kernels::{llm_dot_i16, llm_dot_u7_i8, llm_dot_u8_i8};

pub trait Matrix {
    type Input<'a>;
    fn pack(x: &[f32], cols: usize) -> Self;
    fn unpack(&self) -> Vec<f32>;
    fn prepare(x: &[f32]) -> Self::Input<'_>;
    fn matmul(&self, x: &Self::Input<'_>, y: &mut [f32]);
}

pub struct Float(Vec<f32>);
impl Matrix for Float {
    type Input<'a> = &'a [f32];
    fn pack(x: &[f32], _: usize) -> Self {
        Self(x.to_vec())
    }
    fn unpack(&self) -> Vec<f32> {
        self.0.clone()
    }
    fn prepare(x: &[f32]) -> &[f32] {
        x
    }
    #[inline(never)]
    fn matmul(&self, x: &&[f32], y: &mut [f32]) {
        for (dst, w) in y.iter_mut().zip(self.0.chunks_exact(x.len())) {
            *dst = x.iter().zip(w).map(|(a, b)| a * b).sum();
        }
    }
}

fn scale(x: &[f32], limit: f32) -> f32 {
    let max = x.iter().fold(0.0_f32, |m, v| m.max(v.abs()));
    if max == 0.0 {
        1.0
    } else {
        max / limit
    }
}

// G=0 is per row. Never merge the last 32 columns of a 288-wide row
// into the next row when using G=64.
pub struct Byte<const G: usize, const SEVEN: bool, const ALIGN: usize = 1> {
    cols: usize,
    data: Vec<i8>,
    scales: Vec<f32>,
    correction: Vec<i32>,
}
pub struct Activation {
    bytes: [u8; H],
    scales: [f32; H / 32],
}

impl<const G: usize, const SEVEN: bool, const ALIGN: usize> Byte<G, SEVEN, ALIGN> {
    const OFFSET: i32 = if SEVEN { 64 } else { 128 };
    // Optional padding experiment. No extra nonzero values and no rescaling.
    fn stride(cols: usize) -> usize {
        cols.next_multiple_of(ALIGN)
    }
    fn group(cols: usize) -> usize {
        if G == 0 {
            cols
        } else {
            G
        }
    }
}

impl<const G: usize, const SEVEN: bool, const ALIGN: usize> Matrix for Byte<G, SEVEN, ALIGN> {
    type Input<'a> = Activation;
    fn pack(x: &[f32], cols: usize) -> Self {
        let group = Self::group(cols);
        let groups = (x.len() / cols) * cols.div_ceil(group);
        let mut data = Vec::with_capacity(x.len() / cols * Self::stride(cols));
        let mut scales = Vec::with_capacity(groups);
        let mut correction = Vec::with_capacity(groups);
        for row in x.chunks_exact(cols) {
            for chunk in row.chunks(group) {
                let s = scale(chunk, 127.0);
                scales.push(s);
                let mut sum = 0;
                for val in chunk {
                    let q = (val / s).round() as i8;
                    data.push(q);
                    sum += i32::from(q);
                }
                correction.push(Self::OFFSET * sum);
            }
            data.resize(data.len() + Self::stride(cols) - cols, 0);
        }
        Self {
            cols,
            data,
            scales,
            correction,
        }
    }
    fn unpack(&self) -> Vec<f32> {
        let mut s = self.scales.iter();
        let mut result = Vec::with_capacity(self.data.len());
        for row in self.data.chunks_exact(Self::stride(self.cols)) {
            for chunk in row[..self.cols].chunks(Self::group(self.cols)) {
                let factor = *s.next().unwrap();
                result.extend(chunk.iter().map(|&q| q as f32 * factor));
            }
        }
        result
    }
    fn prepare(x: &[f32]) -> Activation {
        let mut a = Activation {
            bytes: [0; H],
            scales: [0.0; H / 32],
        };
        let g = Self::group(x.len());
        for (i, chunk) in x.chunks(g).enumerate() {
            let s = scale(chunk, (Self::OFFSET - 1) as f32);
            a.scales[i] = s;
            for (q, val) in a.bytes[i * g..].iter_mut().zip(chunk) {
                *q = ((val / s).round() as i32 + Self::OFFSET) as u8;
            }
        }
        a
    }
    #[inline(never)]
    fn matmul(&self, x: &Activation, y: &mut [f32]) {
        let a = &x.bytes[..Self::stride(self.cols)];
        let rows = self.data.chunks_exact(Self::stride(self.cols));
        if G == 0 {
            // The optional diagnostic changes only the wrapper's input type.
            #[cfg(hoist)]
            let checked = if SEVEN {
                Some(kernels::Ascii::new(a))
            } else {
                None
            };
            for (((out, w), &s), &bias) in y
                .iter_mut()
                .zip(rows)
                .zip(&self.scales)
                .zip(&self.correction)
            {
                let dot = if SEVEN {
                    #[cfg(hoist)]
                    let a = checked.unwrap();
                    llm_dot_u7_i8(a, w)
                } else {
                    llm_dot_u8_i8(a, w)
                };
                *out = (dot - bias) as f32 * s * x.scales[0];
            }
        } else {
            let groups = self.cols.div_ceil(G);
            for (i, (out, w)) in y.iter_mut().zip(rows).enumerate() {
                let mut sum = 0.0;
                for (j, (xa, wb)) in a.chunks(G).zip(w.chunks(G)).enumerate() {
                    let idx = i * groups + j;
                    let dot = llm_dot_u8_i8(xa, wb) - self.correction[idx];
                    sum += dot as f32 * self.scales[idx] * x.scales[j];
                }
                *out = sum;
            }
        }
    }
}

impl Byte<32, false> {
    // Compare every signed code and scale against the v2 export produced by runq.c.
    pub fn check_export(&self, input: &mut &[u8]) {
        let (codes, rest) = input.split_at(self.data.len());
        assert!(self.data.iter().zip(codes).all(|(&q, &b)| q == b as i8));
        let (scales, rest) = rest.split_at(self.scales.len() * 4);
        assert!(self
            .scales
            .iter()
            .zip(scales.chunks_exact(4))
            .all(|(s, b)| s.to_le_bytes() == b));
        *input = rest;
    }
}

pub struct Wide {
    cols: usize,
    data: Vec<i16>,
    scales: Vec<f32>,
}
pub struct WideInput {
    hi: [i16; H],
    lo: [i16; H],
    scale: f32,
}

// One full i16 dot can exceed i32. Use balanced radix 256 for the
// activation only. Each partial sum is bounded by 512 * 128 * 32767.
fn wide_dot(x: &WideInput, w: &[i16]) -> i64 {
    let mut sum = 0i64;
    for (j, chunk) in w.chunks(512).enumerate() {
        let idx = 512 * j..512 * j + chunk.len();
        let high = llm_dot_i16(&x.hi[idx.clone()], chunk);
        let low = llm_dot_i16(&x.lo[idx], chunk);
        sum += 256 * i64::from(high) + i64::from(low);
    }
    sum
}

impl Matrix for Wide {
    type Input<'a> = WideInput;
    fn pack(x: &[f32], cols: usize) -> Self {
        let mut data = Vec::with_capacity(x.len());
        let mut scales = Vec::with_capacity(x.len() / cols);
        for row in x.chunks_exact(cols) {
            let s = scale(row, 32767.0);
            scales.push(s);
            data.extend(row.iter().map(|v| (v / s).round() as i16));
        }
        Self { cols, data, scales }
    }
    fn unpack(&self) -> Vec<f32> {
        self.data
            .chunks_exact(self.cols)
            .zip(&self.scales)
            .flat_map(|(w, s)| w.iter().map(move |&q| q as f32 * s))
            .collect()
    }
    fn prepare(x: &[f32]) -> WideInput {
        let s = scale(x, 32767.0);
        let mut a = WideInput {
            hi: [0; H],
            lo: [0; H],
            scale: s,
        };
        for (i, v) in x.iter().enumerate() {
            let q = (v / s).round() as i32;
            let hi = (q + 128) >> 8;
            a.hi[i] = hi as i16;
            a.lo[i] = (q - hi * 256) as i16;
        }
        a
    }
    #[inline(never)]
    fn matmul(&self, x: &WideInput, y: &mut [f32]) {
        for ((out, row), &s) in y
            .iter_mut()
            .zip(self.data.chunks_exact(self.cols))
            .zip(&self.scales)
        {
            *out = wide_dot(x, row) as f32 * s * x.scale;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wide_including_extremes() {
        for n in [288, 512, 768] {
            for sign in [-1.0, 1.0] {
                let mut raw = vec![32767.0 * sign; n];
                let w = vec![32767i16; n];
                for v in [32767.0 * sign, -32640.0, 32640.0, -128.0, 128.0] {
                    raw[1..].fill(v);
                    let expected = raw
                        .iter()
                        .zip(&w)
                        .map(|(&a, &b)| a as i64 * b as i64)
                        .sum::<i64>();
                    assert_eq!(wide_dot(&Wide::prepare(&raw), &w), expected);
                }
            }
        }
    }

    #[test]
    fn offsets_tails_and_fma() {
        for n in [0, 1, 31, 32, 48, 63, 64, 65, 127, 128, 129, 288, 768] {
            let w: Vec<i8> = (0..n).map(|i| (i * 53 + 127) as i8).collect();
            for offset in [64, 128] {
                let a: Vec<u8> = (0..n).map(|i| ((i * 137) % (offset * 2)) as u8).collect();
                let expected: i32 = a
                    .iter()
                    .zip(&w)
                    .map(|(&x, &b)| (x as i32 - offset) * b as i32)
                    .sum();
                let dot = if offset == 128 {
                    llm_dot_u8_i8(&a, &w)
                } else {
                    #[cfg(hoist)]
                    let a = kernels::Ascii::new(&a);
                    #[cfg(not(hoist))]
                    let a = &a;
                    llm_dot_u7_i8(a, &w)
                };
                assert_eq!(
                    dot - offset * w.iter().map(|&b| b as i32).sum::<i32>(),
                    expected
                );
            }
            let values: Vec<f32> = w.iter().map(|&v| v as f32 / 7.0).collect();
            let mut y = vec![-0.17; values.len()];
            kernels::llm_fma_saxpy(&mut y, &values, 0.76);
            assert!(values
                .iter()
                .zip(y)
                .all(|(v, r)| v.mul_add(0.76, -0.17).to_bits() == r.to_bits()));
        }
    }
}

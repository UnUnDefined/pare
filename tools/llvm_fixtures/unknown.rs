#[inline(never)]
fn internal_sub(mode: u8, buf: &mut [u8]) {
    match mode {
        1 => {
            buf.iter_mut().reduce(|prev, curr| {
                *curr = curr.wrapping_add(*prev);
                curr
            });
        }
        2 => {
            let mut z = [0; 2];
            for v in buf.chunks_exact_mut(2) {
                let t = [v[0].wrapping_add(z[0]), v[1].wrapping_add(z[1])];
                *<&mut [u8; 2]>::try_from(v).unwrap() = t;
                z = t;
            }
        }
        _ => buf.reverse(),
    }
}

#[inline(never)]
fn internal_ascii(s: &[u8]) -> usize {
    s.iter().position(|&b| b > 127).unwrap_or(s.len())
}

pub fn sub(mode: u8, s: &mut [u8]) {
    internal_sub(mode, s)
}
pub fn ascii(s: &[u8]) -> usize {
    internal_ascii(s)
}
pub use distance::hamming;
mod distance {
    #[inline(never)]
    fn internal_hamming(a: &[u8], b: &[u8]) -> usize {
        a.iter().zip(b).map(|(x, y)| (x != y) as usize).sum()
    }

    pub fn hamming(a: &[u8], b: &[u8]) -> usize {
        internal_hamming(a, b)
    }
}
// Negative controls. A local recurrence is insufficient.
pub fn wrong(s: &[u8]) -> usize {
    s.iter().position(|&b| b > 127).unwrap_or(42)
}
pub fn extra(s: &mut [u8]) {
    let mut prev = 0u8;
    for b in s {
        prev = prev.wrapping_add(*b);
        *b = prev;
        std::hint::black_box(*b);
    }
}

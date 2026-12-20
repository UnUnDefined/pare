//! Single-threaded stories15M decoder. The only backend API is the four safe kernels.
#![forbid(unsafe_code)]
mod matrix;
mod tokenizer;
use kernels::llm_fma_saxpy;
use matrix::{Byte, Float, Matrix, Wide};
use std::{env, fs, path::Path, time::Instant};
use tokenizer::Tokenizer;

const D: usize = 288;
const H: usize = 768;
const L: usize = 6;
const HEADS: usize = 6;
const HD: usize = D / HEADS;
const V: usize = 32000;
const WINDOW: usize = 256;
const NEW: usize = 256;

struct Model<M> {
    embedding: Vec<f32>,
    cls: M,
    att_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    final_norm: Vec<f32>,
    q: Vec<M>,
    k: Vec<M>,
    v: Vec<M>,
    o: Vec<M>,
    w1: Vec<M>,
    w2: Vec<M>,
    w3: Vec<M>,
}

fn take<'a>(input: &mut &'a [f32], n: usize) -> &'a [f32] {
    let (x, rest) = input.split_at(n);
    *input = rest;
    x
}

fn stack<M: Matrix>(input: &mut &[f32], rows: usize, cols: usize) -> Vec<M> {
    (0..L)
        .map(|_| M::pack(take(input, rows * cols), cols))
        .collect()
}

impl<M: Matrix> Model<M> {
    fn load() -> Self {
        let raw = fs::read("stories15M.bin").unwrap();
        let mut words = raw
            .chunks_exact(4)
            .map(|b| u32::from_le_bytes(b.try_into().unwrap()));
        for expected in [D, H, L, HEADS, HEADS, V, WINDOW] {
            assert_eq!(words.next().unwrap() as usize, expected);
        }
        let floats: Vec<_> = words.map(f32::from_bits).collect();
        let mut src = floats.as_slice();
        let cls = M::pack(take(&mut src, V * D), D);
        let model = Self {
            embedding: cls.unpack(),
            cls,
            att_norm: take(&mut src, L * D).to_vec(),
            q: stack(&mut src, D, D),
            k: stack(&mut src, D, D),
            v: stack(&mut src, D, D),
            o: stack(&mut src, D, D),
            ffn_norm: take(&mut src, L * D).to_vec(),
            w1: stack(&mut src, H, D),
            w2: stack(&mut src, D, H),
            w3: stack(&mut src, H, D),
            final_norm: take(&mut src, D).to_vec(),
        };
        assert_eq!(src.len(), WINDOW * HD); // obsolete cached RoPE tables
        model
    }
}

impl Model<Byte<32, false>> {
    fn check_export(&self) {
        let v2 = fs::read("stories15M_q80.bin").unwrap();
        assert_eq!(v2[36], 1); // shared embedding / classifier
        assert_eq!(&v2[37..41], &32i32.to_le_bytes());
        let mut data = &v2[256..];
        for s in [&self.att_norm, &self.ffn_norm, &self.final_norm] {
            for x in s {
                assert_eq!(&data[..4], &x.to_le_bytes());
                data = &data[4..];
            }
        }
        self.cls.check_export(&mut data);
        for stack in [
            &self.q, &self.k, &self.v, &self.o, &self.w1, &self.w2, &self.w3,
        ] {
            for m in stack {
                m.check_export(&mut data);
            }
        }
        assert!(data.is_empty());
    }
}

// A separate monomorphization eliminates all stage clocks from throughput runs.
enum Stage {
    Layers,
    Classifier,
    Scores,
    Values,
    Softmax,
    Norm,
    Quant,
    SwiGLU,
    RoPE,
    Argmax,
    Other,
}
use Stage::*;
struct Clock<const PROFILE: bool> {
    last: Instant,
    ns: [u64; 11],
}
impl<const PROFILE: bool> Clock<PROFILE> {
    #[inline(always)]
    fn mark(&mut self, stage: Stage) {
        if PROFILE {
            let now = Instant::now();
            self.ns[stage as usize] += (now - self.last).as_nanos() as u64;
            self.last = now;
        }
    }
}

fn rms(x: &[f32], weight: &[f32], out: &mut [f32]) {
    let factor = 1.0 / (x.iter().map(|v| v * v).sum::<f32>() / D as f32 + 1e-5).sqrt();
    for i in 0..D {
        out[i] = weight[i] * (factor * x[i]);
    }
}

fn softmax(a: &mut [f32]) {
    let max = a.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0;
    for v in &mut *a {
        *v = (*v - max).exp();
        sum += *v;
    }
    for v in a {
        *v /= sum;
    }
}

fn rotate(x: &mut [f32], phase: &[(f32, f32); HD / 2]) {
    for head in x.chunks_exact_mut(HD) {
        for (pair, &(s, c)) in head.chunks_exact_mut(2).zip(phase) {
            let (a, b) = (pair[0], pair[1]);
            pair[0] = a * c - b * s;
            pair[1] = a * s + b * c;
        }
    }
}

struct State {
    keys: Vec<f32>,
    values: Vec<f32>,
    logits: Vec<f32>,
}

impl State {
    fn new() -> Self {
        Self {
            keys: vec![0.; L * WINDOW * D],
            values: vec![0.; L * WINDOW * D],
            logits: vec![0.; V],
        }
    }

    fn forward<M: Matrix, const P: bool>(
        &mut self,
        m: &Model<M>,
        token: usize,
        pos: usize,
        clock: &mut Clock<P>,
    ) -> usize {
        let mut x = [0.0; D];
        x.copy_from_slice(&m.embedding[token * D..(token + 1) * D]);
        let mut xb = [0.0; D];
        let mut proj = [0.0; D];
        let mut q = [0.0; D];
        let mut h1 = [0.0; H];
        let mut h3 = [0.0; H];
        let count = (pos + 1).min(WINDOW);
        let start = pos + 1 - count;
        let mut att = [0.0; WINDOW];
        let a = &mut att[..count];
        clock.mark(Other);
        let phase = std::array::from_fn(|i| {
            let freq = 1.0 / 10000f32.powf((i * 2) as f32 / HD as f32);
            (pos as f32 * freq).sin_cos()
        });
        clock.mark(RoPE);
        for l in 0..L {
            let base = l * WINDOW * D;
            let slot = base + (pos % WINDOW) * D;
            rms(&x, &m.att_norm[l * D..], &mut xb);
            clock.mark(Norm);
            let z = M::prepare(&xb);
            clock.mark(Quant);
            m.q[l].matmul(&z, &mut q);
            m.k[l].matmul(&z, &mut self.keys[slot..slot + D]);
            m.v[l].matmul(&z, &mut self.values[slot..slot + D]);
            drop(z);
            clock.mark(Layers);
            rotate(&mut q, &phase);
            rotate(&mut self.keys[slot..slot + D], &phase);
            clock.mark(RoPE);

            for head in 0..HEADS {
                let off = head * HD;
                let query = &q[off..off + HD];
                for (t, score) in a.iter_mut().enumerate() {
                    let i = base + ((start + t) % WINDOW) * D + off;
                    let k = &self.keys[i..i + HD];
                    *score =
                        query.iter().zip(k).map(|(q, k)| q * k).sum::<f32>() / (HD as f32).sqrt();
                }
                clock.mark(Scores);
                softmax(a);
                clock.mark(Softmax);
                let dst = &mut xb[off..off + HD];
                dst.fill(0.0);
                for (t, &alpha) in a.iter().enumerate() {
                    let i = base + ((start + t) % WINDOW) * D + off;
                    llm_fma_saxpy(dst, &self.values[i..i + HD], alpha);
                }
                clock.mark(Values);
            }
            let z = M::prepare(&xb);
            clock.mark(Quant);
            m.o[l].matmul(&z, &mut proj);
            drop(z);
            clock.mark(Layers);
            llm_fma_saxpy(&mut x, &proj, 1.0);
            clock.mark(Other);
            rms(&x, &m.ffn_norm[l * D..], &mut xb);
            clock.mark(Norm);
            let z = M::prepare(&xb);
            clock.mark(Quant);
            m.w1[l].matmul(&z, &mut h1);
            m.w3[l].matmul(&z, &mut h3);
            drop(z);
            clock.mark(Layers);
            for (v, g) in h1.iter_mut().zip(&h3) {
                *v *= 1.0 / (1.0 + (-*v).exp());
                *v *= g;
            }
            clock.mark(SwiGLU);
            let z = M::prepare(&h1);
            clock.mark(Quant);
            m.w2[l].matmul(&z, &mut xb);
            clock.mark(Layers);
            llm_fma_saxpy(&mut x, &xb, 1.0);
            clock.mark(Other);
        }
        rms(&x, &m.final_norm, &mut xb);
        clock.mark(Norm);
        let z = M::prepare(&xb);
        clock.mark(Quant);
        m.cls.matmul(&z, &mut self.logits);
        clock.mark(Classifier);
        let mut best = 0;
        for (i, &v) in self.logits.iter().enumerate().skip(1) {
            if v > self.logits[best] {
                best = i;
            }
        }
        clock.mark(Argmax);
        best
    }
}

fn generate<M: Matrix, const PROFILE: bool>(model: &Model<M>, trace: Option<&String>) {
    let tok = Tokenizer::load(Path::new("tokenizer.bin"), V);
    let mut ids = tok.encode("Once upon a time,");
    assert_eq!(ids, [1, 9038, 2501, 263, 931, 29892]);
    ids.reserve(NEW);
    let mut state = State::new();
    let mut clock = Clock::<PROFILE> {
        last: Instant::now(),
        ns: [0; 11],
    };
    let first = ids.len() - 1;
    for (pos, &id) in ids[..first].iter().enumerate() {
        state.forward(model, id, pos, &mut clock);
    }
    let mut logits = trace.map(|_| Vec::with_capacity(NEW * V * 4));
    clock.ns.fill(0);
    let start = Instant::now();
    clock.last = start;
    for pos in first..first + NEW {
        let next = state.forward(model, ids[pos], pos, &mut clock);
        ids.push(next);
        if let Some(buf) = &mut logits {
            for v in &state.logits {
                assert!(v.is_finite());
                buf.extend_from_slice(&v.to_le_bytes());
            }
        }
    }
    clock.mark(Other);
    let elapsed = start.elapsed().as_nanos();
    if let (Some(path), Some(bytes)) = (trace, logits) {
        fs::write(path, bytes).unwrap();
    }
    println!("{}\n{:?}\n{:?}", elapsed, clock.ns, ids);
    print!("{}", tok.decode(&ids));
}

fn run<M: Matrix>(args: &[String]) {
    let model = Model::<M>::load();
    match args.get(2).map(String::as_str) {
        None => generate::<_, false>(&model, None),
        Some("profile") => generate::<_, true>(&model, None),
        Some("trace") => generate::<_, false>(&model, Some(&args[3])),
        _ => panic!("expected profile or trace PATH"),
    }
}

fn main() {
    let args: Vec<_> = env::args().collect();
    match args[1].as_str() {
        "fp32" => run::<Float>(&args),
        "q8" => run::<Byte<0, false>>(&args),
        "q8g64" => run::<Byte<64, false>>(&args),
        "q8g32" => run::<Byte<32, false>>(&args),
        "q7" => run::<Byte<0, true>>(&args),
        "q8pad" => run::<Byte<0, false, 64>>(&args),
        "q7pad" => run::<Byte<0, true, 128>>(&args),
        "q16" => run::<Wide>(&args),
        "check-export" => Model::<Byte<32, false>>::load().check_export(),
        _ => panic!("unknown regime"),
    }
}

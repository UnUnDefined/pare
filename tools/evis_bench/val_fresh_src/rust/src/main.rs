//! The Rust half of Val-Fresh: `workloads_fresh NAME DATA`.
//!
//! Prints `NAME CHECKSUM` on stdout, and on stderr how many nanoseconds the first of REPS runs took and how many the others, in the median. That is what
//! `adaptive_layout.Clock` reads. Only `work_NAME` is timed and counted: inputs are made before it, and its result is folded into the checksum after it.
mod audio;
mod columnar;
mod crypto;
mod geometry;
mod graph;
mod js;
mod ml;
mod packet;
mod sorting;
mod text;
mod vm;

use std::hint::black_box;
use std::time::Instant;

/// SplitMix64. All inputs come from it, so they are the same everywhere.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed)
    }
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    /// 0..n
    pub fn below(&mut self, n: usize) -> usize {
        ((self.next() as u128 * n as u128) >> 64) as usize
    }
    /// 0..n, and small numbers far more often than large ones
    pub fn skewed(&mut self, n: usize) -> usize {
        let x = self.unit();
        ((x * x * x) * n as f64) as usize
    }
    /// [0, 1)
    pub fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
    /// About a normal distribution. A sum, since `ln` and `cos` need not give the same bits with every libm.
    pub fn normal(&mut self) -> f64 {
        (0..12).map(|_| self.unit()).sum::<f64>() - 6.0
    }
    pub fn pick<'a, T>(&mut self, of: &'a [T]) -> &'a T {
        &of[self.below(of.len())]
    }
}

/// `sin` and `cos` of libm may differ in the last bit between processors. Inputs made with them are rounded, so that this is not seen.
pub fn rounded(x: f64) -> f64 {
    (x * 1048576.0).round() / 1048576.0
}

/// The checksum. Not part of what is measured.
pub struct Sum(u64);

impl Sum {
    pub fn new() -> Self {
        Sum(0xcbf2_9ce4_8422_2325)
    }
    pub fn add(&mut self, x: u64) {
        self.0 = (self.0 ^ x).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        self.0 ^= self.0 >> 29;
    }
    pub fn bytes(&mut self, b: &[u8]) {
        self.add(b.len() as u64);
        for c in b.chunks(8) {
            let mut w = [0; 8];
            w[..c.len()].copy_from_slice(c);
            self.add(u64::from_le_bytes(w));
        }
    }
    pub fn f64(&mut self, x: f64) {
        self.add(x.to_bits());
    }
    pub fn end(self) -> u64 {
        self.0
    }
}

/// Runs `work` REPS times. `prepare` puts the state back to where it was, and `digest` turns state and result into the checksum, both off the clock.
pub fn drive<S, O>(name: &str, mut state: S, prepare: impl Fn(&mut S), work: fn(&mut S) -> O, digest: impl Fn(&S, &O) -> u64) {
    let reps = std::env::var("REPS").map_or(1, |x| x.parse::<usize>().unwrap()).max(1);
    let (mut each, mut result) = (Vec::with_capacity(reps), None);
    for _ in 0..reps {
        prepare(&mut state);
        let start = Instant::now();
        let out = black_box(work(black_box(&mut state)));
        each.push(start.elapsed().as_nanos());
        let sum = digest(&state, &out);
        if *result.get_or_insert(sum) != sum {
            eprintln!("{name}: a later run in the same process has another result");
            std::process::exit(4);
        }
    }
    println!("{name} {:016x}", result.unwrap());
    let first = each[0];
    let rest = if reps > 1 { &mut each[1..] } else { &mut each[..] };
    rest.sort();
    eprintln!("{first} {}", rest[rest.len() / 2]);
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (name, data) = (args[1].as_str(), args.get(2).map_or("", |x| x.as_str()));
    match name {
        "roaring_setops" => columnar::roaring_setops(name),
        "pco_telemetry" => columnar::pco_telemetry(name),
        "ndarray_stencil" => geometry::ndarray_stencil(name),
        "geo_polygons" => geometry::geo_polygons(name),
        "petgraph_routes" => graph::petgraph_routes(name),
        "pathfinding_mix" => graph::pathfinding_mix(name),
        "radsort_records" => sorting::radsort_records(name),
        "regex_logs" => text::regex_logs(name),
        "nucleo_paths" => text::nucleo_paths(name),
        "oxc_modules" => js::oxc_modules(name),
        "smartcore_cluster" => ml::smartcore_cluster(name),
        "wasmi_kernels" => vm::wasmi_kernels(name),
        "p256_ecdsa" => crypto::p256_ecdsa(name),
        "ark_msm_ntt" => crypto::ark_msm_ntt(name),
        "rubato_resample" => audio::rubato_resample(name),
        "symphonia_mp3" => audio::symphonia_mp3(name, data),
        "smoltcp_frames" => packet::smoltcp_frames(name),
        _ => {
            eprintln!("{name}: there is no such workload");
            std::process::exit(2);
        }
    }
}

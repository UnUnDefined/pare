//! Warm, paired timing of the public Rust APIs, including dispatch and call overhead.
//! Run the release binary with --raw to get batch times on stderr and summary CSV on stdout.

use simd_bridge::{add_scaled, has_kernel, reference};
use std::hint::black_box;
use std::time::Instant;

const PAIRS: usize = 12;
const BASE: u32 = 0xace0_1234;
const SCALE: u32 = 0x9876_5431;
const TARGET_NS: u64 = 5_000_000;
// Empty-call control, AVX2 boundaries and tails, then 8 KiB through 64 MiB of working data.
const SIZES: &[usize] = &[
    0, 1, 7, 8, 9, 11, 31, 32, 33, 64, 257, 1024, 8192, 65536, 262144, 1048576, 8388608,
];
type Operation = fn(&mut [u32], &[u32], u32);

#[inline(never)]
fn batch(op: Operation, dst: &mut [u32], src: &[u32], repetitions: u64) -> u64 {
    dst.fill(BASE);
    // The same opaque indirect call for both paths prevents hoisting and specialization.
    let op = black_box(op);
    let scale = black_box(SCALE);
    let start = Instant::now();
    for _ in 0..repetitions {
        op(dst, src, scale);
    }
    let ns = start.elapsed().as_nanos() as u64;
    // Both measurements leave exactly the same cache-warming work for the
    // next one and reuse *identical* addresses. These reads are not timed.
    let factor = SCALE.wrapping_mul(repetitions as u32);
    for (&out, &input) in black_box(dst).iter().zip(src) {
        assert_eq!(out, BASE.wrapping_add(factor.wrapping_mul(input)));
    }
    ns
}

fn median(mut values: [f64; PAIRS]) -> f64 {
    values.sort_unstable_by(f64::total_cmp);
    (values[PAIRS / 2 - 1] + values[PAIRS / 2]) / 2.0
}

fn measure(elements: usize, raw: bool, offset: Option<usize>) {
    // In the layout control keep the source cache-line aligned, and move
    // the destination by 0..15 words relative to a 64-byte boundary.
    let extra = if offset.is_some() { 32 } else { 0 };
    let source: Vec<u32> = (0..elements + extra)
        .map(|i| (i as u32).wrapping_mul(0x9e37_79b9).rotate_left(13))
        .collect();
    let mut destination = vec![0u32; elements + extra];
    let (a, b) = match offset {
        None => (0, 0),
        Some(words) => (
            source.as_ptr().align_offset(64),
            destination.as_ptr().align_offset(64) + words,
        ),
    };
    let src = &source[a..a + elements];
    let dst = &mut destination[b..b + elements];
    let (src_mod64, dst_mod64) = (src.as_ptr().addr() % 64, dst.as_ptr().addr() % 64);
    let mut pair = |reps, rust_first| {
        let (a, b): (Operation, Operation) = if rust_first {
            (reference, add_scaled)
        } else {
            (add_scaled, reference)
        };
        let a_ns = batch(a, dst, src, reps);
        let b_ns = batch(b, dst, src, reps);
        if rust_first {
            (a_ns, b_ns)
        } else {
            (b_ns, a_ns)
        }
    };

    // Warm both paths and choose one batch length for the entire comparison.
    let mut reps = 1;
    loop {
        let (a, b) = pair(reps, true);
        let faster = a.min(b);
        if faster >= TARGET_NS / 10 {
            reps = (reps * TARGET_NS / faster).max(1);
            break;
        }
        reps *= 8;
    }

    let samples: [(_, _); PAIRS] = std::array::from_fn(|i| pair(reps, i % 2 == 0));
    let rust_ns = median(samples.map(|(a, _)| a as f64 / reps as f64));
    let candidate_ns = median(samples.map(|(_, b)| b as f64 / reps as f64));
    let speedup = median(samples.map(|(a, b)| a as f64 / b as f64));
    let wins = samples.iter().filter(|(a, b)| b < a).count();
    println!("{elements},{reps},{PAIRS},{rust_ns:.3},{candidate_ns:.3},{speedup:.4},{wins},{src_mod64},{dst_mod64}");
    if raw {
        for (i, (a, b)) in samples.iter().enumerate() {
            let order = if i % 2 == 0 { "reference" } else { "candidate" };
            eprintln!("{elements},{},{order},{reps},{a},{b}", i + 1);
        }
    }
}

fn main() {
    if cfg!(debug_assertions) {
        eprintln!("Build with cargo build --release --example bench");
        std::process::exit(2);
    }
    if !has_kernel() {
        eprintln!("Kernel unavailable. Refusing to compare Rust against its own fallback.");
        std::process::exit(2);
    }
    let raw = std::env::args().skip(1).any(|arg| arg == "--raw");
    if raw {
        eprintln!("elements,pair,first,repetitions,reference_batch_ns,candidate_batch_ns");
    }
    println!(
        "elements,repetitions,pairs,reference_ns,candidate_ns,speedup,wins,src_mod64,dst_mod64"
    );
    if std::env::args().any(|a| a == "--layout") {
        assert!(!raw, "use --layout without --raw");
        for offset in 0..16 {
            measure(64, false, Some(offset));
        }
        return;
    }
    for &elements in SIZES {
        measure(elements, raw, None);
    }
}

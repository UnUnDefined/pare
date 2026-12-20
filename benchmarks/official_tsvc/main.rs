//! Paired measurements. Run via run.sh to generate and check the Pare crate.
#![forbid(unsafe_code)]

use std::fmt::Debug;
use std::hint::black_box;
use std::time::Instant;

mod pare {
    // Only the two unclassified functions use the original Rust entry points.
    pub use native::{s000_control_saxpy, s311_control_wrapping_sum};
    pub use verified::*;
}

mod preflight;

const WARMUP: usize = 8;
const ROUNDS: usize = 60;
const LARGE: usize = 8_388_608;
const GAIN: u32 = 0x9e37_79b9;
const MASK: u32 = 0x53ca_8f24;
const INIT: u32 = 17;
const CAP: u32 = 1 << 30;
const THRESHOLD: u32 = 1 << 31;

// SplitMix64. Generate inputs outside the timed region.
fn words(n: usize, mut seed: u64) -> Vec<u32> {
    (0..n)
        .map(|_| {
            seed = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let z = (seed ^ (seed >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            let z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            (z ^ (z >> 31)) as u32
        })
        .collect()
}

// Match alignment for both slots without changing the kernels' input types.
// The preflight also checks slices with an offset of one word.
fn aligned(storage: &mut [u32], len: usize) -> &mut [u32] {
    let start = storage.as_ptr().align_offset(64);
    &mut storage[start..start + len]
}

// Balance both order and buffer assignment in every four pairs. Each side
// sees each slot both first and second, even during warmup.
fn measure<F: Copy, T: Eq + Debug>(
    name: &str,
    src: &[u32],
    initial: &[u32],
    variants: [F; 2],
    expected: T,
    invoke: impl Fn(F, &mut [u32], &[u32]) -> T,
) {
    let n = src.len().max(initial.len());
    let mut sources = [(); 2].map(|_| vec![0; src.len() + 15]);
    let inputs = sources.each_mut().map(|storage| {
        let input = aligned(storage, src.len());
        input.copy_from_slice(src);
        &*input
    });
    let mut destinations = [(); 2].map(|_| vec![0; initial.len() + 15]);
    let mut outputs = destinations
        .each_mut()
        .map(|storage| aligned(storage, initial.len()));
    let mut samples = Vec::with_capacity(WARMUP + ROUNDS);
    for round in 0..WARMUP + ROUNDS {
        let mut ns = [0; 2];
        for position in 0..2 {
            let side = (round % 2) ^ position;
            let slot = (round / 2 % 2) ^ position;
            let f = black_box(variants[side]);
            let dst = &mut outputs[slot];
            dst.copy_from_slice(initial);
            let dst = black_box(&mut **dst);
            let input = black_box(inputs[slot]);
            let start = Instant::now();
            let value = black_box(invoke(f, dst, input));
            ns[side] = start.elapsed().as_nanos();
            assert_eq!(value, expected, "{name} n={n} pair={round} side={side}");
        }
        // Both scalar returns must equal the same independently computed value.
        // Compare every output word for mutating kernels, including warmups.
        if outputs[0] != outputs[1] {
            let i = outputs[0]
                .iter()
                .zip(outputs[1].iter())
                .position(|(a, b)| a != b)
                .unwrap();
            panic!(
                "{name} n={n} pair={round} mismatch at {i}: {} vs {}",
                outputs[0][i], outputs[1][i]
            );
        }
        samples.push(ns);
    }
    for (i, [native, pare]) in samples.into_iter().enumerate() {
        let phase = if i < WARMUP { "warmup" } else { "measure" };
        let first = if i % 2 == 0 { "native" } else { "pare" };
        println!("{name}\t{n}\t{i}\t{phase}\t{first}\t{native}\t{pare}");
    }
}

type Scan = fn(&mut [u32]);
type Map = fn(&mut [u32], &[u32]);
type MapK = fn(&mut [u32], &[u32], u32);
type Reduce = fn(&[u32], u32) -> u32;
type Clamp = fn(&[u32], u32, u32) -> u32;
type Search = fn(&[u32], u32) -> usize;
type Fusion = fn(&[u32], u32, u32, u32, u32) -> u32;

// Use function pointers for both paths to preserve the same call boundary.
macro_rules! pair {
    ($name:ident, $ty:ty) => {
        [native::$name as $ty, pare::$name as $ty]
    };
}

fn reductions(src: &[u32], small: &[u32]) {
    let n = src.len();
    let mut sat = small.to_vec();
    sat[n - 1] = u32::MAX; // Saturate on the final word only.
    let sum = small.iter().map(|&x| u64::from(x)).sum::<u64>() + u64::from(INIT);
    assert!(sum < u64::from(CAP));
    measure(
        "s311_sat_add_reduction",
        &sat,
        &[],
        pair!(s311_sat_add_reduction, Reduce),
        u32::MAX,
        |f, _, xs| f(xs, INIT),
    );

    for pct in [10, 100] {
        let mut clamped = small.to_vec();
        let mut min = src.iter().map(|x| x | 1).collect::<Vec<_>>();
        let mut search = src.iter().map(|x| x & (THRESHOLD - 1)).collect::<Vec<_>>();
        let mut index = n;
        if pct < 100 {
            index = (n * pct).div_ceil(100) - 1;
            // One stripe can prove absorption even before a horizontal sum.
            clamped[index] = CAP;
            min[index] = 0;
            search[index] = THRESHOLD;
        }
        let expected_min = *min.iter().min().unwrap();
        assert_eq!(expected_min == 0, pct < 100);
        assert_eq!(
            search.iter().position(|&x| x >= THRESHOLD).unwrap_or(n),
            index
        );

        measure(
            &format!("s311_clamped_reduction_{pct}pct"),
            &clamped,
            &[],
            pair!(s311_clamped_reduction, Clamp),
            if pct < 100 { CAP } else { sum as u32 },
            |f, _, xs| f(xs, INIT, CAP),
        );
        measure(
            &format!("s315_min_reduction_{pct}pct"),
            &min,
            &[],
            pair!(s315_min_reduction, Reduce),
            expected_min,
            |f, _, xs| f(xs, u32::MAX),
        );
        measure(
            &format!("s3110_find_first_ge_{pct}pct"),
            &search,
            &[],
            pair!(s3110_find_first_ge, Search),
            index,
            |f, _, xs| f(xs, THRESHOLD),
        );
    }

    let total = src.iter().map(|&x| u64::from(x)).sum::<u64>() + u64::from(INIT);
    measure(
        "s311_control_wrapping_sum",
        src,
        &[],
        pair!(s311_control_wrapping_sum, Reduce),
        total as u32,
        |f, _, xs| f(xs, INIT),
    );
}

fn fusion(small: &[u32]) {
    // Strictly positive transformed words in 2..=161. A cap equal to a
    // prefix total first becomes reachable on the last word of that prefix.
    let total = |len| {
        let sum = small[..len]
            .iter()
            .map(|&x| (5 * u64::from(x) + 11) / 8)
            .sum::<u64>();
        u32::try_from(sum + u64::from(INIT)).unwrap()
    };
    let full = total(small.len());
    for pct in [1, 10, 50, 100] {
        let cap = if pct == 100 {
            full.checked_add(1).unwrap()
        } else {
            total((small.len() * pct).div_ceil(100))
        };
        measure(
            &format!("s_fusion_map_reduce_{pct}pct"),
            small,
            &[],
            pair!(s_fusion_map_reduce, Fusion),
            cap.min(full),
            |f, _, xs| f(xs, INIT, cap, 5, 11),
        );
    }
}

fn main() {
    preflight::check();
    println!("bench\tsize\tpair\tphase\tfirst\tnative_ns\tpare_ns");
    for n in [32_000, 1_048_576, LARGE] {
        let src = words(n, 0x51a7);
        let initial = words(n, 0xbee5);
        let small = src.iter().map(|x| (x & 255) + 1).collect::<Vec<_>>();
        if n != LARGE {
            measure(
                "s111_prefix_sum",
                &[],
                &initial,
                pair!(s111_prefix_sum, Scan),
                (),
                |f, dst, _| f(dst),
            );
            reductions(&src, &small);
            measure(
                "s_work_elim_reconcile",
                &src,
                &initial,
                pair!(s_work_elim_reconcile, Map),
                (),
                |f, dst, xs| f(dst, xs),
            );
            for (name, variants, k) in [
                (
                    "s_work_elim_double_xor",
                    pair!(s_work_elim_double_xor, MapK),
                    MASK,
                ),
                ("s_work_elim_blend", pair!(s_work_elim_blend, MapK), MASK),
                ("s000_control_saxpy", pair!(s000_control_saxpy, MapK), GAIN),
                (
                    "saxpy_direct",
                    [probe::saxpy_direct as MapK, pare::saxpy_direct as MapK],
                    GAIN,
                ),
            ] {
                measure(name, &src, &initial, variants, (), |f, dst, xs| {
                    f(dst, xs, k)
                });
            }
        }
        fusion(&small);
        measure(
            "s_fusion_3pass_pipeline",
            &src,
            &initial,
            pair!(s_fusion_3pass_pipeline, MapK),
            (),
            |f, dst, xs| f(dst, xs, GAIN),
        );
    }
}

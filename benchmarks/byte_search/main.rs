#![allow(dead_code)]
#[cfg(not(all(
    target_os = "linux",
    target_arch = "x86_64",
    target_feature = "avx2",
    target_feature = "bmi1"
)))]
compile_error!("Requires Linux x86-64 with AVX2 and BMI1");
#[path = "../real_crates_shootout/src/corpus.rs"]
mod corpus;
#[path = ".build/current/pare_index_delim2.rs"]
mod current;
#[path = "../real_crates_shootout/src/kernels.rs"]
mod kernels;
#[path = ".build/narrow/index32.rs"]
mod narrow;
#[path = ".build/pare/first3.rs"]
mod new;
#[path = ".build/current/pare_find_delim4.rs"]
mod old;
mod search;
use corpus::{Format, MIB};
use std::{hint::black_box, time::Instant};

fn check_search() {
    let mut bytes = [0; 544];
    for n in 0..=512 {
        let s = &mut bytes[n % 32..][..n];
        s.fill(0);
        for i in 0..=n {
            for key in [1, 128, 255] {
                if i < n {
                    s[i] = key;
                }
                assert_eq!(new::first3(s, 1, 128, 255), i);
                if i < n {
                    s[i] = 0;
                }
            }
        }
    }
    let mut rng = corpus::Rng(1199);
    for n in 0..=512 {
        let s = &mut bytes[..n];
        for b in s.iter_mut() {
            *b = rng.below(256) as u8;
        }
        for (a, b, c) in [(1, 2, 3), (15, 15, 128), (0, 0, 0), (255, 0, 255)] {
            assert_eq!(new::first3(s, a, b, c), search::first3(s, a, b, c));
            assert_eq!(
                old::pare_find_delim4(s, a, b, c, 254),
                kernels::pare_find_delim4(s, a, b, c, 254)
            );
        }
    }
}

// Each of four methods occurs once in each slot every four rounds.
fn measure(
    task: &str,
    case: &str,
    len: usize,
    rounds: usize,
    names: [&str; 4],
    mut sample: impl FnMut(usize) -> (u128, usize, usize),
) {
    for idx in 0..4 {
        sample(idx);
    }
    for round in 0..rounds {
        for (slot, offset) in [0, 1, 3, 2].into_iter().enumerate() {
            let idx = (round + offset) % 4;
            let (ns, result, calls) = sample(idx);
            println!(
                "{task},{case},{len},{round},{slot},{},{result},{calls},{ns}",
                names[idx]
            );
        }
    }
}
fn first(case: &str, n: usize, where_: usize, shift: usize, rounds: usize) {
    let mut data = vec![b'x'; n + 64];
    let start = data.as_ptr().align_offset(64) + shift;
    let b = &mut data[start..][..n];
    if where_ < n {
        b[where_] = b'"';
    }
    let methods: [fn(&[u8]) -> usize; 4] = [
        |s| search::first3(s, b',', b':', b'"'),
        |s| memchr::memchr3(b',', b':', b'"', s).unwrap_or(s.len()),
        |s| old::pare_find_delim4(s, b',', b':', b'"', b'"'),
        |s| new::first3(s, b',', b':', b'"'),
    ];
    let calls = (4 * MIB / (where_ + 1)).clamp(1, 8192);
    measure(
        "first",
        case,
        n,
        rounds,
        ["rust", "memchr3", "pare4", "pare3"],
        |idx| {
            let f = methods[idx];
            let mut sum = 0;
            let start = Instant::now();
            for _ in 0..calls {
                sum += black_box(f(black_box(b)));
            }
            let ns = start.elapsed().as_nanos();
            assert_eq!(sum, where_ * calls);
            (ns, where_, calls)
        },
    );
}

fn index(case: &str, b: &[u8], rounds: usize) {
    let gold: Vec<u32> = b
        .iter()
        .enumerate()
        .filter_map(|(i, &x)| matches!(x, b';' | b'\n').then_some(i as u32))
        .collect();
    let mut out = vec![0u32; b.len() + 1];
    let methods: [fn(&[u8], &mut [u32]) -> usize; 4] = [
        |s, o| kernels::pare_index_delim2(s, b';', b'\n', o),
        |s, o| {
            let mut n = 0;
            for i in memchr::memchr2_iter(b';', b'\n', s) {
                o[n] = i as u32;
                n += 1;
            }
            n
        },
        |s, o| narrow::index32(s, b';', b'\n', o),
        |s, o| current::pare_index_delim2(s, b';', b'\n', o),
    ];
    let calls = (4096 / b.len()).max(1);
    measure(
        "index",
        case,
        b.len(),
        rounds,
        ["rust", "memchr2", "pare32", "pare_auto"],
        |idx| {
            let f = methods[idx];
            out[..=gold.len()].fill(u32::MAX);
            let start = Instant::now();
            let mut total = 0;
            for _ in 0..calls {
                total += black_box(f(black_box(b), black_box(&mut out)));
            }
            let ns = start.elapsed().as_nanos();
            assert_eq!(total, gold.len() * calls);
            assert!(out[..gold.len()] == gold);
            assert_eq!(out[gold.len()], u32::MAX);
            (ns, gold.len(), calls)
        },
    );
}
fn main() {
    let rounds: usize = std::env::var("ROUNDS")
        .unwrap_or("20".into())
        .parse()
        .unwrap();
    assert!(rounds > 0 && rounds % 4 == 0);
    check_search();
    println!("task,case,bytes,round,slot,variant,result,calls,ns");
    for n in [32 * 1024, 256 * 1024, 4 * MIB] {
        first("last", n, n - 1, 0, rounds);
    }
    first("unaligned", 4 * MIB, 4 * MIB - 1, 1, rounds);
    first("absent", 4 * MIB, 4 * MIB, 0, rounds);
    first("early", 4 * MIB, 7, 0, rounds);

    let (weather, rows) = corpus::records(32 * MIB, Format::Weather);
    assert_eq!(2 * rows, 3_413_614);
    for n in [
        47,
        128,
        1024,
        16383,
        16384,
        16385,
        32768,
        65536,
        131072,
        MIB,
        4 * MIB,
        32 * MIB,
    ] {
        index("weather", &weather[..n], rounds);
    }
    for (case, step) in [
        ("all", 1),
        ("dense", 8),
        ("sparse", 256),
        ("empty", MIB + 1),
    ] {
        index(case, &corpus::stride(MIB, step), rounds);
    }
    let mut rng = corpus::Rng(208);
    let irregular: Vec<u8> = (0..MIB)
        .map(|_| match rng.below(20) {
            0 => b';',
            1 => b'\n',
            _ => b'x',
        })
        .collect();
    index("irregular", &irregular, rounds);
}

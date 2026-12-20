//! Fixture generation and hashing are untimed. Formatting the 1-mers is timed.
use std::fmt::Write;

pub const WIDTH: usize = 60;
pub const N: usize = 2_500_000; // The three sequences contain 2N + 3N + 5N bases.
pub const HEADERS: [&[u8]; 3] = [
    b">ONE Homo sapiens alu\n",
    b">TWO IUB ambiguity codes\n",
    b">THREE Homo sapiens frequency\n",
];

// CLBG fasta data: https://benchmarksgame-team.pages.debian.net/benchmarksgame/program/fasta-rust-1.html
const ALU: &[u8; 287] = b"GGCCGGGCGCGGTGGCTCACGCCTGTAATCCCAGCACTTTGG\
GAGGCCGAGGCGGGCGGATCACCTGAGGTCAGGAGTTCGAGA\
CCAGCCTGGCCAACATGGTGAAACCCCGTCTCTACTAAAAAT\
ACAAAAATTAGCCGGGCGTGGTGGCGCGCGCCTGTAATCCCA\
GCTACTCGGGAGGCTGAGGCAGGAGAATCGCTTGAACCCGGG\
AGGCGGAGGTTGCAGTGAGCCGAGATCGCGCCACTGCACTCC\
AGCCTGGGCGACAGAGCGAGACTCCGTCTCAAAAA";

fn random_bases<'a>(
    seed: &'a mut u32,
    codes: &'static [u8],
    probabilities: &[f64],
) -> impl Iterator<Item = u8> + 'a {
    let mut sum = 0.;
    let cumulative: Vec<_> = probabilities
        .iter()
        .map(|p| {
            sum += p;
            sum
        })
        .collect();
    std::iter::from_fn(move || {
        *seed = (*seed * 3877 + 29573) % 139_968;
        let draw = f64::from(*seed) / 139_968.;
        Some(codes[cumulative.partition_point(|&p| p <= draw)])
    })
}

pub fn generate(n: usize) -> Vec<u8> {
    let mut data = Vec::with_capacity(10 * n + 10 * n / WIDTH + 100);
    let mut record = |header: &[u8], bases: &mut dyn Iterator<Item = u8>, len: usize| {
        data.extend_from_slice(header);
        for i in (0..len).step_by(WIDTH) {
            data.extend(bases.take(WIDTH.min(len - i)));
            data.push(b'\n');
        }
    };
    let mut seed = 42;
    let mut iub = [0.02; 15];
    iub[..4].copy_from_slice(&[0.27, 0.12, 0.12, 0.27]);
    let human = [
        0.3029549426680,
        0.1979883004921,
        0.1975473066391,
        0.3015094502008,
    ];
    record(HEADERS[0], &mut ALU.iter().copied().cycle(), 2 * n);
    record(
        HEADERS[1],
        &mut random_bases(&mut seed, b"acgtBDHKMNRSVWY", &iub),
        3 * n,
    );
    record(
        HEADERS[2],
        &mut random_bases(&mut seed, b"acgt", &human),
        5 * n,
    );
    data
}

pub fn fnv(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf29ce484222325, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x100000001b3)
    })
}

pub fn percentages(counts: [usize; 4]) -> String {
    let total = counts.iter().sum::<usize>() as f64;
    let mut order = [0, 1, 2, 3];
    order.sort_unstable_by_key(|&i| (std::cmp::Reverse(counts[i]), i));
    let mut output = String::new();
    for i in order {
        writeln!(
            output,
            "{} {:.3}",
            b"ACGT"[i] as char,
            100. * counts[i] as f64 / total
        )
        .unwrap();
    }
    output.push('\n');
    output
}

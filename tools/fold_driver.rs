// The caller appends Kernel, CASES, and wrappers using the same three arguments.
// CASES[0] is the original Rust function. Keep this harness independent of the IR.
mod fold_check {
    use super::{CASES, Kernel, STEADY};
    use std::{fmt::Write as _, hint::black_box, time::Instant};

    struct Rng(u64);

    impl Rng {
        fn word(&mut self) -> u32 {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            (z ^ (z >> 31)) as u32
        }
    }

    fn differential() {
        const LENS: &[usize] = &[
            0, 1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257,
            258, 511, 512, 513, 514, 515, 1023, 1024, 1025, 1027, 1028, 1029, 1279, 1280, 1281,
            1285, 1501, 1535, 1536, 1537, 1542, 1793, 2047, 2048, 2049, 2055, 2056, 2057,
        ];
        const EDGE: [u32; 8] = [
            0,
            1,
            u32::MAX,
            u32::MAX - 1,
            0x7fff_ffff,
            0x8000_0000,
            0xaaaa_aaaa,
            0x5555_5555,
        ];
        let mut rng = Rng(0xf39a_d5a1_95e7_b064);
        let count = 16 * LENS.len() + 256;
        for i in 0..count {
            let round = i / LENS.len();
            let (n, offset, init, k, pattern) = if round < 16 {
                let a = (round + i % LENS.len()) % 8;
                let b = (i % LENS.len() + round / 2) % 8;
                (
                    LENS[i % LENS.len()],
                    round,
                    EDGE[a],
                    EDGE[b],
                    (round + i / 7) % 8,
                )
            } else {
                (
                    rng.word() as usize % 4097,
                    rng.word() as usize % 16,
                    rng.word(),
                    rng.word(),
                    7,
                )
            };
            let mut data = vec![0u32; n + offset];
            let xs = &mut data[offset..];
            for (j, v) in xs.iter_mut().enumerate() {
                *v = match pattern {
                    0 => 0,
                    1 => u32::MAX,
                    2 => EDGE[j % EDGE.len()],
                    3 => {
                        if j + 1 == n {
                            u32::MAX
                        } else {
                            1
                        }
                    }
                    4 => k,
                    5 => rng.word() & 255,
                    6 => {
                        if j % 2 == 0 {
                            u32::MAX
                        } else {
                            0
                        }
                    }
                    _ => rng.word(),
                };
            }
            let expected = black_box(CASES[0].1)(xs, init, k);
            for &(name, f) in &CASES[1..] {
                assert_eq!(
                    black_box(f)(xs, init, k),
                    expected,
                    "{name} trial={i} n={n} offset={offset} init={init} k={k}"
                );
            }
        }
        eprintln!(
            "{count} differential inputs passed for {} candidate(s)",
            CASES.len() - 1
        );
    }

    // Store every return value in a preallocated buffer. Check after the clock stops.
    #[inline(never)]
    fn batch(f: Kernel, xs: &[u32], init: u32, k: u32, out: &mut [u32], expected: u32) -> u128 {
        let start = Instant::now();
        for answer in out.iter_mut() {
            *answer = black_box(black_box(f)(black_box(xs), black_box(init), black_box(k)));
        }
        let ns = start.elapsed().as_nanos();
        assert!(
            out.iter().all(|&v| v == expected),
            "incorrect result during timing"
        );
        ns
    }

    // An early exit can be orders of magnitude cheaper. Calibrate both sides
    // separately so that a very fast result does not time just two calls.
    fn repetitions(f: Kernel, xs: &[u32], init: u32, k: u32, expected: u32) -> usize {
        let pilot = batch(f, xs, init, k, &mut [0; 8], expected);
        ((8 * 50_000) / pilot.max(1)).clamp(2, 16_384) as usize
    }

    fn measure() {
        const SIZES: [&str; 3] = ["small", "medium", "large"];
        const GROUPS: [&str; 6] = [
            "high_init",
            "low_init",
            "random",
            "zeros",
            "steady",
            "resist",
        ];
        // Each named case has a fixed length in each phase. No length repeats across phases.
        const LENS: [[[usize; 6]; 3]; 2] = [
            [
                [17, 31, 32, 47, 63, 73],
                [3968, 4095, 4096, 4097, 4221, 1024],
                [64513, 65535, 65536, 65537, 66049, 65538],
            ],
            [
                [23, 41, 64, 77, 97, 101],
                [3899, 3953, 4160, 4203, 4352, 1025],
                [63691, 64512, 65029, 65981, 67584, 66051],
            ],
        ];
        let mut csv = String::from(
            "phase,case,variant,pair,native_ns,candidate_ns,native_reps,candidate_reps\n",
        );
        let native = CASES[0].1;
        for (phase_id, phase) in ["train", "holdout"].iter().enumerate() {
            let mut rng = Rng([0x493c_e2af_8297_15b7, 0xfa50_9081_37da_61b0][phase_id]);
            for (size_id, size) in SIZES.iter().enumerate() {
                for (group_id, group) in GROUPS.iter().enumerate() {
                    let n = LENS[phase_id][size_id][group_id];
                    let mut out = vec![0; 16_384];
                    // Each of five inputs is timed twice in opposite orders.
                    for sample in 0..5 {
                        let low = 1 + (rng.word() & 127);
                        let high = u32::MAX - 1 - (rng.word() & 127);
                        let (init, k) = match *group {
                            "resist" => (STEADY.0, STEADY.1),
                            "high_init" => (high, low),
                            "low_init" => (low, high),
                            "random" => (rng.word(), rng.word()),
                            _ => (0x4000_0000 + low, 0xc000_0000 - low),
                        };
                        let offset = rng.word() as usize % 16;
                        let mut data = vec![0u32; offset + n];
                        let xs = &mut data[offset..];
                        for x in xs.iter_mut() {
                            *x = match *group {
                                "random" => rng.word(),
                                "resist" => STEADY.2,
                                "zeros" => 0,
                                _ => rng.word() & 63,
                            };
                        }
                        let expected = black_box(native)(xs, init, k);
                        for (id, &(name, candidate)) in CASES[1..].iter().enumerate() {
                            assert_eq!(black_box(native)(xs, init, k), expected);
                            assert_eq!(black_box(candidate)(xs, init, k), expected, "{name}");
                            let na = repetitions(native, xs, init, k, expected);
                            let nb = repetitions(candidate, xs, init, k, expected);
                            for order in 0..2 {
                                let pair = 2 * sample + 1 + order;
                                let mut run =
                                    |f, reps| batch(f, xs, init, k, &mut out[..reps], expected);
                                let (a, b) = if (sample + id + order + group_id) % 2 == 0 {
                                    (run(native, na), run(candidate, nb))
                                } else {
                                    let b = run(candidate, nb);
                                    (run(native, na), b)
                                };
                                writeln!(
                                    csv,
                                    "{phase},{size}_{group},{name},{pair},{a},{b},{na},{nb}"
                                )
                                .unwrap();
                            }
                        }
                    }
                }
            }
        }
        print!("{csv}");
    }

    pub fn run() {
        assert_eq!(CASES[0].0, "native");
        differential();
        match std::env::args().nth(1).as_deref() {
            None => (),
            Some("--measure") => measure(),
            Some(flag) => panic!("unexpected argument {flag}"),
        }
    }
}

fn main() {
    fold_check::run();
}

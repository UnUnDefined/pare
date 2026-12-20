use std::fmt::Debug;
use std::fs::File;
use std::hint::black_box;
use std::io::Write;
use std::time::Instant;

pub const ASCII: &str = "1brc_ascii_check_140MB";
pub const FULL: &str = "1brc_full_e2e_10M_rows";
pub const LONG: &str = "json_long_payload_scan_4MB";
const ROUNDS: usize = 12;
const PAIRS: [[usize; 2]; 2] = [[0, 1], [1, 0]];
const TRIPLES: [[usize; 3]; 6] = [
    [0, 1, 2],
    [2, 1, 0],
    [1, 2, 0],
    [0, 2, 1],
    [2, 0, 1],
    [1, 0, 2],
];

// Dispatch once per entire pass. Each workload has statically selected kernels.
// Keep every output for exact comparison, outside the clock, even for batches.
fn sample<'a, T: Debug + Eq>(
    input: &'a [u8],
    f: fn(&'a [u8]) -> T,
    expected: &T,
    batch: usize,
) -> u128 {
    let mut results = Vec::with_capacity(batch);
    let start = Instant::now();
    for _ in 0..batch {
        results.push(black_box(f(black_box(input))));
    }
    let ns = start.elapsed().as_nanos();
    for value in results {
        assert_eq!(&value, expected);
    }
    ns
}

fn median_ms(values: &mut [u128], batch: usize) -> f64 {
    assert_eq!(values.len(), ROUNDS);
    values.sort_unstable();
    let mid = ROUNDS / 2;
    (values[mid - 1] + values[mid]) as f64 / (2e6 * batch as f64)
}

pub struct Suite {
    samples: File,
    tsv: String,
    summary: String,
}

impl Suite {
    pub fn new() -> Self {
        let mut samples = File::create(".build/samples.tsv").unwrap();
        writeln!(samples, "bench\tround\torder\tvariant\tbatch\telapsed_ns").unwrap();
        Self {
            samples,
            tsv: "record\ttrack\tbench\tbytes\tnative_ms\tpare_ms\tspeedup\tnative_gbs\tpare_gbs\tnotes\n".into(),
            summary: format!("\n{:<33} {:>10} {:>10} {:>9} {:>10} {:>10}\n",
                "Median per pass", "Native ms", "Pare ms", "Speedup", "N GB/s", "P GB/s"),
        }
    }

    pub fn run<'a, T: Debug + Eq>(
        &mut self,
        name: &str,
        input: &'a [u8],
        expected: T,
        pair: (fn(&'a [u8]) -> T, fn(&'a [u8]) -> T),
        mut notes: String,
    ) {
        let variants = [pair.0, pair.1];
        let batch = if name == LONG { 32 } else { 1 };
        let with_std = name == ASCII;
        let mut samples: [Vec<u128>; 3] = Default::default();
        for f in variants {
            sample(input, f, &expected, batch);
        }
        if with_std {
            sample(input, <[u8]>::is_ascii, &true, batch);
        }
        for r in 0..ROUNDS {
            let order: &[usize] = if with_std {
                &TRIPLES[r % 6]
            } else {
                &PAIRS[r % 2]
            };
            for (pos, &id) in order.iter().enumerate() {
                let ns = if id == 2 {
                    sample(input, <[u8]>::is_ascii, &true, batch)
                } else {
                    sample(input, variants[id], &expected, batch)
                };
                samples[id].push(ns);
                let variant = ["native", "pare", "std"][id];
                writeln!(
                    self.samples,
                    "{name}\t{}\t{}\t{variant}\t{batch}\t{ns}",
                    r + 1,
                    pos + 1
                )
                .unwrap();
            }
        }

        let n = median_ms(&mut samples[0], batch);
        let p = median_ms(&mut samples[1], batch);
        let bytes = input.len();
        let gbs = |ms| bytes as f64 / (ms * 1e6);
        let (speed, ng, pg) = (n / p, gbs(n), gbs(p));
        self.summary.push_str(&format!(
            "{name:<33} {n:10.4} {p:10.4} {speed:8.3}x {ng:10.3} {pg:10.3}\n"
        ));
        if with_std {
            let std = median_ms(&mut samples[2], batch);
            notes.push_str(&format!(
                " std_bool_ms={std:.6} std_gbs={:.6} std_over_pare={:.6}",
                gbs(std),
                std / p
            ));
            self.summary.push_str(&format!(
                "  std is_ascii (bool) {std:.4} ms, {:.3} GB/s, std time / Pare time {:.3}x\n",
                gbs(std),
                std / p
            ));
        }
        if name == FULL {
            let (ns, ps) = (n * 0.1, p * 0.1);
            notes.push_str(&format!(
                " estimated_1B_native_s={ns:.6} estimated_1B_pare_s={ps:.6}"
            ));
            self.summary.push_str(&format!(
                "  1B projection (100x, memory only)  native {ns:.3} s, Pare {ps:.3} s\n"
            ));
        }
        self.tsv.push_str(&format!(
            "RESULT\t1\t{name}\t{bytes}\t{n:.6}\t{p:.6}\t{speed:.6}\t{ng:.6}\t{pg:.6}\t{notes}\n"
        ));
    }

    pub fn finish(self) {
        eprintln!(
            "All oracle, offset and per-pass comparisons passed. {ROUNDS} rounds.{}",
            self.summary
        );
        print!("{}", self.tsv);
    }
}

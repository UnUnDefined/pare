//! Alternating paired samples. Keep every returned value until its timer stops.
use std::{fmt::Write, fs, hint::black_box, time::Instant};

const ROUNDS: usize = 10;
const TARGET_NS: u64 = 100_000_000;

fn sample<T>(run: &impl Fn() -> T, check: &impl Fn(&T), batch: usize, calls: usize) -> u64 {
    let mut results = Vec::with_capacity(batch.min(calls));
    let mut elapsed = 0;
    for start in (0..calls).step_by(batch) {
        let count = batch.min(calls - start);
        let t = Instant::now();
        for _ in 0..count {
            results.push(run());
        }
        black_box(results.as_slice());
        elapsed += t.elapsed().as_nanos() as u64;
        for value in &results {
            check(value);
        }
        results.clear();
    }
    elapsed
}

// Independent pilot sizes let us time very short Pare calls without also
// running millions of expensive native calls. Freeze both sizes before round 1.
fn calibrate<T>(run: &impl Fn() -> T, check: &impl Fn(&T), batch: usize) -> usize {
    sample(run, check, batch, 1);
    let mut calls = 1;
    loop {
        let ns = sample(run, check, batch, calls).max(1);
        let estimate = (TARGET_NS as f64 * calls as f64 / ns as f64).round() as usize;
        if ns >= 5_000_000 {
            return estimate.max(1);
        }
        calls = (estimate / 10).clamp(calls * 2, calls * 128);
    }
}

fn median(mut x: [f64; ROUNDS]) -> f64 {
    x.sort_unstable_by(f64::total_cmp);
    (x[(ROUNDS - 1) / 2] + x[ROUNDS / 2]) * 0.5
}

pub struct Suite {
    samples: String,
    results: String,
    table: String,
}

impl Suite {
    pub fn new() -> Self {
        eprintln!(
            "{ROUNDS} paired rounds, alternating AB/BA, ~100 ms per side, checking every call"
        );
        Self {
            samples: "bench\tround\tfirst\tnative_calls\tnative_ns\tpare_calls\tpare_ns\n".into(),
            results: String::new(),
            table: format!(
                "{:<36} {:>14} {:>14} {:>12} {:>6}\n",
                "benchmark", "native ms", "Pare ms", "speedup", "wins"
            ),
        }
    }

    pub fn pair<T>(
        &mut self,
        name: &str,
        bytes: usize,
        note: &str,
        batch: usize,
        native: impl Fn() -> T,
        pare: impl Fn() -> T,
        check: impl Fn(&T),
    ) {
        let nc = calibrate(&native, &check, batch);
        let pc = calibrate(&pare, &check, batch);
        let mut ns = [0.; ROUNDS];
        let mut ps = [0.; ROUNDS];
        let mut wins = 0;
        for i in 0..ROUNDS {
            let n = || sample(&native, &check, batch, nc);
            let p = || sample(&pare, &check, batch, pc);
            let (a, b, first) = if i % 2 == 0 {
                (n(), p(), "native")
            } else {
                let b = p();
                (n(), b, "pare")
            };
            ns[i] = a as f64 / nc as f64;
            ps[i] = b as f64 / pc as f64;
            wins += usize::from(ns[i] > ps[i]);
            writeln!(
                self.samples,
                "{name}\t{}\t{first}\t{nc}\t{a}\t{pc}\t{b}",
                i + 1
            )
            .unwrap();
        }
        let (n, p) = (median(ns), median(ps));
        let (nm, pm, ratio) = (n / 1e6, p / 1e6, n / p);
        let (ng, pg) = (bytes as f64 / n, bytes as f64 / p);
        writeln!(self.results, "RESULT\tclbg\t{name}\t{bytes}\t{nm:.12}\t{pm:.12}\t{ratio:.6}\t{ng:.6}\t{pg:.6}\t{note}").unwrap();
        writeln!(
            self.table,
            "{name:<36} {nm:>14.9} {pm:>14.9} {ratio:>11.3}x {wins:>3}/{ROUNDS}"
        )
        .unwrap();
        eprintln!("verified {name} ({nc} native, {pc} Pare calls per round)");
    }

    pub fn report(self) {
        fs::write(".build/samples.tsv", self.samples).unwrap();
        fs::write(".build/results.tsv", &self.results).unwrap();
        eprintln!("\nPer-operation medians, Pare wins by pair\n{}", self.table);
        print!("{}", self.results);
    }
}

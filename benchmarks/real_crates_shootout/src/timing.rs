use crate::corpus::Rng;
use std::hint::black_box;
use std::time::Instant;

pub fn timed<T>(run: impl FnOnce() -> T) -> (u128, T) {
    let start = Instant::now();
    let value = black_box(run());
    (start.elapsed().as_nanos(), value)
}

// Shuffle within each round. A single call already covers at least ~4 MiB.
// Return from each variant only after checking the full result outside timed().
pub fn measure(
    task: &str,
    input: &str,
    bytes: usize,
    variants: &[&str],
    mut sample: impl FnMut(usize) -> (u128, String),
) {
    const ROUNDS: usize = 15;
    let mut rng = Rng(0x515151);
    let mut order: Vec<_> = (0..variants.len()).collect();
    for round in 0..=ROUNDS {
        for i in (1..order.len()).rev() {
            order.swap(i, rng.below(i + 1));
        }
        for &i in &order {
            let (ns, result) = sample(i);
            if round > 0 {
                println!(
                    "{task}\t{input}\t{bytes}\t{}\t{result}\t{round}\t{ns}",
                    variants[i]
                );
            }
        }
    }
}

pub fn scalar<T: Eq + std::fmt::Debug>(
    task: &str,
    input: &str,
    buf: &[u8],
    expected: T,
    variants: &[(&str, fn(&[u8]) -> T)],
) {
    let names: Vec<_> = variants.iter().map(|v| v.0).collect();
    measure(task, input, buf.len(), &names, |i| {
        let f = variants[i].1;
        let (ns, value) = timed(|| f(black_box(buf)));
        assert_eq!(value, expected, "{task} {input} {}", names[i]);
        (ns, format!("{value:?}"))
    });
}

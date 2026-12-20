use std::hint::black_box;
use std::time::Instant;

fn time<T>(reps: usize, f: &mut impl FnMut() -> T) -> f64 {
    let start = Instant::now();
    for _ in 0..reps {
        black_box(f());
    }
    start.elapsed().as_secs_f64() * 1e9 / reps as f64
}

fn median(mut samples: Vec<f64>) -> f64 {
    samples.sort_by(f64::total_cmp);
    samples[samples.len() / 2]
}

fn paired<T>(
    label: &str,
    n: usize,
    mut baseline: impl FnMut() -> T,
    mut kernel: impl FnMut() -> T,
) {
    let mut reps = 8;
    loop {
        time(reps, &mut baseline);
        if time(reps, &mut kernel) * (reps as f64) >= 500_000.0 {
            break;
        }
        reps *= 2;
    }
    let mut native = vec![];
    let mut pare = vec![];
    let mut ratios = vec![];
    for round in 0..21 {
        let (a, b) = if round % 2 == 0 {
            (time(reps, &mut baseline), time(reps, &mut kernel))
        } else {
            let b = time(reps, &mut kernel);
            (time(reps, &mut baseline), b)
        };
        native.push(a);
        pare.push(b);
        ratios.push(a / b);
        println!("sample {label} {n} {round} {reps} {a:.4} {b:.4}");
    }
    println!(
        "baseline={label} n={n} base_ns={:.3} kernel_ns={:.3} speedup={:.3}",
        median(native),
        median(pare),
        median(ratios)
    );
}

fn words(n: usize, mut x: u64) -> Vec<u64> {
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        })
        .collect()
}

// Match cache-line offsets for paired measurements, including separate outputs.
fn aligned<T>(storage: &mut [T], n: usize) -> &mut [T] {
    let offset = storage.as_ptr().align_offset(64);
    &mut storage[offset..][..n]
}

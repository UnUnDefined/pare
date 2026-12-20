use std::{
    hash::{DefaultHasher, Hash, Hasher},
    hint::black_box,
    time::Instant,
};

// Keep setup, hashing, and I/O out of the timed region. Each call is
// black-boxed independently, including calls returning borrowed values.
pub fn measure<T, O: Hash + ?Sized>(case: &str, bytes: usize, output: &O, f: impl FnMut() -> T) {
    let budget = if bytes >= 8 * 1024 * 1024 {
        32_000_000
    } else {
        8_000_000
    };
    measure_for(case, bytes, output, budget, f);
}

pub fn measure_for<T, O: Hash + ?Sized>(
    case: &str,
    bytes: usize,
    output: &O,
    budget: u64,
    mut f: impl FnMut() -> T,
) {
    let mut h = DefaultHasher::new();
    output.hash(&mut h);
    let mut batch = |n: u64| {
        let start = Instant::now();
        for _ in 0..n {
            black_box(f());
        }
        start.elapsed().as_nanos() as u64
    };
    let mut iters = 1;
    let estimate = loop {
        let dt = batch(iters);
        if dt >= 200_000 {
            break dt;
        }
        iters *= 2;
    };
    let n = (iters * budget / estimate).max(1);
    let elapsed = batch(n);
    println!("{case}\t{bytes}\t{n}\t{elapsed}\t{:016x}", h.finish());
}

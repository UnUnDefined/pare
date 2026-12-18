//! Native measurement worker. The controller supplies a generated, safe dispatch module.
use simd_bridge::{reference, Operation};
use std::{
    hint::black_box,
    io::{self, BufRead},
    time::Instant,
};

mod policy;
mod registry;

fn buffer(n: usize, residue: usize, memory: &mut [u32]) -> &mut [u32] {
    let start = memory.as_ptr().align_offset(64) + residue / 4;
    let answer = &mut memory[start..start + n];
    assert_eq!(answer.as_ptr().addr() % 64, residue);
    answer
}

struct Case {
    source: Vec<u32>,
    dest: Vec<u32>,
    src_offset: usize,
    dst_offset: usize,
    n: usize,
    scale: u32,
    initial: u32,
}

impl Case {
    fn new(n: usize, src_offset: usize, dst_offset: usize, seed: usize) -> Self {
        // Change both values and absolute addresses between phases. Only the
        // low six address bits are controlled. Reuse each allocation per pair.
        let pad = 32 + seed * 16;
        let source = (0..n + pad)
            .map(|i| {
                (i as u32 ^ seed as u32)
                    .wrapping_mul(0x9e3779b9)
                    .rotate_left(17)
            })
            .collect();
        Self {
            source,
            dest: vec![0; n + 2 * pad],
            src_offset,
            dst_offset,
            n,
            scale: 0x98765431 ^ (seed as u32 * 0x14236),
            initial: 0xfedcba05 ^ (seed as u32 * 0x6ac47),
        }
    }

    fn selected(&mut self) -> Operation {
        let d = buffer(self.n, self.dst_offset, &mut self.dest);
        let s = buffer(self.n, self.src_offset, &mut self.source);
        policy::select(d, s)
    }

    #[inline(never)]
    fn batch(&mut self, op: Operation, reps: u64) -> u64 {
        let d = buffer(self.n, self.dst_offset, &mut self.dest);
        let s = &*buffer(self.n, self.src_offset, &mut self.source);
        d.fill(self.initial);
        let k = black_box(self.scale);
        let op = black_box(op);
        let start = Instant::now();
        for _ in 0..reps {
            op(d, s, k);
        }
        let ns = start.elapsed().as_nanos() as u64;
        // Check the result, including accumulated wrapping, outside the timer.
        let factor = self.scale.wrapping_mul(reps as u32);
        for (&got, &value) in black_box(d).iter().zip(s) {
            assert_eq!(
                got,
                (self.initial as u64 + factor as u64 * value as u64) as u32
            );
        }
        ns.max(1)
    }

    fn calibrate(&mut self, target: u64) -> u64 {
        let mut reps = 1;
        loop {
            let t = self.batch(reference, reps);
            if t >= target / 8 || reps >= 1 << 24 {
                return (reps * target / t).clamp(1, 1 << 25);
            }
            reps *= 4;
        }
    }
}

fn main() {
    assert!(
        cfg!(target_feature = "avx2") && !cfg!(debug_assertions),
        "The tuner requires native x86-64 AVX2 release builds"
    );
    // Requests contain only integers and names from a fixed registry.
    for line in io::stdin().lock().lines() {
        let line = line.unwrap();
        let fields: Vec<_> = line.split_whitespace().collect();
        let [n, s, d, seed, pairs, micros]: [usize; 6] =
            std::array::from_fn(|i| fields[i].parse().unwrap());
        let mut case = Case::new(n, s, d, seed);
        let reps = case.calibrate(micros as u64 * 1000);
        let mut jobs: Vec<_> = fields[6..]
            .iter()
            .map(|&name| {
                let op: Operation = match name {
                    "selected" => case.selected(),
                    "dispatch" => policy::add_scaled,
                    _ => registry::candidate(name, n),
                };
                case.batch(op, 1);
                (name, op)
            })
            .collect();
        // Rotate the candidate order. For each candidate, counterbalance which
        // member of each pair gets the first turn on these exact addresses.
        for round in 0..pairs {
            for &(name, op) in &jobs {
                let (a, b) = if round % 2 == 0 {
                    (case.batch(reference, reps), case.batch(op, reps))
                } else {
                    let t = case.batch(op, reps);
                    (case.batch(reference, reps), t)
                };
                println!("{n},{s},{d},{name},{round},{reps},{a},{b}");
            }
            jobs.rotate_left(1);
        }
    }
}

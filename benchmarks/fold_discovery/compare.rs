//! Independent, full-scan confirmation of three selected folds.
//! Compile with compare.py. The path environment variables point to fresh local builds.
#![allow(dead_code, unused_parens)]
use std::{hint::black_box, time::Instant};
mod original {
    include!(concat!(env!("FOLD_EXAMPLES"), "/balance.rs"));
    include!(concat!(env!("FOLD_EXAMPLES"), "/heldout.rs"));
}
mod balance {
    include!(concat!(env!("BALANCE_OUT"), "/selected/remaining.rs"));
}
mod inventory {
    include!(concat!(env!("HELDOUT_OUT"), "/selected/inventory.rs"));
}
mod flags {
    include!(concat!(env!("HELDOUT_OUT"), "/selected/retained_flags.rs"));
}

type F = fn(&[u32], u32, u32) -> u32;

fn blocked_cost(xs: &[u32], mut stock: u32, floor: u32) -> u32 {
    for chunk in xs.chunks(1024) {
        let total: u64 = chunk.iter().map(|&x| u64::from(x)).sum();
        stock = stock
            .saturating_sub(total.min(u32::MAX as u64) as u32)
            .max(floor);
        if stock == floor {
            break;
        }
    }
    stock
}

fn combined_flags(xs: &[u32], seed: u32, required: u32) -> u32 {
    if xs.is_empty() {
        return seed;
    }
    xs.iter().fold(seed, |s, &x| s & x) | required
}

fn check(name: &str, methods: [F; 3]) {
    let mut seed = 83471u64;
    let mut word = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        (seed >> 32) as u32
    };
    // Every timed input forces a full scan. Hold bit 31 high while required has it
    // clear. Charges never approach the distance between start and floor.
    const N: usize = 65539;
    const REPS: usize = 16;
    let mut values = [0u32; REPS];
    let mut rows = Vec::new();
    for r in 0..36 {
        let mut xs: Vec<u32> = (0..N + r % 16).map(|_| word()).collect();
        let buf = &mut xs[r % 16..];
        let (start, k) = (u32::MAX, word() & 0x0000ffff);
        for x in buf.iter_mut() {
            if name == "retained_flags" {
                *x |= 1 << 31;
            } else {
                *x &= 0xff;
            }
        }
        let expected = if name == "retained_flags" {
            (0..32).fold(0, |answer, bit| {
                let mask = 1 << bit;
                if k & mask != 0 || buf.iter().all(|x| x & mask != 0) {
                    answer | mask
                } else {
                    answer
                }
            })
        } else {
            let sum = buf.iter().map(|x| u64::from(*x)).sum::<u64>();
            assert!(sum + u64::from(k) < u64::from(start));
            start - sum as u32
        };
        for &f in &methods {
            assert_eq!(black_box(f)(buf, start, k), expected);
        }
        let order = [
            [0, 1, 2],
            [2, 0, 1],
            [1, 2, 0],
            [1, 0, 2],
            [0, 2, 1],
            [2, 1, 0],
        ][r % 6];
        let mut time = [0u128; 3];
        for i in order {
            let f = methods[i];
            let start_time = Instant::now();
            for value in &mut values {
                *value = black_box(black_box(f)(black_box(buf), black_box(start), black_box(k)));
            }
            time[i] = start_time.elapsed().as_nanos();
            assert!(values.iter().all(|v| *v == expected));
        }
        if r >= 6 {
            rows.push(time);
        }
    }
    for (r, [native, manual, selected]) in rows.into_iter().enumerate() {
        println!("{name},{N},{r},{REPS},{native},{manual},{selected}");
    }
}

fn main() {
    println!("function,length,round,reps,native_ns,manual_ns,selected_ns");
    check(
        "remaining",
        [original::remaining, blocked_cost, balance::remaining],
    );
    check(
        "inventory",
        [
            |x, i, _| original::inventory(x, i),
            |x, i, _| blocked_cost(x, i, 0),
            |x, i, _| inventory::inventory(x, i),
        ],
    );
    check(
        "retained_flags",
        [
            original::retained_flags,
            combined_flags,
            flags::retained_flags,
        ],
    );
}

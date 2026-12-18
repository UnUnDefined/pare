//! Consume the archived policy. Retune on the intended machine before adoption.
mod policy {
    include!("../results/optimizer/checked/policy.rs");
}

use std::hint::black_box;

fn main() {
    // Exercise recorded keys, unknown keys, both calling patterns and canaries.
    for n in [0, 1, 2, 63, 64, 1024, 8192, 65536, 262144, 1 << 20, 1 << 23] {
        for (s, d) in [(0, 0), (0, 16), (4, 4), (32, 48), (12, 60)] {
            let src = vec![u32::MAX; n + 32];
            let mut dst = vec![3u32; n + 32];
            let i = src.as_ptr().align_offset(64) + s / 4;
            let j = dst.as_ptr().align_offset(64) + d / 4;
            let a = black_box(&src[i..i + n]);
            let b = black_box(&mut dst[j..j + n]);
            let update = policy::select(b, a);
            update(b, a, 5);
            policy::add_scaled(b, a, 1);
            // 3 + 5 * MAX + MAX = -3 modulo 2^32.
            assert!(b.iter().all(|&x| x == u32::MAX - 2));
            assert!(dst[..j].iter().chain(&dst[j + n..]).all(|&x| x == 3));
        }
    }
    println!("Both policy entry points passed all 55 input layouts.");
}

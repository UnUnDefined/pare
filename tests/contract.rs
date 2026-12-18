use simd_bridge::{
    add_scaled, add_scaled_aligned, add_scaled_scalar, add_scaled_x2, add_scaled_x4, candidates,
    has_kernel, reference,
};

type Operation = fn(&mut [u32], &[u32], u32);
const OPERATIONS: &[(&str, Operation)] = &[
    ("reference", reference),
    ("add_scaled", add_scaled),
    ("add_scaled_aligned", add_scaled_aligned),
    ("add_scaled_scalar", add_scaled_scalar),
    ("add_scaled_x2", add_scaled_x2),
    ("add_scaled_x4", add_scaled_x4),
    ("short", candidates::short),
    ("blocked", candidates::blocked),
    ("aligned", candidates::aligned),
    ("masked", candidates::masked),
    ("exact_7", candidates::exact::<7>),
    ("exact_128", candidates::exact::<128>),
];

#[test]
fn upstream_eleven() {
    let mut dst = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
    add_scaled(&mut dst, &[5; 11], 3);
    assert_eq!(dst, [15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25]);
}

#[test]
fn selection() {
    let expected = cfg!(all(
        target_os = "linux",
        target_pointer_width = "64",
        not(feature = "portable")
    ));
    #[cfg(target_arch = "x86_64")]
    assert_eq!(
        has_kernel(),
        expected && std::is_x86_feature_detected!("avx2")
    );
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = expected;
        assert!(!has_kernel());
    }
}

#[test]
fn mismatch_is_rejected_before_first_store() {
    for &(name, op) in OPERATIONS {
        for (dst_len, src_len) in [
            (0, 1),
            (7, 6),
            (6, 7),
            (9, 0),
            (9, 8),
            (9, 10),
            (257, 256),
            (257, 258),
        ] {
            let mut dst = vec![99; dst_len];
            let src = vec![1; src_len];
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                op(&mut dst, &src, 5);
            }));
            assert!(
                result.is_err(),
                "{name} accepted lengths {dst_len} and {src_len}"
            );
            assert!(
                dst.iter().all(|&x| x == 99),
                "{name} modified the destination"
            );
        }
    }
}

#[test]
fn differential() {
    let mut rng = 0x782b_0e45u32;
    let mut random = || {
        rng ^= rng << 13;
        rng ^= rng >> 17;
        rng ^= rng << 5;
        rng
    };
    for n in (0..=80).chain([127, 128, 129, 255, 256, 257, 1023, 1024, 1025]) {
        let src: Vec<_> = (0..n + 16).map(|_| random()).collect();
        let original: Vec<_> = (0..n + 16).map(|_| random()).collect();
        // Reuse allocations so left and right actually sweep every u32
        // alignment within a 64-byte vector across all kernels.
        let mut got = original.clone();
        let mut oracle = original.clone();
        for scale in [0, 1, 2, 1 << 31, u32::MAX, random()] {
            for left in 0..16 {
                for right in 0..16 {
                    let input = &src[right..right + n];
                    oracle.copy_from_slice(&original);
                    // Even MAX * MAX + MAX fits u64. Cast only at the end.
                    for i in 0..n {
                        oracle[left + i] =
                            (original[left + i] as u64 + input[i] as u64 * scale as u64) as u32;
                    }
                    for &(name, op) in OPERATIONS {
                        got.copy_from_slice(&original);
                        op(&mut got[left..left + n], input, scale);
                        // Compare the complete allocation to catch stray writes.
                        assert_eq!(
                            got, oracle,
                            "{name} n={n} left={left} right={right} scale={scale}"
                        );
                    }
                }
            }
        }
    }
}

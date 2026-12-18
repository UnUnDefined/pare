use simd_bridge::{add_scaled, has_kernel, reference};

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
    for n in [0, 7, 8, 10] {
        let mut dst = [99; 9];
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            add_scaled(&mut dst, &vec![1; n], 5);
        }));
        assert!(result.is_err());
        assert_eq!(dst, [99; 9]);
    }
}

#[test]
fn differential() {
    // Each pointer independently takes every u32 offset within a vector.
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
        for scale in [0, 1, 2, 1 << 31, u32::MAX, random()] {
            for left in 0..8 {
                for right in 0..8 {
                    let input = &src[right..right + n];
                    let mut got = original.clone();
                    let mut want = got.clone();
                    let mut oracle = got.clone();
                    // Even MAX * MAX + MAX fits u64. Cast only at the end.
                    for i in 0..n {
                        oracle[left + i] =
                            (original[left + i] as u64 + input[i] as u64 * scale as u64) as u32;
                    }
                    reference(&mut want[left..left + n], input, scale);
                    add_scaled(&mut got[left..left + n], input, scale);
                    assert_eq!(want, oracle);
                    assert_eq!(got, oracle, "n={n} left={left} right={right} scale={scale}");
                }
            }
        }
    }
}

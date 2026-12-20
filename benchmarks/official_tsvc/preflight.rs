//! Exercise empty, offset, overflowing, tail and boundary cases before timing.
use super::*;

pub fn check() {
    for n in [
        0, 1, 2, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 257, 1025,
    ] {
        let data = words(n + 1, 0x1234);
        let xs = &data[1..];
        let initial = words(n + 2, 0xfade);
        let mut a = initial.clone();
        let mut b = initial.clone();
        native::s111_prefix_sum(&mut a[1..n + 1]);
        pare::s111_prefix_sum(&mut b[1..n + 1]);
        assert_eq!(a, b);
        native::s_work_elim_reconcile(&mut a[1..n + 1], xs);
        pare::s_work_elim_reconcile(&mut b[1..n + 1], xs);
        assert_eq!(a, b);
        assert_eq!(&b[1..n + 1], xs);

        for k in [0, 1, MASK, THRESHOLD, u32::MAX] {
            assert_eq!(
                native::s311_sat_add_reduction(xs, k),
                pare::s311_sat_add_reduction(xs, k)
            );
            assert_eq!(
                native::s315_min_reduction(xs, k),
                pare::s315_min_reduction(xs, k)
            );
            assert_eq!(
                native::s3110_find_first_ge(xs, k),
                pare::s3110_find_first_ge(xs, k)
            );
            for cap in [0, CAP, u32::MAX] {
                assert_eq!(
                    native::s311_clamped_reduction(xs, k, cap),
                    pare::s311_clamped_reduction(xs, k, cap)
                );
                assert_eq!(
                    native::s_fusion_map_reduce(xs, k, cap, GAIN, MASK),
                    pare::s_fusion_map_reduce(xs, k, cap, GAIN, MASK)
                );
            }
            for (rust, lifted) in [
                (
                    native::s_work_elim_double_xor as MapK,
                    pare::s_work_elim_double_xor as MapK,
                ),
                (native::s_work_elim_blend, pare::s_work_elim_blend),
                (
                    native::s_fusion_3pass_pipeline,
                    pare::s_fusion_3pass_pipeline,
                ),
                (probe::saxpy_direct, pare::saxpy_direct),
            ] {
                a.copy_from_slice(&initial);
                b.copy_from_slice(&initial);
                rust(&mut a[1..n + 1], xs, k);
                lifted(&mut b[1..n + 1], xs, k);
                assert_eq!(a, b);
            }
        }
    }
    eprintln!("Preflight passed for 20 lengths including empty slices and SIMD tails.");
}

mod timing;
use candle_core::{
    cpu::kernels::VecOps,
    quantized::{
        k_quants::{BlockQ8_0, QK8_0},
        GgmlType,
    },
};
use half::{bf16, f16};
use std::hint::black_box;
use timing::measure;

fn dot<T: VecOps>(name: &str, a: &[T], b: &[T], zero: T, bits: impl Fn(T) -> u32) {
    let run = || {
        let mut out = zero;
        // Both arrays have k initialized elements, and output is disjoint.
        unsafe {
            T::vec_dot(
                black_box(a.as_ptr()),
                black_box(b.as_ptr()),
                black_box(&mut out),
                black_box(a.len()),
            );
        }
        out
    };
    measure(
        &format!("{name}/{}", a.len()),
        std::mem::size_of_val(a),
        &bits(run()),
        run,
    );
}

fn main() {
    assert!(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma"));
    assert_eq!(QK8_0, 32);
    for k in [64, 128, 256, 512] {
        let a: Vec<f32> = (0..k).map(|i| i as f32).collect();
        let b: Vec<f32> = (0..k).map(|i| i as f32 * 0.5).collect();
        dot("f32", &a, &b, 0f32, f32::to_bits);
        macro_rules! narrow {
            ($t:ident) => {{
                let to_half = |v: &[f32]| v.iter().copied().map($t::from_f32).collect::<Vec<_>>();
                dot(stringify!($t), &to_half(&a), &to_half(&b), $t::ZERO, |v| {
                    v.to_bits() as u32
                });
            }};
        }
        narrow!(f16);
        narrow!(bf16);
        let quantize = |v: &[f32]| {
            let mut blocks = vec![BlockQ8_0::zeros(); k / QK8_0];
            BlockQ8_0::from_float(v, &mut blocks);
            blocks
        };
        let x = quantize(&a);
        let y = quantize(&b);
        let run = || BlockQ8_0::vec_dot(black_box(k), black_box(&x), black_box(&y));
        measure(
            &format!("q8_0/{k}"),
            k / QK8_0 * size_of::<BlockQ8_0>(),
            &run().to_bits(),
            run,
        );
    }
}

"""Differential and timing harness linked by pare_wave3_rattle."""

from pare_fp64_rattle import RELU, SAXPY


def harness(kind):
    bias = kind != SAXPY
    return (
        RUST.replace("BIAS_ARG", ", bias: f64" if bias else "")
        .replace("BIAS_VAL", ", black_box(bias)" if bias else "")
        .replace("ADDEND", "bias" if bias else "*y")
        .replace("let bias =", "let bias =" if bias else "let _bias =")
        .replace("CLAMP", "if v > 0.0 { v } else { 0.0 }" if kind == RELU else "v")
    )


RUST = r"""
#[inline(never)]
#[unsafe(no_mangle)]
pub fn native(dst: &mut [f64], src: &[f64], alpha: f64 BIAS_ARG) {
    for (y, x) in dst.iter_mut().zip(src) {
        let v = x.mul_add(alpha, ADDEND);
        *y = CLAMP;
    }
}

fn main() {
    assert!(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma"));
    let special = [0., -0., f64::MAX, -f64::MAX, f64::INFINITY, f64::NEG_INFINITY,
                   1., -1., f64::from_bits(1), f64::MIN_POSITIVE, -f64::from_bits(1),
                   f64::from_bits(0xfff8_0000_0000_0123), f64::from_bits(0x7ff0_0000_0000_1234)];
    for n in 0..=129 {
        for shift in 0..special.len() {
            let alpha = special[shift];
            let bias = special[(shift + 3) % special.len()];
            let mut data = words(n+8, 93).into_iter().map(f64::from_bits).collect::<Vec<_>>();
            let src = (0..n).map(|i| if i%2==0 {special[i%special.len()]} else {data[i]})
                .collect::<Vec<_>>();
            for j in 0..n/2 { data[j+3] = special[(j+shift+1)%special.len()]; }
            let mut expected = data.clone();
            let dst = &mut data[3..][..n];
            unsafe { KERNEL(dst.as_mut_ptr(), src.as_ptr(), n, alpha BIAS_VAL); }
            for (x, y) in src.iter().zip(&mut expected[3..]) {
                let operands = [*x, alpha, ADDEND];
                let v = x.mul_add(alpha, ADDEND);
                let v = if v.is_nan() {
                    let first = operands.into_iter().find(|x| x.is_nan())
                        .map_or(0xfff8_0000_0000_0000, f64::to_bits);
                    f64::from_bits(first | (1 << 51))
                } else { v };
                *y = CLAMP;
            }
            for (x,y) in data.iter().zip(&expected) {
                assert_eq!(x.to_bits(),y.to_bits(), "n={n} shift={shift}");
            }
        }
    }
    println!("differential=passed");
    if !std::env::args().any(|v| v=="--bench") {return;}
    for n in [1024,65536] {
        let mut inputs = (0..n+8).map(|x| (x as f64-512.0)*0.001).collect::<Vec<_>>();
        let mut left = vec![1.; n+8];
        let mut right = left.clone();
        let src = aligned(&mut inputs, n);
        let a = aligned(&mut left, n);
        let b = aligned(&mut right, n);
        let alpha = 0.75;
        let bias = 1.25;
        paired("rust", n,
            || native(black_box(&mut *a), black_box(&*src), black_box(alpha) BIAS_VAL),
            || unsafe {KERNEL(black_box(b.as_mut_ptr()),black_box(src.as_ptr()),
                                black_box(n),black_box(alpha) BIAS_VAL)});
        assert_eq!(a,b);
    }
}
"""

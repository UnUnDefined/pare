//! Ordinary safe Rust. The same four functions are the complete input to pare-fast.

pub fn llm_dot_u8_i8(a: &[u8], b: &[i8]) -> i32 {
    assert_eq!(a.len(), b.len());
    let mut acc = 0i32;
    for i in 0..a.len() {
        acc = acc.wrapping_add((a[i] as i32) * (b[i] as i32));
    }
    acc
}

pub fn llm_dot_u7_i8(a: &[u8], b: &[i8]) -> i32 {
    assert_eq!(a.len(), b.len());
    assert!(a.is_ascii());
    let mut acc = 0i32;
    for i in 0..a.len() {
        acc = acc.wrapping_add((a[i] as i32) * (b[i] as i32));
    }
    acc
}

pub fn llm_dot_i16(a: &[i16], b: &[i16]) -> i32 {
    assert_eq!(a.len(), b.len());
    let mut acc = 0i32;
    for i in 0..a.len() {
        acc = acc.wrapping_add((a[i] as i32) * (b[i] as i32));
    }
    acc
}

pub fn llm_fma_saxpy(dst: &mut [f32], src: &[f32], alpha: f32) {
    assert_eq!(dst.len(), src.len());
    for i in 0..dst.len() {
        dst[i] = src[i].mul_add(alpha, dst[i]);
    }
}

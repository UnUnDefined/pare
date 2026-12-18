//! Independent original loops for synthesis and native comparisons.

#[inline(never)]
pub fn scaled_add(dst: &mut [u32], src: &[u32], k: u32) {
    assert_eq!(dst.len(), src.len());
    for (d, &s) in dst.iter_mut().zip(src) {
        *d = d.wrapping_add(s.wrapping_mul(k));
    }
}

#[inline(never)]
pub fn saturating(dst: &mut [u32], src: &[u32], k: u32) {
    assert_eq!(dst.len(), src.len());
    for i in 0..dst.len() {
        dst[i] = dst[i].saturating_add(src[i].wrapping_mul(k));
    }
}

#[inline(never)]
pub fn distance(dst: &mut [u32], src: &[u32], k: u32) {
    assert_eq!(dst.len(), src.len());
    for i in 0..src.len() {
        let high = dst[i].max(src[i]);
        let low = dst[i].min(src[i]);
        dst[i] = high.wrapping_sub(low).min(k);
    }
}

#[inline(never)]
pub fn blend(dst: &mut [u32], src: &[u32], k: u32) {
    assert_eq!(dst.len(), src.len());
    for (d, s) in dst.iter_mut().zip(src.iter()) {
        *d = (*d & !k) | (*s & k);
    }
}

#[inline(never)]
pub fn threshold(dst: &mut [u32], src: &[u32], k: u32) {
    assert_eq!(dst.len(), src.len());
    let mut i = 0;
    while i < dst.len() {
        let delta = src[i].saturating_sub(k);
        dst[i] = dst[i].max(delta.wrapping_shr(3));
        i += 1;
    }
}

#[inline(never)]
pub fn mix(dst: &mut [u32], src: &[u32], k: u32) {
    assert_eq!(src.len(), dst.len());
    for i in 0..dst.len() {
        let x = (src[i] ^ k).wrapping_mul(31);
        dst[i] = x.wrapping_add(dst[i].wrapping_shl(4));
    }
}

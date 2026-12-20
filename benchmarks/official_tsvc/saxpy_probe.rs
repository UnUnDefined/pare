//! Supplemental matched SAXPY, timed separately from the native control.
pub fn saxpy_direct(dst: &mut [u32], src: &[u32], k: u32) {
    assert_eq!(dst.len(), src.len());
    for i in 0..dst.len() {
        dst[i] = dst[i].wrapping_add(src[i].wrapping_mul(k));
    }
}

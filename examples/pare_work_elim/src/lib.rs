//! Pare work-elimination benchmark suite: ordinary Rust loops with Z3-provable
//! algebraic, dead-read (write-only), and saturating work eliminations.

#[inline(never)]
pub fn stock_reconciliation(dst: &mut [u32], src: &[u32]) {
    assert_eq!(dst.len(), src.len());
    for i in 0..dst.len() {
        let taken = src[i].min(dst[i]);
        let remainder = src[i].saturating_sub(dst[i]);
        dst[i] = taken.wrapping_add(remainder);
    }
}

#[inline(never)]
pub fn raise_floor(dst: &mut [u32], src: &[u32], k: u32) {
    assert_eq!(dst.len(), src.len());
    for i in 0..dst.len() {
        dst[i] = dst[i].saturating_add(src[i].saturating_sub(dst[i])).min(k);
    }
}

#[inline(never)]
pub fn distributive_scale(dst: &mut [u32], src: &[u32], k: u32) {
    assert_eq!(dst.len(), src.len());
    for i in 0..dst.len() {
        dst[i] = dst[i].wrapping_mul(k).wrapping_add(src[i].wrapping_mul(k));
    }
}

#[inline(never)]
pub fn bounded_gap(dst: &mut [u32], src: &[u32], k: u32) {
    assert_eq!(dst.len(), src.len());
    for i in 0..dst.len() {
        let hi = dst[i].max(src[i]);
        let lo = dst[i].min(src[i]);
        dst[i] = hi.saturating_sub(lo).min(k);
    }
}

#[inline(never)]
pub fn sat_min_collapse(dst: &mut [u32], src: &[u32]) {
    assert_eq!(dst.len(), src.len());
    for i in 0..dst.len() {
        dst[i] = dst[i].saturating_sub(dst[i].saturating_sub(src[i]));
    }
}

#[inline(never)]
pub fn double_xor_mask(dst: &mut [u32], src: &[u32], k: u32) {
    assert_eq!(dst.len(), src.len());
    for i in 0..dst.len() {
        dst[i] = ((dst[i] ^ src[i]) ^ dst[i]) & k;
    }
}

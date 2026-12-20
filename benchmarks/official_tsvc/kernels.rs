//! Safe u32 loop adaptations for Pare Track 2. IDs are local to this track.
//! See README.md for the correspondence to TSVC.

pub fn s111_prefix_sum(values: &mut [u32]) {
    let mut running = 0u32;
    for x in values.iter_mut() {
        running = running.wrapping_add(*x);
        *x = running;
    }
}

pub fn s311_sat_add_reduction(src: &[u32], init: u32) -> u32 {
    let mut acc = init;
    for &x in src {
        acc = acc.saturating_add(x);
    }
    acc
}

pub fn s311_clamped_reduction(src: &[u32], init: u32, cap: u32) -> u32 {
    let mut acc = init;
    for &x in src {
        acc = acc.saturating_add(x).min(cap);
    }
    acc
}

pub fn s315_min_reduction(src: &[u32], init: u32) -> u32 {
    let mut acc = init;
    for &x in src {
        acc = acc.min(x);
    }
    acc
}

pub fn s3110_find_first_ge(src: &[u32], threshold: u32) -> usize {
    src.iter()
        .position(|&x| x >= threshold)
        .unwrap_or(src.len())
}

pub fn s_fusion_map_reduce(src: &[u32], init: u32, cap: u32, a: u32, b: u32) -> u32 {
    let mut tmp = vec![0u32; src.len()];
    for i in 0..src.len() {
        tmp[i] = src[i].wrapping_mul(a).wrapping_add(b) >> 3;
    }
    let mut acc = init;
    for &x in &tmp {
        acc = acc.saturating_add(x).min(cap);
    }
    acc
}

pub fn s_fusion_3pass_pipeline(dst: &mut [u32], src: &[u32], gain: u32) {
    assert_eq!(dst.len(), src.len());
    for i in 0..dst.len() {
        dst[i] = dst[i].wrapping_add(src[i].wrapping_mul(gain));
    }
    for i in 0..dst.len() {
        dst[i] = dst[i].min(0xbfff_ffff);
    }
    for i in 0..dst.len() {
        dst[i] = dst[i] ^ 0xa5a5_5a5a;
    }
}

pub fn s_work_elim_reconcile(dst: &mut [u32], src: &[u32]) {
    assert_eq!(dst.len(), src.len());
    for i in 0..dst.len() {
        let kept = dst[i].min(src[i]);
        let extra = src[i].saturating_sub(dst[i]);
        dst[i] = kept.wrapping_add(extra);
    }
}

pub fn s_work_elim_double_xor(dst: &mut [u32], src: &[u32], k: u32) {
    assert_eq!(dst.len(), src.len());
    for i in 0..dst.len() {
        dst[i] = ((dst[i] ^ src[i]) ^ dst[i]) & k;
    }
}

pub fn s_work_elim_blend(dst: &mut [u32], src: &[u32], k: u32) {
    assert_eq!(dst.len(), src.len());
    for (d, &s) in dst.iter_mut().zip(src) {
        *d = (*d & !k) | (s & k);
    }
}

// Naming the bound keeps this control on the native path at 44a49a1.
// The direct-bound version in saxpy_probe.rs also measures the available lift.
pub fn s000_control_saxpy(dst: &mut [u32], src: &[u32], k: u32) {
    let n = dst.len();
    assert_eq!(n, src.len());
    for i in 0..n {
        dst[i] = dst[i].wrapping_add(src[i].wrapping_mul(k));
    }
}

pub fn s311_control_wrapping_sum(src: &[u32], init: u32) -> u32 {
    let mut acc = init;
    for &x in src {
        acc = acc.wrapping_add(x);
    }
    acc
}

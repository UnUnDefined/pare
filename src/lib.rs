//! A fixed AVX2 kernel with a portable Rust reference.
//! See SPEC.md for what the AnTT check does and does not cover.
#![deny(unsafe_op_in_unsafe_fn)]

/// Compute `dst[i] += scale * src[i]` modulo 2^32, using ordinary Rust.
///
/// # Panics
/// Panics before any write if the lengths differ.
#[inline(never)]
pub fn reference(dst: &mut [u32], src: &[u32], scale: u32) {
    assert_eq!(dst.len(), src.len());
    for (d, &s) in dst.iter_mut().zip(src) {
        *d = d.wrapping_add(scale.wrapping_mul(s));
    }
}

#[cfg(all(
    target_arch = "x86_64",
    target_os = "linux",
    target_pointer_width = "64",
    not(feature = "portable")
))]
mod kernel {
    core::arch::global_asm!(include_str!("../kernels/add_scaled.s"));

    unsafe extern "C" {
        fn simd_bridge_add_scaled_avx2_v1(
            dst: *mut u32,
            n: usize,
            src: *const u32,
            m: usize,
            scale: u32,
        );
    }

    pub fn has_kernel() -> bool {
        std::is_x86_feature_detected!("avx2")
    }

    pub fn dispatch(dst: &mut [u32], src: &[u32], scale: u32) {
        if !has_kernel() {
            return super::reference(dst, src, scale);
        }
        assert_eq!(dst.len(), src.len());
        // SAFETY: The hidden leaf uses SysV integer registers (rdi,rsi,rdx,rcx,r8d)
        // and no stack scratch space. Rust supplies live, nonoverlapping,
        // equal-length slices. Their byte sizes fit isize, so index + 8 fits
        // usize. Vector accesses are unaligned and only cover complete blocks.
        // The tail handles 0..7 words, including the empty case without access.
        // The OS and CPU support AVX2. The kernel makes no calls or unwinds.
        unsafe {
            simd_bridge_add_scaled_avx2_v1(
                dst.as_mut_ptr(),
                dst.len(),
                src.as_ptr(),
                src.len(),
                scale,
            );
        }
    }
}

#[cfg(not(all(
    target_arch = "x86_64",
    target_os = "linux",
    target_pointer_width = "64",
    not(feature = "portable")
)))]
mod kernel {
    pub fn has_kernel() -> bool {
        false
    }
    pub use super::reference as dispatch;
}

/// Whether this build and machine support the AVX2 kernel.
pub use kernel::has_kernel;

/// Update `dst[i]` with `(dst[i] + scale * src[i]) mod 2^32`.
/// Uses the AVX2 candidate when available and the Rust reference otherwise.
///
/// # Panics
/// Panics before any write if the lengths differ.
///
/// ```
/// let mut out = [1, u32::MAX];
/// simd_bridge::add_scaled(&mut out, &[3, 1], 2);
/// assert_eq!(out, [7, 1]);
/// ```
#[inline(never)]
pub fn add_scaled(dst: &mut [u32], src: &[u32], scale: u32) {
    kernel::dispatch(dst, src, scale);
}

//! A family of AVX2 kernels with a portable Rust reference.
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
    core::arch::global_asm!(include_str!("../kernels/variant.s"));
    core::arch::global_asm!(include_str!("../kernels/variant2.s"));
    core::arch::global_asm!(include_str!("../kernels/variant3.s"));
    core::arch::global_asm!(include_str!("../kernels/variant4.s"));

    type Leaf = unsafe extern "C" fn(*mut u32, usize, *const u32, usize, u32);

    unsafe extern "C" {
        fn simd_bridge_variant_v4(d: *mut u32, n: usize, s: *const u32, m: usize, k: u32);
        fn simd_bridge_variant_v3(d: *mut u32, n: usize, s: *const u32, m: usize, k: u32);
        fn simd_bridge_add_scaled_avx2_v1(d: *mut u32, n: usize, s: *const u32, m: usize, k: u32);
        fn simd_bridge_variant_v1(d: *mut u32, n: usize, s: *const u32, m: usize, k: u32);
        fn simd_bridge_variant_v2(d: *mut u32, n: usize, s: *const u32, m: usize, k: u32);
    }

    pub fn has_kernel() -> bool {
        std::is_x86_feature_detected!("avx2")
    }

    #[inline(always)]
    fn call(leaf: Leaf, dst: &mut [u32], src: &[u32], scale: u32) {
        if !has_kernel() {
            return super::reference(dst, src, scale);
        }
        assert_eq!(dst.len(), src.len());
        // SAFETY: The hidden leaf uses SysV integer registers (rdi,rsi,rdx,rcx,r8d)
        // and no stack scratch space. Rust supplies live, nonoverlapping,
        // equal-length slices. Their byte sizes fit isize, so index + 32 fits
        // usize. Vector accesses are unaligned and only cover complete blocks.
        // The tail handles 0..7 words, including the empty case without access.
        // The OS and CPU support AVX2. The kernel makes no calls or unwinds.
        unsafe {
            leaf(dst.as_mut_ptr(), dst.len(), src.as_ptr(), src.len(), scale);
        }
    }
    #[inline(never)]
    pub fn add_scaled_scalar(dst: &mut [u32], src: &[u32], scale: u32) {
        call(simd_bridge_variant_v3, dst, src, scale);
    }
    #[inline(never)]
    pub fn add_scaled_aligned(dst: &mut [u32], src: &[u32], scale: u32) {
        call(simd_bridge_variant_v4, dst, src, scale);
    }
    #[inline(always)]
    pub fn dispatch(dst: &mut [u32], src: &[u32], scale: u32) {
        call(simd_bridge_add_scaled_avx2_v1, dst, src, scale);
    }
    #[inline(never)]
    pub fn add_scaled_x2(dst: &mut [u32], src: &[u32], scale: u32) {
        call(simd_bridge_variant_v1, dst, src, scale);
    }
    #[inline(never)]
    pub fn add_scaled_x4(dst: &mut [u32], src: &[u32], scale: u32) {
        call(simd_bridge_variant_v2, dst, src, scale);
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
    pub use super::reference as add_scaled_aligned;
    pub use super::reference as add_scaled_scalar;
    pub use super::reference as add_scaled_x2;
    pub use super::reference as add_scaled_x4;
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

/// Alignment-peeling Rattle variant of [add_scaled], with the same panic contract.
pub use kernel::add_scaled_aligned;
/// Scalar Rattle variant of [add_scaled], with the same panic contract.
pub use kernel::add_scaled_scalar;
/// Two-vector Rattle variant of [add_scaled], with the same panic contract.
pub use kernel::add_scaled_x2;
/// Four-vector Rattle variant of [add_scaled], with the same panic contract.
pub use kernel::add_scaled_x4;

/// The shape of one reusable kernel. All choices can be called with new slices.
pub type Operation = fn(&mut [u32], &[u32], u32);
pub mod candidates;

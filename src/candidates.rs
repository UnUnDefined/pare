//! Experimental Rust kernels. The AnTT theorem is specific to the Rattle
//! assembly leaf and does not cover these alternatives.
//!
//! Every entry point checks lengths before mutation and dispatches to the
//! original Rust loop when its ISA is unavailable.

macro_rules! candidate {
    ($name:ident, $isa:tt, $doc:literal) => {
        #[doc = $doc]
        ///
        /// # Panics
        /// Panics before any write if the slice lengths differ.
        #[inline(never)]
        pub fn $name(dst: &mut [u32], src: &[u32], scale: u32) {
            #[cfg(all(target_arch = "x86_64", not(feature = "portable")))]
            if std::is_x86_feature_detected!($isa) {
                assert_eq!(dst.len(), src.len());
                // SAFETY: Equal-length, nonoverlapping slices and a checked ISA.
                return unsafe { x86::$name(dst, src, scale) };
            }
            crate::reference(dst, src, scale);
        }
    };
}

candidate!(
    short,
    "avx2",
    "Specialize small lengths and unroll the final words."
);
candidate!(
    blocked,
    "avx2",
    "Process four independent AVX2 vectors per block."
);
candidate!(
    aligned,
    "avx2",
    "Peel a prefix to align AVX2 destination accesses."
);
candidate!(
    masked,
    "avx512f",
    "Use AVX-512F masks on the final partial vector."
);

#[cfg(all(target_arch = "x86_64", not(feature = "portable")))]
mod x86 {
    use core::arch::x86_64::*;

    #[inline(always)]
    fn one(dst: &mut u32, src: u32, scale: u32) {
        *dst = dst.wrapping_add(scale.wrapping_mul(src));
    }

    // SAFETY for each entry below: the caller has established the required
    // instruction set and supplied equal-length, disjoint slices.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn short(dst: &mut [u32], src: &[u32], scale: u32) {
        if dst.len() < 2 {
            if let ([a], [b]) = (dst, src) {
                one(a, *b, scale);
            }
            return;
        }
        let k = _mm256_set1_epi32(scale as i32);
        let mut i = 0;
        while i + 8 <= dst.len() {
            // SAFETY: all eight lanes are in bounds of both slices.
            unsafe { vector(dst.as_mut_ptr().add(i), src.as_ptr().add(i), k) };
            i += 8;
        }
        let left = dst.len() - i;
        // SAFETY: both slices have left < 8 elements remaining. Each set bit
        // consumes a disjoint subrange of exactly that many elements.
        unsafe {
            if left & 4 != 0 {
                let d = dst.as_mut_ptr().add(i).cast();
                let s = src.as_ptr().add(i).cast();
                let prod = _mm_mullo_epi32(_mm_loadu_si128(s), _mm_set1_epi32(scale as i32));
                _mm_storeu_si128(d, _mm_add_epi32(_mm_loadu_si128(d), prod));
                i += 4;
            }
            if left & 2 != 0 {
                one(dst.get_unchecked_mut(i), *src.get_unchecked(i), scale);
                one(
                    dst.get_unchecked_mut(i + 1),
                    *src.get_unchecked(i + 1),
                    scale,
                );
                i += 2;
            }
            if left & 1 != 0 {
                one(dst.get_unchecked_mut(i), *src.get_unchecked(i), scale);
            }
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn vector(dst: *mut u32, src: *const u32, scale: __m256i) {
        // SAFETY: callers provide at least eight words at each address.
        // loadu/storeu do not require vector alignment. Low product and sum
        // are the same modulo 2^32 for signed and unsigned operands.
        unsafe {
            let product = _mm256_mullo_epi32(_mm256_loadu_si256(src.cast()), scale);
            let updated = _mm256_add_epi32(_mm256_loadu_si256(dst.cast()), product);
            _mm256_storeu_si256(dst.cast(), updated);
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn blocked(dst: &mut [u32], src: &[u32], scale: u32) {
        let k = _mm256_set1_epi32(scale as i32);
        let mut i = 0;
        while i + 32 <= dst.len() {
            // SAFETY: four disjoint vectors are in bounds of both arrays.
            for j in [i, i + 8, i + 16, i + 24] {
                unsafe { vector(dst.as_mut_ptr().add(j), src.as_ptr().add(j), k) };
            }
            i += 32;
        }
        // SAFETY: the same prefix was consumed from each slice.
        unsafe { short(&mut dst[i..], &src[i..], scale) }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn aligned(dst: &mut [u32], src: &[u32], scale: u32) {
        let n = dst.len().min(dst.as_ptr().align_offset(32));
        let (prefix, body) = dst.split_at_mut(n);
        let (front, rest) = src.split_at(n);
        // SAFETY: both pairs of slices have matching lengths.
        unsafe {
            short(prefix, front, scale);
            blocked(body, rest, scale);
        }
    }

    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn masked(dst: &mut [u32], src: &[u32], scale: u32) {
        let k = _mm512_set1_epi32(scale as i32);
        let mut i = 0;
        while i + 16 <= dst.len() {
            // SAFETY: full unaligned vector contained in both slices.
            unsafe {
                let d = dst.as_mut_ptr().add(i).cast();
                let s = src.as_ptr().add(i).cast();
                let prod = _mm512_mullo_epi32(_mm512_loadu_si512(s), k);
                _mm512_storeu_si512(d, _mm512_add_epi32(_mm512_loadu_si512(d), prod));
            }
            i += 16;
        }
        if i != dst.len() {
            let mask = (1u16 << (dst.len() - i)) - 1;
            // SAFETY: 1..=15 lanes active. Masked-off lanes never access memory.
            unsafe {
                let d = dst.as_mut_ptr().add(i).cast();
                let s = src.as_ptr().add(i).cast();
                let prod = _mm512_mullo_epi32(_mm512_maskz_loadu_epi32(mask, s), k);
                let updated = _mm512_add_epi32(_mm512_maskz_loadu_epi32(mask, d), prod);
                _mm512_mask_storeu_epi32(d, mask, updated);
            }
        }
    }
}

/// Ask LLVM to specialize the ordinary Rust loop for a particular length.
/// Calls of other lengths remain safe and fall back to ordinary Rust.
///
/// # Panics
/// Panics before any write if lengths differ.
#[inline(never)]
pub fn exact<const N: usize>(dst: &mut [u32], src: &[u32], scale: u32) {
    if dst.len() != N || src.len() != N {
        return crate::reference(dst, src, scale);
    }
    for i in 0..N {
        dst[i] = dst[i].wrapping_add(src[i].wrapping_mul(scale))
    }
}

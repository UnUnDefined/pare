"""Iter 15 Track 3: General Fixed-Point, Pixel-Channel & 8-Point Linear Transform SIMD Synthesizer.

Provides zero-hardcoding symbolic LLVM-IR lifting, AVX2 machine-code synthesis,
hardened dual-solver (Bitwuzla + Z3) decoded machine-code verification, direct
Anthropic `x86-model/x86/antt` (`axioms: none`) certification, and fail-closed
`certify()` / `embed()` / `linked()` ELF integration across three general families:

  * Family A: Multi-channel fixed-point affine pixel transforms (`AffinePixelSpec`)
  * Family B: 4-channel swizzle (`Swizzle4Spec`), alpha premultiply (`AlphaPremulSpec`),
              and 1D FIR / PNG-style scanline filters (`ScanlineFilterSpec`)
  * Family C: 8-point & 8x8 separable fixed-point linear transforms (`LinearTransform8Spec`)
"""

from .synth import (
    AffinePixelSpec,
    AlphaPremulSpec,
    LinearTransform8Spec,
    PixelKernel,
    PixelSpec,
    ScanlineFilterSpec,
    Swizzle4Spec,
    eval_affine_pixel_ref,
    eval_alpha_premul_ref,
    eval_linear_transform_8_ref,
    eval_scanline_filter_ref,
    eval_swizzle4_ref,
    synth_affine_pixel,
    synth_alpha_premul,
    synth_linear_transform_8,
    synth_pixel_kernel,
    synth_scanline_filter,
    synth_swizzle4,
)

__all__ = [
    "AffinePixelSpec",
    "AlphaPremulSpec",
    "LinearTransform8Spec",
    "PixelKernel",
    "PixelSpec",
    "ScanlineFilterSpec",
    "Swizzle4Spec",
    "eval_affine_pixel_ref",
    "eval_alpha_premul_ref",
    "eval_linear_transform_8_ref",
    "eval_scanline_filter_ref",
    "eval_swizzle4_ref",
    "synth_affine_pixel",
    "synth_alpha_premul",
    "synth_linear_transform_8",
    "synth_pixel_kernel",
    "synth_scanline_filter",
    "synth_swizzle4",
]

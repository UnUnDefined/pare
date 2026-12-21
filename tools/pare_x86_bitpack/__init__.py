"""General Symbolic Bit-Packing, Bit-Unpacking & Bit-Permutation Synthesizer (`pare_x86_bitpack`).

Synthesizes, formally verifies (Anthropic `x86-model/x86/antt` + Fable-grade
dual-solver Bitwuzla/Z3 over decoded `iced-x86` machine code), and rewrites
LLVM-23 IR loops for three general bit-level kernel families with zero hardcoding:

  * Family A (`BitPackSpec`): General k-bit-per-byte packing (k in {1, 2, 4},
    LSB/MSB order, arbitrary 256-entry u8 -> Option<k-bit> map with optional
    invalid-byte early exit) via AVX2 + BMI2 (`PEXT`) + GFNI (`VGF2P8AFFINEQB`)
    + `VPMOVMSKB` / `VPMADDUBSW` / `VPACKUSWB` / `VPSHUFB`.
  * Family B (`BitUnpackSpec`): General k-bit-per-byte unpacking (k in {1, 2, 4},
    LSB/MSB order, arbitrary 2^k-entry output alphabet) via BMI2 (`PDEP`) +
    AVX2 (`VPSHUFB`) with pure-AVX2 fallback.
  * Family C (`BitPermSpec`): General 8x8 GF(2) byte-bit affine permutation
    (y = A*x ^ c) with optional whole-buffer byte reversal via GFNI
    (`VGF2P8AFFINEQB`) + AVX2 (`VPSHUFB` / `VPERM2I128`) with pure-AVX2
    nibble-split `VPSHUFB` fallback.
"""

from .synth import (
    INVALID_CODE,
    BitKernel,
    BitPackSpec,
    BitPermSpec,
    BitSpec,
    BitUnpackSpec,
    bitpack_reference,
    bitperm_reference,
    bitunpack_reference,
    gf2_affine_apply,
    gf2_affine_from_table,
    gf2_matrix_bit_reverse,
    gf2_matrix_chunk_reverse,
    gf2_matrix_from_rows,
    gf2_matrix_gray,
    gf2_matrix_identity,
    gf2_matrix_rotate_left,
    synth_bitpack,
    synth_bitperm,
    synth_bitunpack,
    synth_kernel,
)
from .proof import (
    Reject,
    certify,
    embed,
    linked,
    normalize_spec,
    spec_from_symbol,
    synth,
)
from .ir_rewrite import rewrite

__all__ = [
    "INVALID_CODE",
    "BitKernel",
    "BitPackSpec",
    "BitPermSpec",
    "BitSpec",
    "BitUnpackSpec",
    "Reject",
    "bitpack_reference",
    "bitperm_reference",
    "bitunpack_reference",
    "certify",
    "embed",
    "gf2_affine_apply",
    "gf2_affine_from_table",
    "gf2_matrix_bit_reverse",
    "gf2_matrix_chunk_reverse",
    "gf2_matrix_from_rows",
    "gf2_matrix_gray",
    "gf2_matrix_identity",
    "gf2_matrix_rotate_left",
    "linked",
    "normalize_spec",
    "rewrite",
    "spec_from_symbol",
    "synth",
    "synth_bitpack",
    "synth_bitperm",
    "synth_bitunpack",
    "synth_kernel",
]

"""Codec loop optimizer: overlapping match copy and fused-loop CRC-32 extraction.

Family A.  The forward byte copy `for i in 0..n { dst[i] = src[i] }` whose source
lies `dist` bytes below its destination (an LZ77 match; a run when dist is 1) is
replaced, behind a run-time guard, by a call to a synthesized kernel that stores
the repeating period with vector stores.

Family B.  A loop that stores a run of bytes and steps a table-driven CRC-32 over
the same bytes is split: the bytes are written by the match-copy kernel, `memmove`
or `memset`, and the CRC is computed once over the finished run by the carry-less
multiply kernels of `pare_x86_math_synth`.

For the driver, the same four entry points as `pare_x86_math_synth`:

    from pare_x86_codec_opt.ir_rewrite import rewrite     # (text, sites, kernels, rejected)
    from pare_x86_codec_opt.proof import certify, embed, linked

What is proved, by which tool, and what is taken on trust is written out in
`docs/iter15_t4_codec_opt_report.md` and in each module's docstring.
"""

from .lz77_synth import (
    CodecKernel,
    SYMBOL_AVX2,
    SYMBOL_SSE,
    reference_copy,
    synth_lz77_copy_avx2,
    synth_lz77_copy_sse,
)
from .proof import CopySpec, Crc32Spec, certify, embed, linked, normalize_spec, synth
from .ir_rewrite import rewrite
from .smt_verify import DualSmtResult, verify_lz77_kernel
from .antt_cert import AnttResult, certify_decode

__all__ = [
    "AnttResult",
    "CodecKernel",
    "CopySpec",
    "Crc32Spec",
    "DualSmtResult",
    "SYMBOL_AVX2",
    "SYMBOL_SSE",
    "certify",
    "certify_decode",
    "embed",
    "linked",
    "normalize_spec",
    "reference_copy",
    "rewrite",
    "synth",
    "synth_lz77_copy_avx2",
    "synth_lz77_copy_sse",
    "verify_lz77_kernel",
]

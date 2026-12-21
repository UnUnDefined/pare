"""Formal x86-64 Loop Superoptimizer & SIMD/ADX Synthesizer for Pare.

Targets multi-instruction hot inner loops that LLVM 23 (-O3 -C target-cpu=native)
fails to optimize with parallel carry chains or nibble-LUT AVX2 vectorization:

  1. ``adx_mul_acc``  — Dual-Carry-Chain ADX/BMI2 (mulx + adcx + adox) multi-limb
                        multiply-accumulate (acc[i] += b[i] * c + carry).
  2. ``adx_add_carry``— ADX (adcx + CF-preserving dec) multi-limb carry-chain add
                        (dst[i] += src[i] + carry).
  3. ``avx2_ascii_mask`` — Arbitrary 128-bit ASCII byte-class bitmask loops
                        synthesized to 32B/iter AVX2 vpshufb nibble-LUT scans
                        (both all_match and find_first_mismatch modes) with
                        page-safe scalar tails.

Every synthesized kernel is formally verified by:
  - Dual-solver SMT (Bitwuzla + Z3, both UNSAT) over decoded x86-64 machine code
    with strict bounds/page-safety and aliasing checks.
  - Anthropic's 249.5K-line formal x86-64 specification (x86-model/x86/antt)
    checked by both ``antt`` and ``antt-core`` with ``axioms: none``.
  - Microarchitectural ``uiCA`` cycle/throughput verification (RKL/ICL/TGL).
"""

from .detector import (
    DetectedLoop,
    AsciiPredicate,
    detect_loops_from_disasm,
    detect_loops_from_rlib,
    detect_loops_from_llvm_ir,
    check_required_features,
)
from .synth import (
    SynthesizedKernel,
    synth_adx_mul_acc,
    synth_adx_add_carry,
    synth_avx2_ascii_mask,
    compile_ascii_nibble_luts,
)
from .smt_verify import (
    DualSmtResult,
    verify_adx_mul_acc,
    verify_adx_add_carry,
    verify_avx2_ascii_mask,
    verify_ascii_nibble_lut_universal,
    verify_no_carry_overflow_lemma,
)
from .uica_eval import (
    UiCAResult,
    evaluate_loop_uica,
    compare_baseline_vs_synth_uica,
)
from .antt_cert import (
    AnTTCertResult,
    certify_adx_bmi2_kernel,
    certify_avx2_mask_kernel,
    certify_all_families,
)

__all__ = [
    "DetectedLoop",
    "AsciiPredicate",
    "detect_loops_from_disasm",
    "detect_loops_from_rlib",
    "detect_loops_from_llvm_ir",
    "check_required_features",
    "SynthesizedKernel",
    "synth_adx_mul_acc",
    "synth_adx_add_carry",
    "synth_avx2_ascii_mask",
    "compile_ascii_nibble_luts",
    "DualSmtResult",
    "verify_adx_mul_acc",
    "verify_adx_add_carry",
    "verify_avx2_ascii_mask",
    "verify_ascii_nibble_lut_universal",
    "verify_no_carry_overflow_lemma",
    "UiCAResult",
    "evaluate_loop_uica",
    "compare_baseline_vs_synth_uica",
    "AnTTCertResult",
    "certify_adx_bmi2_kernel",
    "certify_avx2_mask_kernel",
    "certify_all_families",
]

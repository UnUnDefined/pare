"""General Formal x86-64 Wide-Math, Carry/Borrow, PCLMULQDQ & Bit-Exact Integer SIMD Synthesizer.

Expands Pare's formal-ISA synthesis beyond narrow u64 ADX to cover three universal
high-leverage families LLVM 23 (-O3 -C target-cpu=native) misses across Rust crates:

  1. Family 1 — Complete Multi-Limb Carry/Borrow Arithmetic (u32 & u64):
     * `adx_sub_borrow_u64` / `adx_sub_borrow_u32` (8x `sbb` + CF-preserving `dec`, zero spills)
     * `adx_add_carry_u32` & `adx_mul_acc_u32` (32-bit `mulx + adcx + adox`)
     * Out-of-place 3-slice carry-add & borrow-sub (`u32` & `u64`)
     * 2x-blocked Comba `mulx + adcx + adox` multi-limb step
  2. Family 2 — General Symbolic GF(2) / CRC -> `PCLMULQDQ` (64B/iter) & `VPCLMULQDQ` (128B/iter):
     * Zero hardcoded polynomials — extracts exact generator polynomial P(x) symbolically
       from arbitrary LLVM-23 `[u32; 256]` / `[u64; 256]` / slice-by-N tables or bit-loops.
     * Supports arbitrary reflected (LSB-first) AND normal (MSB-first / big-endian) CRC32 & CRC64.
  3. Family 3 — Bit-Exact Integer SIMD Dot / Multiply-Accumulate (`AVX2 vpmaddwd + vpaddd`):
     * `i16*i16 -> i32` and `i8/u8 * i8/u8 -> i32` (100% bit-exact mod 2^32, zero saturation).

Every synthesized kernel is verified by:
  * Dual-solver SMT (Bitwuzla + Z3, both UNSAT) over decoded x86-64 machine code
  * Direct Anthropic `x86-model/x86/antt` (`axioms: none`, `0 with holes`) certificates
  * `PROT_NONE` guard-page native verification, `uiCA` RKL, `callgrind Ir`, and paired CPU-0 wallclock.
"""

from .gf2_math import (
    Crc32FoldConstants,
    Crc64FoldConstants,
    bit_reverse,
    build_crc32_table,
    build_crc64_table,
    clmul,
    compute_crc32_fold_constants,
    compute_crc64_fold_constants,
    crc32_normal_reference,
    crc32_reflected_reference,
    crc64_normal_reference,
    crc64_reflected_reference,
    poly_divmod,
    poly_mod,
    x_pow_mod,
)
from .ir_lifter import (
    DetectedMathLoop,
    ExtractedCrcTable,
    REQUIRED_FEATURES,
    check_required_features,
    detect_all_math_loops_from_llvm_ir,
    detect_crc_loops_from_llvm_ir,
    detect_int_dot_loops_from_llvm_ir,
    detect_wide_math_loops_from_llvm_ir,
    extract_crc_tables_from_llvm_ir,
    parse_llvm_cstr,
    verify_crc_table_entries,
)
from .synth import (
    MathKernel,
    synth_adx_3slice_carry_op,
    synth_adx_add_carry_u32,
    synth_adx_mul_acc_u32,
    synth_adx_sub_borrow_u32,
    synth_adx_sub_borrow_u64,
    synth_avx2_dot_i16_i32,
    synth_avx2_dot_i8_i32,
    synth_comba_2x_mul_acc_u64,
    synth_pclmul_crc32_normal,
    synth_pclmul_crc32_reflected,
    synth_pclmul_crc64_reflected,
)
from .smt_verify import (
    DualSmtResult,
    verify_avx2_dot_kernel,
    verify_comba_2x_step_lemma,
    verify_crc_table_gf2,
    verify_dual_carry_mul_acc_u32_lemma,
    verify_pclmul_crc32_kernel,
    verify_pclmul_crc64_kernel,
    verify_wide_math_kernel,
)
from .antt_cert import (
    AnTTCertResult,
    certify_pclmul_kernel,
    certify_sbb_borrow_kernel,
    certify_vpmadd_kernel,
)
from .census import CensusReport, run_train50_census
from .bench import (
    ExecutableKernel,
    UiCAResult,
    evaluate_loop_uica,
    run_callgrind_and_wallclock,
    run_guard_page_test_crc,
    run_guard_page_test_dot,
    run_guard_page_test_wide_math,
)
from .proof import (
    Crc32Spec,
    DotSpec,
    WideMathSpec,
    certify,
    embed,
    linked,
    synth as synth_spec,
)
from .ir_rewrite import rewrite

__all__ = [
    "Crc32FoldConstants",
    "Crc64FoldConstants",
    "bit_reverse",
    "build_crc32_table",
    "build_crc64_table",
    "clmul",
    "compute_crc32_fold_constants",
    "compute_crc64_fold_constants",
    "crc32_normal_reference",
    "crc32_reflected_reference",
    "crc64_normal_reference",
    "crc64_reflected_reference",
    "poly_divmod",
    "poly_mod",
    "x_pow_mod",
    "DetectedMathLoop",
    "ExtractedCrcTable",
    "REQUIRED_FEATURES",
    "check_required_features",
    "detect_all_math_loops_from_llvm_ir",
    "detect_crc_loops_from_llvm_ir",
    "detect_int_dot_loops_from_llvm_ir",
    "detect_wide_math_loops_from_llvm_ir",
    "extract_crc_tables_from_llvm_ir",
    "parse_llvm_cstr",
    "verify_crc_table_entries",
    "MathKernel",
    "synth_adx_3slice_carry_op",
    "synth_adx_add_carry_u32",
    "synth_adx_mul_acc_u32",
    "synth_adx_sub_borrow_u32",
    "synth_adx_sub_borrow_u64",
    "synth_avx2_dot_i16_i32",
    "synth_avx2_dot_i8_i32",
    "synth_comba_2x_mul_acc_u64",
    "synth_pclmul_crc32_normal",
    "synth_pclmul_crc32_reflected",
    "synth_pclmul_crc64_reflected",
    "DualSmtResult",
    "verify_avx2_dot_kernel",
    "verify_comba_2x_step_lemma",
    "verify_crc_table_gf2",
    "verify_dual_carry_mul_acc_u32_lemma",
    "verify_pclmul_crc32_kernel",
    "verify_pclmul_crc64_kernel",
    "verify_wide_math_kernel",
    "AnTTCertResult",
    "certify_pclmul_kernel",
    "certify_sbb_borrow_kernel",
    "certify_vpmadd_kernel",
    "CensusReport",
    "run_train50_census",
    "ExecutableKernel",
    "UiCAResult",
    "evaluate_loop_uica",
    "run_callgrind_and_wallclock",
    "run_guard_page_test_crc",
    "run_guard_page_test_dot",
    "run_guard_page_test_wide_math",
    "Crc32Spec",
    "DotSpec",
    "WideMathSpec",
    "certify",
    "embed",
    "linked",
    "synth_spec",
    "rewrite",
]

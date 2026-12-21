"""General Symbolic Loop-Body CEGIS / Formal-x86 Vector Synthesizer for Pare.

Lifts arbitrary LLVM-23 inner byte loops into exact QF_BV 256-byte specs,
synthesizes minimum-cycle (uiCA RKL-ranked) AVX2 + GFNI machine-code kernels,
verifies every decoded kernel with dual-solver Bitwuzla + Z3 SMT (equivalence,
strict page-safety, aliasing safety, ABI & vzeroupper discipline), and
certifies exact x86-64 encodings, negative ISA feature gates, and semantics
directly against Anthropic's formal x86-64 model (`x86-model/x86/antt`,
`axioms: none`, 0 holes).
"""

from .spec import (
    ALL_256_MASK,
    BytePredicate,
    ByteTransform,
    LoopSpec,
    VALID_LOOP_KINDS,
)
from .ir_lift import (
    parse_constant_byte_globals,
    lift_loops_from_llvm_ir,
    lift_loops_from_ll_file,
)
from .cegis_synth import (
    LaneOp,
    LaneProgram,
    SynthesizedKernel,
    eval_lane_program_word,
    verify_lane_program_predicate,
    verify_lane_program_transform,
    synthesize_predicate_plan,
    synthesize_transform_plan,
    synthesize_kernel,
)
from .smt_verify import (
    DualSmtResult,
    verify_lane_program_dual_smt,
    verify_kernel_dual_smt,
)
from .antt_cert import (
    AnTTCertResult,
    certify_kernel_antt,
)
from .uica_eval import (
    UiCAResult,
    uica_available,
    evaluate_loop_uica,
    compare_uica,
)
from .census_bench import (
    ExecutableKernel,
    run_guard_page_test_all_4096_offsets,
    run_train50_census,
    run_paired_benchmarks,
)

__all__ = [
    "ALL_256_MASK",
    "BytePredicate",
    "ByteTransform",
    "LoopSpec",
    "VALID_LOOP_KINDS",
    "parse_constant_byte_globals",
    "lift_loops_from_llvm_ir",
    "lift_loops_from_ll_file",
    "LaneOp",
    "LaneProgram",
    "SynthesizedKernel",
    "eval_lane_program_word",
    "verify_lane_program_predicate",
    "verify_lane_program_transform",
    "synthesize_predicate_plan",
    "synthesize_transform_plan",
    "synthesize_kernel",
    "DualSmtResult",
    "verify_lane_program_dual_smt",
    "verify_kernel_dual_smt",
    "AnTTCertResult",
    "certify_kernel_antt",
    "UiCAResult",
    "uica_available",
    "evaluate_loop_uica",
    "compare_uica",
    "ExecutableKernel",
    "run_guard_page_test_all_4096_offsets",
    "run_train50_census",
    "run_paired_benchmarks",
]

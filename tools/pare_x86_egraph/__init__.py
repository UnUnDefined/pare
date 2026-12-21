"""Pare x86-64 Formal-ISA E-Graph Superoptimizer & Anthropic `x86-model` TCB Bridge."""

from .egraph_opt import (
    CpuFeatures,
    EGraphSuperoptimizer,
    RewriteResult,
    compute_liveness,
    extract_basic_block_windows,
    format_bytes,
)
from .uica_cost import UiCAResult, compare_uica, estimate_uica, static_cost_score
from .x86_model_oracle import (
    AnTTCertResult,
    AnTTCertifier,
    ConformanceCase,
    ConformanceReport,
    build_corner_case_matrix,
    inspect_x86_model,
    native_hardware_cross_check,
    verify_semantics_against_x86_model,
)
from .x86_semantics import (
    BugConfig,
    EquivalenceResult,
    FLAG_NAMES,
    GPR64_NAMES,
    SymState,
    UnsupportedInstruction,
    X86Semantics,
    verify_rewrite_dual_smt,
)

__all__ = [
    "AnTTCertResult",
    "AnTTCertifier",
    "BugConfig",
    "ConformanceCase",
    "ConformanceReport",
    "CpuFeatures",
    "EGraphSuperoptimizer",
    "EquivalenceResult",
    "FLAG_NAMES",
    "GPR64_NAMES",
    "RewriteResult",
    "SymState",
    "UiCAResult",
    "UnsupportedInstruction",
    "X86Semantics",
    "build_corner_case_matrix",
    "compare_uica",
    "compute_liveness",
    "estimate_uica",
    "extract_basic_block_windows",
    "format_bytes",
    "inspect_x86_model",
    "native_hardware_cross_check",
    "static_cost_score",
    "verify_rewrite_dual_smt",
    "verify_semantics_against_x86_model",
]

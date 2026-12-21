"""Multi-ISA Sail-formal machine-code optimizer and verifier (AArch64 & RISC-V).

Provides exact Sail-ARMv8.5-A and Sail-RISC-V (RV64IM + Zba/Zbb/Zbs) semantics,
intra-function CFG register/flag liveness, dual-solver Bitwuzla+Z3 UNSAT
equivalence checking, and LLVM-23 MC machine-code roundtrip validation.
"""

from .arm64 import AArch64SailBackend
from .engine import (
    AsmFunction,
    BasicBlock,
    SailOptimizer,
    compute_function_liveness,
    dual_solve_unsat,
    parse_assembly_functions,
    verify_rewrite,
)
from .llvm_mc import compile_ir_to_asm, disassemble_bytes, validate_asm
from .rv64 import RV64SailBackend
from .spec import (
    ArchState,
    BlockOptResult,
    FormalISABackend,
    Instruction,
    MCValidationResult,
    ModuleOptResult,
    ProofCertificate,
    RewriteCandidate,
    TargetConfig,
    UnsupportedInstruction,
)


def backend_for_triple(triple: str) -> FormalISABackend:
    """Route a target triple to its Sail-formal optimizer backend."""
    t = triple.lower()
    if t.startswith(("aarch64", "arm64")):
        return AArch64SailBackend()
    if t.startswith("riscv64"):
        return RV64SailBackend()
    raise ValueError(f"Unsupported Sail-formal target triple: {triple!r}")


__all__ = [
    "AArch64SailBackend",
    "ArchState",
    "AsmFunction",
    "BasicBlock",
    "BlockOptResult",
    "FormalISABackend",
    "Instruction",
    "MCValidationResult",
    "ModuleOptResult",
    "ProofCertificate",
    "RV64SailBackend",
    "RewriteCandidate",
    "SailOptimizer",
    "TargetConfig",
    "UnsupportedInstruction",
    "backend_for_triple",
    "compile_ir_to_asm",
    "compute_function_liveness",
    "disassemble_bytes",
    "dual_solve_unsat",
    "parse_assembly_functions",
    "validate_asm",
    "verify_rewrite",
]

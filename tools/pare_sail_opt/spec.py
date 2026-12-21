"""Target-independent Sail-formal ISA optimizer protocol and data models.

Defines the FormalISABackend abstraction shared across AArch64 (Sail-ARMv8.5-A),
RISC-V (Sail-RISC-V RV64IM + Zba/Zbb/Zbs), and future formal ISA backends.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Sequence

import z3


class UnsupportedInstruction(Exception):
    """Raised when an instruction is outside the modeled Sail-formal subset."""


@dataclass(frozen=True)
class TargetConfig:
    """Target triple, CPU, and enabled ISA feature set."""

    triple: str
    cpu: str
    features: frozenset[str] = frozenset()

    @property
    def mattr(self) -> str:
        if not self.features:
            return ""
        return ",".join(f"+{feat}" for feat in sorted(self.features))

    def has_feature(self, feat: str) -> bool:
        return feat in self.features

    def has_features(self, feats: frozenset[str] | set[str]) -> bool:
        return feats.issubset(self.features)


@dataclass
class ArchState:
    """Symbolic architectural register and flag state for QF_BV verification."""

    regs: dict[str, z3.BitVecRef]
    flags: dict[str, z3.BoolRef] = field(default_factory=dict)

    def copy(self) -> "ArchState":
        return ArchState(regs=dict(self.regs), flags=dict(self.flags))

    def get_reg(self, name: str) -> z3.BitVecRef:
        return self.regs[name]

    def set_reg(self, name: str, val: z3.BitVecRef) -> None:
        self.regs[name] = val

    def get_flag(self, name: str) -> z3.BoolRef:
        return self.flags[name]

    def set_flag(self, name: str, val: z3.BoolRef) -> None:
        self.flags[name] = val


@dataclass(frozen=True)
class Instruction:
    """Parsed assembly instruction with dataflow and Sail-semantic metadata."""

    raw: str
    mnemonic: str
    operands: tuple[str, ...]
    reads: frozenset[str] = frozenset()
    writes: frozenset[str] = frozenset()
    reads_flags: frozenset[str] = frozenset()
    writes_flags: frozenset[str] = frozenset()
    required_features: frozenset[str] = frozenset()
    is_barrier: bool = False
    is_branch: bool = False
    is_call: bool = False
    is_return: bool = False
    is_memory: bool = False
    has_side_effect: bool = False
    modeled: bool = False
    meta: tuple[tuple[str, Any], ...] = ()

    def meta_dict(self) -> dict[str, Any]:
        return dict(self.meta)


@dataclass(frozen=True)
class RewriteCandidate:
    """Proposed contiguous basic-block slice rewrite."""

    rule_name: str
    start_idx: int
    end_idx: int  # exclusive
    orig_insns: tuple[Instruction, ...]
    new_asm: tuple[str, ...]
    required_features: frozenset[str] = frozenset()
    live_out_regs: frozenset[str] = frozenset()
    live_out_flags: frozenset[str] = frozenset()
    # Optional reduced pair for verifying pure-ALU sinking past disjoint unmodeled
    # memory/address instructions (e.g. ldr/str/adrp) whose footprint is disjoint
    # from the sunk pure-ALU instruction.
    verify_orig_asm: tuple[str, ...] | None = None
    verify_new_asm: tuple[str, ...] | None = None


@dataclass(frozen=True)
class MCValidationResult:
    """Result of LLVM-23 MC assembly and ELF .text extraction."""

    ok: bool
    error: str = ""
    elf_size: int = 0
    text_size: int = 0
    text_bytes: bytes = b""


@dataclass(frozen=True)
class ProofCertificate:
    """Audit record for a single rewrite verification attempt."""

    status: str  # proved | rejected_smt | rejected_feature | rejected_mc | rejected_unsupported | rejected_cost
    rule_name: str
    orig_asm: tuple[str, ...]
    new_asm: tuple[str, ...]
    solver: str = ""
    solve_ms: float = 0.0
    mc_validated: bool = False
    mc_bytes_orig: int = 0
    mc_bytes_new: int = 0
    insn_delta: int = 0
    latency_delta: float = 0.0
    reason: str = ""
    counterexample: dict[str, Any] | None = None


@dataclass
class BlockOptResult:
    """Optimization outcome for a single basic block."""

    label: str
    orig_insns: list[str]
    new_insns: list[str]
    certificates: list[ProofCertificate] = field(default_factory=list)
    rewrites_applied: int = 0
    insns_saved: int = 0
    latency_saved: float = 0.0
    bytes_saved: int = 0


@dataclass
class ModuleOptResult:
    """Aggregate metrics across an assembly module or corpus."""

    arch: str
    config: TargetConfig
    functions_scanned: int = 0
    blocks_scanned: int = 0
    insns_scanned: int = 0
    candidates_proposed: int = 0
    proved_smt: int = 0
    rejected_smt: int = 0
    rejected_feature: int = 0
    rejected_mc: int = 0
    rejected_other: int = 0
    mc_validated: int = 0
    rewrites_applied: int = 0
    insns_saved: int = 0
    latency_saved: float = 0.0
    bytes_saved: int = 0
    elapsed_ms: float = 0.0
    solver_ms: float = 0.0
    mc_ms: float = 0.0
    rule_counts: dict[str, int] = field(default_factory=dict)
    certificates: list[ProofCertificate] = field(default_factory=list)
    optimized_asm: str = ""


class FormalISABackend(ABC):
    """Abstract Sail-formal ISA backend protocol."""

    arch_name: str
    comment_regex: str
    canonical_regs: tuple[str, ...]
    flag_names: tuple[str, ...]
    callee_saved_regs: frozenset[str]
    return_regs: frozenset[str]
    arg_regs: frozenset[str]
    caller_saved_regs: frozenset[str]
    zero_reg: str | None = None

    @abstractmethod
    def default_config(self) -> TargetConfig:
        """Return default target triple, CPU, and feature set."""

    @abstractmethod
    def parse_instruction(self, line: str) -> Instruction:
        """Parse one normalized assembly instruction line."""

    @abstractmethod
    def fresh_state(self, prefix: str = "s0") -> ArchState:
        """Create fresh symbolic 64-bit architectural state."""

    @abstractmethod
    def step(self, state: ArchState, insn: Instruction) -> ArchState:
        """Execute one instruction under exact Sail-formal bitvector semantics."""

    @abstractmethod
    def estimate_cost(
        self, insns: Sequence[Instruction], config: TargetConfig
    ) -> tuple[int, float]:
        """Return (instruction_count, estimated_latency_cycles)."""

    @abstractmethod
    def propose_rewrites(
        self,
        block: Sequence[Instruction],
        live_after_regs: Sequence[frozenset[str]],
        live_after_flags: Sequence[frozenset[str]],
        config: TargetConfig,
    ) -> list[RewriteCandidate]:
        """Discover candidate local / window rewrites in a basic block."""

    @abstractmethod
    def branch_targets(self, insn: Instruction) -> list[str]:
        """Return intra-function branch target label names, if any."""

    @abstractmethod
    def is_unconditional_jump(self, insn: Instruction) -> bool:
        """True if control does not fall through to the next instruction."""

    def check_features(self, insn: Instruction, config: TargetConfig) -> bool:
        return config.has_features(insn.required_features)

    def wrap_for_mc(self, asm_lines: Sequence[str]) -> str:
        """Wrap an instruction sequence for standalone LLVM-23 MC assembly."""
        body = "\n".join(f"\t{line}" for line in asm_lines)
        return f".text\n{body}\n"

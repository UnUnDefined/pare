"""The contract between the target-independent optimizer and one formal ISA.

The engine knows nothing about a particular instruction set. It sees decoded
instructions through `Info`, asks the backend for rewrite candidates, and then
requires three independent verdicts before it touches the assembly:

1. `prove`: both SMT solvers refute a difference in every live-out location;
2. `certify`: the ISA's formal specification accepts a theorem about the exact
   machine-code bytes on both sides;
3. `cost`: a microarchitectural model predicts that the change does not lose.

An AArch64 or RISC-V backend supplies the same methods over its Sail model.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Info:
    """What the engine may assume about one decoded instruction."""

    text: str
    size: int
    uses: frozenset          # locations read, as full registers and single flags
    defs: frozenset          # locations possibly written
    kills: frozenset         # locations certainly overwritten, whatever they held
    barrier: bool = False    # every location is live before it (call, return, unknown)
    boundary: bool = False   # a barrier that is a call or return, where the ABI speaks
    branch: bool = False     # direct jump; the label comes from the assembly text
    conditional: bool = False
    memory: bool = False     # reads or writes memory
    pure: bool = False       # may be removed or replaced if its results are unneeded
    modelled: bool = False   # the backend has formal semantics for it
    features: frozenset = frozenset()
    padding: bool = False    # alignment filler emitted by the assembler
    terminal: bool = False   # control never continues with the next instruction
    reach: tuple = ()        # (lowest, highest) displacement of a branch the assembler may widen
    # Memory, for rewrites that reason about it. A cell names `size` bytes by how their address
    # is written: two cells with the same `frame` are the same bytes, overlap or are disjoint by
    # `disp` and `size` alone; `stack` says the address is the stack pointer plus a constant.
    accesses: tuple = ()     # (cell or None, reads, writes) for every access, implicit ones too
    transfer: tuple = ()     # ("load" | "store", register, bytes, exact) for a plain move
    sp_delta: object = 0     # how far it moves the stack pointer, None if not by a constant
    takes_frame: bool = False  # it puts an address derived from the stack pointer somewhere
    modelled_memory: bool = False  # the backend has semantics for it once memory is modelled
    indirect: bool = False   # a jump whose targets the text does not show


@dataclass
class Candidate:
    """Replace `before` (consecutive instructions `start..stop` of a block) by `after`."""

    kind: str
    start: int
    stop: int                 # exclusive
    after: list               # what the proof's instructions become, in order
    edits: dict               # instruction index -> its replacement, or None to remove it
    features: frozenset = frozenset()


@dataclass
class Certificate:
    key: str
    backend: str
    spec: dict                # which formal model, at which revision
    axioms: str               # "none", or the names relied on
    verdict: str              # the checker's own word
    universal: bool           # quantified over every state, not sampled
    theorem_sha256: str = ""
    seconds: float = 0.0
    detail: dict = field(default_factory=dict)


class Unprovable(Exception):
    """A verdict the engine must treat as a refusal, with the reason."""


class FormalISA(ABC):
    name: str
    triples: tuple

    @abstractmethod
    def decode(self, code: bytes, ip: int = 0) -> list: ...

    @abstractmethod
    def info(self, insn) -> Info: ...

    @abstractmethod
    def exit_live(self) -> frozenset:
        """Locations assumed live wherever control leaves the analysed code."""

    @abstractmethod
    def tracked(self) -> frozenset:
        """Locations whose values `prove` and `certify` compare. Others must be untouched."""

    # Discovery primitives for the engine's moves. Nothing they return is trusted: every
    # suggestion goes through `prove`, `certify` and `cost` before it is applied.
    @abstractmethod
    def copy_of(self, insn):
        """(destination, source) if the instruction copies one location to another, else None."""

    @abstractmethod
    def substitute(self, insn, old, new):
        """The instruction reading `new` wherever it read `old`, or None."""

    @abstractmethod
    def fuse(self, a, b) -> list:
        """Single instructions that might replace the pair `a; b`."""

    @abstractmethod
    def redundancy_hint(self, insn) -> bool:
        """Whether the instruction is of a kind that is often a no-op in context."""

    @abstractmethod
    def render(self, insn) -> str:
        """Assembly text for an instruction the backend built."""

    @abstractmethod
    def required_features(self, insn):
        """Target features needed to emit the instruction, or None if it may never be introduced."""

    @abstractmethod
    def prove(self, before, after, live_out) -> dict:
        """Refute, in every required solver, that `after` differs from `before` on `live_out`."""

    @abstractmethod
    def certify(self, before, after, live_out, features, workdir) -> Certificate:
        """Check the same claim against the ISA's formal specification."""

    @abstractmethod
    def cost(self, before: bytes, after: bytes, loop: bool) -> dict:
        """Predicted cycles and micro-ops for both bodies on the tuned microarchitecture."""

    def semantics_id(self) -> bytes:
        """A digest of everything `prove`, `info` and `cost` depend on besides their arguments.
        Verdicts are kept on disk under it. Empty means: keep nothing between builds."""
        return b""

    def differ(self, before, after, live_out) -> bool:
        """A cheap test that may show the two sequences to differ on `live_out`. True is a
        refusal. False says nothing: the candidate goes on to `prove`."""
        return False

    def prover_id(self) -> str:
        """Identifies the certifier's proof strategies. A cached refusal holds only for the
        strategies that were tried; a cached acceptance is a checked theorem and stays."""
        return ""

    @abstractmethod
    def same(self, a, b) -> bool:
        """Two decoded instructions denote the same operation on the same operands."""


def backend_for_triple(triple: str) -> FormalISA:
    if triple.startswith("x86_64-"):
        from .x86 import X86_64

        return X86_64()
    raise ValueError(f"no formal machine-code backend for {triple}: "
                     "aarch64 and riscv64 plug in here over their Sail models (see tools/pare_isa)")

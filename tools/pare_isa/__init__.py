"""Target routing for verified Pare leaves, and for the machine-code optimizer.

Two contracts live side by side. `ISABackend` (here) certifies whole leaf routines that
Pare substitutes for IR loops. `FormalISA` (in `pare_x86opt.isa`) is what the
machine-code optimizer needs of an instruction set: decoding, use/def facts,
solver semantics, certificates against the formal specification, and a cost model.
x86-64 implements both over Anthropic's x86 model. The AArch64 and RISC-V backends
here implement the first over Sail; the second is the hook they plug into next.
"""

from .base import (
    ArchSpec,
    ISABackend,
    VerifiedLeaf,
    backend_for_ir,
    backend_for_triple,
    leaves_for_plan,
)


def machine_optimizer_for_triple(triple: str):
    """The `FormalISA` backend that rewrites machine code for a target, if there is one."""
    from pare_x86opt.isa import backend_for_triple as formal

    return formal(triple)


__all__ = [
    "ArchSpec",
    "ISABackend",
    "VerifiedLeaf",
    "backend_for_ir",
    "backend_for_triple",
    "leaves_for_plan",
    "machine_optimizer_for_triple",
]

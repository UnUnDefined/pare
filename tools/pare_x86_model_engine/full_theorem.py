"""The whole-function theorem for `synth_adx_add_carry(unroll=8)`: all 250 bytes, `axioms: none`.

`kernel_layout()` names the 61 instructions of the kernel; `code_layout.generate_code_module` proves
that `x86-model` decodes the 250 bytes to them. `antt/AdxAddCarryFull.antt` then runs the byte list from
its load address, following the model's own RIP, and proves `adx_add_carry_full_correct`: for every
length, load address, carry-in, processor model, and answer to what the manuals leave open, the
function returns to its caller with the sum in `[dst]` and the carry-out in RAX.

`docs/tierA_adx_add_carry_theorem.md` has the statement and says what is assumed.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

from . import code_layout as C
from .antt_runner import AnTTCheckResult, run_antt_project
from .code_layout import CodeRow, antt_source, generate_code_module, layout_bytes, place

PACKAGE = "PareLoopEngine"
KERNEL_NAME = "adx_add_carry"
KERNEL_LEN = 250
THEOREM = f"{PACKAGE}.AdxAddCarryFull.adx_add_carry_full_correct"
EXAMPLE = f"{PACKAGE}.Example.example_call"

# Hand-written modules in the order of their imports; `KernelCode` is generated and comes between.
_BEFORE_CODE = ("LoopPrelude", "GlueSteps", "CodeRun", "CarryLoop")
_AFTER_CODE = ("AdxAddCarryFull", "Example")

_NEG_RCX = ("48f7d9", "neg rcx", C.unary64("neg", "rcx"))
_ZERO_RAX = ("31c0", "xor eax, eax", C.alu32_reg("xor", "rax", "rax"))
_TEST_RCX = ("4885c9", "test rcx, rcx", C.test64("rcx"))
_SETNE_AL = ("0f95c0", "setne al", C.setcc8("notEqual", "rax"))
_MOV_EAX_0 = ("b800000000", "mov eax, 0", C.mov32_imm("rax", 0))
_ADCX_RAX = ("66480f38f6c0", "adcx rax, rax", C.adx64_reg("adcx", "rax", "rax"))
_RET = ("c3", "ret", C.RET)

_PROLOGUE = (
    ("4885d2", "test rdx, rdx", C.test64("rdx")),
    ("7509", "jne 0x0e", C.jcc("notEqual", 9)),
    _ZERO_RAX,
    _TEST_RCX,
    _SETNE_AL,
    _RET,
    ("4989d1", "mov r9, rdx", C.mov64_reg("r9", "rdx")),
    ("4183e107", "and r9d, 7", C.alu32_imm("and", "r9", 7)),
    ("48c1ea03", "shr rdx, 3", C.shift64("shr", "rdx", 3)),
    ("4885d2", "test rdx, rdx", C.test64("rdx")),
    ("0f84a2000000", "je 0xc4", C.jcc("equal", 162)),
    _NEG_RCX,
    ("66662e0f1f840000000000", "nop (11 bytes)", C.NOP),
)
_BRIDGE = (
    _MOV_EAX_0,
    _ADCX_RAX,
    ("4889c1", "mov rcx, rax", C.mov64_reg("rcx", "rax")),
    ("4d85c9", "test r9, r9", C.test64("r9")),
    ("7428", "je 0xf1", C.jcc("equal", 40)),
    _NEG_RCX,
)
_EPILOGUE = (_MOV_EAX_0, _ADCX_RAX, _RET, _ZERO_RAX, _TEST_RCX, _SETNE_AL, _RET)


def kernel_layout() -> Tuple[CodeRow, ...]:
    """All 61 instructions of `adx_add_carry`, in order, with no gap between them."""
    from .loop_theorem import adx_add_carry_loop8_spec, adx_add_carry_tail_spec, loop_rows

    return place(
        _PROLOGUE
        + loop_rows(adx_add_carry_loop8_spec())
        + _BRIDGE
        + loop_rows(adx_add_carry_tail_spec())
        + _EPILOGUE
    )


def verify_layout_matches_loopsynth(layout: Optional[Sequence[CodeRow]] = None) -> dict:
    """Assert that the layout is, byte for byte, all of `synth_adx_add_carry(unroll=8).code_bytes`."""
    from pare_x86_loopsynth.synth import synth_adx_add_carry

    kernel = synth_adx_add_carry(unroll=8)
    layout = kernel_layout() if layout is None else tuple(layout)
    ours, live = layout_bytes(layout), bytes(kernel.code_bytes)
    if len(live) != KERNEL_LEN:
        raise ValueError(f"synth_adx_add_carry(unroll=8) has {len(live)} bytes, not {KERNEL_LEN}")
    if ours != live:
        at = next((i for i, (a, b) in enumerate(zip(ours, live)) if a != b), min(len(ours), len(live)))
        raise ValueError(
            f"kernel layout differs from synth_adx_add_carry(unroll=8) at byte 0x{at:x} "
            f"({len(ours)} bytes against {len(live)})"
        )
    return {
        "code_sha256": kernel.code_sha256,
        "bytes": len(ours),
        "instructions": len(layout),
        "matched": True,
    }


def theorem_modules(layout: Optional[Sequence[CodeRow]] = None) -> Dict[str, str]:
    """Every AnTT module of the proof, for this layout or for the kernel's own."""
    rows = kernel_layout() if layout is None else layout
    mods = {m: antt_source(m) for m in _BEFORE_CODE}
    mods["KernelCode"] = generate_code_module(rows, KERNEL_NAME)
    mods.update({m: antt_source(m) for m in _AFTER_CODE})
    return mods


def core_report(core_output: str, theorem: str = THEOREM) -> dict:
    """What `antt-core --show --hashes` says of one theorem.

    The hash that it prints for a statement covers its own term, and other items by name only: it
    would not change with `kernelBytes`. But first it prints a hash for each item that the statement
    mentions, directly or not (the bytes, the hypotheses, the run semantics, and the decoder and the
    instructions of `x86-model`). `meaning_hash` is one SHA-256 over all those lines.
    """
    lines, after = [], core_output.splitlines()
    for at, line in enumerate(after):
        if not line.startswith("-- content hash of "):
            continue
        lines.append(line)
        if line.startswith(f'-- content hash of the statement of "{theorem}"'):
            counts = re.search(
                r"it rests on (\d+) other items; items that took an answer from native code: (\d+)",
                "\n".join(after[at + 1 : at + 2]),
            )
            return {
                "meaning_hash": hashlib.sha256("\n".join(sorted(lines)).encode("utf8")).hexdigest(),
                "meaning_items": len(lines) - 1,
                "proof_items": int(counts.group(1)) if counts else 0,
                "native_items": int(counts.group(2)) if counts else 0,
            }
    return {"meaning_hash": "", "meaning_items": 0, "proof_items": 0, "native_items": 0}


@dataclass(frozen=True)
class FullCertResult:
    """What the two checkers said about the whole-function theorem.

    `statement_hash` is `antt-core`'s own, `meaning_hash` also covers every definition below the
    statement, of which there are `meaning_items`. The proof rests on `proof_items` items, of which
    `native_items` took an answer from the native Nat extension. All these need `verify_core`.
    """

    certified: bool
    axioms: str
    admitted: int
    rejected: int
    holes: int
    statement_hash: str
    bytes_covered: int
    instructions: int
    code_sha256: str
    elapsed_check_s: float
    elapsed_core_s: float
    meaning_hash: str = ""
    meaning_items: int = 0
    proof_items: int = 0
    native_items: int = 0
    verdicts: Dict[str, Tuple[int, int, int]] = field(default_factory=dict)
    errors: Dict[str, str] = field(default_factory=dict)


def certify_adx_add_carry_full(
    *, verify_core: bool = True, jobs: int = 1, cache_dir: Optional[Path] = None
) -> FullCertResult:
    """Check `adx_add_carry_full_correct` with `antt check`, then again with `antt-core`.

    Raises `ValueError` first if the bytes that the theorem is about are not the 250 live ones.
    """
    layout = kernel_layout()
    match = verify_layout_matches_loopsynth(layout)
    res = run_antt_project(
        PACKAGE,
        theorem_modules(layout),
        show_symbols=[THEOREM, EXAMPLE],
        verify_core=verify_core,
        jobs=jobs,
        cache_dir=cache_dir,
    )
    ok = res.passed and res.holes == 0 and res.rejected == 0 and (res.axioms == "none" or not verify_core)
    return FullCertResult(
        certified=ok,
        axioms=res.axioms,
        admitted=res.admitted,
        rejected=res.rejected,
        holes=res.holes,
        statement_hash=res.statement_hashes.get(THEOREM, ""),
        bytes_covered=match["bytes"],
        instructions=match["instructions"],
        code_sha256=match["code_sha256"],
        elapsed_check_s=res.elapsed_check_s,
        elapsed_core_s=res.elapsed_core_s,
        **core_report(res.core_output),
        verdicts=dict(res.verdicts),
        errors=dict(res.errors),
    )


# ---------------------------------------------------------------------------
# Traps
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class KernelTrap:
    """A mutated kernel, with the `Instr` that its new bytes really decode to.

    Every decode theorem of a trap holds, so what must fail is the correctness proof itself.
    """

    name: str
    layout: Tuple[CodeRow, ...]


def _mutate(offset: int, hx: str, asm: str, term: str) -> Tuple[CodeRow, ...]:
    """Replace the instruction at `offset` by one of the same length."""
    layout = kernel_layout()
    old = next(r for r in layout if r.offset == offset)
    if len(hx) != len(old.hex):
        raise ValueError(f"the instruction at 0x{offset:x} has {old.length} bytes")
    return tuple(replace(r, hex=hx, asm=asm, term=term) if r is old else r for r in layout)


def _delete(offset: int) -> Tuple[CodeRow, ...]:
    """Take the instruction at `offset` out, and close the gap."""
    return place([(r.hex, r.asm, r.term) for r in kernel_layout() if r.offset != offset])


def kernel_traps() -> Tuple[KernelTrap, ...]:
    """Mutations of the glue and of both loops. None of them may be certified."""
    return (
        KernelTrap("nop_for_neg_rcx_at_22", _mutate(0x22, "0f1f00", "nop", C.NOP)),
        KernelTrap("neg_rcx_deleted_at_c9", _delete(0xC9)),
        KernelTrap("adox_for_adcx_in_bridge_at_bb", _mutate(0xBB, "f3480f38f6c0", "adox rax, rax", C.adx64_reg("adox", "rax", "rax"))),
        KernelTrap("and_3_for_and_7_at_11", _mutate(0x11, "4183e103", "and r9d, 3", C.alu32_imm("and", "r9", 3))),
        KernelTrap("je_one_byte_short_at_1c", _mutate(0x1C, "0f84a1000000", "je 0xc3", C.jcc("equal", 161))),
        KernelTrap("sete_for_setne_at_f6", _mutate(0xF6, "0f94c0", "sete al", C.setcc8("equal", "rax"))),
        KernelTrap("inc_for_dec_in_loop8_at_ad", _mutate(0xAD, "48ffc2", "inc rdx", C.unary64("inc", "rdx"))),
        KernelTrap("wrong_stride_in_tail_at_dc", _mutate(0xDC, "488d7f10", "lea rdi, [rdi + 16]", "leaInstr rdi 16")),
    )


def check_trap(trap: KernelTrap, *, jobs: int = 1, cache_dir: Optional[Path] = None) -> AnTTCheckResult:
    """Run `antt check` on a mutated kernel. `passed` must come out false."""
    return run_antt_project(
        PACKAGE, theorem_modules(trap.layout), verify_core=False, jobs=jobs, cache_dir=cache_dir
    )

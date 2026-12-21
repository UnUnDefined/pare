"""General x86-64 disassembly and LLVM IR loop detector (zero hardcoding).

Identifies three high-leverage formal-ISA synthesis families where LLVM 23
(-O3 -C target-cpu=native) leaves major loop performance on the table:

  * ``adx_mul_acc``: counted multi-limb 64x64->128 multiply-accumulate loop
    lacking dual-carry ``adcx`` + ``adox`` chains.
  * ``adx_add_carry``: counted multi-limb carry-chain addition loop spilling CF
    via ``add $0xff`` / ``setb`` instead of ``adcx`` + CF-preserving ``dec``.
  * ``avx2_ascii_mask``: scalar 1-byte/iter ASCII bitmask / byte-class loop
    using ``movzbl`` + ``shrx``/``bt`` + ``cmp`` instead of 32B/iter AVX2
    ``vpshufb`` nibble-LUT scanning.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
import subprocess
from typing import Callable, Iterable, List, Optional, Sequence, Set, Tuple

REQUIRED_FEATURES = {
    "adx_mul_acc": ("bmi2", "adx"),
    "adx_add_carry": ("adx",),
    "avx2_ascii_mask": ("avx2", "bmi1"),
}


@dataclass(frozen=True)
class AsciiPredicate:
    """Arbitrary 128-bit ASCII predicate with uniform behavior on 0x80..0xFF."""

    ascii_bits: int  # 128-bit bitmask: bit b == 1 iff ASCII byte b matches
    non_ascii_match: bool = False
    mode: str = "all_match"  # "all_match" | "find_first_mismatch"

    def __post_init__(self) -> None:
        if not (0 <= self.ascii_bits < (1 << 128)):
            raise ValueError("ascii_bits must be a 128-bit unsigned integer")
        if self.mode not in ("all_match", "find_first_mismatch"):
            raise ValueError(f"unsupported mode: {self.mode}")

    def eval_byte(self, b: int) -> bool:
        b &= 0xFF
        if b < 128:
            return bool((self.ascii_bits >> b) & 1)
        return self.non_ascii_match

    @classmethod
    def from_callable(
        cls, fn: Callable[[int], bool], mode: str = "all_match"
    ) -> "AsciiPredicate":
        non_ascii_vals = {bool(fn(b)) for b in range(128, 256)}
        if len(non_ascii_vals) != 1:
            raise ValueError(
                "AsciiPredicate requires uniform predicate value for bytes 128..255"
            )
        bits = 0
        for b in range(128):
            if fn(b):
                bits |= 1 << b
        return cls(
            ascii_bits=bits,
            non_ascii_match=next(iter(non_ascii_vals)),
            mode=mode,
        )

    @classmethod
    def from_mask64_and_threshold(
        cls,
        mask64: int,
        threshold: int,
        *,
        ge_matches: bool = True,
        ascii_only: bool = True,
        mode: str = "all_match",
    ) -> "AsciiPredicate":
        """Build predicate from common LLVM 64-bit ASCII bitmask lowering.

        Examples:
          * ``ge_matches=True, ascii_only=True``:
            ``(b < 128) and (b >= threshold or ((mask64 >> b) & 1))``
          * ``ge_matches=False, ascii_only=True``:
            ``(b < threshold) and (((mask64 >> b) & 1) != 0)``
        """
        mask64 &= (1 << 64) - 1

        def pred(b: int) -> bool:
            if ascii_only and b >= 128:
                return False
            if b >= threshold:
                return ge_matches
            if b < 64:
                return bool((mask64 >> b) & 1)
            return False

        return cls.from_callable(pred, mode=mode)


@dataclass
class DetectedLoop:
    """A structurally detected optimization candidate loop."""

    family: str  # "adx_mul_acc" | "adx_add_carry" | "avx2_ascii_mask"
    source_kind: str  # "x86_disasm" | "llvm_ir"
    location: str
    insn_count: int
    required_features: Tuple[str, ...]
    unroll_detected: int = 1
    ascii_predicate: Optional[AsciiPredicate] = None
    body_lines: Tuple[str, ...] = field(default_factory=tuple)
    metadata: dict = field(default_factory=dict)


def check_required_features(
    required: Iterable[str], available: Optional[Iterable[str]]
) -> bool:
    """Return True iff every required ISA extension is present in ``available``."""
    if available is None:
        return True
    avail_set = {f.lower().strip() for f in available}
    return all(req.lower() in avail_set for req in required)


_DISASM_INSN_RE = re.compile(r"^\s*([0-9a-f]+):\s+([a-z0-9]+)\s*(.*)$")
_JUMP_TGT_RE = re.compile(r"^([0-9a-f]+)(?:\s|<|$)")
_HEX_IMM_RE = re.compile(r"\$0x([0-9a-f]+)")
_MOVABS_RE = re.compile(r"\$0x([0-9a-f]+),\s*(%[a-z0-9]+)")


def _parse_disasm_blocks(
    disasm_text: str,
) -> List[Tuple[str, List[Tuple[int, str, str, str]]]]:
    """Split objdump text into per-function instruction lists (no name matching)."""
    funcs: List[Tuple[str, List[Tuple[int, str, str, str]]]] = []
    cur_label = "<anonymous>"
    cur_insns: List[Tuple[int, str, str, str]] = []
    func_hdr_re = re.compile(r"^[0-9a-f]+\s+<([^>]+)>:\s*$")
    for line in disasm_text.splitlines():
        hm = func_hdr_re.match(line)
        if hm:
            if cur_insns:
                funcs.append((cur_label, cur_insns))
            cur_label = hm.group(1)
            cur_insns = []
            continue
        im = _DISASM_INSN_RE.match(line)
        if im:
            addr = int(im.group(1), 16)
            op = im.group(2).lower()
            ops = im.group(3).strip()
            cur_insns.append((addr, op, ops, line.strip()))
    if cur_insns:
        funcs.append((cur_label, cur_insns))
    return funcs


def _extract_preceding_movabs(
    insns: Sequence[Tuple[int, str, str, str]], loop_start_idx: int
) -> dict:
    """Collect recent 64-bit constant bitmasks loaded into registers before loop."""
    consts = {}
    lo = max(0, loop_start_idx - 64)
    for _, op, ops, _ in insns[lo:loop_start_idx]:
        if op in ("movabs", "mov", "movq"):
            m = _MOVABS_RE.search(ops)
            if m:
                val = int(m.group(1), 16)
                reg = m.group(2)
                consts[reg] = val
    return consts


def _classify_x86_loop(
    label: str,
    insns: Sequence[Tuple[int, str, str, str]],
    start_idx: int,
    end_idx: int,
) -> Optional[DetectedLoop]:
    body = insns[start_idx : end_idx + 1]
    ops = [x[1] for x in body]
    operands = [x[2] for x in body]
    raw_lines = tuple(x[3] for x in body)
    op_set = set(ops)

    # Ignore loops with function calls or indirect branches
    if any(o.startswith("call") or o in ("ret", "retq", "ud2") for o in ops):
        return None

    start_addr = body[0][0]
    loc = f"{label}+0x{start_addr:x}"

    # --- Family 1: Dual-Carry-Chain ADX/BMI2 multi-limb multiply-accumulate ---
    # Structural signature: widening unsigned mul/mulx + carry propagation (add + adc)
    # + 64-bit memory store back to accumulator, WITHOUT adcx+adox dual-carry chains.
    mul_count = sum(1 for o in ops if o in ("mul", "mulx"))
    has_adcx_adox = ("adcx" in op_set) and ("adox" in op_set)
    has_add = any(o in ("add", "addq") for o in ops)
    has_adc = any(o in ("adc", "adcq") for o in ops)
    has_mem_store = any(
        o in ("mov", "movq") and ",(" in p.replace(" ", "") or re.search(r",\s*-?0x[0-9a-f]+\(", p)
        for o, p in zip(ops, operands)
    )
    has_qword_index = any(",8)" in p or "0x8(" in p or "0x10(" in p for p in operands)

    if (
        mul_count >= 1
        and has_add
        and has_adc
        and has_mem_store
        and not has_adcx_adox
    ):
        return DetectedLoop(
            family="adx_mul_acc",
            source_kind="x86_disasm",
            location=loc,
            insn_count=len(body),
            required_features=REQUIRED_FEATURES["adx_mul_acc"],
            unroll_detected=mul_count,
            body_lines=raw_lines,
            metadata={
                "mul_count": mul_count,
                "has_setb": "setb" in op_set,
                "has_qword_index": has_qword_index,
            },
        )

    # --- Family 2: ADX multi-limb carry-chain addition (adcx + CF-preserving dec) ---
    # Structural signature: adc chain with CF spill/re-inject (add $0xff / setb)
    # and no widening multiply, without adcx.
    adc_count = sum(1 for o in ops if o in ("adc", "adcq"))
    has_cf_reinject = any(
        o in ("add", "addb") and "$0xff" in p for o, p in zip(ops, operands)
    )
    if (
        adc_count >= 1
        and mul_count == 0
        and "adcx" not in op_set
        and (has_cf_reinject or "setb" in op_set)
        and any("(" in p for o, p in zip(ops, operands) if o in ("adc", "adcq"))
    ):
        return DetectedLoop(
            family="adx_add_carry",
            source_kind="x86_disasm",
            location=loc,
            insn_count=len(body),
            required_features=REQUIRED_FEATURES["adx_add_carry"],
            unroll_detected=adc_count,
            body_lines=raw_lines,
            metadata={"adc_count": adc_count, "has_cf_reinject": has_cf_reinject},
        )

    # --- Family 3: Scalar ASCII bitmask / byte-class loop -> AVX2 vpshufb ---
    # Structural signature: scalar byte load (movzbl/movzx) + no vector insns +
    # bitmask test (shrx or bt) + byte threshold cmp + unit stride increment.
    has_vec = any(o.startswith(("v", "p")) and o not in ("pop", "push") for o in ops)
    has_byte_load = any(o in ("movzbl", "movzx") and "(" in p for o, p in zip(ops, operands))
    has_bitmask_op = any(o in ("shrx", "bt", "btq") for o in ops)
    has_unit_inc = any(
        o in ("inc", "incq") or (o in ("add", "addq") and "$0x1," in p.replace(" ", ""))
        for o, p in zip(ops, operands)
    )
    if (
        not has_vec
        and has_byte_load
        and has_bitmask_op
        and has_unit_inc
        and len(body) <= 24
    ):
        consts = _extract_preceding_movabs(insns, start_idx)
        # Also scan inside the loop body for inline movabs
        for _, op, p, _ in body:
            if op in ("movabs", "mov", "movq"):
                m = _MOVABS_RE.search(p)
                if m:
                    consts[m.group(2)] = int(m.group(1), 16)

        # Recover 64-bit mask register used by shrx/bt
        mask64: Optional[int] = None
        for _, op, p, _ in body:
            if op == "shrx":
                parts = [s.strip() for s in p.split(",")]
                if len(parts) >= 2 and parts[1] in consts:
                    mask64 = consts[parts[1]]
            elif op in ("bt", "btq"):
                parts = [s.strip() for s in p.split(",")]
                if len(parts) >= 2 and parts[1] in consts:
                    mask64 = consts[parts[1]]

        # Recover threshold immediate from cmp $imm, ...
        threshold: Optional[int] = None
        ge_matches = False
        ascii_only = False
        for idx, (_, op, p, _) in enumerate(body):
            if op in ("cmp", "cmpb", "cmpq") and "$0x" in p:
                hm = _HEX_IMM_RE.search(p)
                if hm:
                    val = int(hm.group(1), 16)
                    if 1 <= val <= 0x7F:
                        threshold = val
                        nxt_op = body[idx + 1][1] if idx + 1 < len(body) else ""
                        if nxt_op in ("setae", "jae"):
                            ge_matches = True
                        elif nxt_op in ("ja",):
                            # cmp $0x20; ja exit => bytes <= 0x20 tested against mask
                            threshold = val + 1
                            ge_matches = False
                        break

        # Detect ASCII sign-bit check (`test %dl, %dl; setns`)
        for idx, (_, op, p, _) in enumerate(body):
            if op == "test" and idx + 1 < len(body) and body[idx + 1][1] in ("setns", "js"):
                ascii_only = True
                break

        # Mode: early exit conditional jump out of loop vs accumulating boolean `and`
        loop_start = body[0][0]
        loop_end = body[-1][0]
        early_exit = False
        for _, op, p, _ in body[:-1]:
            if op.startswith("j") and op != "jmp":
                tm = _JUMP_TGT_RE.match(p)
                if tm:
                    tgt = int(tm.group(1), 16)
                    if tgt < loop_start or tgt > loop_end:
                        early_exit = True
                        break
        mode = "find_first_mismatch" if early_exit else "all_match"
        if not ge_matches:
            # e.g. `b <= 0x20 && ((mask >> b) & 1)` is automatically False for b >= 128
            ascii_only = True

        pred = None
        if mask64 is not None and threshold is not None:
            pred = AsciiPredicate.from_mask64_and_threshold(
                mask64,
                threshold,
                ge_matches=ge_matches,
                ascii_only=ascii_only,
                mode=mode,
            )

        return DetectedLoop(
            family="avx2_ascii_mask",
            source_kind="x86_disasm",
            location=loc,
            insn_count=len(body),
            required_features=REQUIRED_FEATURES["avx2_ascii_mask"],
            unroll_detected=1,
            ascii_predicate=pred,
            body_lines=raw_lines,
            metadata={
                "mask64": hex(mask64) if mask64 is not None else None,
                "threshold": threshold,
                "ge_matches": ge_matches,
                "ascii_only": ascii_only,
                "mode": mode,
            },
        )

    return None


def detect_loops_from_disasm(
    disasm_text: str,
    available_features: Optional[Iterable[str]] = None,
    max_loop_insns: int = 64,
) -> List[DetectedLoop]:
    """Detect all synthesizable formal-ISA loop opportunities in x86-64 disassembly."""
    detected: List[DetectedLoop] = []
    for label, insns in _parse_disasm_blocks(disasm_text):
        addr_to_idx = {a: idx for idx, (a, _, _, _) in enumerate(insns)}
        seen_ranges: Set[Tuple[int, int]] = set()
        for end_idx, (addr, op, ops, _) in enumerate(insns):
            if not op.startswith("j"):
                continue
            tm = _JUMP_TGT_RE.match(ops)
            if not tm:
                continue
            tgt = int(tm.group(1), 16)
            if tgt not in addr_to_idx:
                continue
            start_idx = addr_to_idx[tgt]
            if start_idx >= end_idx:
                continue
            if end_idx - start_idx + 1 > max_loop_insns:
                continue
            if (start_idx, end_idx) in seen_ranges:
                continue
            seen_ranges.add((start_idx, end_idx))
            cand = _classify_x86_loop(label, insns, start_idx, end_idx)
            if cand is not None and check_required_features(
                cand.required_features, available_features
            ):
                detected.append(cand)
    return detected


def detect_loops_from_rlib(
    binary_path: str | Path,
    available_features: Optional[Iterable[str]] = None,
) -> List[DetectedLoop]:
    """Disassemble an ELF object/rlib via objdump and detect candidate loops."""
    out = subprocess.check_output(
        ["objdump", "-d", "--no-show-raw-insn", str(binary_path)],
        text=True,
    )
    return detect_loops_from_disasm(out, available_features=available_features)


def detect_loops_from_llvm_ir(
    ir_text: str,
    available_features: Optional[Iterable[str]] = None,
) -> List[DetectedLoop]:
    """General LLVM IR basic-block loop detector (zero function/crate hardcoding)."""
    detected: List[DetectedLoop] = []
    blocks: List[Tuple[str, List[str]]] = []
    cur_lbl = "entry"
    cur_lines: List[str] = []
    for raw in ir_text.splitlines():
        line = raw.strip()
        if not line or line.startswith(";"):
            continue
        m_lbl = re.match(r"^([A-Za-z0-9_.-]+):\s*(?:;.*)?$", line)
        if m_lbl:
            if cur_lines:
                blocks.append((cur_lbl, cur_lines))
            cur_lbl = m_lbl.group(1)
            cur_lines = []
            continue
        cur_lines.append(line)
    if cur_lines:
        blocks.append((cur_lbl, cur_lines))

    for lbl, lines in blocks:
        joined = "\n".join(lines)
        # Must be a self-looping basic block
        if f"label %{lbl}" not in joined:
            continue
        if "call " in joined and "llvm.uadd.with.overflow" not in joined:
            continue

        # Family 1: i64 -> i128 widening multiply-accumulate loop
        has_zext128 = "zext i64" in joined and "to i128" in joined
        has_mul128 = bool(re.search(r"\bmul\b.*i128", joined))
        has_add128 = bool(re.search(r"\badd\b.*i128", joined))
        has_lshr64 = bool(re.search(r"\blshr\b.*i128.*,\s*64\b", joined))
        has_store64 = "store i64" in joined
        if has_zext128 and has_mul128 and has_add128 and has_lshr64 and has_store64:
            cand = DetectedLoop(
                family="adx_mul_acc",
                source_kind="llvm_ir",
                location=f"ir:%{lbl}",
                insn_count=len(lines),
                required_features=REQUIRED_FEATURES["adx_mul_acc"],
                body_lines=tuple(lines),
            )
            if check_required_features(cand.required_features, available_features):
                detected.append(cand)
            continue

        # Family 2: uadd.with.overflow.i64 carry-chain loop
        has_uadd_ovf = "llvm.uadd.with.overflow.i64" in joined
        if has_uadd_ovf and has_store64 and not has_mul128:
            cand = DetectedLoop(
                family="adx_add_carry",
                source_kind="llvm_ir",
                location=f"ir:%{lbl}",
                insn_count=len(lines),
                required_features=REQUIRED_FEATURES["adx_add_carry"],
                body_lines=tuple(lines),
            )
            if check_required_features(cand.required_features, available_features):
                detected.append(cand)
            continue

        # Family 3: byte-load + 64-bit bitmask shift loop
        has_load_i8 = "load i8," in joined
        m_mask = re.search(r"\blshr\s+i64\s+(0x[0-9a-fA-F]+|\d+),\s*%", joined)
        m_cmp = re.search(r"\bicmp\s+(uge|ult|ule)\s+i8\s+%[^,]+,\s*(\d+)", joined)
        if has_load_i8 and m_mask and m_cmp:
            mask_val = int(m_mask.group(1), 0)
            cmp_pred = m_cmp.group(1)
            thr = int(m_cmp.group(2))
            ge_matches = cmp_pred == "uge"
            if cmp_pred == "ule":
                thr += 1
                ge_matches = False
            ascii_only = bool(re.search(r"\bicmp\s+sge\s+i8\s+%[^,]+,\s*0\b|\bicmp\s+ult\s+i8\s+%[^,]+,\s*128\b", joined)) or not ge_matches
            mode = "all_match" if re.search(r"\band\s+i1\b", joined) else "find_first_mismatch"
            pred = AsciiPredicate.from_mask64_and_threshold(
                mask_val,
                thr,
                ge_matches=ge_matches,
                ascii_only=ascii_only,
                mode=mode,
            )
            cand = DetectedLoop(
                family="avx2_ascii_mask",
                source_kind="llvm_ir",
                location=f"ir:%{lbl}",
                insn_count=len(lines),
                required_features=REQUIRED_FEATURES["avx2_ascii_mask"],
                ascii_predicate=pred,
                body_lines=tuple(lines),
                metadata={"mask64": hex(mask_val), "threshold": thr, "mode": mode},
            )
            if check_required_features(cand.required_features, available_features):
                detected.append(cand)

    return detected

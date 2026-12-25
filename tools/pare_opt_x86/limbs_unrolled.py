"""Fixed-width unrolled N-limb (N in {4, 6, 8}) multiply-accumulate kernels and contract recognizer.

Supports both:
  * Memory-backed leaf kernels (`mode="memory"`):
        uint64_t evis_limbs_unrolled_u{N}_<hash>(uint64_t *y, const uint64_t *a, uint64_t m, uint64_t carry_in)
        rdi = y, rsi = a, rdx = m, rcx = carry_in -> rax = carry_out
    Uses ONLY System V scratch registers (rax, rcx, rdx, rsi, rdi, r8..r11): zero callee-saved
    spills for all N in {4, 6, 8}, with 1-step pipelined MULX + dual-carry-chain ADCX/ADOX.
  * Pure-SSA register-allocated sequences (`mode="ssa"`):
        xor t_zero, t_zero
        for k in 0..N-1:
            adcx out_k, cout
            mulx cout, t_lo, a_k
            adox out_k, t_lo
        adcx cout, t_zero
        adox cout, t_zero

`kUnrolledMulAcc{4,6,8}` in `llvm-plugin/evis/evis_seq_limbs_unrolled.cpp` must match
`mem_kernel_asm(n)` byte for byte; `extract_plugin_asm()` checks this before any proof or plan.
"""
from __future__ import annotations

import dataclasses
import functools
import hashlib
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from pare_contract import schema
from pare_opt_x86 import limbs
from pare_x86_core.solver import require

ROOT = Path(__file__).resolve().parents[2]
PLUGIN_SOURCE = ROOT / "llvm-plugin/evis/evis_seq_limbs_unrolled.cpp"
SUPPORTED_WIDTHS = (4, 6, 8)
MODES = ("memory", "ssa")
MASK64 = (1 << 64) - 1


def mem_kernel_asm(n: int) -> str:
    """Exact Intel-syntax leaf kernel for y[0..n-1] += a[0..n-1] * m + carry_in (0 callee-saved spills)."""
    require(n in SUPPORTED_WIDTHS, f"unsupported unrolled limb width: {n}")
    lines = ["", "    xor r11d, r11d", "    mulx r9, r8, [rsi]"]
    prev_hi, cur_hi, cur_lo = "rcx", "r9", "r8"
    free = ["r10", "rax"]
    for k in range(n):
        if k + 1 < n:
            nh, nl = free[0], free[1]
            lines.append(f"    mulx {nh}, {nl}, [rsi + {8 * (k + 1)}]")
        off = "" if k == 0 else f" + {8 * k}"
        lines.append(f"    adcx {cur_lo}, {prev_hi}")
        lines.append(f"    adox {cur_lo}, [rdi{off}]")
        lines.append(f"    mov [rdi{off}], {cur_lo}")
        if k + 1 < n:
            old_prev, old_lo = prev_hi, cur_lo
            prev_hi, cur_hi, cur_lo = cur_hi, nh, nl
            free = [old_lo, old_prev]
    lines.append(f"    adcx {cur_hi}, r11")
    lines.append(f"    adox {cur_hi}, r11")
    if cur_hi != "rax":
        lines.append(f"    mov rax, {cur_hi}")
    lines.append("    ret")
    lines.append("")
    return "\n".join(lines)


def ssa_wrapper_asm(n: int) -> str:
    """Standalone ABI wrapper around the exact Pure-SSA ADCX/MULX/ADOX core for formal byte verification.

    ABI: rdi = acc/out buffer, rsi = a buffer, rdx = m, rcx = carry_in -> rax = carry_out.
    Preserves all callee-saved registers.
    """
    require(n in SUPPORTED_WIDTHS, f"unsupported unrolled limb width: {n}")
    out_regs = ("r8", "r9", "r10", "rbx", "r12", "r13", "r14", "r15")[:n]
    saved = [r for r in out_regs if r in ("rbx", "r12", "r13", "r14", "r15")]
    lines = [f"    push {r}" for r in saved]
    lines.append("    mov rax, rcx")
    for k, r in enumerate(out_regs):
        off = "" if k == 0 else f" + {8 * k}"
        lines.append(f"    mov {r}, [rdi{off}]")
    # Exact SSA core matching emitSsaAdxInlineAsm in evis_seq_limbs_unrolled.cpp
    lines.append("    xor r11, r11")
    for k, r in enumerate(out_regs):
        off = "" if k == 0 else f" + {8 * k}"
        lines.append(f"    adcx {r}, rax")
        lines.append(f"    mulx rax, rcx, [rsi{off}]")
        lines.append(f"    adox {r}, rcx")
    lines.append("    adcx rax, r11")
    lines.append("    adox rax, r11")
    for k, r in enumerate(out_regs):
        off = "" if k == 0 else f" + {8 * k}"
        lines.append(f"    mov [rdi{off}], {r}")
    lines += [f"    pop {r}" for r in reversed(saved)]
    lines.append("    ret")
    return "\n".join(lines) + "\n"


@functools.lru_cache(None)
def extract_plugin_asm() -> Dict[int, str]:
    """Read kUnrolledMulAcc{4,6,8} directly from evis_seq_limbs_unrolled.cpp."""
    text = PLUGIN_SOURCE.read_text(encoding="utf-8")
    found = {int(n): body for n, body in re.findall(
        r'^static const char kUnrolledMulAcc(\d+)\[\] = R"unrolled\((.*?)\)unrolled";',
        text, re.M | re.S,
    )}
    require(set(found) == set(SUPPORTED_WIDTHS), f"plugin missing unrolled limb kernels: {sorted(found)}")
    for n in SUPPORTED_WIDTHS:
        require(found[n] == mem_kernel_asm(n), f"kUnrolledMulAcc{n} in C++ differs from mem_kernel_asm({n})")
    return found


def kernel_text_digest(n: int) -> str:
    return hashlib.sha256(mem_kernel_asm(n).encode()).hexdigest()


def symbol_name(n: int) -> str:
    """Exact COMDAT symbol name emitted by evis_seq_limbs_unrolled.cpp."""
    return f"evis_limbs_unrolled_u{n}_{kernel_text_digest(n)[:16]}"


@functools.lru_cache(None)
def synth_unrolled_mem(n: int) -> limbs.LimbKernel:
    extract_plugin_asm()
    return limbs.assemble_limb_kernel(symbol_name(n), mem_kernel_asm(n))


@functools.lru_cache(None)
def synth_unrolled_ssa(n: int) -> limbs.LimbKernel:
    return limbs.assemble_limb_kernel(f"evis_limbs_unrolled_ssa_u{n}", ssa_wrapper_asm(n))


# -- Layer-1 contract recognizer for unrolled N-limb rows --------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class ContractStep:
    sum_node: int
    mul_node: int
    a_node: int
    acc_node: Optional[int]      # None means constant 0
    mult_node: int
    cin_node: Optional[int]      # only on step 0; None means constant 0
    carry_shr_node: Optional[int]
    low_nodes: Tuple[int, ...]   # trunc (w=64) or and-mask64 (w=128)


@dataclasses.dataclass(frozen=True)
class UnrolledRowSpec:
    limbs: int                   # 4, 6, or 8
    mode: str                    # "memory" or "ssa"
    mult_node: int
    cin_node: Optional[int]
    steps: Tuple[ContractStep, ...]
    has_acc_or_carry: bool


def _is_const(nodes: Sequence[dict], idx: int, val: int, w: Optional[int] = None) -> bool:
    n = nodes[idx]
    if n["op"] != "const":
        return False
    if w is not None and n["w"] != w:
        return False
    return int(n["v"]) == val


def _match_u64_in_128(
    nodes: Sequence[dict],
    idx: int,
    live_ins: Optional[Sequence[dict]] = None,
) -> Optional[Tuple[int, Optional[int], bool]]:
    """Return (canonical_key, narrow_i64_or_None, is_zero) if node `idx` is an unsigned 64-bit value in i128."""
    n = nodes[idx]
    if n["w"] != 128:
        return None
    op = n["op"]
    if op == "const":
        v = int(n["v"])
        if 0 <= v <= MASK64:
            return (idx, idx, v == 0)
        return None
    if op == "zext":
        src = n["a"][0]
        if nodes[src]["w"] == 64:
            return (src, src, _is_const(nodes, src, 0, 64))
        return None
    if op == "livein" and live_ins is not None:
        x = n.get("x")
        if isinstance(x, int) and 0 <= x < len(live_ins):
            defn = live_ins[x].get("def")
            if isinstance(defn, int) and 0 <= defn < len(nodes) and defn != idx:
                inner = _match_u64_in_128(nodes, defn, None)
                if inner is not None:
                    return (inner[0], inner[1], inner[2])
        return None
    if op == "and":
        a0, a1 = n["a"]
        if _is_const(nodes, a0, MASK64, 128) or _is_const(nodes, a1, MASK64, 128):
            return (idx, None, False)
        return None
    if op == "lshr":
        _, sh = n["a"]
        if _is_const(nodes, sh, 64, 128):
            return (idx, None, False)
        return None
    return None


def _is_carry_from(nodes: Sequence[dict], idx: int, prev_shr: int) -> bool:
    if idx == prev_shr:
        return True
    n = nodes[idx]
    if n["op"] == "zext" and n["w"] == 128:
        src = n["a"][0]
        sn = nodes[src]
        if sn["op"] == "trunc" and sn["w"] == 64 and sn["a"][0] == prev_shr:
            return True
    return False


def _use_counts(nodes: Sequence[dict]) -> Dict[int, List[int]]:
    users: Dict[int, List[int]] = {}
    for i, n in enumerate(nodes):
        for a in n.get("a", ()):
            users.setdefault(a, []).append(i)
    return users


def _parse_contract_step(
    nodes: Sequence[dict],
    users: Mapping[int, List[int]],
    sum_idx: int,
    prev_shr: Optional[int],
    fixed_mult_key: Optional[int],
    live_ins: Optional[Sequence[dict]] = None,
) -> Optional[ContractStep]:
    n = nodes[sum_idx]
    if n["w"] != 128:
        return None
    leaves: List[int] = []
    if n["op"] == "add":
        l, r = n["a"]
        la = l if nodes[l]["op"] == "add" and nodes[l]["w"] == 128 and len(users.get(l, ())) == 1 else None
        ra = r if nodes[r]["op"] == "add" and nodes[r]["w"] == 128 and len(users.get(r, ())) == 1 else None
        if la is not None and ra is not None:
            return None
        if la is not None:
            leaves = [nodes[la]["a"][0], nodes[la]["a"][1], r]
        elif ra is not None:
            leaves = [l, nodes[ra]["a"][0], nodes[ra]["a"][1]]
        else:
            leaves = [l, r]
    elif n["op"] == "mul":
        leaves = [sum_idx]
    else:
        return None

    muls = [x for x in leaves if nodes[x]["op"] == "mul" and nodes[x]["w"] == 128]
    if len(muls) != 1:
        return None
    mul_idx = muls[0]
    if mul_idx != sum_idx and len(users.get(mul_idx, ())) != 1:
        return None
    rest = [x for x in leaves if x != mul_idx]

    m0, m1 = nodes[mul_idx]["a"]
    u0, u1 = _match_u64_in_128(nodes, m0, live_ins), _match_u64_in_128(nodes, m1, live_ins)
    if u0 is None or u1 is None:
        return None

    if fixed_mult_key is not None:
        if u1[0] == fixed_mult_key:
            a_node, mult_node = m0, m1
        elif u0[0] == fixed_mult_key:
            a_node, mult_node = m1, m0
        else:
            return None
    else:
        a_node, mult_node = m0, m1

    acc_node: Optional[int] = None
    cin_node: Optional[int] = None
    if prev_shr is not None:
        found_carry = False
        for x in rest:
            if not found_carry and _is_carry_from(nodes, x, prev_shr):
                found_carry = True
            else:
                if acc_node is not None:
                    return None
                u = _match_u64_in_128(nodes, x, live_ins)
                if u is None:
                    return None
                acc_node = None if u[2] else x
        if not found_carry:
            return None
    else:
        if len(rest) == 1:
            u = _match_u64_in_128(nodes, rest[0], live_ins)
            if u is None:
                return None
            acc_node = None if u[2] else rest[0]
        elif len(rest) == 2:
            u, v = _match_u64_in_128(nodes, rest[0], live_ins), _match_u64_in_128(nodes, rest[1], live_ins)
            if u is None or v is None:
                return None
            acc_node = None if u[2] else rest[0]
            cin_node = None if v[2] else rest[1]

    # Classify users of sum_idx
    low_nodes: List[int] = []
    carry_shr: Optional[int] = None
    for ui in users.get(sum_idx, ()):
        un = nodes[ui]
        if un["op"] == "trunc" and un["w"] == 64:
            low_nodes.append(ui)
        elif un["op"] == "and" and un["w"] == 128 and (
            _is_const(nodes, un["a"][0], MASK64, 128) or _is_const(nodes, un["a"][1], MASK64, 128)
        ):
            low_nodes.append(ui)
        elif un["op"] == "lshr" and un["w"] == 128 and un["a"][0] == sum_idx and _is_const(nodes, un["a"][1], 64, 128):
            if carry_shr is not None and carry_shr != ui:
                return None
            carry_shr = ui
        else:
            return None

    return ContractStep(
        sum_node=sum_idx,
        mul_node=mul_idx,
        a_node=a_node,
        acc_node=acc_node,
        mult_node=mult_node,
        cin_node=cin_node,
        carry_shr_node=carry_shr,
        low_nodes=tuple(low_nodes),
    )


def has_unrolled_shape(contract: dict) -> bool:
    """Fast O(nodes) pre-filter for planner.shapes(): checks for >= 4 128-bit mul + lshr nodes."""
    if not contract or schema.has_float(contract) or schema.guarded(contract):
        return False
    nodes = contract.get("body", {}).get("nodes", ())
    muls = sum(1 for n in nodes if n["op"] == "mul" and n["w"] == 128)
    shrs = sum(1 for n in nodes if n["op"] == "lshr" and n["w"] == 128)
    return muls >= 4 and shrs >= 4


def _infer_row_mode(contract: dict, steps: Sequence[ContractStep]) -> str:
    """Classify row as 'memory' if all a[k], acc[k] are 8-byte loads and all out[k] are 8-byte stores."""
    nodes = contract["body"]["nodes"]
    live_ins = contract.get("live_ins", ())
    effects = contract.get("effects", ())
    store_vals = {e["value"] for e in effects if e["kind"] == "store" and e.get("bytes") == 8}

    def is_load64(node_idx: Optional[int]) -> bool:
        if node_idx is None:
            return False
        m = _match_u64_in_128(nodes, node_idx, live_ins)
        if m is None or m[1] is None:
            return False
        ln = nodes[m[1]]
        return ln["op"] in ("load", "oload") and ln["w"] == 64

    all_a_load = all(is_load64(s.a_node) for s in steps)
    all_acc_load = all(is_load64(s.acc_node) for s in steps)
    all_stored = all(any(lo in store_vals for lo in s.low_nodes) for s in steps)
    return "memory" if (all_a_load and all_acc_load and all_stored) else "ssa"


def find_unrolled_rows(contract: dict) -> List[UnrolledRowSpec]:
    """Recognize all non-overlapping N-limb (N in {4, 6, 8}) MAC rows in a Layer-1 contract."""
    if not has_unrolled_shape(contract):
        return []
    nodes = contract["body"]["nodes"]
    live_ins = contract.get("live_ins", ())
    users = _use_counts(nodes)

    # Map sum_node -> next sum_node via unique lshr(..., 64) carry link.
    next_step: Dict[int, int] = {}
    has_pred = set()
    for i, n in enumerate(nodes):
        if n["op"] != "lshr" or n["w"] != 128 or not _is_const(nodes, n["a"][1], 64, 128):
            continue
        prod = n["a"][0]
        us = users.get(i, ())
        if len(us) != 1:
            continue
        u = us[0]
        # Unwrap optional zext(trunc(lshr, 64), 128)
        if nodes[u]["op"] == "trunc" and nodes[u]["w"] == 64 and len(users.get(u, ())) == 1:
            z_u = users[u][0]
            if nodes[z_u]["op"] == "zext" and nodes[z_u]["w"] == 128 and len(users.get(z_u, ())) == 1:
                u = users[z_u][0]
        if nodes[u]["op"] != "add" or nodes[u]["w"] != 128:
            continue
        # Step may be Add(Add(carry, acc), mul)
        if len(users.get(u, ())) == 1:
            u2 = users[u][0]
            if nodes[u2]["op"] == "add" and nodes[u2]["w"] == 128:
                u = u2
        if u != prod and prod not in next_step:
            next_step[prod] = u
            has_pred.add(u)

    consumed = set()
    rows: List[UnrolledRowSpec] = []
    for head in range(len(nodes)):
        if head not in next_step or head in has_pred or head in consumed:
            continue
        chain: List[int] = []
        seen = set()
        cur: Optional[int] = head
        while cur is not None and cur not in seen and len(chain) < 32:
            seen.add(cur)
            chain.append(cur)
            cur = next_step.get(cur)
        if len(chain) < 4:
            continue

        s0 = _parse_contract_step(nodes, users, chain[0], None, None, live_ins)
        if s0 is None or s0.carry_shr_node is None:
            continue

        # Disambiguate shared multiplier M between the two operands of s0's mul.
        m0_a, m0_b = nodes[s0.mul_node]["a"]
        u0_a, u0_b = _match_u64_in_128(nodes, m0_a, live_ins), _match_u64_in_128(nodes, m0_b, live_ins)
        if u0_a is None or u0_b is None:
            continue
        shared_key: Optional[int] = None
        s1: Optional[ContractStep] = None
        for cand_m, cand_a in ((m0_b, m0_a), (m0_a, m0_b)):
            key = _match_u64_in_128(nodes, cand_m, live_ins)[0]
            try_s1 = _parse_contract_step(nodes, users, chain[1], s0.carry_shr_node, key, live_ins)
            if try_s1 is not None:
                shared_key = key
                s0 = dataclasses.replace(s0, a_node=cand_a, mult_node=cand_m)
                s1 = try_s1
                break
        if shared_key is None or s1 is None:
            continue

        parsed = [s0, s1]
        for nxt in chain[2:]:
            prev = parsed[-1]
            if prev.carry_shr_node is None:
                break
            sk = _parse_contract_step(nodes, users, nxt, prev.carry_shr_node, shared_key, live_ins)
            if sk is None:
                break
            parsed.append(sk)

        def emit_chunk(start: int, width: int) -> None:
            if width not in SUPPORTED_WIDTHS:
                return
            chunk = parsed[start:start + width]
            cin = chunk[0].cin_node if start == 0 else parsed[start - 1].carry_shr_node
            has_acc_or_carry = (cin is not None) or any(s.acc_node is not None for s in chunk)
            for s in chunk:
                consumed.add(s.sum_node)
            if not has_acc_or_carry:
                return  # Row 0 pure multiply (acc=0, cin=0): single carry chain, leave to LLVM
            mode = _infer_row_mode(contract, chunk)
            rows.append(UnrolledRowSpec(
                limbs=width,
                mode=mode,
                mult_node=chunk[0].mult_node,
                cin_node=cin,
                steps=tuple(chunk),
                has_acc_or_carry=has_acc_or_carry,
            ))

        total = len(parsed)
        if total in SUPPORTED_WIDTHS:
            emit_chunk(0, total)
        elif total > 8:
            pos = 0
            while pos < total:
                rem = total - pos
                if rem == 12:
                    w = 6
                elif rem >= 8 and (rem - 8 == 0 or rem - 8 >= 4):
                    w = 8
                elif rem == 6:
                    w = 6
                elif rem >= 4:
                    w = 4
                else:
                    break
                emit_chunk(pos, w)
                pos += w

    return rows


# -- Planner integration & evis.plan.v1 entry builder -----------------------------------------------------------------


def plan_unrolled_region(region):
    """Verify and plan an unrolled N-limb (N in {4, 6, 8}) contract region for `planner.py`.

    Returns `(entry, evidence)` or raises `planner.No` on refusal.
    """
    from pare_opt_x86 import limbs_unrolled_proofs, planner

    try:
        facts = limbs_unrolled_proofs.verify_contract_rows(region)
    except limbs_unrolled_proofs.UnrolledLimbsRejected as exc:
        raise planner.No(str(exc)) from exc

    primary_width = facts["primary_limbs"]
    primary_mode = facts["primary_mode"]
    kproof = limbs_unrolled_proofs.ensure_kernels(widths=(primary_width,))
    entry = {
        "kind": "limbs",
        "unrolled": 1,
        "limbs": primary_width,
        "mode": primary_mode,
        "min": 1,
    }
    evidence = {
        "claim": f"unrolled {primary_width}-limb dual-carry-chain MULX/ADCX/ADOX ({primary_mode})",
        "unrolled": True,
        "limbs": primary_width,
        "mode": primary_mode,
        "rows": facts["rows"],
        "noundef_ok": facts["noundef_ok"],
        "solver_queries": facts["queries"],
        "kernel_proofs": kproof["summary"],
        "kernel_sha256": synth_unrolled_mem(primary_width).code_sha256,
    }
    return entry, evidence


def build_evis_v1_entry(
    *,
    function: str,
    hook: str,
    ir_sha256: str,
    header: int,
    region: str,
    width: int,
    mode: str,
    proof_id: str,
    priority: int = 0,
) -> dict:
    """Build an unsealed `stage2_lowering` entry for `evis.plan.v1` reusing `kind="seq_limbs"`."""
    require(width in SUPPORTED_WIDTHS, f"unsupported unrolled limb width: {width}")
    require(mode in MODES, f"unsupported unrolled limb mode: {mode}")
    return {
        "id": f"seq-limbs-unrolled-{width}-{proof_id[:16]}-{header}",
        "engine": "seq",
        "kind": "seq_limbs",
        "function": function,
        "region": region,
        "hook": hook,
        "ir_sha256": ir_sha256,
        "header": header,
        "priority": priority,
        "params": {
            "unrolled": True,
            "limbs": width,
            "mode": mode,
            "min": 1,
            "kernel": synth_unrolled_mem(width).code_sha256,
        },
        "proof": proof_id,
    }

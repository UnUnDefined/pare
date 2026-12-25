"""Fixed-width unrolled N-limb rows (N in 3..8): multiply-accumulate and subtraction, kernels and contract recognizer.

Two ways into this module:

  * With a survey of the plugin (production). `evis_seq_limbs_unrolled.cpp` finds the rows, in 128 bits (`lshr 64`) or with
    carries and borrows that are compared or come from `llvm.u{add,sub}.with.overflow`, and says for every limb which
    instructions compute it. `Region` finds these very instructions in the contract, and `limbs_unrolled_proofs.verify_rows`
    proves what they compute. There is no second matcher here that could see something else than the plugin does.
  * With a contract alone: `find_unrolled_rows` recognizes multiply-accumulate rows in 128 bits.

Kernels:
  * Memory-backed leaf kernels (`mode="memory"`):
        uint64_t evis_limbs_unrolled_u{N}_<hash>(uint64_t *y, const uint64_t *a, uint64_t m, uint64_t carry_in)
        rdi = y, rsi = a, rdx = m, rcx = carry_in -> rax = carry_out
    Uses ONLY System V scratch registers (rax, rcx, rdx, rsi, rdi, r8..r11): zero callee-saved
    spills for all N in 3..8, with 1-step pipelined MULX + dual-carry-chain ADCX/ADOX.
  * Pure-SSA register-allocated sequences (`mode="ssa"`):
        xor t_zero, t_zero
        for k in 0..N-1:
            adcx out_k, cout
            mulx cout, t_lo, a_k
            adox out_k, t_lo
        adcx cout, t_zero
        adox cout, t_zero
  * The same for `x[] - y[] - borrow`: `sub`/`sbb` in a chain, and `sbb b, b` for the borrow that comes out.
    `row_asm` is the text of both, as `rowAsm` in the plugin writes it. A survey has its digest for each row.

`kUnrolledMulAcc{3..8}` in `llvm-plugin/evis/evis_seq_limbs_unrolled.cpp` must match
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
SUPPORTED_WIDTHS = (3, 4, 5, 6, 7, 8)
MODES = ("memory", "ssa")
MASK64 = (1 << 64) - 1
OPS = ("mac", "sub")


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
    """Read kUnrolledMulAcc{3..8} directly from evis_seq_limbs_unrolled.cpp."""
    text = PLUGIN_SOURCE.read_text(encoding="utf-8")
    found = {int(n): body for n, body in re.findall(
        r'^static const char kUnrolledMulAcc(\d+)\[\] = R"unrolled\((.*?)\)unrolled";',
        text, re.M | re.S,
    )}
    require(set(found) == set(SUPPORTED_WIDTHS), f"plugin missing unrolled limb kernels: {sorted(found)}")
    for n in SUPPORTED_WIDTHS:
        require(found[n] == mem_kernel_asm(n), f"kUnrolledMulAcc{n} in C++ differs from mem_kernel_asm({n})")
    return found


# -- Rows in registers: one text for the plugin and for the proof -------------------------------------------------------------


@dataclasses.dataclass(frozen=True, order=True)
class RowShape:
    """What `rowAsm` in the plugin is asked for. `carry_in`, `carry_out`: of a subtraction it is the borrow."""
    op: str
    limbs: int
    carry_in: bool
    carry_out: bool

    def __post_init__(self):
        require(self.op in OPS and self.limbs in SUPPORTED_WIDTHS, f"no such row: {self}")

    @property
    def outputs(self) -> int:
        """Registers that the text writes. A multiplication needs a carry, the lower half of a product, and up to 6 limbs a register that is 0."""
        n = self.limbs
        return n + (2 if n > 6 else 3) if self.op == "mac" else n + (self.carry_in or self.carry_out)

    @property
    def first_source(self) -> int:
        return self.outputs + self.limbs + self.carry_in + (self.op == "mac")


def row_asm(s: RowShape) -> str:
    """The text of the inline assembly for a row, letter by letter what `rowAsm` in the plugin gives. $0.. are the limbs that come out, and
    before that the ones that are added to or taken from. The limbs of the other side stand in memory or in registers from `first_source` on."""
    n, src = s.limbs, s.first_source
    if s.op == "sub":
        lines = [f"add ${n}, -1"] if s.carry_in else []
        lines += [f"{'sbb' if k or s.carry_in else 'sub'} ${k}, ${src + k}" for k in range(n)]
        lines += [f"sbb ${n}, ${n}"] if s.carry_out else []
    else:
        carry, low, zero = f"${n}", f"${n + 1}", f"${n + 2 if n <= 6 else n + 1}"
        lines = [f"xor {zero}, {zero}"]
        for k in range(n):
            lines += [f"adcx ${k}, {carry}"] if k or s.carry_in else []
            lines += [f"mulx {carry}, {low}, ${src + k}", f"adox ${k}, {low}"]
        lines += [f"mov {zero}, 0"] if n > 6 else []
        lines += [f"adcx {carry}, {zero}", f"adox {carry}, {zero}"]
    return "".join(x + "\n" for x in lines)


def row_text_digest(s: RowShape) -> str:
    return hashlib.sha256(row_asm(s).encode()).hexdigest()


def fits_registers(s: RowShape) -> bool:
    """May the limbs that are taken away stand in registers? `kRegisterLimbs` in the plugin"""
    return s.op == "sub" and s.limbs <= 6


def row_wrapper_asm(s: RowShape, text: Optional[str] = None, registers: bool = False) -> str:
    """`text`, else `row_asm(s)`, as a function: rdi = limbs that go in and come out, rsi = limbs of the other side, rdx = multiplier, rcx = carry or
    borrow that comes in -> rax = the one that goes out. `registers`: the other side is loaded before and not read by the row."""
    n = s.limbs
    out = ["r8", "r9", "r10", "rbx", "r12", "r13", "r14", "r15"][:n]
    names = dict(enumerate(out + ["rax", "rcx", "r11"]))
    taken = ["rcx", "r11", "rdx", "rbp", "r13", "r14", "r15", "rsi"]
    if registers:
        require(fits_registers(s), "too many limbs for registers")
        free = [r for r in taken if r not in out][:n]
    saved = [r for r in out + (free if registers else []) if r in ("rbx", "rbp", "r12", "r13", "r14", "r15")]
    at = lambda base, k: f"[{base} + {8 * k}]" if k else f"[{base}]"  # noqa: E731
    lines = [f"push {r}" for r in saved]
    lines += ["mov rax, rcx"] if s.carry_in else []
    lines += [f"mov {r}, {at('rdi', k)}" for k, r in enumerate(out)]
    if registers:
        lines += [f"mov {r}, {at('rsi', k)}" for k, r in enumerate(free)]
    for k in range(n):
        names[s.first_source + k] = free[k] if registers else "qword ptr " + at("rsi", k)
    lines += [re.sub(r"\$(\d+)", lambda m: names[int(m[1])], x) for x in (row_asm(s) if text is None else text).splitlines()]
    lines += [f"mov {at('rdi', k)}, {r}" for k, r in enumerate(out)]
    lines += [f"pop {r}" for r in reversed(saved)]
    return "".join(f"    {x}\n" for x in [*lines, "ret"])


@functools.lru_cache(None)
def synth_row(s: RowShape, registers: bool = False) -> limbs.LimbKernel:
    name = f"evis_limbs_row_{s.op}{s.limbs}{'_in' * s.carry_in}{'_out' * s.carry_out}{'_regs' * registers}"
    return limbs.assemble_limb_kernel(name, row_wrapper_asm(s, registers=registers))


def shape_of(row: dict) -> RowShape:
    """Of a row in a survey. A multiplication has its carry in a register, also if nobody asks for it"""
    return RowShape(row["op"], row["limbs"], bool(row["in"]), bool(row["out"]) or row["op"] == "mac")


def expected_digest(row: dict) -> str:
    """The text that the plugin should put in for this row, if it is the one that is proved here"""
    return kernel_text_digest(row["limbs"]) if row["mode"] == "memory" else row_text_digest(shape_of(row))


def chunks(total: int) -> List[int]:
    """How a chain is cut into rows, as `chunks` in the plugin does it"""
    out = []
    while total > 8:
        out.append(6 if total <= 12 else 8)
        total -= out[-1]
    return out + [total] * (total >= 3)


# -- The instructions of a survey in a contract --------------------------------------------------------------------------------


class Misplaced(ValueError):
    """The survey names an instruction that this contract does not have, or says nothing about."""


class Region:
    """Finds the node of a contract for an instruction, an argument or a number, as `Places` in the plugin writes them down."""

    def __init__(self, contract: dict):
        self.c, self.nodes = contract, contract["body"]["nodes"]
        self.kind, self.roles = contract["kind"], contract["accounting"]["roles"]
        self.outside = {tuple(x["made_at"]): x["node"] for x in contract.get("live_ins", ()) if x.get("made_at")}
        self.outside.update({tuple(x["made_at"]): i for x in contract.get("args", ()) if x.get("made_at")
                             for i, n in enumerate(self.nodes) if n["op"] == "arg" and contract["args"][n["x"]] is x})
        self.starts_at = contract["metadata"].get("starts_at")
        # Does it say where values were made that come from outside? Only with `locs` in EVIS_CONTRACT_FLAGS
        self.located = bool(self.outside) or not any(x.get("kind") == "instruction" for x in contract.get("live_ins", ()))

    def place(self, block: int, at: int, in_function: int, in_loop: int) -> Optional[int]:
        """The number of an instruction among those of the region, None if it is outside of it"""
        if self.kind == "loop":
            return in_loop if in_loop >= 0 else None
        if self.kind == "straight_block":  # only the first piece says where it begins
            return at - self.starts_at[1] if self.starts_at and self.starts_at[0] == block and at >= self.starts_at[1] else None
        return in_function

    def instruction(self, at: Sequence[int], opcode: Optional[str] = None) -> int:
        k = self.place(*at)
        if k is None:
            if opcode is None and tuple(at[:2]) in self.outside:  # a value that comes in. What the region gives is made inside of it
                return self.outside[tuple(at[:2])]
            raise Misplaced(f"the contract does not know the value made at {at[:2]}")
        if k >= len(self.roles):
            raise Misplaced(f"the region has no instruction {k}")
        name, _, *nodes = self.roles[k]
        if opcode is not None and name != opcode:
            raise Misplaced(f"instruction {k} is `{name}` in the contract and `{opcode}` in the survey")
        if not nodes:
            raise Misplaced(f"the contract says nothing about instruction {k}, `{name}`")
        return nodes[0]

    def argument(self, number: int) -> int:
        for i, n in enumerate(self.nodes):
            if n["op"] == "arg" and self.c.get("args") and self.c["args"][n["x"]].get("arg", n["x"]) == number:
                return i
        for x in self.c.get("live_ins", ()):
            if x.get("kind") == "arg" and x.get("arg") == number:
                return x["node"]
        raise Misplaced(f"the contract does not know argument {number}")

    def value(self, refs) -> Tuple[Optional[int], int]:
        """(node, 0) or (None, the number). `refs`: ways to write one value, the first that the contract knows counts"""
        why = "no value"
        for ref in refs:
            if isinstance(ref, str) and ref[:1] == "c":
                return None, int(ref[1:])
            try:
                return (self.argument(int(ref[1:])) if isinstance(ref, str) else self.instruction(ref)), 0
            except Misplaced as e:
                why = str(e)
        raise Misplaced(why)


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
    limbs: int                   # 3 to 8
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
    """Fast O(nodes) pre-filter for planner.shapes(): checks for >= 3 128-bit mul + lshr nodes."""
    if not contract or schema.has_float(contract) or schema.guarded(contract):
        return False
    nodes = contract.get("body", {}).get("nodes", ())
    muls = sum(1 for n in nodes if n["op"] == "mul" and n["w"] == 128)
    shrs = sum(1 for n in nodes if n["op"] == "lshr" and n["w"] == 128)
    return muls >= min(SUPPORTED_WIDTHS) and shrs >= min(SUPPORTED_WIDTHS)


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
    """Recognize all non-overlapping N-limb (N in 3..8) MAC rows in 128 bits in a Layer-1 contract."""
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
        if len(chain) < min(SUPPORTED_WIDTHS):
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

        pos = 0
        for w in chunks(len(parsed)):
            emit_chunk(pos, w)
            pos += w

    return rows


# -- Planner integration & evis.plan.v1 entry builder -----------------------------------------------------------------


def plan_unrolled_region(region, found: Optional[Sequence[dict]] = None):
    """Verify and plan the unrolled rows of one region for `planner.py`. `found`: what the survey of the plugin says about them. Without it
    the rows are looked for in the contract, and those are multiply-accumulate rows in 128 bits only.

    Returns `(entry, evidence)` or raises `planner.No` on refusal.
    """
    from pare_opt_x86 import limbs_unrolled_proofs, planner

    try:
        facts = limbs_unrolled_proofs.verify_contract_rows(region) if found is None else limbs_unrolled_proofs.verify_rows(region, found)
    except limbs_unrolled_proofs.UnrolledLimbsRejected as exc:
        raise planner.No(str(exc)) from exc
    widths, modes = {r["limbs"] for r in facts["rows"]}, {r["mode"] for r in facts["rows"]}
    if found is None:  # the plugin takes the rows of one width, the largest
        widths, modes = {facts["primary_limbs"]}, {facts["primary_mode"]}
        shapes = {RowShape("mac", *widths, i, True) for i in (False, True)}
    else:
        shapes = {shape_of(r) for r in facts["rows"] if r["mode"] == "ssa"}
    memory = sorted({r["limbs"] for r in facts["rows"] if r["mode"] == "memory"} if found is not None else widths)
    kproof = limbs_unrolled_proofs.ensure_kernels(widths=memory, shapes=sorted(shapes))
    # 0: rows of more than one width, and the plugin takes them all. No mode: some are in memory and some in registers
    width, mode = next(iter(widths)) if len(widths) == 1 else 0, next(iter(modes)) if len(modes) == 1 else ""
    entry = {"kind": "limbs", "unrolled": 1, "limbs": width, "mode": mode, "min": 1}
    kernels = {f"memory{n}": synth_unrolled_mem(n).code_sha256 for n in memory} | {
        f"{s.op}{s.limbs}{'+in' * s.carry_in}{'+out' * s.carry_out}": row_text_digest(s) for s in sorted(shapes)}
    evidence = {
        "claim": f"{len(facts['rows'])} unrolled rows of {'/'.join(map(str, sorted(widths)))} limbs: MULX/ADCX/ADOX with two chains of carries, SBB with one",
        "unrolled": True,
        "limbs": width,
        "mode": mode,
        "rows": facts["rows"],
        **({"by_shape": True} if facts.get("by_shape") else {}),
        "noundef_ok": facts["noundef_ok"],
        "frozen": facts.get("frozen", []),
        "solver_queries": facts["queries"],
        "kernel_proofs": [{k: r[k] for k in ("name", "bitwuzla", "z3", "queries")} for r in kproof["summary"]],
        "kernel_sha256": hashlib.sha256("".join(f"{k}={v}\n" for k, v in sorted(kernels.items())).encode()).hexdigest(),
        "kernels": kernels,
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
    """Build an unsealed `stage2_lowering` entry for `evis.plan.v1` reusing `kind="seq_limbs"`. Width 0: rows of any width."""
    require(width == 0 or width in SUPPORTED_WIDTHS, f"unsupported unrolled limb width: {width}")
    require(mode in ("", *MODES), f"unsupported unrolled limb mode: {mode}")
    kernel = {"kernel": synth_unrolled_mem(width).code_sha256} if width else {}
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
            **({"mode": mode} if mode else {}),
            "min": 1,
            **kernel,
        },
        "proof": proof_id,
    }

"""Bitwuzla + Z3 verification of the decoded match-copy kernels.

Input is the kernel's bytes, decoded with iced-x86.  Two independent arguments
are built from one executor (`x86sem.py`), and every formula either of them
relies on is decided by both solvers in a separate, resource-bounded process.

BOUNDED.  For concrete (dist, len) and an odd buffer base the kernel is executed
with every register, flag and memory byte symbolic.  The executor follows the one
feasible path and checks each access byte by byte against the exact sets

    writes  [dst, dst + len)
    reads   [dst - dist, dst - dist + len), a destination byte only once written

Then the stored bytes are compared with the sequential byte loop.  Z3's rewriter
is used to find the concrete addresses and branch directions, and is not trusted
for them: each folded value becomes a claim `term == value` in the final query.

INDUCTIVE.  dst, len and memory (an array) are symbolic; dist is symbolic on the
far path and enumerated 1..W-1 on the period paths.  Each loop carries an
invariant at a cut-point, and the proof obligations are the usual ones: every
path from the entry or a cut-point to the next cut-point or to `ret` keeps the
access discipline above, re-establishes the invariant, decreases a measure, and
at `ret` gives

    for all j < len:  M[dst + j] = M[dst + j - dist]
    for all a outside [dst, dst + len):  M[a] = M0[a]
    rbx, rbp, rsp, r12..r15 unchanged, no ymm register left dirty

which determines the final memory and is the byte loop's result.  The universal
statements are proved at fresh constants; hypotheses of that form are supplied at
finitely many terms.  A missing instance makes a proof fail, never succeed.
An invariant is a hint: a wrong one cannot be established.

What this does not cover is stated in the report.  In short: the semantics in
`x86sem.py` are written by hand; the kernel image is assumed not to overlap the
destination; the precondition `dist + len <= 2^64 - 1` is the caller's; a
universal goal is split by cases on the path's store log in Python, not by a solver.
"""

from __future__ import annotations

import concurrent.futures
from dataclasses import dataclass, field
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple
import concurrent.futures.process

import iced_x86 as iced
import z3 as z

from . import x86sem as X
from .lz77_synth import CodecKernel, D16_OFF, step_table
from .x86sem import Reject, bv, byte_of, conj, disj, require

RAX, RCX, RDX, RSI, RDI = X.RAX, X.RCX, X.RDX, X.RSI, X.RDI
R8, R10, R11 = X.R8, X.R10, X.R11
_FC = iced.FlowControl


# ---------------------------------------------------------------------------
# Decoding and control flow
# ---------------------------------------------------------------------------


class Program:
    """The instructions of a kernel, as iced-x86 decodes its text bytes."""

    def __init__(self, code: bytes, text_end: int):
        require(0 < text_end <= len(code), "text bound")
        self.code = code
        self.text_end = text_end
        self.ins: Dict[int, iced.Instruction] = {}
        end = 0
        for ins in iced.Decoder(64, code[:text_end], ip=0):
            require(not ins.is_invalid, f"undecodable bytes at {ins.ip:#x}")
            self.ins[ins.ip] = ins
            end = ins.next_ip
        require(end == text_end, "instructions do not tile the text")
        self.reachable = set()
        work = [0]
        while work:
            ip = work.pop()
            if ip in self.reachable:
                continue
            require(ip in self.ins, f"control reaches {ip:#x}, which is not an instruction")
            ins = self.ins[ip]
            require(X.modelled(ins), f"unmodelled instruction {X.MNEMONIC.get(ins.mnemonic)} "
                    f"at {ip:#x}")
            self.reachable.add(ip)
            work.extend(self.successors(ins))
        for ip, ins in self.ins.items():
            require(ip in self.reachable or ins.mnemonic == iced.Mnemonic.NOP,
                    f"unreachable instruction at {ip:#x} is not padding")

    @staticmethod
    def successors(ins: iced.Instruction) -> List[int]:
        flow = ins.flow_control
        if flow == _FC.RETURN:
            return []
        if flow == _FC.NEXT:
            return [ins.next_ip]
        if flow == _FC.UNCONDITIONAL_BRANCH:
            require(ins.op0_kind == iced.OpKind.NEAR_BRANCH64, "indirect jump")
            return [ins.near_branch_target]
        if flow == _FC.CONDITIONAL_BRANCH:
            return [ins.near_branch_target, ins.next_ip]
        raise Reject(f"control transfer at {ins.ip:#x} is not modelled")

    def after(self, ip: int, count: int) -> int:
        for _ in range(count):
            ip = self.ins[ip].next_ip
        return ip

    def require_cut(self, cuts: Iterable[int]) -> None:
        """Every cycle of the control-flow graph must pass through a cut-point."""
        cuts = set(cuts)
        state: Dict[int, int] = {}
        for root in self.reachable:
            stack = [(root, iter(self._open_successors(root, cuts)))]
            if state.get(root):
                continue
            state[root] = 1
            while stack:
                node, it = stack[-1]
                for nxt in it:
                    require(state.get(nxt) != 1, f"cycle through {nxt:#x} has no cut-point")
                    if not state.get(nxt):
                        state[nxt] = 1
                        stack.append((nxt, iter(self._open_successors(nxt, cuts))))
                        break
                else:
                    state[node] = 2
                    stack.pop()

    def _open_successors(self, ip: int, cuts: set) -> List[int]:
        return [t for t in self.successors(self.ins[ip]) if t not in cuts]


# ---------------------------------------------------------------------------
# Bounded runs: concrete dist, len and addresses; symbolic contents
# ---------------------------------------------------------------------------

# Odd on purpose: a kernel may not rely on where it is placed, so an instruction
# that needs an aligned table operand is refused here as well.
CODE_BASE = 0x7F00_0040_0001
SOURCE_BASES = (0x100001, 0x20001F)


class BoundedEnv:
    """Byte-exact memory for one concrete (dst, dist, len)."""

    def __init__(self, prog: Program, table_off: int, dst: int, dist: int, length: int, tag: str):
        self.prog, self.table_off = prog, table_off
        self.dst, self.dist, self.length, self.tag = dst, dist, length, tag
        self.cells = {a: z.BitVec(f"m{tag}_{a - dst}", 8) for a in range(dst - dist, dst + length)}
        self.initial = dict(self.cells)
        self.written: set = set()
        self.claims: List[z.BoolRef] = []
        self.counter = 0

    def fork(self) -> "BoundedEnv":
        raise Reject("a bounded run does not fork")

    def fresh_bool(self, name: str) -> z.BoolRef:
        self.counter += 1
        return z.Bool(f"{name}_{self.tag}_{self.counter}")

    def code_address(self, offset: int) -> z.BitVecRef:
        return bv(CODE_BASE + offset)

    def tidy(self, value):
        """Fold a closed term with Z3's rewriter and make the fold a proof obligation."""
        folded = z.simplify(value)
        if z.is_bv_value(folded) or z.is_true(folded) or z.is_false(folded):
            if not z.eq(folded, value):
                self.claims.append(value == folded)
            return folded
        return value

    def _address(self, addr: z.BitVecRef, n: int, align: int, ip: int) -> int:
        require(z.is_bv_value(addr), f"address at {ip:#x} depends on data")
        a = addr.as_long()
        require(a % align == 0, f"aligned {n}-byte access at {ip:#x} to an unaligned address")
        return a

    def load(self, st, addr, n: int, align: int, ip: int) -> z.BitVecRef:
        a = self._address(addr, n, align, ip)
        out = []
        for k in range(n):
            b = a + k
            off = b - CODE_BASE
            if self.table_off <= off < len(self.prog.code):
                out.append(bv(self.prog.code[off], 8))
                continue
            rel = b - self.dst
            require(-self.dist <= rel < self.length - self.dist,
                    f"read outside the source range at {ip:#x}: dst{rel:+d}")
            require(rel < 0 or b in self.written,
                    f"read of destination byte {rel} before it is written, at {ip:#x}")
            out.append(self.cells[b])
        return X.from_bytes(out)

    def store(self, st, addr, n: int, value, align: int, ip: int) -> None:
        a = self._address(addr, n, align, ip)
        for k in range(n):
            rel = a + k - self.dst
            require(0 <= rel < self.length, f"write outside the destination at {ip:#x}: dst{rel:+d}")
            self.cells[a + k] = byte_of(value, k)
            self.written.add(a + k)


def bounded_claims(prog: Program, table_off: int, dist: int, length: int,
                   source_base: int, tag: str) -> List[z.BoolRef]:
    """Run one concrete case.  Returns the claims whose conjunction is the proof."""
    dst = source_base + dist
    env = BoundedEnv(prog, table_off, dst, dist, length, tag)
    gpr = [z.BitVec(f"g{tag}_{i}", 64) for i in range(16)]
    initial = list(gpr)
    gpr[RDI], gpr[RSI], gpr[RDX] = bv(dst), bv(dist), bv(length)
    st = X.State(gpr, [z.BitVec(f"v{tag}_{i}", 256) for i in range(16)],
                 {f: z.Bool(f"f{tag}_{f}") for f in X.FLAGS}, env)
    ip, steps = 0, 0
    while True:
        require(steps < 4096, "bounded run does not terminate")
        outs = X.execute(st, prog.ins[ip])
        steps += 1
        if len(outs) > 1:
            require(all(z.is_true(c) or z.is_false(c) for c, _ in outs),
                    f"branch at {ip:#x} depends on data")
            outs = [(c, t) for c, t in outs if z.is_true(c)]
            require(len(outs) == 1, "branch conditions are not complementary")
        ip = outs[0][1]
        if ip == "ret":
            break
    require(not st.dirty, "a ymm register is dirty at ret: missing vzeroupper")
    claims = env.claims
    for reg in X.CALLEE_SAVED:
        require(z.eq(st.gpr[reg], initial[reg]), f"{X.GPR_NAMES[reg]} is not preserved")
    # The specification: the sequential byte loop, on terms.
    cells = dict(env.initial)
    if dist:
        for i in range(length):
            cells[dst + i] = cells[dst + i - dist]
    for a in range(dst - dist, dst + length):
        claims.append(env.cells[a] == cells[a])
    return claims


# ---------------------------------------------------------------------------
# Inductive proof: symbolic addresses, memory as an array
# ---------------------------------------------------------------------------


def _mentions(expr, symbol) -> bool:
    seen, stack = set(), [expr]
    while stack:
        node = stack.pop()
        ident = node.get_id()
        if ident in seen:
            continue
        seen.add(ident)
        if z.eq(node, symbol):
            return True
        stack.extend(node.children())
    return False


@dataclass
class Inv:
    """A loop invariant at a cut-point, as a function of the ghost `cur`.

    `cur` is the number of destination bytes the loop has advanced over; `where`
    reads it back from a machine state.
    """

    where: Callable                        # state -> cur
    binds: Dict[int, z.BitVecRef]          # register == term
    facts: List[z.BoolRef]                 # about cur and the parameters
    bound: z.BitVecRef                     # M[dst+j] = M[dst+j-dist] holds for j < bound
    dirty: bool
    measure: z.BitVecRef
    pattern: Callable = lambda st: []      # facts about vec0 and memory


class NeedSplit(Exception):
    """A table offset is not a constant on this path: split the path on its value."""

    def __init__(self, term: z.BitVecRef, values: List[int]):
        super().__init__("table offset is symbolic")
        self.term, self.values = term, values


def byte_at(value: z.BitVecRef, index: z.BitVecRef) -> z.BitVecRef:
    """Byte `index` of `value`, for index below the (power of two) byte count."""
    level = [byte_of(value, k) for k in range(value.size() // 8)]
    bit = 0
    while len(level) > 1:
        pick = z.Extract(bit, bit, index) == bv(1, 1)
        level = [z.If(pick, level[k + 1], level[k]) for k in range(0, len(level), 2)]
        bit += 1
    return level[0]


class ArrayEnv:
    """Memory as an SMT array `base` under a log of the stores made on this path.

    A byte read is `base[a]` overridden, newest store last, by every store whose
    interval may contain `a`.  A store whose distance from `a` the rewriter folds
    to a constant is resolved here, and that fold is handed to both solvers as an
    identity to confirm.  Each access becomes a proof obligation.
    """

    def __init__(self, ctx: "Context", base, writes, frontier, hyps: List[z.BoolRef],
                 pins: Optional[Dict[int, int]] = None):
        self.ctx, self.base, self.writes = ctx, base, list(writes)
        self.frontier, self.hyps = frontier, hyps
        self.pins = dict(pins or {})       # table offset term -> its value on this path

    def fork(self) -> "ArrayEnv":
        return ArrayEnv(self.ctx, self.base, self.writes, self.frontier, self.hyps, self.pins)

    def read_byte(self, addr: z.BitVecRef, facts: Sequence[z.BoolRef]) -> z.BitVecRef:
        return self.read(addr, 1, facts)

    def read(self, addr: z.BitVecRef, n: int, facts: Sequence[z.BoolRef]) -> z.BitVecRef:
        """`n` bytes at `addr`, given `facts`.

        A store is skipped when `facts` put the whole read outside it.  Z3 is asked
        first, in this process, and a "yes" is not believed: it becomes a lemma for
        both solvers.
        """
        ctx = self.ctx
        addrs = [ctx.normal(addr + bv(k)) for k in range(n)]
        values: List[Optional[z.BitVecRef]] = [None] * n
        maybe: List[List[tuple]] = [[] for _ in range(n)]
        for start, size, data in reversed(self.writes):
            open_bytes = [k for k in range(n) if values[k] is None]
            if not open_bytes:
                break
            gaps = {k: z.simplify(addrs[k] - start) for k in open_bytes}
            if all(z.is_bv_value(g) for g in gaps.values()):
                for k, gap in gaps.items():
                    ctx.identities.append(addrs[k] - start == gap)
                    if gap.as_long() < size:
                        values[k] = byte_of(data, gap.as_long())
                continue
            tests = [z.ULT(addrs[k] - start, bv(size)) for k in open_bytes]
            if ctx.refuted(facts, disj(*tests)):
                continue
            for k, test in zip(open_bytes, tests):
                maybe[k].append((test, data, addrs[k] - start))
        out = []
        for k in range(n):
            value = z.Select(self.base, addrs[k]) if values[k] is None else values[k]
            for test, data, index in reversed(maybe[k]):
                value = z.If(test, byte_at(data, index), value)
            out.append(value)
        return X.from_bytes(out)

    def fresh_bool(self, name: str) -> z.BoolRef:
        return self.ctx.fresh(name, None)

    def code_address(self, offset: int) -> z.BitVecRef:
        return self.ctx.code_base + bv(offset)

    def tidy(self, value):
        return value                         # no rewriting on the solvers' behalf

    def _rom_offset(self, st, addr, ip: int):
        """`addr - code_base` when the rewriter can show it is free of code_base."""
        ctx = self.ctx
        rel = z.simplify(addr - ctx.code_base)
        if _mentions(rel, ctx.code_base):
            return None
        # The rewriter only proposes; both solvers confirm.
        ctx.identities.append(addr == ctx.code_base + rel)
        return rel

    def load(self, st, addr, n: int, align: int, ip: int) -> z.BitVecRef:
        ctx = self.ctx
        if align > 1:
            ctx.emit(f"align@{ip:#x}", self.hyps + st.pc, addr & bv(align - 1) == bv(0))
        rel = self._rom_offset(st, addr, ip)
        if rel is not None:
            size = len(ctx.prog.code)
            ctx.emit(f"rom-bounds@{ip:#x}", self.hyps + st.pc,
                     conj(z.ULE(bv(ctx.table_off), rel), z.ULE(rel, bv(size - n))))
            if z.is_bv_value(rel):
                at = rel.as_long()
            elif rel.get_id() in self.pins:
                at = self.pins[rel.get_id()]       # the path condition says rel == at
            else:
                raise NeedSplit(rel, ctx.values_of(self.hyps + st.pc, rel))
            require(ctx.table_off <= at <= size - n, f"table read outside the table at {ip:#x}")
            return bv(int.from_bytes(ctx.prog.code[at:at + n], "little"), n * 8)
        off = addr - (ctx.dst0 - ctx.dist0)
        ctx.emit(f"read@{ip:#x}", self.hyps + st.pc, conj(
            z.ULE(bv(n), ctx.len0), z.ULE(off, ctx.len0 - bv(n)),
            z.ULE(off + bv(n), ctx.dist0 + self.frontier)))
        return self.read(addr, n, self.hyps + st.pc)

    def store(self, st, addr, n: int, value, align: int, ip: int) -> None:
        ctx = self.ctx
        require(_mentions(z.simplify(addr - ctx.code_base), ctx.code_base),
                f"store into the kernel image at {ip:#x}")
        if align > 1:
            ctx.emit(f"align@{ip:#x}", self.hyps + st.pc, addr & bv(align - 1) == bv(0))
        rel = addr - ctx.dst0
        ctx.emit(f"write@{ip:#x}", self.hyps + st.pc,
                 conj(z.ULE(bv(n), ctx.len0), z.ULE(rel, ctx.len0 - bv(n))))
        self.writes.append((ctx.normal(addr), n, value))
        end = rel + bv(n)
        self.frontier = z.If(conj(z.ULE(rel, self.frontier), z.UGT(end, self.frontier)),
                             end, self.frontier)


class Context:
    """One kernel under one assumption about `dist`: symbolic and far, or a constant."""

    def __init__(self, kernel: CodecKernel, prog: Program, dist: Optional[int], name: str):
        self.kernel, self.prog, self.name = kernel, prog, name
        self.table_off = kernel.text_end
        self.width = int(kernel.metadata["vector_bytes"])
        self.concrete = dist
        self.counter = 0
        self.dst0 = z.BitVec("dst", 64)
        self.len0 = z.BitVec("len", 64)
        self.code_base = z.BitVec("code_base", 64)
        self.mem0 = z.Array("M0", z.BitVecSort(64), z.BitVecSort(8))
        self.init_gpr = [z.BitVec(f"init_{n}", 64) for n in X.GPR_NAMES]
        if dist is None:
            self.dist0 = z.BitVec("dist", 64)
            self.assume = [z.UGE(self.dist0, bv(self.width))]
            self.depth = 1
        else:
            self.dist0 = bv(dist)
            self.assume = []
            self.depth = 32 // max(dist, 1) + 2
        # The caller's contract: dist + len does not wrap.
        self.assume += [z.ULE(self.len0, ~self.dist0)]
        self.vcs: List[Tuple[str, z.BoolRef]] = []
        self.identities: List[z.BoolRef] = []     # rewriter folds, to be confirmed
        self._oracles: Dict[tuple, z.Solver] = {}
        self.lemmas = 0
        self.path = "entry"
        self.cuts = self._cut_points()
        prog.require_cut(self.cuts)

    # -- naming ------------------------------------------------------------
    def fresh(self, name: str, bits: Optional[int]):
        self.counter += 1
        label = f"{name}.{self.counter}"     # never "a!N": that is Z3's own let syntax
        return z.Bool(label) if bits is None else z.BitVec(label, bits)

    def emit(self, what: str, hyps: Sequence[z.BoolRef], goal) -> None:
        self.vcs.append((f"{self.name}/{self.path}/{what}.{len(self.vcs)}",
                         conj(*hyps, z.Not(goal))))

    def values_of(self, facts: Sequence[z.BoolRef], term: z.BitVecRef) -> List[int]:
        """Candidate values of `term` under `facts`.  The caller proves they are all."""
        solver = z.Solver()
        solver.set(timeout=5000)
        solver.add(*self.assume, *facts)
        found: List[int] = []
        while solver.check() == z.sat:
            value = solver.model().eval(term, model_completion=True).as_long()
            found.append(value)
            require(len(found) <= 64, "table offset has too many values")
            solver.add(term != bv(value))
        return sorted(found)

    def refuted(self, facts: Sequence[z.BoolRef], claim: z.BoolRef) -> bool:
        """True when `facts` exclude `claim`; then that is recorded as an obligation."""
        key = tuple(f.get_id() for f in facts)
        if key not in self._oracles:
            solver = z.Solver()
            solver.set(timeout=3000)
            solver.add(*self.assume, *facts)
            self._oracles = {key: solver}        # keep one: facts change path by path
        solver = self._oracles[key]
        solver.push()
        solver.add(claim)
        answer = solver.check()
        solver.pop()
        if answer != z.unsat:
            return False
        self.lemmas += 1
        self.emit(f"disjoint.{self.lemmas}", list(facts), z.Not(claim))
        return True

    def normal(self, term: z.BitVecRef) -> z.BitVecRef:
        """A canonical form for an address, so that equal sums print alike.

        Z3's rewriter proposes it; the equality goes to both solvers.
        """
        folded = z.simplify(term, bv_sort_ac=True)
        if not z.eq(folded, term):
            self.identities.append(term == folded)
        return folded

    # -- invariants --------------------------------------------------------
    def _cut_points(self) -> Dict[int, Callable[[z.BitVecRef], Inv]]:
        labels = self.kernel.label_offsets
        cuts: Dict[int, Callable] = {labels[".Lsmall"]: self._inv_small,
                                     labels[".Lfloop"]: self._inv_far}
        # The period loops are cut at the compare that follows `store ; add`.
        cuts[self.prog.after(labels[".Lloop16"], 2)] = lambda cur: self._inv_near(cur, 16)
        if ".Lloop32" in labels:
            cuts[self.prog.after(labels[".Lloop32"], 2)] = lambda cur: self._inv_near(cur, 32)
        return cuts

    def _inv_small(self, cur) -> Inv:
        d, n, p = self.dist0, self.len0, self.dst0
        return Inv(where=lambda st: st.gpr[RDI] - p,
                   binds={RDI: p + cur, RAX: p + cur - d, RDX: n - cur},
                   facts=[z.ULT(cur, n), z.UGE(d, bv(1))],
                   bound=cur, dirty=False, measure=n - cur)

    def _inv_far(self, cur) -> Inv:
        d, n, p, w = self.dist0, self.len0, self.dst0, bv(self.width)
        return Inv(where=lambda st: st.gpr[RCX],
                   binds={RCX: cur, RDI: p, RAX: p - d, R10: n - w},
                   facts=[z.UGE(n, w), z.UGE(d, w), z.ULE(cur, n - w)],
                   bound=cur, dirty=self.width == 32, measure=n - cur)

    def _inv_near(self, cur, w: int) -> Inv:
        dist = self.concrete
        n, p = self.len0, self.dst0
        if dist is None or not 1 <= dist < w or (w == 16 and dist >= 16):
            return Inv(lambda st: st.gpr[R11], {}, [z.BoolVal(False)], bv(0), w == 32, bv(0))
        if w == 32:
            step = step_table(32)[dist] if dist < 16 else dist
            least = int(self.kernel.metadata["near32_min_len"]) if dist < 16 else 32
            binds = {R11: cur, RDI: p, RCX: bv(step), R10: n - bv(32)}
        else:
            step, least = step_table(16)[dist], 16
            binds = {R11: cur, RDI: p, RCX: bv(step), R10: n - bv(16), RDX: n,
                     RSI: bv(dist), R8: self.code_base + bv(self.table_off)}

        def pattern(st) -> List[z.BoolRef]:
            vec0 = st.vec[0]
            out = []
            for t in range(w):
                if t < dist:
                    out.append(byte_of(vec0, t) == st.env.read_byte(
                        p + st.gpr[R11] - bv(dist) + bv(t), st.env.hyps + st.pc))
                else:
                    out.append(byte_of(vec0, t) == byte_of(vec0, t - dist))
            return out

        return Inv(where=lambda st: st.gpr[R11], binds=binds,
                   facts=[z.UGE(n, bv(least)), z.UGE(cur, bv(step)),
                          z.ULE(cur - bv(step), n - bv(w))],
                   bound=cur - bv(step) + bv(w), dirty=w == 32, measure=n - cur,
                   pattern=pattern)

    # -- quantified facts, by instance -------------------------------------
    def periodic(self, read, bound, j) -> z.BoolRef:
        return z.Implies(z.ULT(j, bound),
                         read(self.dst0 + j) == read(self.dst0 + j - self.dist0))

    def frame(self, read, a, at_return: bool = False) -> z.BoolRef:
        outside = z.Not(z.ULT(a - self.dst0, self.len0))
        if at_return:
            outside = disj(outside, self.dist0 == bv(0))
        return z.Implies(outside, read(a) == z.Select(self.mem0, a))

    # -- paths -------------------------------------------------------------
    def run(self) -> List[Tuple[str, z.BoolRef]]:
        pending: List[Optional[int]] = [None]
        done: set = set()
        edges: set = set()
        while pending:
            start = pending.pop()
            if start in done:
                continue
            done.add(start)
            for end in self._paths_from(start):
                if end is not None:
                    if end != start:
                        edges.add((start, end))
                    pending.append(end)
        # Termination: each loop has a measure, and the cut-points themselves must
        # not form a cycle, or a path could go round without any measure falling.
        graph: Dict[object, set] = {}
        for a, b in edges:
            graph.setdefault(a, set()).add(b)
        colour: Dict[object, int] = {}

        def visit(node) -> None:
            colour[node] = 1
            for nxt in graph.get(node, ()):
                require(colour.get(nxt) != 1, "cut-points form a cycle without a measure")
                if nxt not in colour:
                    visit(nxt)
            colour[node] = 2

        for node in list(graph):
            if node not in colour:
                visit(node)
        out = [(name, conj(*self.assume, bad)) for name, bad in self.vcs]
        if self.identities:
            out.append((f"{self.name}/identities", z.Not(conj(*self.identities))))
        return out

    def _start_state(self, start: Optional[int]):
        tag = "entry" if start is None else f"cut{start:x}"
        jq = aq = lambda term: []          # nothing is known beyond M0 at the entry
        gpr = [z.BitVec(f"{tag}_{n}", 64) for n in X.GPR_NAMES]
        vec = [z.BitVec(f"{tag}_ymm{i}", 256) for i in range(16)]
        flags = {f: z.Bool(f"{tag}_{f}") for f in X.FLAGS}
        if start is None:
            gpr = list(self.init_gpr)
            gpr[RDI], gpr[RSI], gpr[RDX] = self.dst0, self.dist0, self.len0
            env = ArrayEnv(self, self.mem0, [], bv(0), [])
            return X.State(gpr, vec, flags, env), None, jq, aq, None
        cur = z.BitVec(f"{tag}_cur", 64)
        inv = self.cuts[start](cur)
        for reg, term in inv.binds.items():
            gpr[reg] = term
        for reg in X.CALLEE_SAVED:
            gpr[reg] = self.init_gpr[reg]
        mem = z.Array(f"{tag}_M", z.BitVecSort(64), z.BitVecSort(8))
        hyps = list(inv.facts)
        env = ArrayEnv(self, mem, [], inv.bound, hyps)
        st = X.State(gpr, vec, flags, env, inv.dirty)
        hyps.extend(inv.pattern(st))
        read = lambda a: z.Select(mem, self.normal(a))
        # The invariant's two universal facts, available at any term on request.
        jq = lambda j: [self.periodic(read, inv.bound, j - bv(m) * self.dist0)
                        for m in range(self.depth + 1)]
        aq = lambda a: [self.frame(read, a)]
        return st, inv, jq, aq, cur

    def _paths_from(self, start: Optional[int]) -> List[Optional[int]]:
        st, inv0, jq, aq, _ = self._start_state(start)
        origin = "entry" if start is None else f"{start:#x}"
        self.path = origin
        ends: List[Optional[int]] = []
        work = [(0 if start is None else start, st, 0)]
        count = 0
        while work:
            ip, st, steps = work.pop()
            while True:
                if steps and ip in self.cuts:
                    count += 1
                    self.path = f"{origin}->{ip:#x}#{count}"
                    self._arrive(ip, st, start, inv0, jq, aq)
                    ends.append(ip)
                    break
                require(steps < 256, "path does not reach a cut-point")
                self.path = origin
                before = st.fork()
                try:
                    outs = X.execute(st, self.prog.ins[ip])
                except NeedSplit as split:
                    self.emit(f"split@{ip:#x}", before.env.hyps + before.pc,
                              disj(*[split.term == bv(v) for v in split.values]))
                    for value in split.values:
                        branch = before.fork()
                        branch.pc.append(split.term == bv(value))
                        branch.env.pins[split.term.get_id()] = value
                        work.append((ip, branch, steps))
                    break
                steps += 1
                if len(outs) == 1:
                    ip = outs[0][1]
                else:
                    live = []
                    for cond, target in outs:
                        branch = st.fork()
                        branch.pc.append(cond)
                        if self._infeasible(branch):
                            self.emit(f"infeasible@{ip:#x}->{target:#x}",
                                      branch.env.hyps + branch.pc, z.BoolVal(False))
                        else:
                            live.append((target, branch))
                    for target, branch in live[1:]:
                        work.append((target, branch, steps))
                    if not live:
                        break
                    ip, st = live[0]
                if ip == "ret":
                    count += 1
                    self.path = f"{origin}->ret#{count}"
                    self._return(st, jq, aq)
                    ends.append(None)
                    break
        self.path = origin
        return [e for e in ends if e is not None]

    def _infeasible(self, st) -> bool:
        """An oracle only: the caller turns a `True` into an obligation for both solvers."""
        solver = z.Solver()
        solver.set(timeout=5000)
        solver.add(*self.assume, *st.env.hyps, *st.pc)
        return solver.check() == z.unsat

    def _preserved(self, st) -> z.BoolRef:
        return conj(*[st.gpr[r] == self.init_gpr[r] for r in X.CALLEE_SAVED])

    def _arrive(self, cut: int, st, start, inv0, jq, aq) -> None:
        hyps = st.env.hyps + st.pc
        cur = self.cuts[cut](bv(0)).where(st)
        inv = self.cuts[cut](cur)
        require(inv.dirty or not st.dirty, "ymm state dirtier than the invariant allows")
        self.emit("invariant", hyps, conj(
            *[st.gpr[reg] == term for reg, term in inv.binds.items()],
            *inv.facts, *inv.pattern(st), self._preserved(st),
            z.ULE(inv.bound, st.env.frontier)))
        self._for_all_bytes("periodic", st, hyps, inv.bound, jq)
        self._for_all_addresses("frame", st, hyps, aq, False)
        if start == cut:
            self.emit("measure", hyps, z.ULT(inv.measure, inv0.measure))

    def _return(self, st, jq, aq) -> None:
        hyps = st.env.hyps + st.pc
        require(not st.dirty, "a ymm register is dirty at ret: missing vzeroupper")
        self.emit("preserved", hyps, self._preserved(st))
        self._for_all_bytes("result", st, hyps, self.len0, jq)
        self._for_all_addresses("frame", st, hyps, aq, True)

    # A statement about every byte is proved by cases on this path's store log:
    # the byte is byte k of some store, for each concrete k, or it is in no store.
    # In a "byte k" case the index is substituted, so the reads resolve by
    # position; that the cases are exhaustive is `x < n  =>  x in {0..n-1}`.
    def _for_all_bytes(self, what: str, st, hyps, bound, known) -> None:
        env = st.env
        j = self.fresh("j", 64)
        writes = env.writes
        for w in range(len(writes) - 1, -1, -1):
            start, n, _ = writes[w]
            for k in range(n):
                # Byte k of store w, and of no later store.
                at = start - self.dst0 + bv(k)
                addr = self.normal(self.dst0 + at)
                facts = hyps + known(at) + [z.Not(z.ULT(addr - s2, bv(n2)))
                                             for s2, n2, _ in writes[w + 1:]]
                self.emit(f"{what}:store{w}+{k}", facts, self.periodic(
                    lambda a: env.read_byte(a, facts), bound, at))
        addr = self.normal(self.dst0 + j)
        facts = hyps + known(j) + [z.Not(z.ULT(addr - s2, bv(n2))) for s2, n2, _ in writes]
        self.emit(f"{what}:untouched", facts,
                  self.periodic(lambda a: env.read_byte(a, facts), bound, j))

    def _for_all_addresses(self, what: str, st, hyps, known, at_return: bool) -> None:
        env = st.env
        a = self.fresh("a", 64)
        outside = z.Not(z.ULT(a - self.dst0, self.len0))
        if at_return:
            outside = disj(outside, self.dist0 == bv(0))
        untouched = []
        for w, (start, n, _) in enumerate(env.writes):
            inside = z.ULT(a - start, bv(n))
            # A stored byte is never outside the destination.
            self.emit(f"{what}:store{w}", hyps + [inside, outside], z.BoolVal(False))
            untouched.append(z.Not(inside))
        facts = hyps + known(a) + untouched
        self.emit(f"{what}:untouched", facts,
                  self.frame(lambda x: env.read_byte(x, facts), a, at_return))


def inductive_queries(kernel: CodecKernel, prog: Program) -> List[Tuple[str, z.BoolRef]]:
    """Every proof obligation of the inductive argument, over all cases of `dist`."""
    width = int(kernel.metadata["vector_bytes"])
    dist = z.BitVec("dist", 64)
    cases = [(None, "far")] + [(d, f"d{d}") for d in range(width)]
    # The cases are exhaustive.
    out = [("cases", conj(z.ULT(dist, bv(width)),
                           *[dist != bv(d) for d in range(width)]))]
    for value, name in cases:
        out.extend(Context(kernel, prog, value, name).run())
    return out


# ---------------------------------------------------------------------------
# Both solvers, in a child process
# ---------------------------------------------------------------------------

_WORKER = r"""
import json, resource, sys
resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
resource.setrlimit(resource.RLIMIT_AS, (@AS@, @AS@))
import bitwuzla as bz
import z3 as z
budget, stop = int(sys.argv[1]), sys.argv[2] == "1"
out = []
for name, query in json.load(sys.stdin):
    solver = z.Solver()
    solver.set(timeout=budget)
    solver.from_string(query)
    third = str(solver.check())
    options = bz.Options()
    options.set(bz.Option.TIME_LIMIT_PER, budget)
    parser = bz.Parser(bz.TermManager(), options, "smt2")
    parser.parse(query, True, False)
    first = str(parser.bitwuzla().check_sat())
    out.append([name, first, third])
    if stop and (first, third) != ("unsat", "unsat"):
        break
json.dump(out, sys.stdout)
""".replace("@AS@", str(12 << 30))


def smt2(bad: z.BoolRef) -> str:
    solver = z.Solver()
    solver.add(bad)
    text = solver.sexpr()
    arrays = "(Array " in text
    functions = re.search(r"\(declare-fun \S+ \(\(", text) is not None
    logic = {(False, False): "QF_BV", (True, False): "QF_ABV",
             (False, True): "QF_UFBV", (True, True): "QF_AUFBV"}[arrays, functions]
    return f"(set-logic {logic})\n{text}"


def _run_worker(batch: List[Tuple[str, str]], budget_ms: int, stop: bool) -> List[List[str]]:
    cmd = [sys.executable, "-B", "-c", _WORKER, str(budget_ms), "1" if stop else "0"]
    payload = json.dumps(batch).encode()
    for attempt in (0, 1):
        run = subprocess.run(cmd, input=payload, capture_output=True)
        if run.returncode == 0:
            return json.loads(run.stdout)
        # A crashed solver has no verdict.  One retry; then the proof fails.
        if run.returncode != -signal.SIGSEGV or attempt:
            raise Reject(f"solver worker exited {run.returncode}: "
                         + run.stderr.decode(errors="replace")[-400:])
    raise Reject("solver worker crashed twice")


def decide(queries: Sequence[Tuple[str, z.BoolRef]], *, jobs: Optional[int] = None,
           budget_ms: int = 120000, stop_early: bool = True) -> Dict[str, object]:
    """Both solvers must answer `unsat` to every query.  Anything else is a failure."""
    texts = [(name, bad if isinstance(bad, str) else smt2(bad)) for name, bad in queries]
    require(len({name for name, _ in texts}) == len(texts), "duplicate query names")
    jobs = jobs or min(16, max(1, (os.cpu_count() or 2) // 2))
    size = max(1, min(64, -(-len(texts) // jobs)))
    batches = [texts[i:i + size] for i in range(0, len(texts), size)]
    answers: Dict[str, Tuple[str, str]] = {}
    with concurrent.futures.ThreadPoolExecutor(jobs) as pool:
        for rows in pool.map(lambda b: _run_worker(b, budget_ms, stop_early), batches):
            for name, first, third in rows:
                answers[name] = (first, third)
    failed = {n: a for n, a in answers.items() if a != ("unsat", "unsat")}
    missing = [n for n, _ in texts if n not in answers]
    digest = hashlib.sha256()
    for name, text in texts:
        digest.update(name.encode() + b"\0" + text.encode() + b"\0")
    return dict(queries=len(texts), failed=failed, missing=missing,
                proved=not failed and not missing, transcript_sha256=digest.hexdigest())


# ---------------------------------------------------------------------------
# Public entry points
# ---------------------------------------------------------------------------

# Every dispatch class, every loop entered zero, one and several times.
BOUNDED_DISTS = tuple(range(0, 41)) + (47, 48, 63, 64, 65, 100, 255, 256, 1000)
BOUNDED_LENS = tuple(range(0, 101)) + (127, 128, 129, 191, 192, 193, 255, 256, 257)
# The second, differently aligned base repeats the grid the task statement names.
SECOND_DISTS = tuple(range(1, 34))
SECOND_LENS = (0, 1, 7, 15, 16, 17, 31, 32, 33, 64, 65)


@dataclass(frozen=True)
class DualSmtResult:
    verified: bool
    bitwuzla_status: str
    z3_status: str
    method: str
    queries: int
    detail: Dict[str, object] = field(default_factory=dict)


def bounded_queries(prog: Program, table_off: int,
                    dists: Sequence[int] = BOUNDED_DISTS,
                    lens: Sequence[int] = BOUNDED_LENS) -> List[Tuple[str, z.BoolRef]]:
    out = []
    for dist in dists:
        claims: List[z.BoolRef] = []
        for length in lens:
            claims += bounded_claims(prog, table_off, dist, length, SOURCE_BASES[0],
                                     f"a{dist}_{length}")
            if dist in SECOND_DISTS and length in SECOND_LENS:
                claims += bounded_claims(prog, table_off, dist, length, SOURCE_BASES[1],
                                         f"b{dist}_{length}")
        out.append((f"bounded/dist{dist}", z.Not(conj(*claims))))
    return out


def _task(task) -> List[Tuple[str, str]]:
    """One unit of proof construction, run in a pool process: its queries as text."""
    kind, kernel, arg, lens = task
    prog = Program(kernel.code_bytes, kernel.text_end)
    if kind == "bounded":
        queries = bounded_queries(prog, kernel.text_end, (arg,), lens)
    elif kind == "cases":
        width = int(kernel.metadata["vector_bytes"])
        dist = z.BitVec("dist", 64)
        queries = [("cases", conj(z.ULT(dist, bv(width)),
                                  *[dist != bv(d) for d in range(width)]))]
    else:
        queries = Context(kernel, prog, arg, "far" if arg is None else f"d{arg}").run()
    return [(name, smt2(bad)) for name, bad in queries]


def build_queries(tasks: Sequence[tuple], jobs: int) -> List[Tuple[str, str]]:
    """All tasks, in processes.  A task that takes its process down is run once more."""
    done: Dict[int, List[Tuple[str, str]]] = {}
    for attempt in (0, 1):
        todo = [i for i in range(len(tasks)) if i not in done]
        if not todo:
            break
        try:
            with concurrent.futures.ProcessPoolExecutor(jobs) as pool:
                futures = {pool.submit(_task, tasks[i]): i for i in todo}
                for future in concurrent.futures.as_completed(futures):
                    done[futures[future]] = future.result()
        except concurrent.futures.process.BrokenProcessPool:
            if attempt:
                raise Reject("a proof construction process died twice")
    return [query for i in range(len(tasks)) for query in done[i]]


def verify_lz77_kernel(kernel: CodecKernel, *, code: Optional[bytes] = None,
                       bounded: bool = True, inductive: bool = True,
                       jobs: Optional[int] = None,
                       dists: Sequence[int] = BOUNDED_DISTS,
                       lens: Sequence[int] = BOUNDED_LENS) -> DualSmtResult:
    """Verify `code` (default: the kernel's own bytes) with the kernel's layout.

    Raises `Reject` when the code is outside the model or violates the access
    discipline on a concrete run.  Returns `verified=False` when a solver does not
    answer `unsat`.
    """
    code = kernel.code_bytes if code is None else code
    # Labels and the table offset come from the reference kernel and only place
    # the cut-points.  The table that is read is the one in `code`.
    require(len(code) == len(kernel.code_bytes), "layout differs from the reference kernel")
    prog = Program(code, kernel.text_end)
    checked = CodecKernel(**{**kernel.__dict__, "code_bytes": code,
                             "code_sha256": hashlib.sha256(code).hexdigest()})
    jobs = jobs or min(16, max(1, (os.cpu_count() or 2) // 2))
    tasks: List[tuple] = []
    if bounded:
        tasks += [("bounded", checked, dist, tuple(lens)) for dist in dists]
    if inductive:
        width = int(kernel.metadata["vector_bytes"])
        tasks += [("cases", checked, None, ())]
        tasks += [("inductive", checked, d, ()) for d in [None] + list(range(width))]
    outcome = decide(build_queries(tasks, jobs), jobs=jobs)
    proved = bool(outcome["proved"])
    worst = lambda i: "unsat" if proved else next(
        (a[i] for a in outcome["failed"].values() if a[i] != "unsat"), "unknown")
    return DualSmtResult(
        verified=proved, bitwuzla_status=worst(0), z3_status=worst(1),
        method="+".join(m for m, on in (("bounded", bounded), ("inductive", inductive)) if on),
        queries=int(outcome["queries"]),
        detail=dict(failed=dict(list(outcome["failed"].items())[:8]),
                    missing=outcome["missing"][:8],
                    transcript_sha256=outcome["transcript_sha256"],
                    code_sha256=checked.code_sha256,
                    instructions=len(prog.reachable)))

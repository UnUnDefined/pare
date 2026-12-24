"""Proofs about whole kernels: bounded runs, and induction over loops for every length.

One executor (`x86sem.py`) serves both.  `Obligations.explore` follows every path from
an address to `ret` or to a cut-point; whatever the argument relies on becomes a named
query that Bitwuzla and Z3 must both answer `unsat`.  Z3's rewriter is used here to find
constant addresses and branch directions and is never trusted for them: each folded
value is itself a query.

INDUCTIVE.  Lengths and addresses are symbols.  Each loop has a cut-point with an
invariant, and the obligations are the usual ones: every path from the entry or a
cut-point to the next cut-point or to `ret` keeps the access discipline, re-establishes
the invariant and decreases a measure.  Invariants are hints, whether written down by a
caller or guessed here (`Stream` carries over whatever register still holds an
expression of the arguments): a wrong one cannot be established.

    Bounded        a whole run at concrete sizes, for kernels without an induction
    Induction      the cut-point driver; `pare_x86_codec_opt` builds LZ77 on it directly
    Stream         loops that walk memory regions front to back in step with a counter
    LimbProof      multi-limb add, subtract and multiply-accumulate, for all lengths
    CrcProof       CRC kernels that fold with carry-less multiplication, for all lengths
    affine_zero    bit-vector identities over GF(2), one input bit at a time

What this does not cover: the semantics in `x86sem.py` are written by hand; the
caller's contract (regions do not overlap unless said so, a slice has at most
2^63 - 1 bytes, tables are 32-byte aligned) is assumed; the induction itself, "these
queries together mean the theorem", is Python and prose.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple, Union

import iced_x86 as iced
import z3 as z

from . import x86sem as X
from .solver import (Node, Query, Reject, Symbols, bv, conj, Printer, disj, extract, from_bytes,
                     is_constant, require, subterms)

_FC = iced.FlowControl


# ---------------------------------------------------------------------------
# Decoding and control flow
# ---------------------------------------------------------------------------


class Program:
    """The instructions of a kernel that control can reach, as iced-x86 decodes them.

    With `text_end` the instructions must also tile the text, and what is not reachable
    must be padding.
    """

    def __init__(self, code: bytes, text_end: Optional[int] = None):
        self.code, self.text_end = code, len(code) if text_end is None else text_end
        require(0 < self.text_end <= len(code), "text bound")
        self.ins: Dict[int, iced.Instruction] = {}
        self.reachable = set()
        if text_end is not None:
            end = 0
            for ins in iced.Decoder(64, code[:text_end], ip=0):
                require(not ins.is_invalid, f"undecodable bytes at {ins.ip:#x}")
                self.ins[ins.ip] = ins
                end = ins.next_ip
            require(end == text_end, "instructions do not tile the text")
        work = [0]
        while work:
            ip = work.pop()
            if ip in self.reachable:
                continue
            if text_end is None and 0 <= ip < len(code):
                self.ins[ip] = iced.Decoder(64, code[ip:ip + 15], ip=ip).decode()
            require(ip in self.ins, f"control reaches {ip:#x}, which is not an instruction")
            ins = self.ins[ip]
            require(X.modelled(ins),
                    f"unmodelled instruction {X.MNEMONIC.get(ins.mnemonic)} at {ip:#x}")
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

    def latch(self, head: int) -> Tuple[iced.Instruction, iced.Instruction]:
        """(the instruction before the backward branch to `head`, that branch)."""
        found = [i for ip, i in self.ins.items() if ip in self.reachable and i.is_jcc_short_or_near
                 and i.near_branch_target == head and i.ip >= head]
        require(len(found) == 1, f"no single backward branch to {head:#x}")
        before = [i for i in self.ins.values() if i.next_ip == found[0].ip]
        require(len(before) == 1, "loop latch")
        return before[0], found[0]

    def require_cut(self, cuts: Iterable[int]) -> None:
        """Every cycle of the control-flow graph must pass through a cut-point."""
        cuts = set(cuts)
        edges = [(ip, t) for ip in self.reachable for t in self.successors(self.ins[ip])
                 if t not in cuts]
        require_acyclic(edges, "a cycle has no cut-point")


def require_acyclic(edges: Iterable[Tuple[object, object]], why: str) -> None:
    graph: Dict[object, List[object]] = {}
    for a, b in edges:
        graph.setdefault(a, []).append(b)
    state: Dict[object, int] = {}
    for root in graph:
        if state.get(root):
            continue
        state[root] = 1
        stack = [(root, iter(graph[root]))]
        while stack:
            node, it = stack[-1]
            for nxt in it:
                require(state.get(nxt) != 1, why)
                if not state.get(nxt):
                    state[nxt] = 1
                    stack.append((nxt, iter(graph.get(nxt, ()))))
                    break
            else:
                state[node] = 2
                stack.pop()


# ---------------------------------------------------------------------------
# Obligations and path exploration
# ---------------------------------------------------------------------------


class NeedSplit(Exception):
    """A value must be a constant and is not: split the path on its possible values."""

    def __init__(self, term: z.BitVecRef, values: List[int]):
        super().__init__("a table offset is symbolic")
        self.term, self.values = term, values


class Obligations:
    """The queries of one argument, under the assumptions `assume`."""

    max_steps = 256
    oracle = True             # ask Z3 whether a branch is possible; a "no" becomes a query
    splits = False            # memory may raise NeedSplit
    opaque_products = False   # a product is any value a product can have, equal for equal factors

    def __init__(self, prog: Program, name: str, assume: Sequence[z.BoolRef] = ()):
        self.prog, self.name, self.assume = prog, name, list(assume)
        self.vcs: List[Tuple[str, Query]] = []
        self.identities: List[z.BoolRef] = []     # rewriter folds, to be confirmed
        self.symbols = Symbols()
        self.affine: Dict[int, z.BitVecRef] = {}  # identities already owed
        self.path = "entry"
        self.counter = 0
        self.products: Dict[Tuple[int, int], Tuple[z.BitVecRef, tuple]] = {}

    def fresh(self, name: str, bits: Optional[int]):
        self.counter += 1
        label = f"{name}.{self.counter}"     # never "a!N": that is Z3's own let syntax
        return z.Bool(label) if bits is None else z.BitVec(label, bits)

    def emit(self, what: str, hyps: Sequence[z.BoolRef], goal) -> None:
        """`goal` holds under `hyps` and the global assumptions."""
        self.owe(what, conj(*hyps, z.Not(goal)))

    def owe(self, what: str, bad: Query) -> None:
        self.vcs.append((f"{self.name}/{self.path}/{what}.{len(self.vcs)}", bad))

    def queries(self) -> List[Tuple[str, z.BoolRef]]:
        """Every obligation, once: paths often owe the same claim (the same term)."""
        unique = {bad if isinstance(bad, str) else bad.get_id(): (name, bad)
                  for name, bad in reversed(self.vcs)}
        out = [(name, bad if isinstance(bad, str) else conj(*self.assume, bad))
               for name, bad in reversed(unique.values())]
        if self.identities:
            out.append((f"{self.name}/identities", z.Not(conj(*self.identities))))
        return out

    def fold(self, value):
        """A term without symbols becomes a constant."""
        if is_constant(value) or self.symbols(value):
            return value
        folded = z.simplify(value)
        require(is_constant(folded), "a closed term does not fold")
        self.identities.append(value == folded)
        return folded

    def constant(self, value: z.BitVecRef) -> Optional[int]:
        """`value` when the rewriter can see that it is a constant, as a signed integer."""
        folded = z.simplify(value)
        if not z.is_bv_value(folded):
            return None
        if not z.eq(folded, value):
            self.identities.append(value == folded)
        return folded.as_signed_long()

    def normal(self, term: z.BitVecRef) -> z.BitVecRef:
        """A canonical form for an address, so that equal sums print alike."""
        folded = z.simplify(term, bv_sort_ac=True)
        if not z.eq(folded, term):
            self.identities.append(term == folded)
        return folded

    def multiply(self, a: z.BitVecRef, b: z.BitVecRef) -> z.BitVecRef:
        if not self.opaque_products:
            return z.ZeroExt(a.size(), a) * z.ZeroExt(b.size(), b)
        key = tuple(sorted((a.get_id(), b.get_id())))
        if key not in self.products:
            p = z.BitVec(f"product{len(self.products)}", 2 * a.size())
            self.products[key] = p, (a, b)            # keeps the factors, and so their ids, alive
            self.assume.append(z.ULE(p, bv(((1 << a.size()) - 1) ** 2, 2 * a.size())))
        return self.products[key][0]

    def _infeasible(self, st: X.State) -> bool:
        """An oracle only: the caller turns a `True` into an obligation for both solvers."""
        solver = z.Solver()
        solver.set(timeout=5000)
        solver.add(*self.assume, *st.env.hyps, *st.pc)
        return solver.check() == z.unsat

    def explore(self, ip: int, st: X.State, cuts: Iterable[int] = ()) -> Iterator[Tuple[object, X.State]]:
        """(end, state) for every path from `ip` to `ret` or to one of `cuts`."""
        work = [(ip, st, 0)]
        while work:
            ip, st, steps = work.pop()
            while ip != "ret" and not (steps and ip in cuts):
                require(steps < self.max_steps, "path does not reach a cut-point")
                before = st.fork() if self.splits else None
                try:
                    outs = X.execute(st, self.prog.ins[ip])
                except NeedSplit as split:
                    self.emit(f"split@{ip:#x}", before.env.hyps + before.pc,
                              disj(*[split.term == bv(v) for v in split.values]))
                    for value in split.values:
                        branch = before.fork()
                        branch.pc.append(split.term == bv(value))
                        branch.env.pin(split.term, value)
                        work.append((ip, branch, steps))
                    break
                steps += 1
                known = [target for cond, target in outs if cond is None or z.is_true(cond)]
                if known or all(z.is_false(cond) for cond, _ in outs):
                    require(len(known) == 1, "branch conditions are not complementary")
                    ip = known[0]
                    continue
                live = []
                for cond, target in outs:
                    branch = st.fork()
                    branch.pc.append(cond)
                    if self.oracle and self._infeasible(branch):
                        self.emit(f"infeasible@{ip:#x}->{target:#x}",
                                  branch.env.hyps + branch.pc, z.BoolVal(False))
                    else:
                        live.append((target, branch))
                work += [(target, branch, steps) for target, branch in live[1:]]
                if not live:
                    break
                ip, st = live[0]
            else:
                yield ip, st


# ---------------------------------------------------------------------------
# Memory as named regions
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Region:
    """`size` bytes at `base` that no other region overlaps.

    `word` is the width in bytes of the symbols its unknown contents are made of.
    `reads` and `writes`, when given, are the only intervals of offsets that may be
    accessed; `unset` says which offsets hold nothing until they are written.
    A `moving` region is addressed relative to the environment's cursor.
    """

    name: str
    base: z.BitVecRef
    size: Union[int, z.BitVecRef]
    word: int = 1
    writable: bool = False
    align: int = 1
    data: Optional[bytes] = None
    reads: Optional[Tuple[Tuple[int, int], ...]] = None
    writes: Optional[Tuple[Tuple[int, int], ...]] = None
    unset: Optional[Callable[[int], bool]] = None
    moving: bool = False


CODE_ALIGN = 32
STACK_BYTES = 256


def code_region(code: bytes, base: z.BitVecRef, align: int = CODE_ALIGN) -> Region:
    return Region("code", base, len(code), align=align, data=code)


def stack_region(rsp: z.BitVecRef) -> Region:
    """The bytes below the entry stack pointer, readable once pushed."""
    return Region("stack", rsp - bv(STACK_BYTES), STACK_BYTES, writable=True, unset=lambda d: True)


class RegionEnv(X.Env):
    """Byte-exact memory.  An address must resolve to a region plus a constant.

    The one exception is a table lookup: constant data at a constant plus a small index.
    """

    def __init__(self, ctx: Obligations, regions: Sequence[Region],
                 cursor: Optional[z.BitVecRef] = None, hyps: Sequence[z.BoolRef] = (), tag: str = ""):
        self.ctx, self.regions, self.tag = ctx, {r.name: r for r in regions}, tag
        self.cursor = bv(0) if cursor is None else cursor
        self.hyps = list(hyps)
        self.written: Dict[Tuple[str, int], Tuple[z.BitVecRef, int]] = {}

    def fork(self) -> "RegionEnv":
        other = RegionEnv(self.ctx, (), self.cursor, self.hyps, self.tag)
        other.regions, other.written = self.regions, dict(self.written)
        return other

    def tidy(self, value):
        return self.ctx.fold(value)

    def fresh(self, name: str, bits: Optional[int] = None):
        return self.ctx.fresh(name, bits)

    def multiply(self, a, b):
        return self.ctx.multiply(a, b)

    def code_address(self, offset: int) -> z.BitVecRef:
        return self.ctx.fold(self.regions["code"].base + bv(offset))

    # -- addresses -----------------------------------------------------------
    def origin(self, r: Region) -> z.BitVecRef:
        return r.base + self.cursor if r.moving else r.base

    def place(self, addr: z.BitVecRef, n: int = 1) -> Optional[Tuple[Region, int]]:
        """The region of `addr` and the constant offset in it (from the cursor, if moving)."""
        nearest = None
        for r in self.regions.values():
            delta = self.ctx.constant(addr - self.origin(r)) if (
                z.is_bv_value(addr) == z.is_bv_value(r.base)) else None
            if delta is None:
                continue
            if not z.is_bv_value(addr) or 0 <= delta <= r.size - n:
                return r, delta
            if nearest is None or abs(delta) < abs(nearest[1]):
                nearest = r, delta
        return nearest

    def _check(self, st, r: Region, delta: int, n: int, align: int, ip: int, write: bool) -> None:
        kind = "WRITE" if write else "READ"
        require(not write or r.writable, f"WRITE to read-only {r.name} at {ip:#x}")
        if align > 1:
            aligned = ((r.base.as_long() + delta) % align == 0 if z.is_bv_value(r.base)
                       else not r.moving and r.align % align == 0 and delta % align == 0)
            require(aligned, f"aligned {n}-byte access at {ip:#x} to an unaligned address")
        if isinstance(r.size, int):
            allowed = (r.writes if write else r.reads) or ((0, r.size),)
            require(any(lo <= delta and delta + n <= hi for lo, hi in allowed),
                    f"OUT-OF-BOUNDS {kind} at {ip:#x}: {r.name}[{delta}..{delta + n}) of {r.size}")
        else:
            at = (self.cursor if r.moving else bv(0)) + bv(delta)
            self.ctx.emit(f"bounds {kind.lower()}@{ip:#x}", self.hyps + st.pc,
                          conj(z.ULE(bv(n), r.size), z.ULE(at, r.size - bv(n))))

    # -- contents ------------------------------------------------------------
    def initial(self, name: str, delta: int, n: int) -> z.BitVecRef:
        """What the region held on entry, or at the cut-point this run started from."""
        r = self.regions[name]
        if r.data is not None:
            return bv(int.from_bytes(r.data[delta:delta + n], "little"), 8 * n)
        return self._join([self._cell(r, delta + k, {}) for k in range(n)])

    def _cell(self, r: Region, delta: int, written: Mapping) -> Tuple[z.BitVecRef, int]:
        if (r.name, delta) in written:
            return written[r.name, delta]
        require(r.unset is None or not r.unset(delta),
                f"read of {r.name}[{delta}] before it is written")
        k = delta % r.word
        at = delta - k
        label = f"{self.tag}{r.name}_{at}" if at >= 0 else f"{self.tag}{r.name}_m{-at}"
        return z.BitVec(label, 8 * r.word), k

    @staticmethod
    def _join(cells: Sequence[Tuple[z.BitVecRef, int]]) -> z.BitVecRef:
        runs: List[List] = []
        for term, k in cells:
            if runs and z.eq(runs[-1][0], term) and runs[-1][2] == k:
                runs[-1][2] += 1
            else:
                runs.append([term, k, k + 1])
        return from_bytes([extract(8 * hi - 1, 8 * lo, term) for term, lo, hi in runs])

    def read(self, name: str, delta: int, n: int) -> z.BitVecRef:
        r = self.regions[name]
        return self._join([self._cell(r, delta + k, self.written) for k in range(n)])

    def load(self, st, addr, n, align, ip):
        found = self.place(addr, n)
        if found is None:
            return self._lookup(st, addr, n, align, ip)
        r, delta = found
        self._check(st, r, delta, n, align, ip, False)
        return self.initial(r.name, delta, n) if r.data is not None else self.read(r.name, delta, n)

    def store(self, st, addr, n, value, align, ip):
        found = self.place(addr, n)
        require(found is not None, f"address at {ip:#x} depends on data")
        r, delta = found
        self._check(st, r, delta, n, align, ip, True)
        for k in range(n):
            self.written[r.name, delta + k] = (value, k)

    def _lookup(self, st, addr, n: int, align: int, ip: int) -> z.BitVecRef:
        """Constant data at `base + c + index`, for an index of at most 9 significant bits."""
        why = f"address at {ip:#x} depends on data"
        require(align == 1, why)
        for r in self.regions.values():
            if r.data is None or r.reads:
                continue
            rel = z.simplify(addr - r.base)
            parts = rel.children() if rel.decl().kind() == z.Z3_OP_BADD else [rel]
            start = sum(p.as_long() for p in parts if z.is_bv_value(p)) & X.MASK64
            index = z.simplify(rel - bv(start))
            top = index.arg(0) if index.decl().kind() == z.Z3_OP_CONCAT else index
            bits = 64 - top.size()
            if not (z.is_bv_value(top) and 0 < bits <= 9):
                continue
            start = (start + (top.as_long() << bits)) & X.MASK64     # an aligned start is folded in
            if start + n > len(r.data):     # not even index 0 is inside, and the bound below would wrap around
                continue
            low = extract(bits - 1, 0, index)
            self.ctx.identities.append(addr == r.base + bv(start) + z.ZeroExt(64 - bits, low))
            if start + (1 << bits) - 1 + n > len(r.data):
                self.ctx.emit(f"bounds table@{ip:#x}", self.hyps + st.pc,
                              z.ULE(z.ZeroExt(64 - bits, low), bv(len(r.data) - n - start)))
            entries = [bv(int.from_bytes(r.data[start + j:start + j + n], "little"), 8 * n)
                       for j in range(1 << bits)]
            return X.mux(entries, low)
        raise Reject(why)


# ---------------------------------------------------------------------------
# Runs at concrete sizes
# ---------------------------------------------------------------------------


class Bounded(Obligations):
    """Every path of one call from the entry to `ret`, without cut-points."""

    max_steps = 4096
    oracle = False

    def __init__(self, prog: Program, name: str, args: Mapping[int, z.BitVecRef],
                 regions: Sequence[Region], assume: Sequence[z.BoolRef] = ()):
        super().__init__(prog, name, assume)
        self.start = X.State.symbolic("init_", RegionEnv(self, ()))
        self.entry = list(self.start.gpr)
        for reg, term in args.items():
            self.start.gpr[reg] = term
        self.start.env = RegionEnv(self, [
            code_region(prog.code, z.BitVec("code_base", 64)), *regions, stack_region(self.entry[X.RSP])])

    def paths(self) -> Iterator[X.State]:
        """The state at each `ret`, once the calling convention is checked there."""
        for count, (_, st) in enumerate(self.explore(0, self.start), 1):
            self.path = f"path{count}"
            require(not st.dirty, "a ymm register is dirty at ret: missing vzeroupper")
            self.claim("callee-saved", st, conj(*[st.gpr[r] == self.entry[r] for r in X.CALLEE_SAVED]))
            yield st

    def claim(self, what: str, st: X.State, goal: z.BoolRef) -> None:
        self.emit(what, st.env.hyps + st.pc, goal)


# ---------------------------------------------------------------------------
# The cut-point driver
# ---------------------------------------------------------------------------


class Induction(Obligations):
    """Every path between the entry, the cut-points and `ret`."""

    cuts: Mapping[int, object] = {}

    def begin(self, start: Optional[int]) -> Tuple[X.State, object]:
        """The state at the entry (None) or at a cut-point, and what `arrive` needs to know of it."""
        raise NotImplementedError

    def arrive(self, cut: int, st: X.State, memo, start: Optional[int]) -> None:
        raise NotImplementedError

    def finish(self, st: X.State, memo) -> None:
        raise NotImplementedError

    def run(self) -> List[Tuple[str, z.BoolRef]]:
        pending: List[Optional[int]] = [None]
        done, edges = set(), set()
        while pending:
            start = pending.pop()
            if start in done:
                continue
            done.add(start)
            origin = self.path = "entry" if start is None else f"{start:#x}"
            st, memo = self.begin(start)
            for count, (end, st) in enumerate(self.explore(start or 0, st, self.cuts), 1):
                if end == "ret":
                    self.path = f"{origin}->ret#{count}"
                    self.finish(st, memo)
                else:
                    self.path = f"{origin}->{end:#x}#{count}"
                    self.arrive(end, st, memo, start)
                    pending.append(end)
                    if end != start:
                        edges.add((start, end))
                self.path = origin
        # Termination: each loop has a measure, and the cut-points themselves must
        # not form a cycle, or a path could go round without any measure falling.
        require_acyclic(edges, "cut-points form a cycle without a measure")
        return self.queries()


# ---------------------------------------------------------------------------
# Loops that walk memory front to back
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Cut:
    """A loop invariant as a function of `i`, the number of units consumed so far."""

    binds: Callable[[z.BitVecRef], Dict[int, z.BitVecRef]]      # register == term
    facts: Callable[[z.BitVecRef], List[z.BoolRef]]
    flags: Mapping[str, bool]


@dataclass
class Start:
    """Where a path of a `Stream` began."""

    i: z.BitVecRef
    env: RegionEnv
    data: object


class Stream(Induction):
    """Moving regions consumed in units of `unit` bytes, `length` units in all.

    Between two cut-points a path consumes a constant number of units.  It may read
    only from the current position on and may write only what it consumes, so what is
    already written stays final and what lies ahead is still as on entry.  The subclass
    says what the consumed window must contain (`relate`) and what is returned
    (`result`); its data invariant is a function of the machine state at the cut-point.

    Registers, vector registers and pushed words that hold an expression of the
    entry state alone when a cut-point is reached, and the same one on every path, are
    added to its invariant by `run` and proved like the rest.
    """

    def __init__(self, prog: Program, name: str, assume: Sequence[z.BoolRef], *, args: Dict[int, z.BitVecRef],
                 regions: Sequence[Region], pointer: int, unit: int, length: z.BitVecRef,
                 cuts: Mapping[int, Cut]):
        super().__init__(prog, name, assume)
        self.args, self.pointer, self.unit, self.length = args, pointer, unit, length
        self.cuts = cuts
        entry = X.State.symbolic("init_", X.Env())
        self.entry = entry.gpr
        self.regions = [*regions, stack_region(self.entry[X.RSP])]
        self.carried: Dict[int, Dict[tuple, z.BitVecRef]] = {}
        self.dirty: Dict[int, bool] = {}
        self.arguments = frozenset().union(*[
            self.symbols(t) for t in [*entry.gpr, *entry.vec, *args.values(), *[r.base for r in regions]]])
        self.learning = self.changed = False

    # -- what the subclass proves --------------------------------------------
    def memorize(self, st: X.State, start: Optional[int]) -> object:
        """The specification's state at the start of a path, read off the machine state."""
        raise NotImplementedError

    def relate(self, cut: int, st: X.State, begun: Start, units: int) -> None:
        raise NotImplementedError

    def result(self, st: X.State, begun: Start, units: int) -> None:
        raise NotImplementedError

    # -- the driver's three hooks ----------------------------------------------
    def begin(self, start):
        if start is None:
            i, tag, hyps = bv(0), "", []
        else:
            tag = f"cut{start:x}_"
            i = z.BitVec(tag + "i", 64)
            hyps = list(self.cuts[start].facts(i))
        env = RegionEnv(self, self.regions, i * bv(self.unit) if start is not None else None, hyps, tag)
        st = X.State.symbolic(tag or "init_", env)
        if start is None:
            for reg, term in self.args.items():
                st.gpr[reg] = term
        else:
            for (kind, at), term in self.carried[start].items():
                if kind == "g":
                    st.gpr[at] = term
                elif kind == "v":                  # half registers: SSE code keeps the upper one
                    k, half = divmod(at, 2)
                    halves = [extract(127, 0, st.vec[k]), extract(255, 128, st.vec[k])]
                    halves[half] = term
                    st.vec[k] = from_bytes(halves)
                else:
                    env.written.update({("stack", at + k): (term, k) for k in range(8)})
            for reg, term in self.cuts[start].binds(i).items():
                st.gpr[reg] = term
            for flag, value in self.cuts[start].flags.items():
                st.flags[flag] = z.BoolVal(value)
            st.dirty = self.dirty[start]
        return st, Start(i, env.fork(), None if self.learning else self.memorize(st, start))

    def _slots(self, cut: int, st: X.State) -> Dict[tuple, z.BitVecRef]:
        bound = self.cuts[cut].binds(bv(0))
        out = {("g", r): t for r, t in enumerate(st.gpr) if r not in bound}
        out.update({("v", 2 * k + half): extract(128 * half + 127, 128 * half, t)
                    for k, t in enumerate(st.vec) for half in (0, 1)})
        out.update({("s", d): st.env.read("stack", d, 8) for d in range(0, STACK_BYTES, 8)
                    if all(("stack", d + k) in st.env.written for k in range(8))})
        return out

    def _learn(self, cut: int, st: X.State) -> None:
        now = {slot: z.simplify(term) for slot, term in self._slots(cut, st).items()
               if self.symbols(term) <= self.arguments}
        old = self.carried.get(cut)
        keep = now if old is None else {
            s: t for s, t in old.items() if s in now and z.eq(now[s], t)}
        dirty = st.dirty or self.dirty.get(cut, False)
        if old is None or len(keep) != len(old) or dirty != self.dirty[cut]:
            self.carried[cut], self.dirty[cut], self.changed = keep, dirty, True

    def position(self, st: X.State) -> z.BitVecRef:
        """The address of the first unit not yet consumed."""
        return st.gpr[self.pointer]

    def _advance(self, st: X.State, begun: Start) -> int:
        """How many units this path consumed, by its pointer; checks what it wrote."""
        found = st.env.place(self.position(st))
        require(found is not None and found[0].moving, "the pointer does not advance by a constant")
        delta = found[1]
        require(delta >= 0 and delta % self.unit == 0, f"the pointer advances by {delta} bytes")
        for name, at in st.env.written:
            require(not st.env.regions[name].moving or 0 <= at < delta,
                    f"write to {name} outside the consumed window: {at} of {delta}")
        return delta // self.unit

    def arrive(self, cut, st, begun, start):
        if self.learning:
            self._learn(cut, st)
            return
        hyps = st.env.hyps + st.pc
        units = self._advance(st, begun)
        i = begun.i + bv(units)
        inv, slots = self.cuts[cut], self._slots(cut, st)
        require(self.dirty[cut] or not st.dirty, "ymm state dirtier than the invariant allows")
        self.emit("invariant", hyps, conj(
            *[st.gpr[r] == t for r, t in inv.binds(i).items()], *inv.facts(i),
            *[slots[s] == t for s, t in self.carried[cut].items()],
            *[st.peek(f) == z.BoolVal(v) for f, v in inv.flags.items()]))
        if start == cut:
            left = self.length
            self.emit("measure", hyps, z.ULT(left - i, left - begun.i))
        self.relate(cut, st, begun, units)

    def finish(self, st, begun):
        if self.learning:
            return
        require(not st.dirty, "a ymm register is dirty at ret: missing vzeroupper")
        self.emit("callee-saved", st.env.hyps + st.pc, conj(
            *[st.gpr[r] == self.entry[r] for r in X.CALLEE_SAVED]))
        self.leave(st, begun)

    def leave(self, st: X.State, begun: Start) -> None:
        """What holds at `ret`: everything was consumed, and `result`."""
        units = self._advance(st, begun)
        self.emit("return", st.env.hyps + st.pc, begun.i + bv(units) == self.length)
        self.result(st, begun, units)

    def run(self):
        self.learning = self.changed = True
        while self.changed:
            self.changed = False
            super().run()
        self.vcs, self.identities, self.learning = [], [], False
        return super().run()


# ---------------------------------------------------------------------------
# Multi-limb arithmetic
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LimbShape:
    """The calling convention of a limb kernel: which register holds what on entry.

    `op` is "add", "sub" or "mul_acc".  For "mul_acc", `scalar` is the multiplier and
    `chain` the register that holds the reference's carry limb at each loop head.
    """

    op: str
    bits: int
    out: int
    a: int
    b: int
    n: int
    carry: int
    scalar: Optional[int] = None
    chain: Optional[int] = None
    group: int = 8


class LimbProof(Stream):
    """`out[j] = a[j] op b[j]` with carry, one reference limb at a time, for n limbs.

    The reference is the sequential loop on unsigned integers twice as wide as a limb:

        add, sub    t = a ± b ± c;              out = low(t);  c = carry out of t
        mul_acc     t = a + b * scalar + c;     out = low(t);  c = high(t)

    For mul_acc the kernel keeps the reference's carry limb split as h + x + y (the high
    half of the last product and the two carry flags).  Its stored limbs are compared
    with the reference in that split form, and `limb_lemma` shows that one step of the
    split form is one step of the reference.  Products are fresh values bounded by the
    largest product, so the result does not depend on a multiplier circuit.

    With an integer `length` the same argument runs without cut-points, and without the
    lemma: a bounded check, to find a concrete length at which a kernel is wrong.
    """

    max_steps = 4096
    opaque_products = True

    def __init__(self, prog: Program, labels: Mapping[str, int], shape: LimbShape, *,
                 same_base: bool, length: Optional[int] = None):
        size = shape.bits // 8
        count = z.BitVec("n", 64) if length is None else bv(length)
        limit = ((1 << 63) - 1) // size
        name = f"{shape.op}{shape.bits}/{'same' if same_base else 'disjoint'}/" + (
            "all" if length is None else f"n{length}")
        # Entry pointers: b is the output itself, or everything is separate.
        moving, args, bases = [], {shape.n: count}, {}
        for role, reg in (("out", shape.out), ("a", shape.a), ("b", shape.b)):
            owner = "out" if reg == shape.out or same_base else role
            if owner not in bases:
                bases[owner] = z.BitVec(owner, 64)
                moving.append(Region(owner, bases[owner],
                                     count * bv(size) if length is None else length * size,
                                     word=size, writable=owner == "out", moving=True))
            args[reg] = bases[owner]
        self.region_a = "out" if shape.a == shape.out or same_base else "a"
        self.region_b = "out" if same_base else "b"
        self.shape, self.size = shape, size
        pointers = {reg: args[reg] for reg in (shape.out, shape.a, shape.b)}
        flags = {"CF": False, "OF": False} if shape.op == "mul_acc" else {}

        def cut(label: str, group: int) -> Cut:
            require(label in labels, f"no loop head {label}")
            counter = prog.latch(labels[label])[0].op0_register
            require(iced.RegisterExt.is_gpr(counter), "loop counter is not a register")
            shift = bv(group.bit_length() - 1)
            return Cut(
                binds=lambda i: {**{r: p + i * bv(size) for r, p in pointers.items()},
                                 X.gpr_number(counter): z.LShR(count - i, shift)},
                facts=lambda i: [z.ULE(i, count), z.ULE(bv(group), count - i),
                                 i & bv(group - 1) == bv(0)],
                flags=flags)

        cuts = {} if length is not None else {
            labels[".Lloop"]: cut(".Lloop", shape.group), labels[".Ltail"]: cut(".Ltail", 1)}
        super().__init__(prog, name, [z.ULE(count, bv(limit))], args=args,
                         regions=[code_region(prog.code, z.BitVec("code_base", 64)), *moving],
                         pointer=shape.out, unit=size, length=count, cuts=cuts)

    def _low(self, value):
        return extract(self.shape.bits - 1, 0, value)

    def memorize(self, st, start):
        s = self.shape
        if s.op == "mul_acc":
            limb = st.gpr[s.carry if start is None else s.chain]
            return self._low(limb), z.BoolVal(False), z.BoolVal(False)
        return self._low(st.gpr[s.carry]) != bv(0, s.bits) if start is None else st.peek("CF")

    def _window(self, st, begun: Start, units: int):
        """Claims about the consumed limbs, and the reference's carry after them."""
        s, env, state, claims = self.shape, begun.env, begun.data, []
        grouped = units - units % s.group
        for j in range(units):
            a = env.initial(self.region_a, j * self.size, self.size)
            b = env.initial(self.region_b, j * self.size, self.size)
            if s.op == "mul_acc":
                h, x, y = state
                product = self.multiply(self._low(self.args_scalar), b)
                first = X.add_wide(self._low(product), h, x)
                wide = X.add_wide(self._low(first), a, y)
                state = extract(2 * s.bits - 1, s.bits, product), X.msb(first), X.msb(wide)
                if (j + 1) % s.group == 0 or j >= grouped:      # where the kernels add it up too
                    state = self._carry_limb(state), z.BoolVal(False), z.BoolVal(False)
            else:
                wide = (X.add_wide if s.op == "add" else X.sub_wide)(a, b, state)
                state = X.msb(wide)
            claims.append(st.env.read("out", j * self.size, self.size) == self._low(wide))
        return claims, state

    @property
    def args_scalar(self) -> z.BitVecRef:
        return self.entry[self.shape.scalar]

    def _carry_limb(self, state) -> z.BitVecRef:
        bits = self.shape.bits
        if self.shape.op != "mul_acc":
            return X.flag_bit(state, bits)
        h, x, y = state
        return h + X.flag_bit(x, bits) + X.flag_bit(y, bits)

    def relate(self, cut, st, begun, units):
        claims, state = self._window(st, begun, units)
        if self.shape.op == "mul_acc":
            claims.append(self._low(st.gpr[self.shape.chain]) == self._carry_limb(state))
        else:
            claims.append(st.peek("CF") == state)
        self.emit("limbs", st.env.hyps + st.pc, conj(*claims))

    def result(self, st, begun, units):
        claims, state = self._window(st, begun, units)
        claims.append(self._low(st.gpr[X.RAX]) == self._carry_limb(state))
        self.emit("limbs", st.env.hyps + st.pc, conj(*claims))

    def queries(self):
        out = super().queries()
        return out + limb_lemma(self.shape.bits) if self.shape.op == "mul_acc" and self.cuts else out


def limb_lemma(bits: int) -> List[Tuple[str, z.BoolRef]]:
    """One step of the split carry h + x + y is one step of the reference's carry limb c.

    With p = hi:lo and c = h + x + y, which fits a limb, the reference is t = p + a + c.
    `regroup`, `assoc` and `low` rewrite its lower limb s = lo + a + ((h + x) + y) into the
    kernel's (lo + h + x) + (a + y), whose two carries are the two flags; in one query the
    same fact takes a solver far longer.  `sum` is t = s + hi * 2^bits, and `high` reads
    the reference's next state off that.
    """
    lo, hi, a, h, c = z.BitVecs("lo hi a h c", bits)
    x, y = z.Bools("x y")
    s, hx, n, w = z.BitVec("s", bits + 2), z.BitVec("hx", bits + 2), 2 * bits + 1, bits + 2
    ext = lambda t, width: z.ZeroExt(width - t.size(), t)
    one = lambda flag: X.flag_bit(flag, w)
    kernel = lambda head: head + (ext(a, w) + one(y))
    first = X.add_wide(lo, h, x)
    second = X.add_wide(extract(bits - 1, 0, first), a, y)
    flags = X.flag_bit(X.msb(first), 2) + X.flag_bit(X.msb(second), 2)
    low = z.Concat(flags, extract(bits - 1, 0, second)) == kernel(ext(lo, w) + ext(h, w) + one(x))
    p = z.Concat(hi, lo)
    t = ext(p, n) + ext(a, n) + ext(c, n)
    total = ext(s, n) + z.Concat(bv(0, 1), hi, bv(0, bits))
    fits = z.ULE(p, bv(((1 << bits) - 1) ** 2, 2 * bits))
    high = conj(extract(2 * bits, 2 * bits, t) == bv(0, 1),
                extract(bits - 1, 0, total) == extract(bits - 1, 0, s),
                z.Implies(extract(2 * bits, 2 * bits, total) == bv(0, 1),
                          ext(hi, w) + ext(extract(bits + 1, bits, s), w)
                          == ext(extract(2 * bits - 1, bits, total), w)))
    return [(f"limb-lemma-u{bits}/regroup", ext(lo, w) + ext(a, w) + (hx + one(y)) != kernel(ext(lo, w) + hx)),
            (f"limb-lemma-u{bits}/assoc", ext(lo, w) + (ext(h, w) + one(x)) != ext(lo, w) + ext(h, w) + one(x)),
            (f"limb-lemma-u{bits}/low", z.Not(low)),
            (f"limb-lemma-u{bits}/sum", conj(s == ext(lo, w) + ext(a, w) + ext(c, w), t != total)),
            (f"limb-lemma-u{bits}/high", conj(fits, z.Not(high)))]


# ---------------------------------------------------------------------------
# Scans for the first byte outside a set
# ---------------------------------------------------------------------------


class ScanProof(Stream):
    """rax = the index in rsi bytes at rdi of the first one that is not `wanted`, or rsi.

    With `every`, rax = 1 if all of them are wanted and 0 otherwise.

    rax counts the bytes already seen, all of them wanted, at each loop head.  A path that
    returns from there has looked at a window of further bytes; it must return the first
    unwanted one in that window, or the window must end the buffer.
    """

    max_steps = 4096
    HEADS = {".Lvec_loop": 32, ".Ltail_loop": 1}        # label: bytes that must be left

    def __init__(self, prog: Program, labels: Mapping[str, int], wanted: Callable[[z.BitVecRef], z.BoolRef], *,
                 every: bool, length: Optional[int] = None):
        count, buf = z.BitVec("n", 64) if length is None else bv(length), z.BitVec("buf", 64)
        self.wanted, self.every = wanted, every

        def cut(left: int) -> Cut:
            return Cut(binds=lambda i: {X.RAX: i}, flags={},
                       facts=lambda i: [z.ULE(i, count), z.ULE(bv(left), count - i)])

        super().__init__(
            prog, "scan/" + ("all" if length is None else f"n{length}"), [z.ULE(count, bv((1 << 63) - 1))],
            args={X.RDI: buf, X.RSI: count}, pointer=X.RAX, unit=1, length=count,
            regions=[code_region(prog.code, z.BitVec("code_base", 64)),
                     Region("buf", buf, count if length is None else length, moving=True)],
            cuts={} if length is not None else {labels[name]: cut(left) for name, left in self.HEADS.items()})

    def position(self, st):
        return self.args[X.RDI] + st.gpr[X.RAX]

    def memorize(self, st, start):
        return None

    def _window(self, begun: Start, units: int) -> List[z.BoolRef]:
        return [self.wanted(begun.env.initial("buf", k, 1)) for k in range(units)]

    def relate(self, cut, st, begun, units):
        self.emit("wanted", st.env.hyps + st.pc, conj(*self._window(begun, units)))

    def leave(self, st, begun):
        # The window is what the path has looked at.  Any choice is sound: the claim
        # then covers exactly those bytes, and asks for the end of the buffer after them.
        looked = self.symbols(conj(*st.pc, st.gpr[X.RAX] == bv(0)))
        prefix = begun.env.tag + "buf_"
        units = max([int(s[len(prefix):]) + 1 for s in looked if s.startswith(prefix)], default=0)
        window = self._window(begun, units)
        value = bv(1) if self.every else begun.i + bv(units)
        for k in reversed(range(units)):
            value = z.If(window[k], value, bv(0) if self.every else begun.i + bv(k))
        end = begun.i + bv(units)
        self.emit("result", st.env.hyps + st.pc, conj(
            st.gpr[X.RAX] == value, z.ULE(end, self.length),
            z.Implies(conj(*window), end == self.length)))


# ---------------------------------------------------------------------------
# Identities over GF(2)
# ---------------------------------------------------------------------------


def require_affine(nodes: Iterable[Node], symbols: Symbols) -> None:
    """Every bit of every term is an exclusive or of symbol bits and a constant, by its shape."""
    for node, kind, args in nodes:
        if not args or not symbols(node):
            continue
        live = [a for a in args if symbols(a)]
        if kind in (z.Z3_OP_BXOR, z.Z3_OP_BNOT, z.Z3_OP_CONCAT, z.Z3_OP_EXTRACT,
                    z.Z3_OP_ZERO_EXT, z.Z3_OP_SIGN_EXT):
            ok = True
        elif kind == z.Z3_OP_BAND:
            ok = len(live) == 1
        elif kind in (z.Z3_OP_BSHL, z.Z3_OP_BLSHR, z.Z3_OP_BASHR):
            ok = not symbols(args[1])
        elif kind == z.Z3_OP_BADD:                 # x + x is a shift
            ok = len(args) == 2 and z.eq(args[0], args[1])
        elif kind == z.Z3_OP_BNEG:                 # -(x & 1) copies one bit everywhere
            ok = (args[0].decl().kind() == z.Z3_OP_BAND
                  and any(z.is_bv_value(a) and a.as_long() == 1 for a in args[0].children()))
        elif kind == z.Z3_OP_EQ:                   # one bit against a constant
            ok = len(live) == 1 and z.is_bv(args[0]) and args[0].size() == 1
        elif kind == z.Z3_OP_ITE:                  # ... choosing between two constants
            ok = len(live) == 1 and bool(symbols(args[0]))
        else:
            ok = False
        require(ok, f"non-GF(2)-linear operation {node.decl().name()}")


def affine_queries(term: z.BitVecRef, what: str, group: int = 256) -> List[Tuple[str, str]]:
    """`term` is zero for every value of its symbols, given that it is affine over GF(2).

    It then is zero everywhere if it is zero with all inputs zero and with any single
    input bit set.  The caller answers for "affine".  One query covers `group`
    input bits: 1 << s, for an unknown s, is each of these inputs in turn (and zero, for a
    large s).  A solver settles that by propagation; over free inputs it has to search.
    """
    nodes = subterms(term)
    leaves: Dict[str, z.BitVecRef] = {}
    used: Dict[str, set] = {}                   # the bytes of each symbol that `term` reads
    for node, kind, args in nodes:
        for leaf in args:
            if leaf.num_args() or is_constant(leaf):
                continue
            require(z.is_bv(leaf) and leaf.size() % 8 == 0, "a symbol is not whole bytes")
            hi, lo = node.decl().params() if kind == z.Z3_OP_EXTRACT else (leaf.size() - 1, 0)
            leaves[leaf.decl().name()] = leaf
            used.setdefault(leaf.decl().name(), set()).update(range(lo // 8, hi // 8 + 1))
    lines, value = Printer().lines(term, declare=False)
    body = [*lines, f"(assert (distinct {value} (_ bv0 {term.size()})))"]
    inputs = [(name, k) for name in sorted(leaves) for k in sorted(used[name])]
    out = []
    for start in range(0, max(1, len(inputs)), group // 8):
        chosen = {key: 8 * at for at, key in enumerate(inputs[start:start + group // 8])}
        width = max(8, 8 * len(chosen))
        text = ["(set-logic QF_BV)", f"(declare-fun s () (_ BitVec {width}))",
                f"(define-fun hot () (_ BitVec {width}) (bvshl (_ bv1 {width}) s))"]
        for name, leaf in sorted(leaves.items()):
            parts = [f"((_ extract {chosen[name, k] + 7} {chosen[name, k]}) hot)" if (name, k) in chosen
                     else "(_ bv0 8)" for k in reversed(range(leaf.size() // 8))]
            text.append(f"(define-fun |{name}| () (_ BitVec {leaf.size()}) "
                        + (f"(concat {' '.join(parts)}))" if len(parts) > 1 else parts[0] + ")"))
        out.append((f"{what}[{start}]", "\n".join(text + body)))
    return out


def affine_zero(ctx: Obligations, what: str, term: z.BitVecRef) -> None:
    """`term` is affine, by `require_affine`, and zero for every value of its symbols."""
    if term.get_id() in ctx.affine:
        return                                    # another path owes the same identity
    ctx.affine[term.get_id()] = term
    require_affine(subterms(term), ctx.symbols)
    for name, text in affine_queries(term, what):
        ctx.owe(name, text)


def crc_update(crc: z.BitVecRef, data: Iterable[z.BitVecRef], poly: int, reflected: bool) -> z.BitVecRef:
    """The CRC register after `data`, one bit at a time: the definition, no tables."""
    bits = crc.size()
    for byte in data:
        wide = z.ZeroExt(bits - 8, byte)
        crc = crc ^ (wide if reflected else wide << bv(bits - 8, bits))
        for _ in range(8):
            out = extract(0, 0, crc) if reflected else X.msb(crc)
            crc = (z.LShR(crc, bv(1, bits)) if reflected else crc << bv(1, bits)) ^ (
                z.SignExt(bits - 1, out if z.is_bv(out) else X.flag_bit(out, 1)) & bv(poly, bits))
    return crc


# What a CRC kernel may use on data.  `require_affine` checks the terms themselves; this
# list also covers results that a mutated kernel computes and then drops.
CRC_MNEMONICS = frozenset(
    "mov movzx cmp test add sub shr shl sar and xor neg dec inc lea nop ret jmp jb jae je jne "
    "movd movq movdqu movdqa pxor pand psrldq pslldq pshufb pclmulqdq pextrd pextrq vmovd vmovq "
    "vmovdqu vmovdqa vpxor vpand vpsrldq vpslldq vpshufb vpclmulqdq vbroadcasti128 vextracti128 "
    "vinserti128 vpextrd vpextrq vzeroupper".upper().split())


class CrcProof(Stream):
    """rax = the CRC register after n bytes at rsi, from the register value in rdi.

    At the head of a folding loop, and between the reductions that follow it, the first
    vector registers hold a message whose CRC from zero equals the CRC of everything
    consumed so far; at the head of the byte loop eax holds that CRC itself.  Each path
    must take one such state to the next by the reference, over the bytes it consumes.
    Every claim is an identity over GF(2).
    """

    max_steps = 4096
    # label: (registers, bytes used of each, bytes that must be left)
    POINTS = {".Lloop128": (4, 32, 128), ".Lfold128_to_64": (4, 32, 0),
              ".Lloop64": (4, 16, 64), ".Lfold64_to_16": (4, 16, 0),
              ".Lloop16": (1, 16, 16), ".Lbarrett": (1, 16, 0), ".Lbyte_loop": (0, 0, 1)}

    def __init__(self, prog: Program, labels: Mapping[str, int], *, bits: int, poly: int, reflected: bool,
                 length: Optional[int] = None):
        used = {X.MNEMONIC[prog.ins[ip].mnemonic] for ip in prog.reachable}
        require(used <= CRC_MNEMONICS, f"non-GF(2)-linear operation {sorted(used - CRC_MNEMONICS)}")
        count, src = z.BitVec("n", 64) if length is None else bv(length), z.BitVec("src", 64)
        self.bits, self.poly, self.reflected = bits, poly, reflected
        self.points = {} if length is not None else {
            labels[name]: shape for name, shape in self.POINTS.items() if labels.get(name) in prog.reachable}

        def cut(left: int) -> Cut:
            return Cut(binds=lambda i: {X.RSI: src + i, X.RDX: count - i},
                       facts=lambda i: [z.ULE(i, count), z.ULE(bv(left), count - i)], flags={})

        super().__init__(
            prog, f"crc{bits}/{'reflected' if reflected else 'normal'}/" + ("all" if length is None else f"n{length}"),
            [z.ULE(count, bv((1 << 63) - 1))], args={X.RSI: src, X.RDX: count},
            regions=[code_region(prog.code, z.BitVec("code_base", 64)),
                     Region("src", src, count if length is None else length, moving=True)],
            pointer=X.RSI, unit=1, length=count, cuts={at: cut(left) for at, (_, _, left) in self.points.items()})

    def update(self, crc, data):
        return crc_update(crc, data, self.poly, self.reflected)

    def _state(self, cut: Optional[int], st: X.State) -> z.BitVecRef:
        count, width, _ = self.points.get(cut, (0, 0, 0))
        if not count:
            return extract(self.bits - 1, 0, st.gpr[X.RDI if cut is None else X.RAX])
        message = []
        for k in range(count):
            for lane in range(0, width, 16):
                block = [extract(8 * j + 7, 8 * j, st.vec[k]) for j in range(lane, lane + 16)]
                message += block if self.reflected else block[::-1]
        return self.update(bv(0, self.bits), message)

    def memorize(self, st, start):
        return self._state(start, st)

    def _window(self, begun: Start, units: int):
        return self.update(begun.data, [begun.env.initial("src", k, 1) for k in range(units)])

    def relate(self, cut, st, begun, units):
        affine_zero(self, "crc", self._state(cut, st) ^ self._window(begun, units))

    def result(self, st, begun, units):
        for term in st.vec:
            require_affine(subterms(term), self.symbols)
        affine_zero(self, "crc", extract(self.bits - 1, 0, st.gpr[X.RAX]) ^ self._window(begun, units))

"""Bitwuzla + Z3 verification of the decoded match-copy kernels.

Input is the kernel's bytes, decoded with iced-x86.  Two independent arguments are
built on the shared executor (`pare_x86_core`), and every formula either of them
relies on is decided by both solvers in a separate, resource-bounded process.

BOUNDED.  For concrete (dist, len) and an odd buffer base the kernel is executed
with every register, flag and memory byte symbolic.  The executor follows the one
feasible path and checks each access byte by byte against the exact sets

    writes  [dst, dst + len)
    reads   [dst - dist, dst - dist + len), a destination byte only once written

Then the stored bytes are compared with the sequential byte loop.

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
finitely many terms.  A missing instance makes a proof fail, never succeed.  The same
goes for a hypothesis that `Context.relevant` leaves out of a query because it speaks
of vectors or of memory and the goal does not: what follows from fewer hypotheses
follows from all of them.
An invariant is a hint: a wrong one cannot be established.

What this does not cover is stated in the report.  In short: the semantics in
`x86sem.py` are written by hand; the kernel image is assumed not to overlap the
destination; the precondition `dist + len <= 2^64 - 1` is the caller's; a
universal goal is split by cases on the path's store log in Python, not by a solver.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import iced_x86 as iced
import z3 as z

from pare_x86_core import inductive, x86sem as X
from pare_x86_core.inductive import Induction, NeedSplit, Obligations, Region, RegionEnv
from pare_x86_core.solver import (DualSmtResult, as_text, bv, byte_of, conclude, conj, decide,  # noqa: F401
                                  digest, disj, from_bytes, in_processes, require)

from .lz77_synth import CodecKernel, step_table

RAX, RCX, RDX, RSI, RDI = X.RAX, X.RCX, X.RDX, X.RSI, X.RDI
R8, R10, R11 = X.R8, X.R10, X.R11


class Program(inductive.Program):
    """A copy kernel multiplies nothing: a product of symbols is out of both solvers' reach."""

    def __init__(self, code: bytes, text_end: int):
        super().__init__(code, text_end)
        require(all(self.ins[ip].mnemonic != iced.Mnemonic.IMUL for ip in self.reachable),
                "multiplication in a copy kernel")


# ---------------------------------------------------------------------------
# Bounded runs: concrete dist, len and addresses; symbolic contents
# ---------------------------------------------------------------------------

# Odd on purpose: a kernel may not rely on where it is placed, so an instruction
# that needs an aligned table operand is refused here as well.
CODE_BASE = 0x7F00_0040_0001
SOURCE_BASES = (0x100001, 0x20001F)


def bounded_claims(prog: Program, table_off: int, dist: int, length: int,
                   source_base: int, tag: str) -> List[Tuple[str, z.BoolRef]]:
    """Run one concrete case.  Returns the obligations that together are its proof."""
    run = Obligations(prog, tag)
    run.max_steps, run.oracle = 4096, False
    size = len(prog.code)
    env = RegionEnv(run, [
        Region("code", bv(CODE_BASE), size, data=prog.code, reads=((table_off, size),)),
        Region("memory", bv(source_base), dist + length, writable=True, reads=((0, length),),
               writes=((dist, dist + length),), unset=lambda at: at >= dist)], tag=tag)
    st = X.State.symbolic(tag, env)
    before = list(st.gpr)
    st.gpr[RDI], st.gpr[RSI], st.gpr[RDX] = bv(source_base + dist), bv(dist), bv(length)
    _, st = next(run.explore(0, st))
    require(not st.pc, "a branch depends on data")
    require(not st.dirty, "a ymm register is dirty at ret: missing vzeroupper")
    for reg in X.CALLEE_SAVED:
        require(z.eq(st.gpr[reg], before[reg]), f"{X.GPR_NAMES[reg]} is not preserved")
    # The specification: the sequential byte loop, on terms.
    if dist:
        cells = [env.initial("memory", k, 1) for k in range(dist)]
        for i in range(length):
            cells.append(cells[i])
        run.emit("bytes", [], conj(*[st.env.read("memory", k, 1) == cells[k]
                                     for k in range(dist, dist + length)]))
    else:
        require(not st.env.written, "dist == 0 must leave every byte alone")
    return run.queries()


# ---------------------------------------------------------------------------
# Inductive proof: symbolic addresses, memory as an array
# ---------------------------------------------------------------------------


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


class ArrayEnv(X.Env):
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

    def pin(self, term: z.BitVecRef, value: int) -> None:
        self.pins[term.get_id()] = value

    def fresh(self, name: str, bits: Optional[int] = None):
        return self.ctx.fresh(name, bits)

    def code_address(self, offset: int) -> z.BitVecRef:
        return self.ctx.code_base + bv(offset)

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
                stored = X.mux([byte_of(data, i) for i in range(data.size() // 8)], index)
                value = z.If(test, stored, value)
            out.append(value)
        return from_bytes(out)

    def _rom_offset(self, addr):
        """`addr - code_base` when the rewriter can show it is free of code_base."""
        ctx = self.ctx
        rel = z.simplify(addr - ctx.code_base)
        if "code_base" in ctx.symbols(rel):
            return None
        ctx.identities.append(addr == ctx.code_base + rel)     # both solvers confirm
        return rel

    def _aligned(self, st, addr, align: int, ip: int) -> None:
        if align > 1:
            self.ctx.emit(f"align@{ip:#x}", self.hyps + st.pc, addr & bv(align - 1) == bv(0))

    def load(self, st, addr, n: int, align: int, ip: int) -> z.BitVecRef:
        ctx = self.ctx
        self._aligned(st, addr, align, ip)
        rel = self._rom_offset(addr)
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
        require(self._rom_offset(addr) is None, f"store into the kernel image at {ip:#x}")
        self._aligned(st, addr, align, ip)
        rel = addr - ctx.dst0
        ctx.emit(f"write@{ip:#x}", self.hyps + st.pc,
                 conj(z.ULE(bv(n), ctx.len0), z.ULE(rel, ctx.len0 - bv(n))))
        self.writes.append((ctx.normal(addr), n, value))
        end = rel + bv(n)
        self.frontier = z.If(conj(z.ULE(rel, self.frontier), z.UGT(end, self.frontier)),
                             end, self.frontier)


class Context(Induction):
    """One kernel under one assumption about `dist`: symbolic and far, or a constant."""

    splits = True

    def __init__(self, kernel: CodecKernel, prog: Program, dist: Optional[int], name: str):
        super().__init__(prog, name)
        self.kernel, self.concrete = kernel, dist
        self.table_off = kernel.text_end
        self.width = int(kernel.metadata["vector_bytes"])
        self.dst0, self.len0, self.code_base = z.BitVecs("dst len code_base", 64)
        self.mem0 = z.Array("M0", z.BitVecSort(64), z.BitVecSort(8))
        self.entry = X.State.symbolic("init_", X.Env()).gpr
        if dist is None:
            self.dist0 = z.BitVec("dist", 64)
            self.assume.append(z.UGE(self.dist0, bv(self.width)))
            self.depth = 1
        else:
            self.dist0 = bv(dist)
            self.depth = 32 // max(dist, 1) + 2
        # The caller's contract: dist + len does not wrap.
        self.assume.append(z.ULE(self.len0, ~self.dist0))
        self._oracle: Tuple[tuple, Optional[z.Solver]] = ((), None)
        self.cuts = self._cut_points()
        prog.require_cut(self.cuts)

    # -- hypotheses that can matter ------------------------------------------
    # An invariant says of every byte of the pattern register which byte of memory it
    # is.  Queries about addresses, lengths and counters need none of that, and with it
    # they are no longer about bit-vectors alone: each of those equations reads the array.
    KINDS = (lambda name: name.endswith("_ymm0"),                    # the pattern register
             lambda name: name.endswith("_M") or name == "M0")       # memory

    def relevant(self, hyps: Sequence[z.BoolRef], goal) -> List[z.BoolRef]:
        """`hyps` without those about vectors, or about memory, if `goal` has no symbol of that kind.

        Any subset would do: a proof from some of the hypotheses is a proof from all.
        """
        names = self.symbols(goal)
        idle = [kind for kind in self.KINDS if not any(map(kind, names))]
        return [h for h in hyps if not any(kind(name) for name in self.symbols(h) for kind in idle)]

    def emit(self, what: str, hyps: Sequence[z.BoolRef], goal) -> None:
        super().emit(what, self.relevant(hyps, goal), goal)

    def _infeasible(self, st: X.State) -> bool:
        # The obligation that follows from a "yes" has no memory in it, so neither has the question.
        return self._asking(self.relevant(st.env.hyps + st.pc, z.BoolVal(False)), 5000).check() == z.unsat

    # -- questions to Z3; whatever is concluded from an answer is an obligation -------
    def _asking(self, facts: Sequence[z.BoolRef], timeout: int) -> z.Solver:
        solver = z.Solver()
        solver.set(timeout=timeout)
        solver.add(*self.assume, *facts)
        return solver

    def values_of(self, facts: Sequence[z.BoolRef], term: z.BitVecRef) -> List[int]:
        """Candidate values of `term` under `facts`.  The caller proves they are all."""
        solver, found = self._asking(self.relevant(facts, term), 5000), []
        while solver.check() == z.sat:
            found.append(solver.model().eval(term, model_completion=True).as_long())
            require(len(found) <= 64, "table offset has too many values")
            solver.add(term != bv(found[-1]))
        return sorted(found)

    def refuted(self, facts: Sequence[z.BoolRef], claim: z.BoolRef) -> bool:
        """True when `facts` exclude `claim`; then that is recorded as an obligation."""
        facts = self.relevant(facts, claim)       # as `emit` will do
        key = tuple(f.get_id() for f in facts)
        if self._oracle[1] is None or self._oracle[0] != key:
            self._oracle = key, self._asking(facts, 3000)     # keep one: facts change path by path
        solver = self._oracle[1]
        solver.push()
        solver.add(claim)
        answer = solver.check()
        solver.pop()
        if answer == z.unsat:
            self.emit("disjoint", facts, z.Not(claim))
        return answer == z.unsat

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
                    out.append(byte_of(vec0, t) == st.env.read(
                        p + st.gpr[R11] - bv(dist) + bv(t), 1, st.env.hyps + st.pc))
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

    def _outside(self, a, at_return: bool) -> z.BoolRef:
        outside = z.Not(z.ULT(a - self.dst0, self.len0))
        return disj(outside, self.dist0 == bv(0)) if at_return else outside

    def frame(self, read, a, at_return: bool = False) -> z.BoolRef:
        return z.Implies(self._outside(a, at_return), read(a) == z.Select(self.mem0, a))

    # -- the driver's three hooks --------------------------------------------
    # What is known where a path starts travels with it: the invariant and its two
    # universal facts, available at any term on request.
    def begin(self, start):
        if start is None:                  # nothing is known beyond M0 at the entry
            st = X.State.symbolic("init_", ArrayEnv(self, self.mem0, [], bv(0), []))
            st.gpr[RDI], st.gpr[RSI], st.gpr[RDX] = self.dst0, self.dist0, self.len0
            return st, (None, lambda j: [], lambda a: [])
        tag = f"cut{start:x}_"
        inv = self.cuts[start](z.BitVec(tag + "cur", 64))
        mem = z.Array(tag + "M", z.BitVecSort(64), z.BitVecSort(8))
        hyps = list(inv.facts)
        st = X.State.symbolic(tag, ArrayEnv(self, mem, [], inv.bound, hyps))
        st.dirty = inv.dirty
        for reg in X.CALLEE_SAVED:
            st.gpr[reg] = self.entry[reg]
        for reg, term in inv.binds.items():
            st.gpr[reg] = term
        hyps.extend(inv.pattern(st))
        read = lambda a: z.Select(mem, self.normal(a))
        return st, (inv, lambda j: [self.periodic(read, inv.bound, j - bv(m) * self.dist0)
                                    for m in range(self.depth + 1)],
                    lambda a: [self.frame(read, a)])

    def _preserved(self, st) -> z.BoolRef:
        return conj(*[st.gpr[r] == self.entry[r] for r in X.CALLEE_SAVED])

    def arrive(self, cut, st, memo, start) -> None:
        begun, periodic, framed = memo
        hyps = st.env.hyps + st.pc
        inv = self.cuts[cut](self.cuts[cut](bv(0)).where(st))
        require(inv.dirty or not st.dirty, "ymm state dirtier than the invariant allows")
        self.emit("invariant", hyps, conj(
            *[st.gpr[reg] == term for reg, term in inv.binds.items()],
            *inv.facts, *inv.pattern(st), self._preserved(st),
            z.ULE(inv.bound, st.env.frontier)))
        self._for_all_bytes("periodic", st, hyps, inv.bound, periodic)
        self._for_all_addresses("frame", st, hyps, framed, False)
        if start == cut:
            self.emit("measure", hyps, z.ULT(inv.measure, begun.measure))

    def finish(self, st, memo) -> None:
        _, periodic, framed = memo
        hyps = st.env.hyps + st.pc
        require(not st.dirty, "a ymm register is dirty at ret: missing vzeroupper")
        self.emit("preserved", hyps, self._preserved(st))
        self._for_all_bytes("result", st, hyps, self.len0, periodic)
        self._for_all_addresses("frame", st, hyps, framed, True)

    # A statement about every byte is proved by cases on this path's store log:
    # the byte is byte k of some store, for each concrete k, or it is in no store.
    # In a "byte k" case the index is substituted, so the reads resolve by
    # position; that the cases are exhaustive is `x < n  =>  x in {0..n-1}`.
    # The claim is about bytes below `bound` only, so that is a fact in each case, and
    # `env.read` can use it: a byte below the bound is not in the store at the very end.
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
                facts = hyps + known(at) + [z.ULT(at, bound)] + [z.Not(z.ULT(addr - s2, bv(n2)))
                                                                 for s2, n2, _ in writes[w + 1:]]
                self.emit(f"{what}:store{w}+{k}", facts, self.periodic(
                    lambda a: env.read(a, 1, facts), bound, at))
        addr = self.normal(self.dst0 + j)
        # A byte that no store of this path touched is what it was: one instance, at the byte
        # itself, and none a period or more in front of it.
        facts = hyps + known(j)[:1] + [z.ULT(j, bound)] + [z.Not(z.ULT(addr - s2, bv(n2)))
                                                           for s2, n2, _ in writes]
        self.emit(f"{what}:untouched", facts,
                  self.periodic(lambda a: env.read(a, 1, facts), bound, j))

    def _for_all_addresses(self, what: str, st, hyps, known, at_return: bool) -> None:
        env = st.env
        a = self.fresh("a", 64)
        untouched = []
        for w, (start, n, _) in enumerate(env.writes):
            inside = z.ULT(a - start, bv(n))
            # A stored byte is never outside the destination.
            self.emit(f"{what}:store{w}", hyps + [inside, self._outside(a, at_return)], z.BoolVal(False))
            untouched.append(z.Not(inside))
        facts = hyps + known(a) + untouched
        self.emit(f"{what}:untouched", facts,
                  self.frame(lambda x: env.read(x, 1, facts), a, at_return))


# ---------------------------------------------------------------------------
# Public entry points
# ---------------------------------------------------------------------------

# Every dispatch class, every loop entered zero, one and several times.
BOUNDED_DISTS = tuple(range(0, 41)) + (47, 48, 63, 64, 65, 100, 255, 256, 1000)
BOUNDED_LENS = tuple(range(0, 101)) + (127, 128, 129, 191, 192, 193, 255, 256, 257)
# The second, differently aligned base repeats the grid the task statement names.
SECOND_DISTS = tuple(range(1, 34))
SECOND_LENS = (0, 1, 7, 15, 16, 17, 31, 32, 33, 64, 65)


def _task(task) -> List[Tuple[str, str]]:
    """One unit of proof construction, run in a pool process: its queries as text."""
    kind, kernel, dist, lens = task
    prog = Program(kernel.code_bytes, kernel.text_end)
    if kind == "bounded":
        cases = [(length, 0) for length in lens]
        cases += [(length, 1) for length in lens if dist in SECOND_DISTS and length in SECOND_LENS]
        bad = [q for length, base in cases for _, q in bounded_claims(
            prog, kernel.text_end, dist, length, SOURCE_BASES[base], f"{'ab'[base]}{dist}_{length}_")]
        queries = [(f"bounded/dist{dist}", disj(*bad))]
    elif kind == "cases":                              # the cases of `dist` are exhaustive
        width = int(kernel.metadata["vector_bytes"])
        d = z.BitVec("dist", 64)
        queries = [("cases", conj(z.ULT(d, bv(width)), *[d != bv(k) for k in range(width)]))]
    else:
        queries = Context(kernel, prog, dist, "far" if dist is None else f"d{dist}").run()
    return as_text(queries)


def build_queries(tasks: Sequence[tuple], jobs: Optional[int] = None) -> List[Tuple[str, str]]:
    return [query for part in in_processes(_task, tasks, jobs) for query in part]


def verify_lz77_kernel(kernel: CodecKernel, *, code: Optional[bytes] = None,
                       bounded: bool = True, inductive: bool = True,
                       jobs: Optional[int] = None,
                       dists: Sequence[int] = BOUNDED_DISTS,
                       lens: Sequence[int] = BOUNDED_LENS) -> DualSmtResult:
    """Verify `code` (default: the kernel's own bytes) with the kernel's layout.

    The status is "error" when the code is outside the model or violates the access
    discipline on a concrete run; `details["error"]` says how.
    """
    code = kernel.code_bytes if code is None else code

    def queries():
        # Labels and the table offset come from the reference kernel and only place
        # the cut-points.  The table that is read is the one in `code`.
        require(len(code) == len(kernel.code_bytes), "layout differs from the reference kernel")
        checked = replace(kernel, code_bytes=code, code_sha256=digest(code))
        tasks = [("bounded", checked, dist, tuple(lens)) for dist in dists] if bounded else []
        if inductive:
            width = int(kernel.metadata["vector_bytes"])
            tasks += [("cases", checked, None, ())]
            tasks += [("inductive", checked, d, ()) for d in [None, *range(width)]]
        return build_queries(tasks, jobs)

    method = "+".join(m for m, on in (("bounded", bounded), ("inductive", inductive)) if on)
    return conclude("lz77_copy", queries, dict(method=method, code_sha256=digest(code)), jobs=jobs)

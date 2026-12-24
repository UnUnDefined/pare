#!/usr/bin/env python3
"""Proofs behind seq_subset_scan: runs of bytes on which a turn only counts, in loops that do more on all others.

    EVIS_PLUGIN=<libevis.so> python3 -B tools/pare_opt_parsers/subset_scan_proofs.py [kind ...]

Everything goes to Bitwuzla and to Z3, and both have to say `unsat`. Without a kind all are done: cpu, copy, apart, length, moves, scan, tables, search, widen, model.

  SD-1  `Turn`. From the contract of layer 1, for one loop and one set S: a turn on any byte of S reads that byte, writes nothing or copies it, calls nothing, moves
        every carried value by a constant and the address by one, and leaves only where a counter says so. Nothing is asked about the other bytes, so the address may move
        by two to four there (`monotonic_cursor`). The premises have a model: both solvers have to say `sat` to them, or the proof would be about nothing.
  SD-2  `apart`. The test in front of a copy: after it no byte that is read lies under one that is written, and four times k does not wrap. That the search itself reads
        no page that the loop does not read is a claim of `Search`. `length`: the number of turns that evis::Bound computes is one that no counter cuts short.
  SD-3  Machine code, decoded from the bytes. `tables`: the class with these very tables stops at b exactly if b is not in S. `scan`: the class and the search around it,
        for all tables (from proofs.py). `Search`: the function that a program calls, with its tables, its stack and the registers it has to give back. `Widen`: the kernel that
        copies 8 to 32 bits, for every k >= 4 by induction, and once more for each k up to 40 one after the other (`I.Bounded`).
  SD-4  `poison`. What noundef_gate has against the contract, and `moves`: k turns at once are k turns, modulo 2^w. Said without nuw and nsw, for with them it is wrong.
  SD-5  Wrong versions of all this have to be refused with a counterexample. `refuted` and `answers` say what both solvers find. tools/test_evis_subset_scan.py has them.

Trusted: that the plugin finds the same loop again (it does so for all 256 bytes, on its own), and that LLVM compiles calls as their convention says. Both are tested.
"""
import argparse
import ctypes
import functools
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import iced_x86 as iced  # noqa: E402
import z3 as z  # noqa: E402
from pare_alive2 import noundef_gate  # noqa: E402
from pare_contract import recognize, verify  # noqa: E402
from pare_opt_parsers import kernels, proofs as parsers  # noqa: E402
from pare_opt_parsers.state_skip import members, spots  # noqa: E402
from pare_opt_x86.planner import No  # noqa: E402
from pare_x86_core import elf, solver  # noqa: E402
from pare_x86_core.solver import bv, byte_of, conj, extract, require  # noqa: E402

P, X, I, M = parsers.P, parsers.X, parsers.I, parsers.M
OUT = ROOT / "target/evis-subset-scan"
SPACE = 1 << 57  # kCopyMax in evis_seq_subset_scan.cpp, and SPACE of pare_opt_x86/proofs.py
COPY_MIN = 4  # kCopyMin
WIDEN = "evis_seq_widen1to4_"
MODES = {"none": 0, "copy1": 1, "widen1to4": 4}  # copy_mode -> how far the target moves per turn


def answers(queries, budget_ms=60000):
    """What (Bitwuzla, Z3) say to the question that a proof fails with, or ("unsat", "unsat")."""
    r = solver.conclude("spoiled", lambda: list(queries), {}, budget_ms=budget_ms, jobs=1)
    return r.bitwuzla_status, r.z3_status


PROVED, REFUTED = ("unsat", "unsat"), ("sat", "sat")


# -- SD-1: a turn of the loop, by its contract ----------------------------------------------------------------------------------------

def both(b, asserts):
    """What (Bitwuzla, Z3) say to these terms of layer 1, all at once."""
    asserts = [t for t in asserts if t.op != "const" or not t.val]
    return answers([("terms", verify.smtlib(asserts, True))]) if asserts else REFUTED


class Turn:
    """One loop of a contract, and a line of the survey about it: {"loads", "set", "moves", "copy_mode", "copies"}."""

    def __init__(self, c, row):
        self.c, self.row, self.set, self.mode = c, row, members(row["set"]), row["copy_mode"]
        if not 0 < len(self.set) < 256 or self.mode not in MODES:
            raise No("no such set of bytes, or way of copying")
        self.v = v = recognize.View(c)
        b = self.b = v.b
        if len(v.phis) != len(row["moves"]):
            raise No("the contract carries other values than the loop")
        where = spots(c)
        mine = [a for a in v.loads if where.get(a.effect) == row["loads"]]
        if len(mine) != 1 or mine[0].bytes != 1:
            raise No("the contract has no such byte")
        self.byte, value = mine[0].value, lambda n: v.loop.value(n, v.step.memo, v.loop.frame)
        self.never, self.copy = [], None  # (what, its guard); (guard, address, value)
        for guard, addr, _, i in v.step.reads:
            if i == mine[0].effect:
                self.runs, self.at = guard, addr
            else:
                self.never.append((f"load {i}", guard))
        for guard, addr, val, i in v.step.writes:
            if c["effects"][i]["kind"] == "store" and where[i] == row["copies"] and self.copy is None:
                self.copy = guard, addr, val
            else:
                self.never.append((f"write {i}", guard))
        self.never += [(f"{e['kind']} {i}", value(e["guard"])) for i, e in enumerate(c["effects"]) if e["kind"] not in ("load", "store")]
        if (self.copy is None) != (self.mode == "none") or self.at is None or self.copy and self.copy[1] is None:
            raise No("the contract has no such copy, or no address")
        self.moves = [b.const(p.w, int(m) % 2 ** p.w) for p, m in zip(v.phis, row["moves"])]
        self.inside = b.eq(recognize.table_term(b, [int(x in self.set) for x in range(256)], 8, self.byte), b.const(8, 1))
        self.r = b.const(8, min(self.set))

    def fixed(self, t):
        """t for the smallest byte of the set."""
        return self.b.rebuild(t, {self.byte.id: self.r}, {})

    def later(self, t):
        """t one turn on: the values that are carried have moved. Nothing that is loaded may be in it."""
        b, k = self.b, self.b.sym("K", 64)
        return b.rebuild(t, {**{p.id: b.add(p, m) for p, m in zip(self.v.phis, self.moves) if p.op == "sym"}, k.id: b.add(k, b.const(64, 1))}, {})

    def hypotheses(self):
        """(what is so in every turn on a byte of the set, that no counter ends this one)"""
        return [*self.v.hyps, self.inside], [self.b.inv(self.fixed(x)) for x in self.v.step.exits]

    def goals(self):
        """[(name, hypotheses, goal)]"""
        b, v = self.b, self.v
        every, stays = self.hypotheses()
        known = {b.sym("K", 64).id}.union(*(b.symbols(p) for p in v.phis), *(b.symbols(v.loop.value(x["node"], {})) for x in self.c["live_ins"]))

        def counted(t):
            """t for one byte of the set, and with zero for all that is no counter, state or input. The goal is that this makes no difference: other things may stand
            in t, as what the ways have that this byte does not take, but t may not depend on them. What is left is what the plugin counts with."""
            t = self.fixed(t)
            return b.rebuild(t, {x.id: b.const(x.w, 0) for x in verify._closure([t]) if x.op == "sym" and x.id not in known}, {}) if not b.symbols(t) <= known else t
        out = [(f"exit {i} is up to the counters", every, b.eq(x, counted(x))) for i, x in enumerate(v.step.exits)]
        here = every + stays
        out.append(("the byte is read", here, self.runs))
        out.append(("whether it is read does not depend on it", [], b.eq(self.runs, counted(self.runs))))
        at = counted(self.at)
        out += [("the address does not depend on the byte", [], b.eq(self.at, at)), ("the address moves by one", here, b.eq(self.later(at), b.add(at, b.const(64, 1))))]
        for i, (n, p, m) in enumerate(zip(v.step.next, v.phis, self.moves)):
            out.append((f"value {i} moves by a constant", here, b.eq(n, b.add(p, m))))
            out.append((f"value {i} is that in the next turn", here, b.eq(self.later(p), b.add(p, m))))
        out += [(f"{what} never runs", here, b.inv(guard)) for what, guard in self.never]
        if self.copy:
            guard, addr, val = self.copy
            if val.w != 8 * MODES[self.mode]:
                raise No("a copy of another width")
            to = counted(addr)
            out += [("the copy runs", here, guard), ("it copies the byte", here, b.eq(val, b.zext(self.byte, val.w) if val.w > 8 else self.byte)), ("the target does not depend on the byte", here, b.eq(addr, to)),
                    ("the target moves on", here, b.eq(self.later(to), b.add(to, b.const(64, MODES[self.mode]))))]
        return out

    def possible(self):
        """Not vacuous: there is a turn that meets the premises, on the byte that stands for the set."""
        every, stays = self.hypotheses()
        return both(self.b, [*every, *stays, self.b.eq(self.byte, self.r)]) == REFUTED

    def prove(self):
        """(how many goals, the counts of the solvers), or No."""
        stats, goals = verify.Stats(), self.goals()
        if not self.possible():
            raise No("the turn that is assumed cannot happen, or a solver does not know")
        for name, hyps, goal in goals:
            if not verify.prove(self.b, hyps, goal, stats):
                raise No(f"not proved: {name}")
        return len(goals), stats

    def refuted(self):
        """The goals for which both solvers have a counterexample. For wrong claims."""
        return [name for name, hyps, goal in self.goals() if not verify.prove(self.b, hyps, goal, verify.Stats()) and both(self.b, [*hyps, self.b.inv(goal)]) == REFUTED]


# -- SD-2: memory and turns -------------------------------------------------------------------------------------------------------------

def apart(mode, fits=True, test=True):
    """What is so behind the test that the plugin puts in front of a copy: `emitApart`, `emitForwardApart` and kCopyMin <= k <= kCopyMax. Without one of its halves
    it is not so."""
    source, target, k, a, w = z.BitVecs("from to k a w", 64)
    small = [z.ULE(k - bv(COPY_MIN), bv(SPACE - COPY_MIN))] if fits else []
    d = target - source
    yield "k is at least 4", conj(*(small or [z.UGE(k, bv(1))]), z.Not(z.UGE(k, bv(COPY_MIN))))
    if mode == "widen1to4":
        size = k << 2
        given = small + ([z.UGE(d, k), z.UGE(-d, size)] if test else [])
        yield "4 k does not wrap", conj(*given, z.LShR(size, bv(2)) != k)
        yield "no byte is read that is written", conj(*given, z.ULT(a, k), z.ULT(w, size), source + a == target + w)
    else:  # turn w has written target + w before turn a > w reads
        given = small + ([z.Or(d == bv(0), z.UGE(d, k))] if test else [])
        yield "no byte is read after it was written", conj(*given, z.ULT(a, k), z.ULT(w, a), source + a == target + w)


def length(widths=(8, 16, 32, 64), steps=(1, 2, 4), off=0):
    """`Bound::emit`: in none of the turns t < count does the counter leave. A is the counter in the first turn, B what it is compared with, both any number, and the count is
    unsigned with the width of the counter. `off`: a count that is too large by so much, for a test."""
    for w in widths:
        a, b, t = z.BitVecs(f"first{w} limit{w} turn{w}", w)
        for s in steps:
            c, one, zero = bv(s, w), bv(1, w), bv(0, w)
            over = lambda x, s=s, c=c: x if s == 1 else z.UDiv(x, c)  # noqa: E731
            yield f"i{w} by {s}: == 0", conj(z.ULT(t, over(a) + bv(off, w)), a - c * t == zero)
            for down in (True, False):
                far = a - b if down else b - a
                now = a - c * t if down else a + c * t
                for strict in (True, False):
                    has = {(True, True): z.UGE(a, b), (True, False): z.UGT(a, b), (False, True): z.ULE(a, b), (False, False): z.ULT(a, b)}[down, strict]
                    count = z.If(has, over(far if strict else far - one) + one, zero) + bv(off, w)
                    leaves = {(True, True): z.ULT(now, b), (True, False): z.ULE(now, b), (False, True): z.UGT(now, b), (False, False): z.UGE(now, b)}[down, strict]
                    yield f"i{w} {'down' if down else 'up'} by {s}{'' if strict else ', or equal'}", conj(z.ULT(t, count), leaves)


def moves(widths=(1, 8, 16, 32, 64), flags=False):
    """SD-4. x + k c, and one more turn: that is x + (k + 1) c, whatever wraps. With `flags`: that the sum does not wrap either, which nuw would claim, and which is wrong."""
    for w in widths:
        x, k, c = z.BitVecs(f"x{w} k{w} c{w}", w)
        if flags:
            yield f"i{w}: no wrap", z.Not(z.BVAddNoOverflow(x, k, False))
            continue
        yield f"i{w}: one more turn", (x + k * c) + c != x + (k + bv(1, w)) * c
        yield f"i{w}: no turn", x + bv(0, w) * c != x


# -- SD-3: which bytes the class stops at -----------------------------------------------------------------------------------------------

def numbers(rows):
    return [bv(int.from_bytes(r, "little"), 128) for r in rows]


def tables(name, rows, idle):
    """The one byte that the class with these rows treats otherwise than the set does. `scan` ties the machine code of the class to `P.stops`, for all rows."""
    b = z.BitVec("b", 8)
    inside = solver.lookup([int(x in idle) for x in range(256)], b, 1) == bv(1, 1)
    yield "stops where it should", P.stops(name, numbers(rows), b) == inside
    for i, want in P.CONSTANT.get(name, {}).items():
        yield f"row {i} is what the text takes for granted", numbers(rows)[i] != bv(int.from_bytes(bytes([want]) * 16, "little"), 128)
    for i, r in enumerate(rows):
        if name.startswith("eq") or name == "range":
            yield f"row {i} has one value", numbers([r])[0] != z.Concat(*[bv(r[0], 8)] * 16)


# -- SD-3: the search, as it is called ------------------------------------------------------------------------------------------------------

def search_text(name, rows, inside=None):
    """`searchBody` in evis_seq_subset_scan.cpp, letter by letter. The parsers have the same one."""
    before = "\n    push rcx\n    push rdx\n" + "".join(f"    vbroadcasti128 ymm{3 + i}, xmmword ptr [rip + .Lrow{i}]\n" for i in range(len(rows)))
    behind = "".join(f".Lrow{i}:\n    .byte {','.join(map(str, r))}\n" for i, r in enumerate(rows))
    text = kernels.texts()["kRun"]
    text = text.replace("@CLASS@", kernels.texts()["kClass_" + name]) if inside is None else re.sub("@CLASS@", inside, text)
    return before + text + "    pop rdx\n    pop rcx\n    vzeroupper\n    ret\n" + ("    .p2align 4\n" + behind if behind else "")


def search_name(name, rows):
    """What the program calls it."""
    return f"evis_seq_run_{name}_{hashlib.sha256(search_text(name, rows).encode()).hexdigest()[:16]}"


@functools.lru_cache(None)
def search_code(name, rows):
    """(code, {start: end} of each copy of the class)"""
    count = [0]

    def marked(_):
        count[0] += 1
        return f".Lin{count[0]}:{kernels.texts()['kClass_' + name]}.Lout{count[0]}:"
    code, at = elf.assemble("search", search_text(name, rows, marked))
    require(code == elf.assemble("search", search_text(name, rows))[0], "labels changed the code")
    return code, {at[f".Lin{i}"]: at[f".Lout{i}"] for i in range(1, count[0] + 1)}


class Search(P.Skeleton):
    """`Skeleton` proves the text that stands in line. This is the function around it: rows from behind its code, two registers on the stack, everything but rax as it was.
    The copies of the class are those of `class_claims`, byte for byte, and what they mean is taken from there."""

    def __init__(self, name, rows, code=None):
        self.name, self.rows = name, [int.from_bytes(r + r, "little") for r in rows]
        mine, self.spots = search_code(name, tuple(rows))
        self.code = mine if code is None else code
        proved = P.scan_code(name)
        text = {proved[0][a:b] for a, b in proved[1]}
        require(len(text) == 1 and {self.code[a:b] for a, b in self.spots.items()} == text, "a class that is not the one that is proved")
        self.ins, self.claims, self.count, self.first = I.Program(self.code).ins, [], 0, None
        self.p, self.n, self.j, self.stop = z.BitVec("p", 64), z.BitVec("n", 64), z.BitVec("j", 64), z.Bool("stop")
        self.base = z.BitVec("code", 64)
        heads = {i.near_branch_target for i in self.ins.values() if i.is_jcc_short_or_near and i.near_branch_target <= i.ip}
        require(len(heads) == 1, "not one loop")
        self.head = heads.pop()

    class Memory(P.Skeleton.Memory):
        """Blocks for the bytes that are looked at, the code with its rows, and a stack of which only what was pushed is known."""

        def __init__(self, proof, walked, stack=None):
            super().__init__(proof, walked)
            self.stack = dict(stack or {})

        def fork(self):
            other = Search.Memory(self.proof, self.walked, self.stack)
            other.blocks = dict(self.blocks)
            return other

        def code_address(self, offset):
            return self.proof.base + bv(offset)

        def off(self, st, addr, base):
            d = z.simplify(addr - base)
            if not z.is_bv_value(d):
                return None
            self.proof.owe("address", st, addr == base + d)
            return d.as_signed_long()

        def load(self, st, addr, n, align, ip):
            me = self.proof
            if (at := self.off(st, addr, me.base)) is not None:
                require(0 <= at <= len(me.code) - n and align == 1, "a row outside of the function")
                return bv(int.from_bytes(me.code[at:at + n], "little"), 8 * n)
            if (at := self.off(st, addr, me.entry.gpr[X.RSP])) is not None:
                require(n == 8 and at in self.stack, "something is popped that was not pushed")
                return self.stack[at]
            return super().load(st, addr, n, align, ip)

        def store(self, st, addr, n, value, align, ip):
            at = self.off(st, addr, self.proof.entry.gpr[X.RSP])
            require(at is not None and n == 8 and -128 <= at < 0, "a search that writes")
            self.stack[at] = value

    def changing(self):
        return {X.RAX, X.RCX, X.RDX}, P.clobbers()[self.name]

    def mask(self, st, end):
        for i, row in enumerate(self.rows):
            require(z.eq(z.simplify(st.vec[3 + i]), bv(row, 256)), f"ymm{3 + i} does not hold its row")
        return super().mask(st, end)

    def run(self):
        st = X.State.symbolic("at_entry_", Search.Memory(self, bv(0)))
        st.gpr[X.RDI], st.gpr[X.RSI] = self.p, self.n
        self.entry = st.fork()
        self.walk(0, st, None)
        require(self.first is not None, "no loop")
        rcx, loop = z.BitVec("rcx", 64), self.first.fork()  # any turn of the loop: what it changes may be anything that the invariant allows
        general, vectors = self.changing()
        for i in general:
            loop.gpr[i] = self.fresh("head", 64)
        for i in vectors:
            loop.vec[i] = self.fresh("head", 256)
        for f in X.FLAGS:
            loop.flags[f] = z.Bool(f"head.{f}")
        loop.gpr[X.RCX], loop.env.walked, loop.pc = rcx, rcx - self.p, self.invariant(rcx)
        self.walk(self.head, loop, rcx)
        return self.claims

    def walk(self, ip, st, rcx):
        work = [(ip, st, True)]
        while work:
            ip, st, first = work.pop()
            if ip == self.head and not first:
                self.owe("invariant", st, conj(*self.invariant(st.gpr[X.RCX])))
                if rcx is not None:
                    self.owe("ends", st, z.UGT(st.gpr[X.RCX] - self.p, rcx - self.p))
                self.first = self.first or st.fork()
                general, vectors = self.changing()
                same = [(a, b) for i, (a, b) in enumerate(zip(st.gpr, self.first.gpr)) if i not in general] + [(a, b) for i, (a, b) in enumerate(zip(st.vec, self.first.vec)) if i not in vectors]
                require(all(z.eq(a, b) for a, b in same) and st.env.stack.keys() == self.first.env.stack.keys() and all(z.eq(v, self.first.env.stack[k]) for k, v in st.env.stack.items())
                        and st.dirty == self.first.dirty, "two ways to the loop with different registers")
                continue
            if ip == "ret":
                k = st.gpr[X.RAX]
                self.owe("result", st, conj(z.ULE(k, self.n), z.Implies(z.ULT(self.j, k), z.Not(self.stop))))
                self.owe("gives back", st, conj(*[st.gpr[i] == self.entry.gpr[i] for i in range(16) if i != X.RAX]))
                require(not st.dirty, "a ymm register is dirty at ret: missing vzeroupper")
                continue
            if ip in self.spots:
                work.append((self.mask(st, self.spots[ip]), st, False))
                continue
            ins = self.ins[ip]
            if rcx is not None and ins.mnemonic in (M.VMOVDQA, M.VMOVDQU):  # as in Skeleton
                self.owe("reached", st, z.ULT(st.env.walked, self.n))
                st.pc.append(z.ULE(st.env.walked, bv(SPACE)))
            outs = X.execute(st, ins)
            for cond, target in outs:
                branch = st.fork() if len(outs) > 1 else st
                if cond is not None:
                    branch.pc.append(cond)
                work.append((target, branch, False))


# -- SD-3: 8 to 32 bits -----------------------------------------------------------------------------------------------------------------

def _tool(*command):
    lib = subprocess.run(["rustc", "--print", "sysroot"], capture_output=True, text=True).stdout.strip() + "/lib"
    r = subprocess.run([str(x) for x in command], capture_output=True, text=True, env={**{k: v for k, v in os.environ.items() if not k.startswith(("EVIS_", "PARE_"))}, "LD_LIBRARY_PATH": lib})
    if r.returncode:
        raise SystemExit(f"{' '.join(map(str, command))[:300]}\n{r.stderr[-2000:]}")
    return r.stdout


@functools.lru_cache(None)
def compiled(plugin=None):
    """(name of the kernel in this libevis.so, {pipeline: its machine code}). Raises SystemExit if the plugin has none."""
    plugin = plugin or kernels.lower.libevis(True)
    with tempfile.TemporaryDirectory() as d:
        d, out, names = Path(d), {}, set()
        (d / "stub.ll").write_text(P.STUB)
        for how, passes in (("O3", ",default<O3>"), ("as it is", "")):  # LLVM's own pipeline runs over it in a program
            _tool(P.LLVM / "opt", f"-load-pass-plugin={plugin}", f"-passes=evis-seq-kernels{passes}", d / "stub.ll", "-o", d / "k.bc")
            _tool(P.LLVM / "llc", "-O3", "-mcpu=raptorlake", "-function-sections", "-filetype=obj", d / "k.bc", "-o", d / "k.o")
            found = re.findall(rf"\b{WIDEN}[0-9a-f]{{16}}\b", _tool("nm", "--defined-only", d / "k.o"))
            if len(set(found)) != 1:
                raise SystemExit(f"{plugin} has no kernel {WIDEN}*: seq_subset_scan is not wired into it")
            names |= set(found)
            if "R_X86_64" in _tool("objdump", "-r", "-j", f".text.{found[0]}", d / "k.o"):
                raise SystemExit("the kernel refers to something outside of itself")
            _tool("objcopy", "-O", "binary", f"--only-section=.text.{found[0]}", d / "k.o", d / "k.bin")
            out[how] = (d / "k.bin").read_bytes()
    require(len(names) == 1, "one name for two kernels")
    return names.pop(), out


class Widen:
    """to[i] = from[i] for i < k. One i = j that is held fixed stands for all, as in `parsers.Copy`: `old` is what from[j] held at the start and `now` what to[j] holds, 32 bits.
    A block that is loaded is a value nobody knows, except that it has `old` where it covers byte j: right if nothing was stored under it, which is claimed each time.
    Every load lies in from[0 .. k), every store in to[0 .. 4 k)."""

    def __init__(self, code):
        self.code, self.ins, self.claims, self.count = code, I.Program(code).ins, [], 0
        self.d, self.s, self.k, self.j = z.BitVecs("to from k j", 64)
        self.old, self.size = z.BitVec("old", 8), self.k << 2
        gap = self.d - self.s
        self.given = [z.UGE(self.k, bv(COPY_MIN)), z.ULE(self.k, bv(SPACE)), z.ULT(self.j, self.k), z.UGE(gap, self.k), z.UGE(-gap, self.size)]
        heads = {i.near_branch_target for i in self.ins.values() if i.is_jcc_short_or_near and i.near_branch_target <= i.ip}
        require(len(heads) == 1, "not one loop")
        self.head = heads.pop()

    def fresh(self, what, bits=None):
        self.count += 1
        return z.Bool(f"{what}.{self.count}") if bits is None else z.BitVec(f"{what}.{self.count}", bits)

    def owe(self, what, st, goal):
        self.claims.append((f"widen: {what}.{len(self.claims)}", conj(*self.given, *st.pc, z.Not(goal))))

    class Memory(X.Env):
        def __init__(self, proof, now, stored=()):
            self.proof, self.now, self.stored = proof, now, list(stored)

        def fork(self):
            return Widen.Memory(self.proof, self.now, self.stored)

        def fresh(self, name, bits=None):
            return self.proof.fresh(name, bits)

        def load(self, st, addr, n, align, ip):
            me, at = self.proof, addr - self.proof.s
            require(align == 1, "an aligned load")
            me.owe(f"load inside@{ip:#x}", st, conj(z.ULE(bv(n), me.k), z.ULE(at, me.k - bv(n))))
            for start, size in self.stored:
                a, b = me.fresh("a", 64), me.fresh("b", 64)
                me.owe(f"nothing stored under the load@{ip:#x}", st, z.Implies(conj(z.ULT(a, bv(n)), z.ULT(b, size)), addr + a != me.d + start + b))
            block = me.fresh("block", 8 * n)
            byte = X.mux([byte_of(block, i) for i in range(n)], extract(n.bit_length() - 2, 0, me.j - at))
            st.pc.append(z.Implies(z.ULT(me.j - at, bv(n)), byte == me.old))
            return block

        def store(self, st, addr, n, value, align, ip):
            me, at, lanes = self.proof, addr - self.proof.d, n // 4
            require(align == 1 and n in (16, 32), "a store of another form")
            me.owe(f"store inside@{ip:#x}", st, conj(z.ULE(bv(n), me.size), z.ULE(at, me.size - bv(n)), at & bv(3) == bv(0)))
            lane = me.j - z.LShR(at, bv(2))
            self.now = z.If(z.ULT(lane, bv(lanes)), X.mux([extract(32 * i + 31, 32 * i, value) for i in range(lanes)], extract(lanes.bit_length() - 2, 0, lane)), self.now)
            self.stored.append((at, bv(n)))

    def invariant(self, i, now):
        """At the head of the loop: the first i are done, and a whole block fits behind them."""
        return [z.ULE(i, self.k - bv(8)), z.Implies(z.ULT(self.j, i), now == z.ZeroExt(24, self.old))]

    def turn(self, st):
        """The general registers that a turn of the loop changes. The machine code does not say which of them counts."""
        ip, probe = self.head, st.fork()
        saved, self.claims = self.claims, []
        while True:
            outs = X.execute(probe, self.ins[ip])
            back = [t for _, t in outs if t == self.head]
            if back:
                break
            require(len(outs) == 1, "a loop with more than one way through")
            ip = outs[0][1]
        self.claims = saved
        return [i for i in range(16) if not z.eq(probe.gpr[i], st.gpr[i])]

    def run(self):
        st = X.State.symbolic("at_entry_", Widen.Memory(self, z.BitVec("before", 32)))
        st.gpr[X.RDI], st.gpr[X.RSI], st.gpr[X.RDX] = self.d, self.s, self.k
        self.entry, work, seen = st.fork(), [(0, st, True)], None
        while work:
            ip, st, outside = work.pop()
            if ip == self.head:
                if outside:
                    require(seen is None and not st.env.stored, "the loop is entered twice, or after a store")
                    changed = self.turn(st)
                    require(len(changed) == 1, "more than one counter")
                    seen, count = st.fork(), changed[0]
                self.owe("invariant", st, conj(*self.invariant(st.gpr[count], st.env.now)))
                if not outside:
                    self.owe("ends", st, z.UGT(st.gpr[count], i))
                    require(all(z.eq(a, b) for n, (a, b) in enumerate(zip(st.gpr, seen.gpr)) if n != count), "another register changes")
                    continue
                i, now = z.BitVec("i", 64), z.BitVec("now", 32)  # any turn
                st.gpr[count], st.env.now = i, now
                for v in range(16):
                    st.vec[v] = self.fresh("vector", 256)
                for f in X.FLAGS:
                    st.flags[f] = z.Bool(f"flag.{f}")
                st.env.stored = [(bv(0), i << 2)]
                st.pc += self.invariant(i, now)
                st.dirty = True
            elif ip == "ret":
                self.owe("result", st, st.env.now == z.ZeroExt(24, self.old))
                self.owe("gives back", st, conj(*[st.gpr[r] == self.entry.gpr[r] for r in X.CALLEE_SAVED]))
                require(not st.dirty or not self.wide(), "a ymm register is dirty at ret: missing vzeroupper")
                continue
            outs = X.execute(st, self.ins[ip])
            for cond, target in outs:
                branch = st.fork() if len(outs) > 1 else st
                if cond is not None:
                    branch.pc.append(cond)
                work.append((target, branch, outside and ip != self.head))
        require(seen is not None, "no loop")
        return self.claims

    def wide(self):
        """Has the function no vzeroupper at all? Then a ymm register would stay dirty on some way; the ways that use xmm alone never made one so."""
        return True


def widen_each(code, most=40):
    """The same for each k from 4 to `most`, one after the other, with memory byte by byte (`I.Bounded`): an access outside of from[0 .. k) or to[0 .. 4 k) ends the proof."""
    program = I.Program(code)
    for k in range(COPY_MIN, most + 1):
        source, target = z.BitVecs("from to", 64)
        proof = I.Bounded(program, f"k = {k}", {X.RDI: target, X.RSI: source, X.RDX: bv(k)}, [I.Region("from", source, k), I.Region("to", target, 4 * k, writable=True)])
        ways = 0
        for st in proof.paths():
            ways += 1
            for i in range(k):
                proof.claim(f"to[{i}]", st, st.env.read("to", 4 * i, 4) == z.ZeroExt(24, st.env.initial("from", i, 1)))
        require(ways == 1, "more than one way for one length")
        yield from proof.queries()


# -- SD-4: poison ---------------------------------------------------------------------------------------------------------------------------

def poison(c):
    """What the gate asks for before anything may be done with this contract, and why the rewrite gives it: [(need, by)]. Raises No if the gate refuses.

    A byte that was never written: the loop may take another number at each look, the kernel looks once and takes one, and the loop may take that one each time.
    Any other value: the test in front of the loop freezes what it looks at, and the loop itself branches on it in the first turn that is skipped, or it would not be
    skipped. Carried values are moved as they are, not looked at."""
    ruling = noundef_gate.judge(c)
    if ruling.refused:
        raise No("noundef: " + "; ".join(ruling.refused)[:200])
    nodes, out = c["body"]["nodes"], []
    for n in ruling.requires:
        if n.kind != "initialized":
            raise No(f"noundef: {n.text}")
        loads = all(nodes[i]["op"] == "load" for i in n.nodes)
        if not loads and any("a" in nodes[i] for i in n.nodes):  # neither a load nor something from outside of the turn
            raise No(f"noundef: {n.text}")
        out.append((n.text, "the kernel looks at each byte once" if loads else "frozen in front of the loop"))
    return out


# -- instructions ------------------------------------------------------------------------------------------------------------------------------

def instructions():
    """Every instruction of the kernel that widens and of the functions around the searches -> its bytes. Those inside of a search are in `parsers.instructions`."""
    show, out = iced.Formatter(iced.FormatterSyntax.INTEL), {}
    some = (kernels.tables(range(128)), kernels.tables(set(range(256)) - {1, 2, 17, 200}))
    for code in [*compiled()[1].values(), *[search_code(n, tuple(rows))[0] for n, rows in some]]:
        for i in I.Program(code).ins.values():
            text = show.format(i) if not i.is_ip_rel_memory_operand else re.sub(r"\[[^]]*\]", "[rip]", show.format(i))
            out.setdefault(text, code[i.ip:i.ip + i.len])
    return out


def against_cpu(trials=300):
    """`X` against this processor, on random registers and memory."""
    from pare_x86_audit import binary_check
    mc = binary_check.private("pare_x86_core.model_check")
    mc.X = X
    return mc.check_instructions(list(instructions().values()), trials)


FORMAL = """vpmovzxbd ymm0, xmm1 | vpmovzxbd xmm0, xmm1 | xor ecx, ecx | add rcx, 8 | cmp rcx, r8; setb al | cmp rcx, r8; setbe al | cmp rcx, 7; setbe al | cmp rcx, 8; setb al
lea rcx, [r8 - 8] | lea rcx, [r8 - 4] | add rcx, -8 | add rcx, -4"""
ONLY_CPU = {"push", "pop", "ret", "nop", "vmovdqu", "vmovdqa", "vbroadcasti128", "vzeroupper"}  # memory or control: compared with the processor alone


def against_model():
    """The instructions of the kernel that widens against x86-model in AnTT: ({case: None or the complaint}, {case: was a wrong claim refused})."""
    from pare_x86_audit import binary_check
    Q = binary_check.private("pare_opt_x86.proofs")
    code = {i.ip: i for c in compiled()[1].values() for i in I.Program(c).ins.values()}
    show = iced.Formatter(iced.FormatterSyntax.INTEL)
    Q.FORMAL, Q.MEMORY_OR_CONTROL, Q.instructions = FORMAL, ONLY_CPU, lambda: {show.format(i): b"" for i in code.values()}
    return Q.against_model()


# -- all of it -----------------------------------------------------------------------------------------------------------------------------------

@functools.lru_cache(None)
def prover():
    """The digest of the files that prove."""
    return hashlib.sha256((Path(__file__).read_text() + parsers.prover()).encode()).hexdigest()


def subject(task):
    """The machine code that a proof is about."""
    kind, arg = task
    if kind == "search":
        return search_code(arg[0], tuple(bytes.fromhex(r) for r in arg[1]))[0]
    if kind in ("widen", "widen each"):
        return compiled()[1][arg]
    if kind == "cpu":
        return P.processor() + b"".join(sorted(instructions().values()))
    return b""


def queries(task):
    kind, arg = task
    if kind == "tables":
        name, rows, idle = arg
        return tables(name, [bytes.fromhex(r) for r in rows], members(idle))
    if kind == "search":
        return Search(arg[0], [bytes.fromhex(r) for r in arg[1]]).run()
    return {"widen": lambda: Widen(subject(task)).run(), "widen each": lambda: widen_each(subject(task)), "apart": lambda: apart(arg), "length": length, "moves": moves}[kind]()


def one(task):
    """A row about one proof, done now."""
    kind, arg = task
    began = time.time()
    if kind in ("scan", "copy"):  # what the parsers have proved about the same text is theirs to remember
        row = parsers.one(task)
        if row["proved"]:
            solver.keep("pare_opt_parsers", parsers.proof_key(task), parsers.OUT / "proofs", row)
        return row
    name = f"{kind} {arg if isinstance(arg, str) else arg[0] if arg else ''}".strip()
    if kind == "cpu":
        r = against_cpu()
        return {"name": f"{r['instructions']} instructions on this processor", "proved": not r["mismatches"], "queries": r["runs"], "seconds": round(time.time() - began, 1), "why": r["mismatches"]}
    r = solver.conclude(name, lambda: list(queries(task)), {"code": hashlib.sha256(subject(task)).hexdigest()})
    return {"name": name, "proved": r.verified, "queries": r.details.get("queries", 0), "seconds": round(time.time() - began, 1), "why": r.details.get("error") or r.details.get("failed") or ""}


def key(task):
    if task[0] in ("scan", "copy"):
        return parsers.proof_key(task)
    return hashlib.sha256(json.dumps(["subset_scan", task, prover(), solver.solver_versions(), subject(task).hex()]).encode()).hexdigest()


def ensure(tasks):
    """{task: row}. Only what is new is proved. Raises No if one of them fails."""
    rows = {}
    for t in dict.fromkeys(tasks):
        shared = ("pare_opt_parsers", key(t), parsers.OUT / "proofs") if t[0] in ("scan", "copy") else ("evis_subset_scan", key(t), OUT / "proofs")
        row = solver.recall(*shared)
        if not (row and row.get("proved") is True):
            row = one(t)
            if row["proved"]:
                solver.keep(*shared, row)
        if not row["proved"]:
            raise No(f"not proved: {row['name']}: {row['why']}"[:300])
        rows[t] = row
    return rows


GENERAL = [("length", None), ("moves", None)]


def needed(name, rows, idle, mode):
    """The proofs that a plan with this class, these rows (hex), this set (hex) and this way of copying rests on."""
    out = [*GENERAL, ("scan", name), ("tables", (name, rows, idle)), ("search", (name, rows))]
    if mode != "none":
        out.append(("apart", mode))
    if mode == "copy1":
        out.append(("copy", None))
    if mode == "widen1to4":
        out += [(kind, how) for how in compiled()[1] for kind in ("widen", "widen each")]
    return out


def main(argv):
    ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)  # PR_SET_DUMPABLE, 0
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("kinds", nargs="*", help="only these, so that parts can run side by side")
    a = a.parse_args(argv)
    low, few = frozenset(range(128)), frozenset(range(128)) - frozenset(b"\t\n\r\"\\")
    sets = {"sign": low, "eq1": frozenset(range(256)) - {0}, "eq2": frozenset(range(256)) - {34, 50}, "eq3": frozenset(range(256)) - {1, 17, 33}, "range": frozenset(range(48, 58)), "nib": frozenset(range(256)) - set(b"\t\n\r\"\\"),
            "high": few, "low": frozenset(range(256)) - set(b"\"2BR"), "full": frozenset(range(48, 58)) | {200, 201, 220}}
    tasks = [("cpu", None), ("copy", None), ("apart", "copy1"), *needed_all(sets), *[(k, how) for how in compiled()[1] for k in ("widen", "widen each")], ("apart", "widen1to4")]
    ok, wanted = True, lambda kind: not a.kinds or kind.split()[0] in a.kinds
    for t in (t for t in dict.fromkeys(tasks) if wanted(t[0])):
        r = one(t)
        ok &= r["proved"]
        print(f"{'proved' if r['proved'] else 'FAILED':7} {r['name']:44} {r['queries']:6} queries {r['seconds']:6.1f} s  {r['why'] or ''}", flush=True)
    if wanted("model"):
        agreed, refused = against_model()
        for k, why in agreed.items():
            if why or not refused[k]:
                print(f"x86-model  {k}: {why or 'a wrong claim was not refused'}")
        print(f"x86-model agrees with this processor on {sum(v is None for v in agreed.values())} of {len(agreed)} cases, and refuses {sum(refused.values())} wrong claims")
        ok &= all(v is None for v in agreed.values()) and all(refused.values())
    return 0 if ok else 1


def needed_all(sets):
    """The tasks for one set of each class."""
    for name, idle in sets.items():
        rows = _rows_of(name, idle)
        yield from needed(name, tuple(r.hex() for r in rows), packed(idle), "none")


def packed(idle):
    """A set as the survey writes it."""
    raw = bytearray(32)
    for x in idle:
        raw[x // 8] |= 1 << x % 8
    return raw.hex()


def _rows_of(name, idle):
    from pare_opt_parsers import subset_scan
    return subset_scan.rows_for(name, idle)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

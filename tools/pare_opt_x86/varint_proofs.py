#!/usr/bin/env python3
"""Proofs behind seq_varint_decode of llvm-plugin/evis/evis_seq_varint.cpp: up to four numbers of one to four bytes at a time, where the highest bit of a
byte says that another one follows. Bitwuzla and Z3 both have to agree to everything.

    python3 -B tools/pare_opt_x86/varint_proofs.py [--no-model] [--sink decode_u32]

  kernel    V1. The machine code, as LLVM's assembler makes it of the text in the plugin and iced-x86 reads it back, table included. For each of the 256
            masks of continuation bits and all other bits of 16 bytes: it goes on by exactly the numbers that `spec` says, writes (or adds, or xors)
            them and nothing else, reads the 16 bytes and nothing else, and those only if they are in the page of the first one.
            Also the way in, the way out, the 16 numbers of one byte, and the number that is read byte by byte at the end of a page.
  bound     V2. The one number that the plugin computes for all tests on the input is never larger than what any of them allows.
  turn      V0. A turn of the contract of layer 1 does the same as one number of `spec`, in both forms: a loop in a loop, and one loop. `check`

One number of `spec` is `number(..)`: the 7 low bits of each byte, the first one lowest. V0 and V1 both compare with this function, and that is what
makes c numbers of the kernel c turns of the loop.

What the instructions mean comes from `pare_x86_core/x86sem.py`. `against_cpu` compares every instruction of the kernels with this processor, and
`against_model` those on registers with x86-model.

Not proved: that LLVM calls the kernel as it was told to (arguments, results, preserve_most), and what `lowerVarint` puts around the call.
`tools/test_evis_seq_varint.py` runs compiled loops for that reason.
"""
import argparse
import concurrent.futures
import ctypes
import functools
import hashlib
import json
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
from pare_contract import verify  # noqa: E402
from pare_opt_x86 import planner, proofs  # noqa: E402
from pare_opt_x86_ext import machine, reduce_proofs  # noqa: E402  its instructions are in X as well
from pare_x86_core import solver  # noqa: E402
from pare_x86_core.solver import bv, conj, disj, extract, require  # noqa: E402

I, X, M = proofs.I, proofs.X, proofs.M  # noqa: E741
assert machine.X is X
SOURCE = ROOT / "llvm-plugin/evis/evis_seq_varint.cpp"
OUT = ROOT / "target/pare-opt-x86"
MOST, WINDOW, LOAD, LANES = 4, 8, 16, 4  # the constants of the same names in the plugin
SINKS = ("decode_u32", "decode_u64", "sum_add", "sum_xor")
BUDGET_MS = 60000


# -- the text of a kernel --------------------------------------------------------------------------------------------------

@functools.lru_cache(None)
def source():
    """(the frame, {sink: its parts}) as they stand in the plugin"""
    text, raw = SOURCE.read_text(), r'R"ASM\((.*?)\)ASM"'
    frame = re.findall(r"kVarint\[\] = " + raw + ";", text, re.S)
    rows = {m[1]: re.findall(raw, m[2], re.S) for m in re.finditer(r'\{"(\w+)",((?:\s*R"ASM\(.*?\)ASM",?)+)\}', text, re.S)}
    require(len(frame) == 1 and set(rows) == set(SINKS) and all(len(r) == 6 for r in rows.values()), "the kernels in the plugin have another form")
    sizes = {n: int(v) for n, v in re.findall(r"constexpr unsigned (\w+) = (\d+);", text)}
    require((sizes["MostBytes"], sizes["Window"], sizes["LoadBytes"], sizes["Lanes"]) == (MOST, WINDOW, LOAD, LANES), "the kernels in the plugin have other sizes")
    return frame[0], rows


def whole(mask):
    """[(first byte, bytes)] of the numbers that stand in the first 8 bytes, at most 4 and up to one that is longer than 4 bytes or not complete"""
    out, at = [], 0
    while len(out) < LANES:
        size = next((k + 1 for k in range(MOST) if at + k < WINDOW and not mask >> at + k & 1), None)
        if size is None:
            break
        out.append((at, size))
        at += size
    return out


EQUAL = {0xB6DB: 3, 0x7777: 4}  # masks of 16 bytes with nothing but numbers of this size, of which the kernel takes four. 0x5555 is entry 0x55 without a look into the table


def entry(mask, twice):
    """VARINT_LUT[mask]: (bytes, numbers, 16 places). This is what the plugin computes in `lutEntry`, written down once more."""
    some = whole(mask)
    n, places = len(some), [0x80] * 16
    for lane in range(LANES):
        i = n + lane - LANES if twice and n >= 2 and lane >= 2 else lane
        if i < n:
            first, size = some[i]
            places[4 * lane:4 * lane + size] = range(first, first + size)
    return sum(size for _, size in some), n, places


def text(sink):
    """The text of `kernelText` in the plugin, letter for letter: a plan has its hash."""
    frame, rows = source()
    for mark, part in zip(("@BEGIN@", "@WRITE@", "@SINGLES@", "@PUT@", "@END@", "@RETURN@"), rows[sink]):
        require(frame.count(mark) == 1, f"{mark} does not stand in the kernel once")
        frame = frame.replace(mark, part.strip("\n"))
    lut = [entry(m, sink.startswith("decode_")) for m in range(256)]
    equal = [[i // 4 * size + i % 4 if i % 4 < size else 0x80 for i in range(16)] for size in (3, 4)]
    return (frame + "    .p2align 4, 204\n.Lshuffles:\n" + "".join("    .byte " + ",".join(map(str, p)) + "\n" for p in [p for _, _, p in lut] + equal)
            + ".Lcounts:\n" + "".join(f"    .byte {b},{n}\n" for b, n, _ in lut) + ".Lfields:\n    .long 127,32512,8323072,2130706432\n")


def digest(sink):
    return hashlib.sha256(text(sink).encode()).hexdigest()


def symbol(sink):
    return f"evis_seq_varint_{sink}_{digest(sink)[:16]}"


@functools.lru_cache(None)
def assembled(sink):
    """(machine code with the table behind it, {label: place}), by the assembler that LLVM uses for module assembly"""
    def make(d, name, body):
        (d / f"{name}.s").write_text(".intel_syntax noprefix\n.text\n" + body)
        subprocess.run([proofs.LLVM / "llvm-mc", "-triple=x86_64-unknown-linux-gnu", "-filetype=obj", d / f"{name}.s", "-o", d / f"{name}.o"], check=True)
        require("R_X86_64" not in subprocess.check_output(["objdump", "-r", d / f"{name}.o"], text=True), "the kernel needs something from outside")
        subprocess.run(["objcopy", "-O", "binary", "--only-section=.text", d / f"{name}.o", d / f"{name}.bin"], check=True)
        return (d / f"{name}.bin").read_bytes()
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        code = make(d, "kernel", text(sink))
        require(make(d, "names", text(sink).replace(".L", "at_")) == code, "labels changed the code")
        names = subprocess.check_output(["nm", d / "names.o"], text=True)
    return code, {n[3:]: int(at, 16) for at, _, n in map(str.split, names.splitlines()) if n.startswith("at_")}


# -- what a number is ----------------------------------------------------------------------------------------------------------

def number(low, first, size, w):
    """The number in the bytes first .. first + size - 1. `low`: the 7 low bits of each byte"""
    out = bv(0, w)
    for t in range(size):
        out = out | z.ZeroExt(w - 7, low[first + t]) << bv(7 * t, w)
    return out


# -- V1: the kernel ---------------------------------------------------------------------------------------------------------

def valid(goal, given):
    """Does Z3 think so? Only to choose what to claim"""
    s = z.Solver()
    s.add(*given, z.Not(goal))
    return s.check() == z.unsat


class Memory(I.RegionEnv):
    """The 16 bytes at the input may only be read where the loop reads as well, or in the same page as its next byte."""

    def __init__(self, ctx, regions, cursor=None, hyps=(), tag=""):
        super().__init__(ctx, regions, cursor, hyps, tag)
        self.read_there = False

    def fork(self):
        other = Memory(self.ctx, (), self.cursor, self.hyps, self.tag)
        other.regions, other.written, other.read_there = self.regions, dict(self.written), self.read_there
        return other

    def load(self, st, addr, n, align, ip):
        found = self.place(addr, n)
        if found and found[0].name == "in":
            base, at = found[0].base, found[1]
            self.read_there = True
            last = z.LShR(base + bv(at + n - 1), bv(12)) == z.LShR(base, bv(12))
            before = [X.msb(self.read("in", i, 1)) for i in range(at)]
            self.ctx.emit(f"page@{ip:#x}", self.hyps + st.pc, disj(last, conj(*before)) if n == 1 and at < MOST else last)
        return super().load(st, addr, n, align, ip)


class Kernel(I.Obligations):
    """The kernel cut into parts: to the head of its loop, from there to the two ways of reading, from each of them to the head or to the end, and
    out. What holds at the head: rdi is the next byte, rsi the next place or the sum, rdx and rcx what is left of both, and the constants
    are in their registers. Every part gives the next state from the last one, for all of them."""

    KEPT = (X.RBX, X.RBP, X.RSI, X.RDI, X.R8, X.R9, X.R10, X.R12, X.R13, X.R14, X.R15)  # by preserve_most, besides rcx where it has no result

    def __init__(self, sink, code=None, name=None):
        plain, self.at = assembled(sink)
        super().__init__(I.Program(plain if code is None else code), name or sink)
        self.sink, self.stores, self.w = sink, sink.startswith("decode_"), 32 if sink == "decode_u32" else 64
        self.p, self.o, self.n, self.k = z.BitVecs("in out bytes_left numbers_left", 64)
        self.base, self.sum = z.BitVec("code", 64), z.BitVec("lanes", 256)
        self.regions = [I.code_region(self.prog.code, self.base), I.Region("in", self.p, LOAD), I.Region("out", self.o, 64 * self.w // 8, writable=True, reads=((0, 0),))]  # `writeonly` in the plugin
        self.prog.require_cut([self.at["next"]])
        self.constants = [z.ZeroExt(128, z.Concat(*[bv(127 << 8 * i, 32)] * 4)) for i in range(4)]

    def claim(self, what, st, goal):
        self.emit(what, st.env.hyps + st.pc, goal)

    # -- the head

    def total(self, st):
        """What all lanes and rsi are together, put together in the way of the last instructions of the kernel"""
        if self.sink == "sum_add":
            a = X.lanes(st.vec[8], 64)
            return (a[2] + a[0]) + (a[3] + a[1]) + st.gpr[X.RSI]
        return functools.reduce(lambda a, b: a ^ b, [z.ZeroExt(32, x) for x in X.lanes(extract(127, 0, st.vec[8]), 32)], st.gpr[X.RSI])

    def head(self, ahead=()):
        """A state at the head of the loop. `ahead`: what is known about the input, {byte: term}"""
        st = X.State.symbolic("loop_", Memory(self, self.regions))
        st.gpr[X.RDI], st.gpr[X.RSI], st.gpr[X.RDX], st.gpr[X.RCX] = self.p, self.o, self.n, self.k
        st.gpr[X.R9], st.gpr[X.R10] = self.base + bv(self.at["shuffles"]), self.base + bv(self.at["counts"])
        st.vec[4:8] = self.constants
        if not self.stores:
            st.vec[8] = self.sum if self.sink == "sum_add" else z.ZeroExt(128, extract(127, 0, self.sum))
            st.vec[9] = bv(0, 256)
        for i, x in dict(ahead).items():
            st.env.written["in", i] = x, 0
        return st

    def same(self, st, old, but=()):
        """The registers that the loop does not change are as they were. rax, r8, r11 and the first vectors mean nothing at the head."""
        out = [st.gpr[r] == old.gpr[r] for r in range(16) if r not in (X.RAX, X.R8, X.R11, *but)]
        return out + [st.vec[r] == old.vec[r] for r in range(4, 10 if self.sink == "sum_add" else 9) if f"v{r}" not in but]

    def went(self, what, st, old, numbers, low, lanes=None):
        """st is `numbers` further than old: [(first byte, bytes)], whose low bits are `low`. `lanes`: the lane that number i is added to, or None for rsi"""
        c, b = len(numbers), sum(size for _, size in numbers)
        places = {at for area, at in st.env.written if area == "out"}
        moved = [st.gpr[X.RDI] == old.gpr[X.RDI] + bv(b), st.gpr[X.RDX] == old.gpr[X.RDX] - bv(b), st.gpr[X.RCX] == old.gpr[X.RCX] - bv(c)]
        if self.stores:
            size = self.w // 8
            self.claim(f"{what}: places", st, z.BoolVal(places == set(range(c * size))))
            moved.append(st.gpr[X.RSI] == old.gpr[X.RSI] + bv(c * size))
            if places >= set(range(c * size)):
                self.claim(f"{what}: numbers", st, conj(*[st.env.read("out", i * size, size) == number(low, *x, self.w) for i, x in enumerate(numbers)]))
        else:
            self.claim(f"{what}: places", st, z.BoolVal(not places))
            self.summed(what, st, old, [number(low, *x, 64) for x in numbers], lanes or [i for i in range(c)])
        self.claim(f"{what}: counters", st, conj(*moved, *self.same(st, old, (X.RDI, X.RSI, X.RDX, X.RCX, "v8"))))

    def summed(self, what, st, old, numbers, lanes):
        """The sum has grown by all numbers. For xor that is one question. That sums of nine numbers of 64 bits in another order are the same is too much for
        Bitwuzla, so for add there is one question for each place that is added to, and `laws` say that the order does not matter: every number is
        added to one place once, and `total` is the sum of all places."""
        if self.sink == "sum_xor":
            self.claim(f"{what}: sum", st, self.total(st) == functools.reduce(lambda a, b: a ^ b, numbers, self.total(old)))
            return
        require(len(lanes) == len(numbers), "a number that is not added, or twice")
        for lane in (*range(4), None):
            now, was = (s.gpr[X.RSI] if lane is None else X.lanes(s.vec[8], 64)[lane] for s in (st, old))
            mine = [v for v, i in zip(numbers, lanes) if i == lane]
            self.claim(f"{what}: place {lane}", st, now == (was + functools.reduce(lambda a, b: a + b, mine) if mine else was))

    def stays(self, what, st, old):
        """The kernel stops: nothing was changed since the head."""
        self.claim(what, st, conj(z.BoolVal(not [a for a, _ in st.env.written if a != "in"]), *self.same(st, old)))

    # -- the parts

    def part(self, name, start, st, ends):
        """[(where it ends, state)]"""
        self.path = name
        found = list(self.explore(self.at[start], st, [self.at[e] for e in ends]))
        names = {self.at[e]: e for e in ends}
        require(found and all(ip in names for ip, _ in found), f"{name}: a way that ends somewhere else")
        return [(names[ip], s) for ip, s in found]

    def guards(self):
        """Behind the tests there are 16 bytes and 4 numbers, and in front of the load all of its bytes are in one page."""
        old = self.head()
        for end, st in self.part("guards", "next", old.fork(), ("done", "edge", "load")):
            self.stays(end, st, old)
            if end != "done":
                self.claim(f"{end}: enough", st, conj(z.UGE(self.n, bv(LOAD)), z.UGE(self.k, bv(LANES))))
            if end == "load":
                self.claim("load: page", st, z.ULE(self.p & bv(4095), bv(4096 - LOAD)))

    def enough(self, st, page=False):
        st.pc += [z.UGE(self.n, bv(LOAD)), z.UGE(self.k, bv(LANES))] + ([z.ULE(self.p & bv(4095), bv(4096 - LOAD))] if page else [])
        return st

    def load(self):
        """The 16 bytes are in xmm0 and their highest bits in r11d. At `singles` none of these is set."""
        old = self.head()
        for end, st in self.part("load", "load", self.enough(old.fork(), page=True), ("mixed", "singles")):
            self.stays(end, st, old)
            every = [st.env.read("in", i, 1) for i in range(LOAD)]
            self.claim(f"{end}: bytes", st, conj(st.vec[0] == z.ZeroExt(128, z.Concat(*every[::-1])), st.gpr[X.R11] == z.ZeroExt(48, z.Concat(*[extract(7, 7, x) for x in every[::-1]]))))
            require(st.env.read_there, "nothing is read")
            if end == "singles":
                self.claim("singles: all", st, conj(*[z.Not(X.msb(x)) for x in every]))

    def loaded(self, tops):
        """The state that `load` proves. `tops`: the highest bit of each byte"""
        low = [z.BitVec(f"low{i}", 7) for i in range(LOAD)]
        old = self.head()
        old.vec[0] = z.ZeroExt(128, z.Concat(*[z.Concat(t, x) for t, x in zip(tops[::-1], low[::-1])]))
        old.gpr[X.R11] = z.ZeroExt(48, z.Concat(*tops[::-1]))
        return self.enough(old), low

    def singles(self):
        """16 numbers of one byte, or if there is no room for so many the state that `mask` 0 begins with"""
        old, low = self.loaded([bv(0, 1)] * LOAD)
        for end, st in self.part("singles", "singles", old.fork(), ("next", "mixed")):
            require(not st.env.read_there, "the input is read again")
            if end == "mixed":
                self.stays("too few places", st, old)
                self.claim("too few places: bytes", st, conj(st.vec[0] == old.vec[0], st.gpr[X.R11] == old.gpr[X.R11]))
            else:
                self.claim("room", st, z.UGE(self.k, bv(LOAD)))
                self.went("sixteen", st, old, [(i, 1) for i in range(LOAD)], low, [i // 8 for i in range(LOAD)])

    def mask(self, m):
        """One entry of the table. The highest bits of the upper eight bytes are anything."""
        tops = [bv(m >> i & 1, 1) for i in range(WINDOW)] + [z.BitVec(f"top{i}", 1) for i in range(WINDOW, LOAD)]
        old, low = self.loaded(tops)
        for end, st in self.part("mask", "mixed", old.fork(), ("next", "done")):
            require(not st.env.read_there, "the input is read again")
            numbers = whole(m)
            for bits, size in EQUAL.items():
                if m == bits & 0xFF and valid(z.Concat(*tops[::-1]) == bits, st.pc):  # a guess. That it is so is a claim, and that these are numbers can be read off the mask
                    require(all((bits >> size * i + k & 1) == (k < size - 1) for i in range(LANES) for k in range(size)), "a mask of something else")
                    numbers = [(size * i, size) for i in range(LANES)]
                    self.claim(f"all of {size} bytes", st, z.Concat(*tops[::-1]) == bv(bits, LOAD))
            if numbers:
                self.claim("goes on", st, z.BoolVal(end == "next"))
                self.went(f"{len(numbers)} numbers", st, old, numbers, low)
            else:
                self.claim("stops", st, z.BoolVal(end == "done"))
                self.stays("no number", st, old)

    def edge(self):
        """One number, byte by byte. Five bytes and more are left to the loop."""
        every = [z.BitVec(f"byte{i}", 8) for i in range(LOAD)]
        low, more = [extract(6, 0, x) for x in every], [X.msb(x) for x in every]
        shape = {size: conj(*more[:size - 1], z.Not(more[size - 1])) for size in range(1, MOST + 1)}
        old, seen = self.head(dict(enumerate(every))), set()
        for i, (end, st) in enumerate(self.part("edge", "edge", self.enough(old.fork()), ("next", "done"))):
            if end == "done":
                self.claim("five", st, conj(*more[:MOST]))
                self.stays("five: nothing", st, old)
                continue
            z3 = z.Solver()  # only to find out which one this is. That it is so is a claim
            z3.add(*st.pc)
            require(z3.check() == z.sat, "a way that nothing takes")
            size = next(k for k, x in shape.items() if z.is_true(z3.model().eval(x, model_completion=True)))
            seen.add(size)
            self.claim(f"size {size}", st, shape[size])
            self.went(f"{size} bytes", st, old, [(0, size)], low, [None])
        require(seen == set(shape), "a number of some size is never read")

    def whole_call(self):
        """From the call to the head of the loop, and from any state that the loop can have there to the return"""
        self.path, frame = "entry", X.State.symbolic("caller_", Memory(self, ()))
        first = frame.fork()
        first.env = Memory(self, [*self.regions, I.stack_region(frame.gpr[X.RSP])])
        first.gpr[X.RDI], first.gpr[X.RSI], first.gpr[X.RDX], first.gpr[X.RCX] = self.p, self.o, self.n, self.k
        given = first.fork()
        ((end, st),) = self.part("entry", "entry", first, ("next",))
        old = self.head()
        require({a for a, _ in st.env.written} == {"stack"}, "something is written before the loop")
        inside = (X.RBX, X.RBP, X.R12, X.R13, X.R14, X.R15, X.RSP)
        self.claim("constants", st, conj(*self.same(st, old, (*inside, "v8")), *[st.gpr[r] == given.gpr[r] for r in inside[:-1]]))
        if not self.stores:
            self.claim("sum", st, self.total(st) == self.o)
        # `went` and `stays` say that the loop writes nothing to the stack and keeps rsp, so the frame is as it is here.
        gone, done, lanes = z.BitVec("gone", 64), z.BitVec("done", 64), self.head().vec[8]
        last = st.fork()
        for r in (X.RAX, X.R8, X.R11):
            last.gpr[r] = z.BitVec(f"any{r}", 64)
        for r in range(4):
            last.vec[r] = z.BitVec(f"any_vector{r}", 256)
        last.gpr[X.RDI], last.gpr[X.RDX], last.gpr[X.RCX] = self.p + gone, self.n - gone, self.k - done
        last.gpr[X.RSI] = z.BitVec("place", 64)
        if not self.stores:
            last.vec[8] = lanes
        want = None if self.stores else self.total(last)
        self.path = "exit"
        ((ip, st),) = self.explore(self.at["done"], last)
        require(ip == "ret" and not st.dirty, "it returns in another way, or without vzeroupper")
        self.claim("results", st, conj(st.gpr[X.RAX] == gone, st.gpr[X.RDX] == done, st.gpr[X.RCX] == (self.k if self.stores else want)))
        self.claim("kept", st, conj(*[st.gpr[r] == given.gpr[r] for r in self.KEPT], st.gpr[X.RSP] == given.gpr[X.RSP]))

    # What a caller with these numbers left can rely on: B bytes and C numbers were done before a turn of the kernel's loop.
    def reach(self):
        self.path = "reach"
        b, c = z.BitVecs("done_bytes done_numbers", 64)
        bytes_, numbers = z.BitVecs("all_bytes all_numbers", 64)
        given = [z.ULE(numbers, bv(1 << 56)), z.ULE(c, numbers - bv(LANES)), z.UGE(numbers, bv(LANES)), z.ULE(b, bv(4) * c), z.UGE(bytes_, bv(LOAD)), z.ULE(b, bytes_ - bv(LOAD))]
        end = b + bv(LOAD)
        self.emit("read", given, conj(z.ULE(end, bytes_), z.ULE(end, bv(4) * numbers + bv(LOAD))))


def mutated(sink, m, what):
    """The kernel with one wrong byte in VARINT_LUT[m]: 'consumed', 'count' or 'shuffle', each one more than it was"""
    code, at = assembled(sink)
    place = {"consumed": at["counts"] + 2 * m, "count": at["counts"] + 2 * m + 1, "shuffle": at["shuffles"] + 16 * m}[what]
    code = bytearray(code)
    code[place] += 1
    return bytes(code)


def frame_queries(sink, code=None):
    k = Kernel(sink, code)
    k.whole_call(), k.guards(), k.load(), k.singles(), k.edge(), k.reach()
    return k.queries() + ([(f"add {n}", q) for n, q in reduce_proofs.law_queries(lambda a, b: a + b, 64, 0)] if sink == "sum_add" else [])


def mask_queries(sink, m, code=None):
    k = Kernel(sink, code, f"{sink} {m:#04x}")
    k.mask(m)
    return k.queries()


def frame(sink):
    return solver.conclude(f"{sink} frame", lambda: frame_queries(sink), budget_ms=BUDGET_MS)


def masks(sink, some):
    return solver.conclude(f"{sink} masks {some[0]:#04x}..{some[-1]:#04x}", lambda: [q for m in some for q in mask_queries(sink, m)], budget_ms=BUDGET_MS)


def mutant(sink, m, what):
    """(Bitwuzla, Z3) about the kernel with this mistake"""
    r = solver.conclude("mutant", lambda: mask_queries(sink, m, mutated(sink, m, what)), budget_ms=BUDGET_MS, stop_early=False)
    return r.bitwuzla_status, r.z3_status


MISTAKES = ("consumed", "count", "shuffle")


# -- V2: how far the input goes ------------------------------------------------------------------------------------------------

def bound_queries():
    """The plugin computes sat(sat(High - Low) - Over) from the tests on the input. A number that begins j bytes behind the first one, j below that, is one at
    which none of these tests ends the loop. For one test in each form that the plugin takes, and for each step from the bound for some tests to the one
    for these and one more: `Limit::merge` only ever makes it smaller."""
    out, less = [], lambda x, y: z.If(z.ULE(y, x), x - y, bv(0, x.size()))
    for w in (32, 64):
        j, high, low = z.BitVecs("j high low", w)
        up, down, inside = low + j, high - j, z.ULT(j, less(high, low))
        ends = {"rises ==": up == high, "rises >=": z.UGE(up, high), "rises >": z.UGT(up, high), "falls ==": down == low, "falls <=": z.ULE(down, low), "falls <": z.ULT(down, low)}
        out += [(f"{w} bits: {name}", conj(inside, leaves)) for name, leaves in ends.items()]
        # `unclamped`: c is a number of bytes, and the loop takes no more than `most`
        c, x, most = z.BitVecs("c x most", w)
        clamped = z.If(z.ULT(x, most), x, most)
        out += [(f"{w} bits: at most so many, {name}", conj(z.UGT(most, c), test(c, clamped) != test(c, x))) for name, test in (("==", lambda a, b: a == b), (">=", z.UGE), (">", z.UGT))]
        # One more test, whose end is a lower or higher than the end so far, and whose beginning is c higher or lower. The plugin keeps the higher end and the lower
        # beginning and adds what that is too much to `over`. In steps, each for all numbers: first the two ends, then `over`, then the order.
        d, over, more = z.BitVecs("d over more", w)
        small = [z.ULE(d, bv(64, w)), z.ULT(over, bv(1 << 20, w)), z.ULT(more, bv(1 << 20, w))]
        out += [(f"{w} bits: a lower end", conj(*small, z.Not(z.ULE(less(less(high, low), d), less(high - d, low))))),
                (f"{w} bits: a later beginning", conj(*small, z.Not(z.ULE(less(less(high, low), d), less(high, low + d))))),
                (f"{w} bits: one after the other", conj(*small, z.Not(less(less(high, over), more) == less(high, over + more)))),
                (f"{w} bits: a larger one", conj(*small, z.ULE(over, more), z.Not(z.ULE(less(high, more), less(high, over))))),
                (f"{w} bits: the order stays", conj(*small, z.ULE(low, high), z.Not(z.ULE(less(low, over), less(high, over)))))]
    return out


# -- V0: a turn of the loop -----------------------------------------------------------------------------------------------------

class No(Exception):
    """Why this loop gets no kernel"""


PROMISES = {"nuw", "nsw", "nneg", "disjoint", "samesign", "inbounds", "exact"}


def bare(contract):
    """The contract without what LLVM promises about its operations. Nothing below needs it, so nothing below leans on it."""
    body = contract["body"]
    return {**contract, "body": {**body, "nodes": [{**n, "f": [f for f in n["f"] if f not in PROMISES]} if n.get("f") else n for n in body["nodes"]]}}


class Input:
    """Memory in a turn over a number of `size` bytes. Places are counted from the first byte that is read. The highest bit of every byte is fixed, and the
    seven others are anything. A byte behind the number is anything too, and `Turn` proves that it is not read."""

    def __init__(self, b, low, size):
        self.b, self.low, self.size = b, low, size
        self.first, self.reads, self.writes, self.unread = None, [], [], 0

    def read(self, guard, addr, n):
        b = self.b
        if guard.op == "const" and not guard.val:
            self.unread += 1
            return b.sym(f"not_read{self.unread}", 8 * n)
        if n != 1 or self.writes:
            raise No("a turn reads something else than bytes, or something behind a store")
        self.first = addr if self.first is None else self.first
        at = b.sub(addr, self.first)
        if at.op != "const":
            raise No("a byte that is not at a fixed distance from the first one")
        self.reads.append((at.val, guard))
        return b.concat(b.const(1, at.val < self.size - 1), self.low[at.val]) if at.val < self.size else b.sym(f"behind{at.val}", 8)

    def write(self, guard, addr, value):
        if guard.op != "const" or guard.val:
            self.writes.append((guard, addr, value))
        return self


class Loop(verify.Region):
    """A region that knows what the fixed bits decide: a comparison that has the same answer for all values of the other bits is that answer."""

    def __init__(self, contract, b, tag, stats, low):
        super().__init__(bare(contract), b, tag)
        self.stats, self.low = stats, low
        self.bits = {x.id for x in low}

    def value(self, i, memo, frame=None):
        return self.tidy(super().value(i, memo, frame))

    def tidy(self, x):
        b, known = self.b, {}
        if not self.bits & b.symbols(x):
            return x
        for t in verify.closure([x]):
            if t.w == 1 and t.op not in ("sym", "const", "and", "or") and self.bits & b.symbols(t):
                answer = next((n for n, goal in ((1, t), (0, b.inv(t))) if verify.prove(b, [], goal, self.stats)), None)
                if answer is not None:
                    known[t.id] = b.const(1, answer)
        return b.rebuild(x, known, {}) if known else x


class Turn(Loop):
    """One turn, in which the counters do not end the loop: `given` are the tests that say so, and no byte is in one of them. That there is no sum in them
    either is for `compare` to see, since only it knows which values are sums. A loop inside runs turn by turn, as its own contract says."""

    def __init__(self, region, b, stats, low, size, phis, k):
        super().__init__(region.contract, b, "", stats, low)
        self.region, self.given, self.must, self.load = region, [], [], None
        self.memory = Input(b, low, size)
        self.done = self.step(phis, k, self.memory)
        self.found(region.contract, self.done)
        if self.leaves(self.c, self.done) is not None:
            raise No(f"the loop ends at a number of {size} bytes")
        self.must.append((self.done.back, "the loop may not go on"))
        self.next = [self.told(x) for x in self.done.next]
        self.writes = [tuple(map(self.told, w)) for w in self.memory.writes]

    def sure(self, goal):
        return verify.prove(self.b, self.given, goal, self.stats)

    def always(self, goal):
        """Without the tests on the counters. `n < 1` would make `v + 999 * n` the number, and `t == 0` a sum of what is only the last one."""
        return verify.prove(self.b, [], goal, self.stats)

    def stores(self):
        """What it does store. The other stores belong to ways that a turn with a number of this size does not go."""
        return [w for w in self.writes if not self.sure(self.b.inv(w[0]))]

    def told(self, x):
        """x in this turn: what the tests and the size of the number decide is no choice any more"""
        b, known = self.b, {}
        for t in verify.closure([x]):
            if t.op == "ite" and t.args[0].op != "const" and t.args[0].id not in known:
                answer = next((n for n, goal in ((1, t.args[0]), (0, b.inv(t.args[0]))) if self.sure(goal)), None)
                if answer is not None:
                    known[t.args[0].id] = b.const(1, answer)
        return b.rebuild(x, known, {}) if known else x

    def found(self, contract, step):
        """Which load reads the first byte, in the words of a plan"""
        if self.load is None and self.memory.first is not None:
            self.load = next((planner.spot(contract, i) for _, addr, _, i in step.reads if addr is self.memory.first), None)

    def leaves(self, contract, step):
        """The exit that every number of this size takes, or None. All other tests must be about counters."""
        b = self.b
        for j in sorted(range(len(step.exits)), key=lambda j: contract["exits"][j]["ord"]):
            x = step.exits[j]
            if x.op == "const" and not x.val:
                continue
            if self.sure(x):
                return j
            if any(t.op == "sym" and (t.id in self.bits or t.val.startswith("behind")) for t in verify.closure([x])):
                raise No("the bits of a number decide whether the loop ends")
            self.given.append(b.inv(x))
        return None

    def _call(self, i, e, guard, args, calls, k, memory):
        b, here = self.b, verify.results(e)
        if guard.op == "const" and not guard.val:
            got = [b.sym(f"no_call{n}", self.nodes[n]["w"]) for n in here]
        else:
            self.must.append((guard, "only some numbers of this size run the loop inside"))
            got = self.inside(self.region.regions[e["child"]], e, args, memory)
        for n, v in zip(here, got, strict=True):
            calls[self.nodes[n]["op"], self.nodes[n]["x"]] = v
        return memory

    def inside(self, child, e, args, memory):
        b, loop = self.b, Loop(child.contract, self.b, "inside_", self.stats, self.low)
        only_bytes(loop.c)
        loop.live = dict(enumerate(args))
        phis = [loop.value(p["init"], {}) for p in loop.phis]
        for t in range(MOST + 1):
            s = loop.step(phis, b.const(64, t), memory)
            self.found(child.contract, s)
            way = self.leaves(loop.c, s)
            if way is not None:
                return [b.const(1, way == j) for j in range(len(e["selectors"]))] + [loop.value(there, s.memo, loop.frame) for _, there in e["outs"]]
            self.must.append((s.back, "the loop inside may not go on"))
            phis = s.next
        raise No("the loop inside does not end with the number")


def only_bytes(contract, calls=False):
    for e in contract["effects"]:
        if e["kind"] not in ("load", "store", *(["loop_call"] if calls else [])) or e.get("volatile") or e.get("atomic"):
            raise No("a turn does something else than to read and to store")


# What the gate asks about a value that may be undef: the program may see another number at each look, and the kernel has to do with one.
MET = {"load": "the kernel reads this byte once", "phi": "frozen in front of the loop", "livein": "frozen in front of the loop", "arg": "frozen in front of the loop",
       "call_out": "a result of the loop inside, about which its own contract is asked"}


def gate(region):
    """The rules of WD-01: what is taken for granted about undef and poison, and why that may be done. [(what, why)]"""
    ruling, out = noundef_gate.judge(region.contract), []
    if not ruling.ok:
        raise No("undef or poison: " + "; ".join(ruling.refused))
    for need in ruling.requires:
        op = region.contract["body"]["nodes"][need.nodes[0]]["op"]
        if need.kind != "initialized" or op not in MET:
            raise No("undef or poison: " + need.text)
        out.append([need.text, MET[op]])
    return out


def possible(b, given, why):
    said = solver.dual(verify.smtlib(given or [b.const(1, 1)], True))
    if (said["bitwuzla"], said["z3"]) != ("sat", "sat"):
        raise No(why)


def compare(region, b, stats):
    """What the plan has to say about this loop, after every number of up to four bytes was taken through a turn. Numbers of all sizes have to go to the same
    place: one store, or one of the carried values, which is a sum then."""
    low = [b.sym(f"low{t}", 7) for t in range(MOST)]
    k, sinks, load, moves, counters = b.sym("K", 64), set(), set(), [], 0
    pointer = [p["ptr"] for p in region.contract["body"]["phis"]]

    def spec(size, w):  # `number`, in the terms of the contract
        return b.concat(b.const(w - 7 * size, 0), *low[:size][::-1])

    for size in range(1, MOST + 1):
        phis = verify.Region(region.contract, b).symbols()
        t = Turn(region, b, stats, low, size, phis, k)
        m = t.memory
        possible(b, t.given, "no number of this size can be shown to go through a turn")
        for goal, why in t.must + [(g if at < size else b.inv(g), "a turn reads something else than the number") for at, g in m.reads]:
            if not t.sure(goal):
                raise No(why)
        if {at for at, _ in m.reads} < set(range(size)):
            raise No("a byte of the number is not read")
        load.add(t.load)
        by = []
        for old, new, is_pointer in zip(phis, t.next, pointer, strict=True):
            d = b.sub(new, old)
            if d.op == "const":
                by.append(verify.signed(d.val, d.w))
                continue
            if is_pointer:
                raise No("a pointer that a number moves")
            if d.w in (32, 64) and t.always(b.eq(new, b.add(old, spec(size, d.w)))):
                by.append("sum_add")
            elif d.w in (32, 64) and t.always(b.eq(new, b.xor(old, spec(size, d.w)))):
                by.append("sum_xor")
            else:
                raise No("a value that is neither a counter, nor a place in the input, nor a sum of the numbers")
        moves.append(by)
        into = [(x, old.w, i) for i, (x, old) in enumerate(zip(by, phis)) if isinstance(x, str)]  # the place of each number: how, how wide, and which carried value
        sums = {phis[i].id for *_, i in into}
        if any(sums & b.symbols(x) for x in t.given):
            raise No("the sum decides whether the loop ends")
        did = t.stores()
        for guard, _, value in did:
            if len(did) > 1 or value.w not in (32, 64) or not t.sure(guard) or not t.always(b.eq(value, spec(size, value.w))):
                raise No("a turn stores something else than the number")
            into.append((f"decode_u{value.w}", value.w, None))
        if len(into) != 1:
            raise No("a number goes to no place or to more than one")
        sinks.add(into[0])
        after = Turn(region, b, stats, low, 1, t.next, b.add(k, b.const(64, 1)))
        possible(b, t.given + after.given, "no two turns can be shown to follow each other")
        if b.sub(after.memory.first, m.first) is not b.const(64, size):
            raise No("the next number does not begin behind the last byte")
        if did:
            then = after.stores()
            if len(then) != 1 or b.sub(then[0][1], did[0][1]) is not b.const(64, did[0][2].w // 8):
                raise No("the numbers are not stored one after the other")
        counters = max(counters, len(t.given))
    for one, *more in zip(*moves):
        if any(x != one for x in more) and (isinstance(one, str) or more != [one * n for n in range(2, MOST + 1)]):
            raise No("a value that moves neither with the bytes nor with the numbers")
    if len(sinks) != 1 or len(load) != 1 or None in load:
        raise No("numbers of different sizes go to different places, or come from different ones")
    ((name, w, _),) = sinks
    return {"sink": name, "width": w, "load": load.pop(), "numbers": f"1 to {MOST} bytes", "tests on counters": counters}


def check(region):
    """(what a plan has to say, None) or (None, why not). `region`: a RegionContract that knows those of the loops inside"""
    try:
        if region.contract["kind"] != "loop" or not region.usable:
            raise No("not a loop with a complete contract")
        only_bytes(region.contract, calls=True)
        if any(r is None or not r.usable for r in region.children) or (wrong := region._child_problems()):
            raise No("the contract of the loop inside does not fit: " + "; ".join(wrong if all(region.children) else ["there is none"]))
        asked = [x for r in (region, *region.children) for x in gate(r)]
        stats = verify.Stats()
        with verify.one_builder():
            facts = compare(region, verify._new_builder(), stats)
        return {**facts, "undef": asked, "queries": stats.queries, "region": region.id, "contract": region.digest, "with those inside": region.deep()}, None
    except No as e:
        return None, str(e)
    except (verify.Unsupported, KeyError, ValueError, IndexError) as e:
        return None, f"error {e!r}"


# -- what the instructions mean ---------------------------------------------------------------------------------------------------

def instructions():
    """Every instruction of the kernels -> its bytes"""
    show, out = iced.Formatter(iced.FormatterSyntax.INTEL), {}
    for s in SINKS:
        code, at = assembled(s)
        for i in iced.Decoder(64, code[:at["shuffles"]], ip=0):
            if i.mnemonic != M.INT3:  # what stands between the last instruction and the table
                out.setdefault(re.sub(r"\[[^]]*\]", "[rip]", show.format(i)) if i.is_ip_rel_memory_operand else show.format(i), code[i.ip:i.ip + i.len])
    return out


def against_cpu(trials=200):
    mc = proofs.binary_check.private("pare_x86_core.model_check")
    mc.X = X
    return mc.check_instructions(list(instructions().values()), trials)


# The same operations, sizes and constants on the registers that the template for x86-model has
FORMAL = """add rcx, r8 | add rcx, 16 | sub rcx, r8 | sub rcx, 16 | sub rcx, -128 | and ecx, 4095 | and ecx, 127 | or ecx, r8d | xor rcx, r8 | shl ecx, 4 | shl ecx, 7
shl ecx, 14 | shl ecx, 21 | mov rcx, r8 | mov ecx, r8d | movzx ecx, cl | lea rcx, [r8 + rax*4] | lea rcx, [r8 + rax*8] | cmp rcx, 16; setb al
cmp ecx, 4080; seta al | cmp ecx, 1; sete al | test ecx, ecx; sete al | test ecx, 128; sete al | test ecx, 268435456; setne al
vpmovmskb eax, xmm1 | vpshufb xmm1, xmm2, xmm3 | vpand xmm1, xmm2, xmm3 | vpor xmm1, xmm2, xmm3 | vpxor xmm1, xmm2, xmm3 | vpsrld xmm1, xmm2, 1 | vpsrld xmm1, xmm2, 2
vpsrld xmm1, xmm2, 3 | vpsrldq xmm1, xmm2, 4 | vpsrldq xmm1, xmm2, 8 | vpsrldq xmm1, xmm2, 12 | vpsadbw xmm1, xmm2, xmm3 | vpaddq xmm1, xmm2, xmm3 | vpaddq ymm1, ymm2, ymm3
vpmovzxdq ymm1, xmm2 | vpmovzxbd ymm1, xmm2 | vpmovzxbq ymm1, xmm2 | vpbroadcastd xmm1, xmm2 | vextracti128 xmm1, ymm2, 1 | vpextrq rcx, xmm1, 1 | vmovq rcx, xmm1
vmovd ecx, xmm1"""
ONLY_CPU = {"push", "pop", "ret", "nop", "vmovdqu", "vzeroupper", "ja", "jb", "je", "jne", "jmp"}


def lines():
    """The lines of FORMAL. Every instruction of the kernels is one of these, or its mnemonic only moves something or jumps."""
    out = [" ".join(x.split()) for x in FORMAL.replace("\n", "|").split("|")]
    used = {X.MNEMONIC[iced.Decoder(64, raw).decode().mnemonic].lower() for raw in instructions().values()}
    missing = used - ONLY_CPU - {y.split()[0] for x in out for y in x.split(";")}
    require(not missing, f"nobody asks x86-model about {', '.join(sorted(missing))}")
    return out


def against_model(part=(0, 1)):
    from pare_opt_x86_ext import meaning
    return meaning.model_says(lines()[part[0]::part[1]], f"Varint{part[0]}")


# -- all of it ----------------------------------------------------------------------------------------------------------------------

PIECE = 64  # masks in one task
TASKS = [("bound", None), ("cpu", None)] + [(kind, s) for s in SINKS for kind in ("frame", "mutants")] + [("masks", (s, at)) for s in SINKS for at in range(0, 256, PIECE)]


@functools.lru_cache(None)
def prover(kind):
    """The digest of the programs that a proof goes through"""
    here = ROOT / "tools"
    files = [Path(__file__), Path(proofs.__file__), Path(machine.__file__), Path(reduce_proofs.__file__), here / "pare_x86_audit/binary_check.py", *sorted((here / "pare_x86_core").glob("*.py"))]
    if kind == "turn":
        files += [Path(planner.__file__), Path(noundef_gate.__file__), *sorted((here / "pare_contract").glob("*.py"))]
    h = hashlib.sha256(solver.solver_versions().encode())
    for f in files:
        data = f.read_bytes()
        h.update(f"{f.name}:{len(data)}:".encode() + data)
    return h.hexdigest()


def proof_key(task):
    kind, arg = task
    about = {"bound": lambda: b"", "cpu": lambda: proofs.processor() + b"".join(sorted(instructions().values()))}.get(kind) or (lambda: b"".join(
        assembled(arg if isinstance(arg, str) else arg[0])[0:1]) + json.dumps(sorted(assembled(arg if isinstance(arg, str) else arg[0])[1].items())).encode())
    return hashlib.sha256(json.dumps(["varint", task, prover(kind)]).encode() + about()).hexdigest()


def one(task):
    """A row about one proof. Runs in a process of its own."""
    ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)  # PR_SET_DUMPABLE, 0
    began, (kind, arg) = time.time(), task
    if kind == "cpu":
        r = against_cpu()
        return {"name": f"{r['instructions']} instructions on this processor", "proved": not r["mismatches"], "queries": r["runs"], "seconds": round(time.time() - began, 1), "why": r["mismatches"]}
    if kind == "mutants":
        said = {f"{what} of mask 0x05": mutant(arg, 0x05, what) for what in MISTAKES}
        return {"name": f"{arg}: {len(said)} wrong tables are refused", "proved": all(x == ("sat", "sat") for x in said.values()), "queries": len(said), "seconds": round(time.time() - began, 1), "why": "", "said": said}
    r = {"bound": lambda _: solver.conclude("bound for the input", bound_queries, budget_ms=BUDGET_MS), "frame": frame, "masks": lambda x: masks(x[0], range(x[1], x[1] + PIECE))}[kind](arg)
    return {"name": r.property_name, "proved": r.verified, "queries": r.details.get("queries", 0), "seconds": round(time.time() - began, 1), "why": r.details.get("error") or r.details.get("failed") or ""}


def prove(tasks=None, say=None, workers=None):
    """A row for each task. What was proved before with the same code, the same programs and the same solvers is not done again."""
    tasks = TASKS if tasks is None else tasks
    keys = {t: proof_key(t) for t in tasks}
    rows = {t: solver.recall("pare_opt_x86", keys[t], OUT / "proofs") for t in tasks}
    new = [t for t in tasks if not (rows[t] and rows[t].get("proved") is True)]
    if new:
        with concurrent.futures.ProcessPoolExecutor(min(workers or solver.workers(2), len(new))) as pool:
            jobs = {pool.submit(one, t): t for t in new}
            for j in concurrent.futures.as_completed(jobs):
                t, row = jobs[j], j.result()
                rows[t] = row
                if row["proved"]:
                    solver.keep("pare_opt_x86", keys[t], OUT / "proofs", row)
                if say:
                    say(row)
    return [rows[t] for t in tasks]


@functools.lru_cache(None)
def ensure(sink):
    """The proofs behind this kernel, all of them. Raises if one fails: then nothing may be planned."""
    rows = prove([t for t in TASKS if t[1] is None or sink in t[1]])
    if not all(r["proved"] for r in rows):
        raise SystemExit("a kernel without proof: " + "; ".join(f"{r['name']}: {r['why']}" for r in rows if not r["proved"]))
    return {"kernel": digest(sink), "queries": sum(r["queries"] for r in rows if "processor" not in r["name"]), "proofs": [r["name"] for r in rows]}


def main(argv):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--no-model", action="store_true", help="skip x86-model")
    a.add_argument("--sink", choices=SINKS)
    a = a.parse_args(argv)
    say = lambda r: print(f"{'proved' if r['proved'] else 'FAILED':7} {r['name']:44} {r['queries']:6} {r['seconds']:6.1f} s  {r['why'] or ''}", flush=True)  # noqa: E731
    began = time.time()
    rows = prove([t for t in TASKS if a.sink is None or t[1] is None or a.sink in t[1]], say)
    ok = all(r["proved"] for r in rows)
    print(f"{sum(r['proved'] for r in rows)} of {len(rows)} proofs, {time.time() - began:.0f} s")
    if not a.no_model:
        began = time.time()
        with concurrent.futures.ProcessPoolExecutor(solver.workers(2)) as pool:
            parts = list(pool.map(against_model, [(i, 2) for i in range(2)]))
        agreed, refused = ({k: v for p in parts for k, v in p[n].items()} for n in (0, 1))
        for k, why in agreed.items():
            if why or not refused[k]:
                print(f"x86-model  {k}: {why or 'a wrong claim was not refused'}")
        print(f"x86-model agrees with this processor on {sum(v is None for v in agreed.values())} of {len(agreed)} lines and refuses {sum(refused.values())} wrong claims, {time.time() - began:.0f} s")
        ok &= all(v is None for v in agreed.values()) and all(refused.values())
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

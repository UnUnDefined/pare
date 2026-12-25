#!/usr/bin/env python3
"""Proofs behind seq_bitbuf_refill of llvm-plugin/evis/evis_seq_bitbuf.cpp: a bit buffer of 64 bits that a loop fills up byte by byte gets all of its bytes from one
load. Bitwuzla and Z3 both have to agree to everything.

    python3 -B tools/pare_opt_x86/bitbuf_proofs.py [--form msb]

  kernel    V1. The machine code that llc makes of the kernels in the plugin, for each of `CPUS`, as iced-x86 reads it back. For every buffer, every count n, every
            target t, every eight bytes and every address: it does something exactly if n < t <= 64, eight bytes are left, they are in one page and, where the
            results go to the reader, no byte of it is among them. Then it takes k = ceil((t - n) / 8) bytes, k from 1 to 8, the buffer is what k turns of
            `one` make of it, count and place have moved by k, and nothing else was read or written. Else (k = 0 is a part of that) nothing has changed.
  bound     V2. The number of turns that the plugin computes from the tests on the input: none of them ends the loop before.
  turn      V0. A turn of the contract of layer 1 is `one`, it ends the loop exactly if at most 8 bits were missing, and everything else that it changes moves by a
            constant. `check`

V0 and V1 both speak of `one`: that is what makes k bytes of the kernel k turns of the loop.

  mutants   Kernels with a mistake have to be refused, by both solvers: no bswap, a shift by 64 at k = 0 and at k = 8, seven bytes left where eight are read.

What the instructions mean comes from `pare_x86_core/x86sem.py`. `against_cpu` compares every instruction of the kernels with this processor.

In a program LLVM compiles the same IR once more, next to other code. That it does so correctly is trusted, as for all kernels in LLVM IR, and tested.
"""
import argparse
import concurrent.futures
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
from pare_contract import verify  # noqa: E402
from pare_opt_x86 import kernels, planner, proofs, varint_proofs  # noqa: E402
from pare_opt_x86.varint_proofs import No  # noqa: E402
from pare_x86_core import elf, solver  # noqa: E402
from pare_x86_core.solver import bv, conj, disj, require  # noqa: E402

I, X, M = proofs.I, proofs.X, proofs.M  # noqa: E741
OUT = ROOT / "target/pare-opt-x86"
FORMS = ("msb", "msb_top", "lsb", "msb_skew")
CPUS = ("x86-64", "x86-64-v2", "x86-64-v3", "raptorlake")
WINDOW, PAGE, READER = 8, 4096, 24  # bytes: of the load, of a page, of what a kernel with a reader reads and writes there
MIN_BYTES = 3                       # runtime need_bytes threshold: 1-2 byte refills stay on the scalar path
MIN_BITS_NEED = 8 * (MIN_BYTES - 1) + 1  # 17 bits -> ceil((t - n) / 8) >= 3 bytes
BUDGET_MS = 60000


def most_bits(form):
    return 57 if form == "msb_top" else 64


def most_turns(form):
    return 7 if form == "msb_skew" else 8


def variants(form):
    return (True,) if form == "msb_skew" else (False, True)


# -- what a turn does ------------------------------------------------------------------------------------------------------

class Bits:
    """`one` in the terms of Z3"""
    num, shl, shr, both, less = staticmethod(bv), staticmethod(lambda a, n: a << n), staticmethod(z.LShR), staticmethod(lambda a, b: a | b), staticmethod(lambda a, b: a - b)

    @staticmethod
    def wide(x):
        return z.ZeroExt(64 - x.size(), x)


class Terms:
    """`one` in the terms of a contract"""

    def __init__(self, b):
        self.b = b
        self.num, self.both, self.less = lambda v, w=64: b.const(w, v), b.or_, b.sub

    def shl(self, a, n):
        return self.b.apply("shl", a.w, [a, n])

    def shr(self, a, n):
        return self.b.apply("lshr", a.w, [a, n])

    def wide(self, x):
        return self.b.zext(x, 64)


def one(o, form, buf, n, byte, after=None, skew=None):
    """The buffer after one more byte. `n`: the bits in it so far, as 64 bits. `after`, `skew`: the byte behind it, and by how many bits (8 bits wide) the stream is behind"""
    if form == "msb":
        return o.both(o.shl(buf, o.num(8)), o.wide(byte))
    if form == "msb_top":
        return o.both(buf, o.shl(o.wide(byte), o.less(o.num(56), n)))
    if form == "lsb":
        return o.both(buf, o.shl(o.wide(byte), n))
    return o.both(o.shl(buf, o.num(8)), o.wide(o.both(o.shl(byte, skew), o.shr(after, o.less(o.num(8, 8), skew)))))


# -- V1: the kernels ----------------------------------------------------------------------------------------------------------

@functools.lru_cache(None)
def _emitted(so, stamp):
    """(LLVM IR with our kernels and nothing else, {(form, whether it has a reader): symbol}, {form: digest})"""
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / "stub.ll").write_text(proofs.STUB)
        run(proofs.LLVM / "opt", f"-load-pass-plugin={so}", "-passes=evis-seq-kernels,verify", d / "stub.ll", "-S", "-o", d / "k.ll")
        text = (d / "k.ll").read_text()
    ours = re.findall(r"^define[^\n]*@evis_seq_bitbuf_\w+\(.*?^}\n", text, re.S | re.M)
    ids = {n for f in ours for n in re.findall(r"#(\d+)", f)}
    attributes = {m[1]: m[0] for m in re.finditer(r"^attributes #(\d+) = .*$", text, re.M)}
    names, digests = {}, {}
    for f in ours:
        m = re.match(r"define[^\n]*@(evis_seq_bitbuf_(msb_top|msb_skew|msb|lsb)_(plain|cell)_([0-9a-f]{16}))\([^\n]* #(\d+) \{", f)
        digest = m and re.search(r'"evis-kernel"="([0-9a-f]{64})"', attributes[m[5]])
        require(bool(digest) and digest[1].startswith(m[4]) and digests.setdefault(m[2], digest[1]) == digest[1], "a kernel in the plugin has another form")
        names[m[2], m[3] == "cell"] = m[1]
    require(set(names) == {(f, c) for f in FORMS for c in variants(f)}, "the plugin has other kernels")
    called = "".join(x + "\n" for x in text.splitlines() if x.startswith("declare i64 @llvm.bswap.i64("))
    return proofs.STUB + "\n".join(ours) + called + "".join(attributes[i] + "\n" for i in sorted(ids | set(re.findall(r"#(\d+)", called)))), names, digests


def run(*a):
    r = subprocess.run([str(x) for x in a], capture_output=True, text=True, stdin=subprocess.DEVNULL, env={"PATH": "/usr/bin:/bin"})
    if r.returncode:
        raise RuntimeError(f"{Path(a[0]).name} does not make the kernels (exit code {r.returncode}): {r.stderr[-2000:]}")


def _plugin():
    so = kernels.plugin()
    s = os.stat(so)
    return so, (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns)


def emitted():
    return _emitted(*_plugin())


@functools.lru_cache(None)
def _compiled(so, stamp, cpu):
    text, names, _ = _emitted(so, stamp)
    with tempfile.TemporaryDirectory() as d:
        d, out = Path(d), {}
        (d / "k.ll").write_text(text)
        run(proofs.LLVM / "llc", "-O3", f"-mcpu={cpu}", "-function-sections", "-filetype=obj", d / "k.ll", "-o", d / "k.o")
        for at, name in names.items():
            run("objcopy", "-O", "binary", f"--only-section=.text.{name}", d / "k.o", d / "k.bin")
            out[at] = (d / "k.bin").read_bytes()
        relocations = subprocess.check_output(["objdump", "-r", d / "k.o"], text=True)
        require(not re.search(r"\[\.text\.", relocations), "a kernel needs something from outside")
    return out


def code_of(form, cell, cpu):
    return _compiled(*_plugin(), cpu)[form, cell]


def digest(form):
    """What a plan has as `kernel`"""
    return emitted()[2][form]


class Memory(I.RegionEnv):
    """The window may only be read if eight bytes are left, and if they are in the page of the first one."""

    def __init__(self, ctx, regions, cursor=None, hyps=(), tag=""):
        super().__init__(ctx, regions, cursor, hyps, tag)
        self.windows = 0

    def fork(self):
        other = Memory(self.ctx, (), self.cursor, self.hyps, self.tag)
        other.regions, other.written, other.windows = self.regions, dict(self.written), self.windows
        return other

    def load(self, st, addr, n, align, ip):
        found = self.place(addr, n)
        if found and found[0].name == "in":
            k, first = self.ctx, found[0].base
            k.emit("eight bytes left", self.hyps + st.pc, z.ULE(bv(WINDOW), k.left))
            k.emit("one page", self.hyps + st.pc, z.LShR(first + bv(WINDOW - 1), bv(12)) == z.LShR(first, bv(12)))
            self.windows += 1
        return super().load(st, addr, n, align, ip)


class Kernel(I.Obligations):
    """i64 (in, left, buffer, n, target, out), or with a reader i64 (in, left, reader, n, target, skew)"""

    def __init__(self, form, cell, code, name):
        super().__init__(I.Program(code), name)
        self.form, self.cell = form, cell
        self.p, self.left, self.o, self.n, self.t, self.skew = z.BitVecs("in left reader n target skew", 64)
        self.first = X.State.symbolic("caller_", Memory(self, ()))
        reader = I.Region("reader", self.o, READER, word=8, writable=True, reads=((0, 8),), unset=None if cell else lambda _: True)
        self.first.env = Memory(self, [I.Region("in", self.p, WINDOW), reader, I.stack_region(self.first.gpr[X.RSP])])
        self.buf = self.first.env.initial("reader", 0, 8) if cell else z.BitVec("buffer", 64)
        third, last = (self.o, self.skew) if cell else (self.buf, self.o)
        for r, x in zip((X.RDI, X.RSI, X.RDX, X.RCX, X.R8, X.R9), (self.p, self.left, third, self.n, self.t, last)):
            self.first.gpr[r] = x

    def claim(self, what, st, goal):
        self.emit(what, st.env.hyps + st.pc, goal)

    def guard(self):
        """When the kernel does something, in full (including the runtime MIN_BYTES check: T - N >= MIN_BITS_NEED)."""
        out = [z.ULT(self.n, self.t), z.ULE(self.t, bv(most_bits(self.form))), z.UGE(self.t - self.n, bv(MIN_BITS_NEED)),
               z.UGE(self.left, bv(WINDOW)), z.ULE(self.p & bv(PAGE - 1), bv(PAGE - WINDOW))]
        if self.form == "msb_skew":
            out += [z.ULE(self.t - self.n, bv(8 * most_turns(self.form))), z.UGE(self.skew, bv(1)), z.ULE(self.skew, bv(7))]
        if self.cell:
            out += [z.UGE(self.o - self.p, bv(WINDOW)), z.UGE(self.p - self.o, bv(READER))]
        return conj(*out)

    def turns(self, k):
        """The buffer after k turns of the loop"""
        byte, buf = [self.first.env.initial("in", i, 1) for i in range(WINDOW)], self.buf
        for t in range(k):
            after = (byte[t + 1], z.Extract(7, 0, self.skew)) if self.form == "msb_skew" else ()
            buf = one(Bits, self.form, buf, self.n + bv(8 * t), byte[t], *after)
        return buf

    def run(self):
        given, seen = self.first.fork(), set()
        for i, (end, st) in enumerate(self.explore(0, self.first)):
            self.path = f"path{i}"
            require(end == "ret" and not st.dirty, "it returns in another way, or without vzeroupper")
            self.claim("registers of the caller", st, conj(*[st.gpr[r] == given.gpr[r] for r in X.CALLEE_SAVED], st.gpr[X.RSP] == given.gpr[X.RSP]))
            wrote = {at for area, at in st.env.written if area == "reader"}
            seen.add(st.env.windows)
            if not st.env.windows:
                self.claim("k = 0: nothing is done", st, conj(z.BoolVal(not wrote), st.gpr[X.RAX] == bv(0)))
                self.claim("left alone without need", st, z.Not(self.guard()))
                continue
            require(wrote == set(range(READER)) and st.env.windows == 1, "a way that reads twice, or that does not write all three results")
            buf, count, place = (st.env.read("reader", 8 * j, 8) for j in range(3))
            self.claim("k = 0: buffer", st, z.Implies(z.ULE(self.t, self.n), buf == self.buf))
            self.claim("the test in front", st, self.guard())
            if self.cell:
                i, j = z.BitVecs("i j", 64)
                self.claim("reader apart from the window", st, z.Implies(conj(z.ULT(i, bv(WINDOW)), z.ULT(j, bv(READER))), self.p + i != self.o + j))
            cases = []
            for k in range(1, most_turns(self.form) + 1):
                cases.append(conj(z.UGT(self.t - self.n, bv(8 * (k - 1))), z.ULE(self.t - self.n, bv(8 * k))))
                here = lambda what, goal: self.claim(f"k = {k}: {what}", st, z.Implies(cases[-1], goal))  # noqa: B023, E731
                here("turns", st.gpr[X.RAX] == bv(k))
                here("the loop stops there", conj(z.ULT(self.n + bv(8 * (k - 1)), self.t), z.UGE(self.n + bv(8 * k), self.t)))
                here("buffer", buf == self.turns(k))
                here("count", count == self.n + bv(8 * k))
                here("place", place == self.p + bv(k))
            self.claim("min_bytes enforced", st, z.UGE(st.gpr[X.RAX], bv(MIN_BYTES)))
            self.claim("no other k", st, disj(*cases[MIN_BYTES - 1:]))
        require(seen == {0, 1}, "the kernel never does anything, or always")
        return self.queries()


def kernel(form, cell, cpu):
    name = f"{form} {'reader' if cell else 'plain'} {cpu}"
    return solver.conclude(name, lambda: Kernel(form, cell, code_of(form, cell, cpu), name).run(), budget_ms=BUDGET_MS)


# -- kernels with a mistake ------------------------------------------------------------------------------------------------------

# What one writes who does not think of x86 taking shifts modulo 64. With @GUARD@ = jae and @MOST@ = 56 it is right (without the case of 8 bytes), and `mutants` asks for that.
BY_HAND = """
    cmp rsi, 8
    jb .Lno
    cmp r8, 64
    ja .Lno
    cmp rcx, r8
    @GUARD@ .Lno
    mov rax, r8
    sub rax, rcx
    cmp rax, @MOST@
    ja .Lno
    mov r10d, edi
    and r10d, 4095
    cmp r10d, 4088
    ja .Lno
    add rax, 7
    shr rax, 3
    mov r10, rcx
    mov r11, qword ptr [rdi]
@PUT@
    mov qword ptr [r9], rdx
    lea r10, [r10 + 8*rax]
    mov qword ptr [r9 + 8], r10
    lea r10, [rdi + rax]
    mov qword ptr [r9 + 16], r10
    ret
.Lno:
    xor eax, eax
    ret
"""
PUT = {
    "msb": "    bswap r11\n    lea ecx, [8*rax]\n    shl rdx, cl\n    neg ecx\n    shr r11, cl\n    or rdx, r11",  # buf << 8k | w >> (64 - 8k)
    "lsb": "    push rbx\n    lea ecx, [8*rax]\n    mov ebx, 1\n    shl rbx, cl\n    dec rbx\n    and r11, rbx\n    mov ecx, r10d\n    shl r11, cl\n    or rdx, r11\n    pop rbx",  # w & ((1 << 8k) - 1)
    "lsb_ones": "    push rbx\n    lea ecx, [8*rax]\n    neg ecx\n    mov rbx, -1\n    shr rbx, cl\n    and r11, rbx\n    mov ecx, r10d\n    shl r11, cl\n    or rdx, r11\n    pop rbx"}  # w & (-1 >> (64 - 8k))


def by_hand(put, guard, most):
    return elf.assemble("by_hand", BY_HAND.replace("@GUARD@", guard).replace("@MOST@", str(most)).replace("@PUT@", PUT[put]))[0]


def changed(code, pick, change):
    """The code with the one instruction for which `pick` is true changed"""
    found = [i for i in iced.Decoder(64, code, ip=0) if pick(i)]
    require(len(found) == 1, "the kernel does not have this instruction once")
    i = found[0]
    new = change(code[i.ip:i.ip + i.len])
    require(len(new) == i.len, "another length")
    return code[:i.ip] + new + code[i.ip + i.len:]


NOPS = {3: b"\x0f\x1f\x00"}


def no_bswap(form="msb", cell=False, cpu="raptorlake"):
    return changed(code_of(form, cell, cpu), lambda i: i.mnemonic == M.BSWAP, lambda raw: NOPS[len(raw)])


def seven_left(form="lsb", cell=False, cpu="raptorlake"):
    """The test on what is left lets one byte less pass."""
    return changed(code_of(form, cell, cpu), lambda i: i.mnemonic == M.CMP and i.op0_register == iced.Register.RSI, lambda raw: raw[:-1] + bytes([raw[-1] - 1]))


def two_bytes_allowed(form="lsb", cell=False, cpu="raptorlake"):
    """Mutant: lowers the MIN_BYTES check by 1 bit so k = 2 (T - N = 16) leaks onto the fast path."""
    return changed(code_of(form, cell, cpu),
                   lambda i: i.mnemonic in (M.LEA, M.ADD, M.SUB) and i.op_count >= 2 and (
                       (i.op1_kind == iced.OpKind.MEMORY and (i.memory_displacement & 0xFFFFFFFF) == (0x100000000 - MIN_BITS_NEED))
                       or (i.op1_kind in (iced.OpKind.IMMEDIATE8TO64, iced.OpKind.IMMEDIATE8, iced.OpKind.IMMEDIATE32TO64)
                           and (i.immediate(1) & 0xFF) in (MIN_BITS_NEED, (256 - MIN_BITS_NEED) & 0xFF))),
                   lambda raw: raw[:-1] + bytes([(raw[-1] + 1) & 0xFF]))


MUTANTS = {  # name -> (form, its code, the claims that have to fall)
    "no bswap": ("msb", no_bswap, r"k = \d: buffer"),
    "no bswap, at the top": ("msb_top", lambda: no_bswap("msb_top"), r"k = \d: buffer"),
    "msb: a shift by 64 at k = 8": ("msb", lambda: by_hand("msb", "jae", 64), "k = 8: buffer"),
    "msb: a shift by 64 at k = 0": ("msb", lambda: by_hand("msb", "ja", 56), "k = 0: buffer"),
    "lsb: a shift by 64 at k = 8": ("lsb", lambda: by_hand("lsb", "jae", 64), "k = 8: buffer"),
    "lsb: a shift by 64 at k = 0": ("lsb", lambda: by_hand("lsb_ones", "ja", 56), "k = 0: buffer"),
    "seven bytes left": ("lsb", seven_left, "eight bytes left"),
    "min_bytes off by one": ("lsb", two_bytes_allowed, "the test in front"),
}


def claims_of(form, code, which, name="mutant"):
    out = [q for q in Kernel(form, False, code, name).run() if re.search(rf"/{which}\.\d+$", q[0])]
    require(out, "no such claim")
    return out


def mutant(name):
    """(Bitwuzla, Z3) about the claims that this mistake breaks"""
    form, code, which = MUTANTS[name]
    r = solver.conclude(name, lambda: claims_of(form, code(), which), budget_ms=BUDGET_MS, stop_early=False)
    return r.bitwuzla_status, r.z3_status


def right_by_hand(put):
    """The same text with the tests that it needs. All that it computes is right then: what `mutant` refuses is the mistake, and not the way it is written."""
    return solver.conclude(put, lambda: claims_of(put.split("_")[0], by_hand(put, "jae", 56), r"k = \d: (?:buffer|count|place|turns)"), budget_ms=BUDGET_MS)


# -- V2: how many turns pass the tests on the input ----------------------------------------------------------------------------------

def bound_queries():
    """`Bound::emit` in evis_loop_utils.cpp for tests that move by one byte per turn, as `Turn::tests` asks for: in turn t below the result none of them ends
    the loop. `Counted` takes the smallest one. The kernel asks for as many as it makes turns, or one less if the test stands behind the count."""
    out = []
    for w in (32, 64):
        a, x, t = z.BitVecs("a x t", w)
        zero, u1 = bv(0, w), bv(1, w)
        rows = {"distance": (a, a - t == zero),
                "falls, <": (z.If(z.UGE(a, x), a - x + u1, zero), z.ULT(a - t, x)), "falls, <=": (z.If(z.UGT(a, x), a - x - u1 + u1, zero), z.ULE(a - t, x)),
                "rises, >": (z.If(z.ULE(a, x), x - a + u1, zero), z.UGT(a + t, x)), "rises, >=": (z.If(z.ULT(a, x), x - a - u1 + u1, zero), z.UGE(a + t, x))}
        out += [(f"{w} bits: {name}", conj(z.ULT(t, turns), leaves)) for name, (turns, leaves) in rows.items()]
    a, x, t, k, n, target = z.BitVecs("a x t k n target", 64)
    out.append(("the smallest", conj(z.ULT(t, z.If(z.ULT(a, x), a, x)), z.Not(conj(z.ULT(t, a), z.ULT(t, x))))))
    for most in (7, 8):
        for early in (0, 1):  # 1: the last turn need not pass
            out.append((f"{most} turns, {early} less", conj(z.UGE(a, bv(most - early)), z.ULE(k, bv(most)), z.UGE(k, bv(1)), z.ULT(t, k - bv(early)), z.Not(z.ULT(t, a)))))
    # ceil((target - n) / 8) turns, each of which goes on exactly if more than 8 bits are missing
    turns = z.LShR(target - n + bv(7), bv(3))
    given = [z.ULT(n, target), z.ULE(target, bv(64))]
    out.append(("the last turn", conj(*given, z.Not(conj(z.ULT(n + bv(8) * (turns - bv(1)), target), z.UGE(n + bv(8) * turns, target), z.UGE(turns, bv(1)), z.ULE(turns, bv(8)))))))
    return out


# -- V0: a turn of the loop ------------------------------------------------------------------------------------------------------------

class Reader:
    """Memory in one turn: bytes of the input, and maybe the buffer. That a byte is not one of those that the turn has written before is what the plugin
    asks when the program runs, and what V1 proves of a kernel with a reader."""

    def __init__(self, b, tag):
        self.b, self.tag, self.bytes, self.cell, self.writes = b, tag, [], None, []

    def read(self, guard, addr, n):
        b = self.b
        if guard.op == "const" and not guard.val:
            return b.sym(f"{self.tag}not_read{addr.id}.{8 * n}", 8 * n)
        if n == 1:
            self.bytes.append((guard, addr, b.sym(f"{self.tag}byte{len(self.bytes)}", 8)))
            return self.bytes[-1][2]
        if n != 8 or self.cell:
            raise No("a turn reads something besides the byte")
        if any(not self.apart(addr, 8, to, v.w // 8) for _, to, v in self.writes):
            raise No("the buffer is read behind a store")
        self.cell = guard, addr, b.sym(f"{self.tag}cell", 64)
        return self.cell[2]

    def write(self, guard, addr, value):
        if guard.op != "const" or guard.val:
            if any(not self.apart(addr, value.w // 8, to, v.w // 8) for _, to, v in self.writes):
                raise No("two stores to the same place")
            self.writes.append((guard, addr, value))
        return self

    def apart(self, a, size_a, b, size_b):
        """Two places a constant apart do not touch each other. About all others the plugin asks LLVM (`areas`)."""
        d = self.b.sub(a, b)
        return d.op != "const" or size_b <= d.val <= (1 << 64) - size_a


def literals(b, t):
    """The parts of a condition, all of which have to be true"""
    out, stack = [], [(t, True)]
    while stack:
        t, want = stack.pop()
        if t.op == "xor" and len(t.args) == 1 and t.val == 1:
            stack.append((t.args[0], not want))
        elif t.op == ("and" if want else "or"):
            stack += [(a, want) for a in t.args]
        elif t.op != "const" or t.val != want:
            out.append(t if want else b.inv(t))
    return out


class Turn:
    """One turn from the given values of the phis"""

    def __init__(self, region, b, phis, k, tag):
        self.memory = Reader(b, tag)
        self.step = region.step(phis, k, self.memory)
        self.next, self.exits, self.back = self.step.next, self.step.exits, self.step.back
        value = lambda nodes: [region.value(n, self.step.memo, region.frame) for n in nodes]  # noqa: E731
        self.after = [value(n for out in e["live_outs"] for n in out) for e in region.c["exits"]]
        self.direct = [value(nodes) for nodes in region.c["direct_live_outs"]]  # used after the loop, and nothing says behind which way out


def compare(contract, row, b, stats):
    """What the loop does with a buffer, in the words of a plan. `row`, from the plugin, says which formula for the target to try, and which form. Whether they are
    right is asked here. `elsewhere`: places of values that must not be used where the loop goes with enough bits. The contract does not say where they are used. The
    plugin does (`usedBehind`), and has to name the same ones."""
    region = verify.Region(varint_proofs.bare(contract), b)
    form, target, offset, k = row["form"], row["goal"], row["offset"], b.sym("K", 64)
    if form not in FORMS or target not in ("fixed", "value", "left"):
        raise No("no such form of a bit buffer")
    phis = region.symbols()
    t = Turn(region, b, phis, k, "")
    then = Turn(region, b, t.next, b.add(k, b.const(64, 1)), "next_")
    num, sure = lambda v: b.const(64, v), lambda given, goal: verify.prove(b, given, goal, stats)  # noqa: E731

    # What moves, and what is the buffer
    steps = [b.sub(new, old) for new, old in zip(t.next, phis, strict=True)]
    moves = [verify.signed(d.val, d.w) if d.op == "const" else None for d in steps]
    others, cell = [i for i, x in enumerate(moves) if x is None], t.memory.cell
    if len(others) + bool(cell) != 1:
        raise No("not one buffer")
    if cell:
        old, new = cell[2], [v for _, to, v in t.memory.writes if to is cell[1]]
        if len(new) != 1:
            raise No("the buffer is not written back")
        new = new[0]
    else:
        old, new = phis[others[0]], t.next[others[0]]
        if old.w != 64 or contract["body"]["phis"][others[0]]["ptr"]:
            raise No("a buffer that has not 64 bits")

    # The bytes
    got = t.memory.bytes
    if len(got) != (2 if form == "msb_skew" else 1) or len(then.memory.bytes) != len(got):
        raise No("a turn reads another number of bytes")
    if len(got) == 2 and b.sub(got[1][1], got[0][1]) is not num(1):
        got = got[::-1]
    if len(got) == 2 and b.sub(got[1][1], got[0][1]) is not num(1):
        raise No("the second byte is not the next one")
    if any(b.sub(y[1], x[1]) is not num(1) for x, y in zip(t.memory.bytes, then.memory.bytes)):
        raise No("the bytes are not read one after the other")
    index = {id_: i for _, addr, n, i in t.step.reads if n == 1 for id_ in [addr.id]}
    loads = [planner.spot(contract, index[x[1].id]) for x in got]

    # The tests
    data, counters = {x[2].id for x in got} | {old.id}, {p.id for p in phis if p is not old}
    eight = {p.id for p, by, x in zip(phis, moves, contract["body"]["phis"]) if by in (8, -8) and not x["ptr"]}
    parts = literals(b, t.back)
    count, rest = [x for x in parts if eight & b.symbols(x)], [x for x in parts if not eight & b.symbols(x)]
    if len(count) != 1 or len(counters & b.symbols(count[0])) != 1:
        raise No("not one test on the number of bits")
    if any(data & b.symbols(x) for x in parts):
        raise No("something else than counters decides whether the loop ends")
    if not any(counters & b.symbols(x) for x in rest):
        raise No("nothing says where the input ends")
    count = count[0]
    at = next(i for i, p in enumerate(phis) if p.id in b.symbols(count) & counters)
    q, rises = phis[at], moves[at] == 8

    # The number of bits n and the target
    if (target == "left") != (not rises and form in ("msb", "msb_skew")):
        raise No("the count goes the other way")
    if target == "fixed":
        want = num(offset % (1 << 64))
    elif target == "left":
        want = b.add(b.zext(q, 64), num(offset % (1 << 64)))
    else:
        test = count.args[0] if count.op == "xor" else count
        side = [x for x in test.args if q.id not in b.symbols(x)] if test.op in ("ult", "slt") else []
        if len(side) != 1:
            raise No("a test on the number of bits that is not understood")
        want = b.add(b.zext(side[0], 64), num(offset % (1 << 64)))
    skew, more = (), []
    if form == "msb_skew":
        up, down = (next((x.args[1] for x in verify.closure([new]) if x.op == op and x.args[0] is byte[2]), None) for op, byte in (("shl", got[0]), ("lshr", got[1])))
        if up is None or down is None:
            raise No("two bytes that are not put together by shifts")
        skew = got[1][2], b.ext(b.zext(up, 64), 0, 8)
        more = [b.ult(b.sub(b.zext(up, 64), num(1)), num(7)), b.eq(b.add(b.zext(up, 64), b.zext(down, 64)), num(8))]
    say = []
    for n, about in numbers(b, form, target, q, rises, old, got[0][2], new):
        given = [b.ult(n, want), b.ule(want, num(most_bits(form))), *more]
        if form == "msb_skew":
            given.append(b.ule(b.sub(want, n), num(8 * most_turns(form))))
        missing, known = b.sub(want, n), {q.id: t.next[at]}
        last = b.ule(missing, num(8))
        goes_on = b.inv(last)
        claims = [([goes_on], count, "the loop ends with too few bits"), ([last], b.inv(count), "the loop goes on with enough bits"),
                  ([goes_on], b.eq(b.sub(b.rebuild(want, known, {}), b.rebuild(n, known, {})), b.sub(missing, num(8))), "a turn does not count 8 bits"),
                  ([], b.eq(new, one(Terms(b), form, old, n, got[0][2], *skew)), "a turn puts something else into the buffer")]
        if target != "left":
            claims.append(([goes_on], b.eq(b.rebuild(n, known, {}), b.add(n, num(8))), "a turn does not count 8 bits"))
        wrong = next((why for hyps, goal, why in claims if not sure(given + hyps, goal)), None)
        if wrong is None:
            break
        say.append(wrong)
    else:
        raise No(say[0] if say else "the byte is not shifted by the number of bits")
    varint_proofs.possible(b, [*given, goes_on, *rest], "no turn that is followed by another one can be shown")
    varint_proofs.possible(b, [*given, last, *rest], "no last turn can be shown")

    # The way out with enough bits. `strict`: only if the tests on the input let this turn pass
    out, strict = next(((j, s) for s in (False, True) for j, x in enumerate(t.exits) if sure([*given, last, *(rest if s else ())], x)), (None, None))
    if out is None:
        raise No("with enough bits the loop does not always end at the same place")
    passes = [*given, *(rest if strict else ())]
    if not all(sure(passes, guard) for guard, *_ in [*got, *t.memory.writes, *([cell] if cell else [])]):
        raise No("something that only some turns do")

    # Everything else moves by a constant
    def moving(x, y):
        return x is new or x.w == y.w and b.sub(y, x).op == "const"
    if len(then.memory.writes) != len(t.memory.writes):
        raise No("something that only some turns do")
    for (_, to, v), (_, to2, v2) in zip(t.memory.writes, then.memory.writes):
        if to is not to2 or b.symbols(to) & {p.id for p in phis}:
            raise No("a store to a place that moves")
        if not moving(v, v2):
            raise No("a store of something that is neither a counter nor the buffer")
    if not all(moving(x, y) for x, y in zip(t.after[out], then.after[out], strict=True)):
        raise No("something is used after the loop that is neither a counter nor the buffer")
    made = contract["live_outs_made_at"]
    if len(made) != len(t.direct):
        raise No("a contract that does not say where the values are made that are used after the loop")
    elsewhere = sorted(list(at) for at, xs, ys in zip(made, t.direct, then.direct) if not all(map(moving, xs, ys)))
    return {"form": form, "goal": target, "offset": offset, "loads": loads, "cell": bool(cell), "stores": len(t.memory.writes), "n": about, "exit": out, "strict": strict, "elsewhere": elsewhere, "tests on counters": len(parts)}


def numbers(b, form, target, q, rises, old, byte, new):
    """[(n in 64 bits, the same in words)]: what the number of bits may be, to be proved. A byte of 1 in an empty buffer shows by how much it was shifted."""
    wide, num = b.zext(q, 64), lambda v: b.const(64, v % (1 << 64))
    if form in ("msb", "msb_skew"):
        yield (num(0), "0") if target == "left" else (wide, "the counter")
        return
    for x in range(256):
        put = b.rebuild(new, {old.id: num(0), byte.id: b.const(8, 1), q.id: b.const(q.w, x)}, {})
        if put.op == "const" and put.val and not put.val & put.val - 1:
            shift = put.val.bit_length() - 1
            n = shift if form == "lsb" else 56 - shift
            for more in (0, 64, -64, 128, -128):  # a shift modulo 64 does not tell
                c = (n - x if rises else n + x) + more
                yield b.add(wide, num(c)) if rises else b.sub(num(c), wide), f"the counter + {c}" if rises else f"{c} - the counter"
            return


def check(region, row):
    """(what a plan has to say, None) or (None, why not). `region`: a RegionContract. `row`: what `surveyBitbuf` says about this loop"""
    try:
        if region.contract["kind"] != "loop" or not region.usable:
            raise No("not a loop with a complete contract")
        if region.children:
            raise No("a loop with another one inside")
        varint_proofs.only_bytes(region.contract)
        asked = varint_proofs.gate(region)
        stats = verify.Stats()
        with verify.one_builder():
            facts = compare(region.contract, row, verify._new_builder(), stats)
        return {**facts, "undef": asked, "queries": stats.queries, "region": region.id, "contract": region.digest}, None
    except No as e:
        return None, str(e)
    except (verify.Unsupported, KeyError, ValueError, IndexError) as e:
        return None, f"error {e!r}"


# -- what the instructions mean -------------------------------------------------------------------------------------------------------

def instructions():
    """Every instruction of the kernels -> its bytes"""
    show, out = iced.Formatter(iced.FormatterSyntax.INTEL), {}
    for cpu in CPUS:
        for form in FORMS:
            for cell in variants(form):
                code = code_of(form, cell, cpu)
                for i in iced.Decoder(64, code, ip=0):
                    out.setdefault(show.format(i), code[i.ip:i.ip + i.len])
    return out


def against_cpu(trials=200):
    mc = proofs.binary_check.private("pare_x86_core.model_check")
    mc.X = X
    return mc.check_instructions(list(instructions().values()), trials)


# -- all of it --------------------------------------------------------------------------------------------------------------------------

TASKS = [("bound", None), ("cpu", None), ("mutants", None)] + [("kernel", (f, c, cpu)) for f in FORMS for c in variants(f) for cpu in CPUS]


@functools.lru_cache(None)
def prover(kind):
    """The digest of the programs that a proof goes through"""
    here = ROOT / "tools"
    files = [Path(__file__), Path(proofs.__file__), *sorted((here / "pare_x86_core").glob("*.py"))]
    if kind == "turn":
        files += [Path(varint_proofs.__file__), Path(planner.__file__), Path(noundef_gate.__file__), *sorted((here / "pare_contract").glob("*.py"))]
    h = hashlib.sha256(solver.solver_versions().encode())
    for f in files:
        data = f.read_bytes()
        h.update(f"{f.name}:{len(data)}:".encode() + data)
    return h.hexdigest()


def proof_key(task):
    kind, arg = task
    about = {"bound": lambda: b"", "cpu": lambda: proofs.processor() + b"".join(sorted(instructions().values())), "mutants": lambda: b"".join(code() for _, code, _ in MUTANTS.values()),
             "kernel": lambda: code_of(*arg)}[kind]()
    return hashlib.sha256(json.dumps(["bitbuf", task, prover(kind)]).encode() + about).hexdigest()


def one_task(task):
    """A row about one proof. Runs in a process of its own."""
    ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)  # PR_SET_DUMPABLE, 0
    began, (kind, arg) = time.time(), task
    if kind == "cpu":
        r = against_cpu()
        return {"name": f"{r['instructions']} instructions on this processor", "proved": not r["mismatches"], "queries": r["runs"], "seconds": round(time.time() - began, 1), "why": r["mismatches"]}
    if kind == "mutants":
        said, right = {n: mutant(n) for n in MUTANTS}, {n: right_by_hand(n) for n in PUT}
        return {"name": f"{len(said)} kernels with a mistake are refused", "proved": all(x == ("sat", "sat") for x in said.values()) and all(r.verified for r in right.values()),
                "queries": len(said) + sum(r.details.get("queries", 0) for r in right.values()), "seconds": round(time.time() - began, 1), "why": "", "said": said}
    r = solver.conclude("turns that pass the tests on the input", bound_queries, budget_ms=BUDGET_MS) if kind == "bound" else kernel(*arg)
    return {"name": r.property_name, "proved": r.verified, "queries": r.details.get("queries", 0), "seconds": round(time.time() - began, 1), "why": r.details.get("error") or r.details.get("failed") or ""}


def prove(tasks=None, say=None, workers=None):
    """A row for each task. What was proved before with the same code, the same programs and the same solvers is not done again."""
    tasks = TASKS if tasks is None else tasks
    keys = {t: proof_key(t) for t in tasks}
    rows = {t: solver.recall("pare_opt_x86", keys[t], OUT / "proofs") for t in tasks}
    new = [t for t in tasks if not (rows[t] and rows[t].get("proved") is True)]
    if new:
        with concurrent.futures.ProcessPoolExecutor(min(workers or solver.workers(2), len(new))) as pool:
            jobs = {pool.submit(one_task, t): t for t in new}
            for j in concurrent.futures.as_completed(jobs):
                t, row = jobs[j], j.result()
                rows[t] = row
                if row["proved"]:
                    solver.keep("pare_opt_x86", keys[t], OUT / "proofs", row)
                if say:
                    say(row)
    return [rows[t] for t in tasks]


@functools.lru_cache(None)
def ensure(form):
    """The proofs behind the kernels of this form, all of them. Raises if one fails: then nothing may be planned."""
    rows = prove([t for t in TASKS if t[1] is None or t[1][0] == form])
    if not all(r["proved"] for r in rows):
        raise SystemExit("a kernel without proof: " + "; ".join(f"{r['name']}: {r['why']}" for r in rows if not r["proved"]))
    return {"kernel": digest(form), "queries": sum(r["queries"] for r in rows if "processor" not in r["name"]), "proofs": [r["name"] for r in rows]}


def main(argv):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--form", choices=FORMS)
    a = a.parse_args(argv)
    say = lambda r: print(f"{'proved' if r['proved'] else 'FAILED':7} {r['name']:44} {r['queries']:6} {r['seconds']:6.1f} s  {r['why'] or ''}", flush=True)  # noqa: E731
    began = time.time()
    rows = prove([t for t in TASKS if a.form is None or t[1] is None or t[1][0] == a.form], say)
    print(f"{sum(r['proved'] for r in rows)} of {len(rows)} proofs, {time.time() - began:.0f} s")
    return 0 if all(r["proved"] for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

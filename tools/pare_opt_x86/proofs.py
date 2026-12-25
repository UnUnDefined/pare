#!/usr/bin/env python3
"""Proofs of the kernels that the plugin puts into programs.

    python3 -B tools/pare_opt_x86/proofs.py [--no-model]

What is proved about machine code, for all inputs, by Bitwuzla and Z3 (both have to agree):

  scan     Every class of bytes: bit i of the mask says whether the kernel may skip byte i of a block, for all tables.
           The skeleton: whatever the masks are, result <= n, all bytes in front of the result may be skipped, only the
           registers that the plugin declares are changed, and every load stays inside a page that holds a byte which
           the loop reads as well.
  mul_acc  y += x * m + carry for all lengths, with x and y apart or the same (`limbs.py`).
  blocks   The kernels in LLVM IR, as llc compiles them for this processor: hex decoding and encoding, four sums of
           sums, CRC-32C. In a program they are compiled again next to other code; that LLVM does the same there is
           trusted, and tested by `test_pare_opt_x86.py`.
  fold     A CRC by carry-less multiplication, for one polynomial at a time: `ensure_fold` proves the one that a loop has
           before the planner may use it. Four lanes hold a message whose CRC from 0 is the checksum so far. Three parts:
           the first 64 bytes make such lanes, a block of 64 bytes keeps that true, the end gives the checksum. Each is compared
           with the CRC bit by bit, for every checksum, every lane and every byte. By induction this is any number of blocks.

The meaning of the instructions comes from `pare_x86_core/x86sem.py`. Every instruction of every kernel is compared with
this processor, and those that work on registers alone with x86-model in AnTT.

Not proved: that LLVM keeps the promises of an inline assembly statement (operands in the registers that were asked for).

Each proof is remembered by itself (`proof_key`): under the bytes that the assembler or llc made of its kernel, the files that prove, and the
versions of both solvers and of the decoder. So another byte in a kernel asks for one new proof, and an edit elsewhere in the plugin for none.
"""
import argparse
import collections
import concurrent.futures
import ctypes
import functools
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import random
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
from pare_opt_x86 import kernels  # noqa: E402
from pare_x86_audit import binary_check  # noqa: E402
from pare_x86_core import elf, solver  # noqa: E402
from pare_x86_core.solver import bv, byte_of, conj, disj, extract, require  # noqa: E402

JOBS = solver.workers(int(os.environ.get("PARE_BUILD_JOBS") or 2))  # pare_slot.py says how many
solver.default_jobs = lambda: 1  # `prove` runs whole proofs side by side
X = binary_check.X  # x86sem with more instructions
_spec = importlib.util.spec_from_file_location("pare_x86_core.inductive_with_more", ROOT / "tools/pare_x86_core/inductive.py")
I = sys.modules[_spec.name] = importlib.util.module_from_spec(_spec)  # noqa: E741  a copy of its own, on top of that
_spec.loader.exec_module(I)
I.X = X
M = iced.Mnemonic
OUT = ROOT / "target/pare-opt-x86"
LLVM = Path.home() / ".cache/pare-llvm-23.1-headers/rust-dev/bin"
POLY = 0x82F63B78


# -- the scan kernels ---------------------------------------------------------------------------------------------------

ROWS = {"low": 4, "high": 4, "full": 6, "eq1": 1, "eq2": 2, "eq3": 3, "range": 2, "sign": 0}
CONSTANT = {"low": {2: 15, 3: 0}, "high": {2: 15, 3: 0}, "full": {2: 15, 3: 0, 5: 128}}  # what `wellFormed` insists on
SPACE = 1 << 57  # no program can have read more bytes in a row than there are addresses


def clobbers():
    """class -> vector registers that the plugin declares as changed, from its source"""
    listed = re.search(r"kClasses\[\]\s*=\s*\{(.*?)\};", kernels.SOURCE.read_text(), re.S)  # `kNib` has the same form and is for the parsers
    require(listed is not None, "the plugin has no list of classes")
    rows = re.findall(r'\{"(\w+)", kClass_\w+, (\d), "([^"]*)"\}', listed.group(1))
    require({n: int(k) for n, k, _ in rows} == ROWS, "the classes in the plugin are not the ones known here")
    return {n: {int(k) for k in re.findall(r"~\{ymm(\d+)\}", x)} for n, _, x in rows}


@functools.lru_cache(None)
def scan_code(name):
    """(code, [(start, end) of each copy of the class])"""
    count = [0]

    def marked(_):
        count[0] += 1
        return f".Lin{count[0]}:{kernels.texts()['kClass_' + name]}.Lout{count[0]}:"
    code, at = elf.assemble("scan", re.sub("@CLASS@", marked, kernels.texts()["kScan"]))
    require(code == elf.assemble("scan", kernels.scan_text(name))[0], "labels changed the code")
    return code, [(at[f".Lin{i}"], at[f".Lout{i}"]) for i in range(1, count[0] + 1)]


def decode(code):
    return {i.ip: i for i in iced.Decoder(64, code, ip=0)}


def stops(name, rows, b):
    """The kernel must not skip byte `b`: `skips` of the plugin, turned around, for tables of symbols."""
    at = lambda row, i: X.mux([byte_of(row, k) for k in range(16)], i)  # noqa: E731
    if name in ("low", "high", "full"):
        upper = at(rows[4], extract(3, 0, b)) if name == "full" else bv(0, 8)
        row = z.If(z.ULT(b, bv(128, 8)), at(rows[0], extract(3, 0, b)), upper)
        hit = row & at(rows[1], extract(7, 4, b)) != bv(0, 8)
        return z.Not(hit) if name == "high" else hit
    if name == "range":
        return z.UGT(b - byte_of(rows[0], 0), byte_of(rows[1], 0))
    if name == "sign":
        return z.UGE(b, bv(128, 8))
    return disj(*[b == byte_of(r, 0) for r in rows])


class Pure(X.Env):
    """No memory at all."""

    def fork(self):
        return self


def class_claims(name):
    """The code of a class: eax gets one bit per byte of ymm0, ZF says that there are none, little else changes."""
    code, spots = scan_code(name)
    require(len({code[a:b] for a, b in spots}) == 1, "the copies of the class differ")
    ins, (start, end) = decode(code), spots[0]
    rows, given = [], []
    for i in range(ROWS[name]):
        if i in CONSTANT.get(name, {}):
            rows.append(bv(int.from_bytes(bytes([CONSTANT[name][i]]) * 16, "little"), 128))
        elif name in CONSTANT:
            rows.append(z.BitVec(f"row{i}", 128))
        else:
            rows.append(z.Concat(*[z.BitVec(f"row{i}", 8)] * 16))
    st = X.State.symbolic("", Pure())
    for i, r in enumerate(rows):
        st.vec[3 + i] = z.Concat(r, r)
    before = st.fork()
    ip = start
    while ip != end:
        ((cond, ip),) = X.execute(st, ins[ip])
        require(cond is None, "a branch in a class")
    changed = {i for i in range(16) if not z.eq(st.vec[i], before.vec[i])}
    require(changed <= clobbers()[name], f"{name}: changes ymm{changed} but declares {clobbers()[name]}")
    require(all(z.eq(st.gpr[i], before.gpr[i]) for i in range(1, 16)), "another register than eax changes")
    yield f"class {name}: upper half", extract(63, 32, st.gpr[0]) != bv(0, 32)
    yield f"class {name}: ZF", st.peek("ZF") != (extract(31, 0, st.gpr[0]) == bv(0, 32))
    for i in range(32):
        yield f"class {name}: byte {i}", conj(*given, X.bit(st.gpr[0], i) != stops(name, rows, byte_of(before.vec[0], i)))


class Skeleton:
    """The scan kernel around its class. A block of memory is a value nobody knows, a class turns it into any mask, and one
    byte j that is held fixed stands for all of them: `stop` says whether the loop may stop at it."""

    def __init__(self, name):
        self.name, (self.code, self.spots) = name, scan_code(name)
        self.ins, self.claims, self.count = decode(self.code), [], 0
        self.p, self.n, self.j, self.stop = z.BitVec("p", 64), z.BitVec("n", 64), z.BitVec("j", 64), z.Bool("stop")
        heads = {i.near_branch_target for i in self.ins.values() if i.is_jcc_short_or_near and i.near_branch_target <= i.ip}
        require(len(heads) == 1, "not one loop")
        self.head = heads.pop()

    def fresh(self, what, bits):
        self.count += 1
        return z.BitVec(f"{what}.{self.count}", bits)

    def owe(self, what, st, goal):
        self.claims.append((f"scan {self.name}: {what}.{len(self.claims)}", conj(z.UGE(self.n, bv(1)), *st.pc, z.Not(goal))))

    class Memory(X.Env):
        def __init__(self, proof, walked):
            self.proof, self.walked, self.blocks = proof, walked, {}

        def fork(self):
            other = Skeleton.Memory(self.proof, self.walked)
            other.blocks = dict(self.blocks)
            return other

        def fresh(self, name, bits=None):
            self.proof.count += 1
            label = f"{name}.{self.proof.count}"
            return z.Bool(label) if bits is None else z.BitVec(label, bits)

        def load(self, st, addr, n, align, ip):
            me = self.proof
            require(n == 32, "a load that is no block")
            if align > 1:
                me.owe(f"aligned@{ip:#x}", st, addr & bv(align - 1) == bv(0))
            # All bytes in front of byte `walked` may be skipped and walked < n, so the loop reads that one, too.
            page = lambda a: z.LShR(a, bv(12))  # noqa: E731
            me.owe(f"page@{ip:#x}", st, conj(z.ULT(self.walked, me.n), page(addr) == page(me.p + self.walked), page(addr + bv(31)) == page(addr)))
            block = me.fresh("block", 256)
            self.blocks[block.get_id()] = block, addr
            return block

        def store(self, *_):
            raise solver.Reject("a scan that writes")

    def start(self, walked):
        st = X.State.symbolic("at_" + ("entry" if walked is None else "head") + "_", Skeleton.Memory(self, bv(0) if walked is None else walked))
        st.gpr[X.RDI], st.gpr[X.RSI] = self.p, self.n
        self.vectors = [z.BitVec(f"constant{i}", 256) for i in range(16)]
        st.vec = list(self.vectors)
        return st

    def invariant(self, rcx):
        """At the head of the loop: the bytes from rdi to rcx may all be skipped."""
        seen = rcx - self.p
        return [rcx & bv(31) == bv(0), z.ULE(seen, bv(SPACE + 32)), z.Implies(z.ULT(self.j, seen), z.Not(self.stop))]

    def mask(self, st, end):
        """The class, by what `class_claims` says about it."""
        found = st.env.blocks.get(st.vec[0].get_id())
        require(found is not None, "the class does not look at a block from memory")
        eax, at = self.fresh("mask", 32), self.j - (found[1] - self.p)
        st.gpr[X.RAX] = z.ZeroExt(32, eax)
        for f in X.FLAGS:
            st.flags[f] = z.Bool(f"flag.{self.count}.{f}")
        st.flags["ZF"] = eax == bv(0, 32)
        for i in clobbers()[self.name]:
            st.vec[i] = self.fresh("vector", 256)
        # If byte j is in this block then its bit in the mask is `stop`.
        st.pc.append(z.Implies(z.ULT(at, bv(32)), (extract(0, 0, z.LShR(eax, extract(31, 0, at))) == bv(1, 1)) == self.stop))
        return end

    def run(self):
        entry, rcx = self.start(None), z.BitVec("rcx", 64)
        self.walk(0, entry, None)
        loop = self.start(rcx - self.p)
        loop.gpr[X.RCX] = rcx
        loop.pc += self.invariant(rcx)
        self.walk(self.head, loop, rcx)
        return self.claims

    def walk(self, ip, st, rcx):
        inside, first = dict(self.spots), True
        work = [(ip, st, first)]
        while work:
            ip, st, first = work.pop()
            if ip == self.head and not first:
                self.owe("invariant", st, conj(*self.invariant(st.gpr[X.RCX])))
                if rcx is not None:
                    self.owe("ends", st, z.UGT(st.gpr[X.RCX] - self.p, rcx - self.p))
                self.untouched(st)
                continue
            if ip == len(self.code):
                k = st.gpr[X.RAX]
                self.owe("result", st, conj(z.ULE(k, self.n), z.Implies(z.ULT(self.j, k), z.Not(self.stop))))
                self.untouched(st)
                continue
            if ip in inside:
                work.append((self.mask(st, inside[ip]), st, False))
                continue
            ins = self.ins[ip]
            if rcx is not None and ins.mnemonic in (M.VMOVDQA, M.VMOVDQU):
                # The loop has read these bytes itself: they exist, and there are not more of them than addresses.
                self.owe("reached", st, z.ULT(st.env.walked, self.n))
                st.pc.append(z.ULE(st.env.walked, bv(SPACE)))
            outs = X.execute(st, ins)
            for cond, target in outs:
                branch = st.fork() if len(outs) > 1 else st
                if cond is not None:
                    branch.pc.append(cond)
                work.append((target, branch, False))

    def untouched(self, st):
        """The plugin declares rax, rcx, rdx and the registers of the class. Nothing else may change, inputs included."""
        for i in range(16):
            if i in (X.RAX, X.RCX, X.RDX):
                continue
            want = {X.RDI: self.p, X.RSI: self.n}.get(i)
            require(z.eq(st.gpr[i], want) if want is not None else st.gpr[i].num_args() == 0, f"register {i} changes")
        require(all(z.eq(a, b) for i, (a, b) in enumerate(zip(st.vec, self.vectors)) if i not in clobbers()[self.name]), "a vector register changes")


def scan(name):
    return solver.conclude(f"scan {name}", lambda: [*class_claims(name), *Skeleton(name).run()], {"code": hashlib.sha256(scan_code(name)[0]).hexdigest()})


# -- limbs --------------------------------------------------------------------------------------------------------------

def mul_acc(aliasing):
    from pare_opt_x86 import limbs
    kernel = limbs.synth_adx_mul_acc()
    code, _ = elf.assemble("kernel", kernels.texts()["kMulAcc"])
    require(code == kernel.code_bytes, "kMulAcc is not the kernel that synth_adx_mul_acc makes")
    return limbs.verify_adx_mul_acc(kernel, aliasing=aliasing)


# -- blocks in LLVM IR --------------------------------------------------------------------------------------------------

STUB = '''target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"
'''
BLOCKS = ("pare_hex_decode", "pare_hex_encode", "pare_adler4", "pare_crc32c", "pare_crc32c_byte")


def compiled(fold=None):
    """kernel -> its machine code with the constants behind it. With `fold` = (width, order, polynomial) the parts of that fold. The two plugins
    make other code of the same kernels, so what is remembered here belongs to one file: `kernels.old_plugin` may begin and end in between."""
    if fold is not None:
        width, order, poly = fold
        require(width in (8, 16, 32, 64) and order in ("lsb", "msb") and 0 < poly < 1 << width, f"no kernel for a CRC of {width} bits, {order}, with {poly:#x}")
    so = kernels.plugin()
    s = os.stat(so)
    return _compiled(so, (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns), fold)


@functools.lru_cache(None)
def _compiled(so, stamp, fold):
    """Cache the machine code by plugin path, file identity and fold parameters."""
    names = BLOCKS if fold is None else [f"pare_crc_{part}_{bits}_{spelled(fold, '_')}" for part in PARTS for bits in (128, 256)]
    with tempfile.TemporaryDirectory() as d:
        d, out = Path(d), {}
        (d / "stub.ll").write_text(STUB)

        def run(*a, **k):
            r = subprocess.run([str(x) for x in a], capture_output=True, text=True, **k)
            if r.returncode:
                raise RuntimeError(f"{Path(a[0]).name} does not make the kernels (exit code {r.returncode}): {r.stderr[-2000:]}")
        run(LLVM / "opt", "-load-pass-plugin", so, "-passes=pare-x86-kernels", d / "stub.ll", "-o", d / "k.bc", env={"PARE_X86_KERNELS": spelled(fold, ":") if fold else "1", "PATH": "/usr/bin:/bin"})
        run(LLVM / "llc", "-O3", "-mcpu=raptorlake", "-function-sections", "-filetype=obj", d / "k.bc", "-o", d / "k.o")
        for name in names:
            (d / "one.ld").write_text("SECTIONS { .text 0 : SUBALIGN(32) { *(.text.%s) *(.rodata*) } /DISCARD/ : { *(*) } }" % name)
            run("ld", "-T", d / "one.ld", "-e", name, d / "k.o", "-o", d / "k.elf")
            run("objcopy", "-O", "binary", "--only-section=.text", d / "k.elf", d / "k.bin")
            out[name] = (d / "k.bin").read_bytes()
        return out


compiled.cache_clear = _compiled.cache_clear


def straight(name, size_in, size_out, fold=None):
    """(proof, state at the end) of a kernel `void f(in, out)` without branches"""
    source, target = z.BitVecs("in out", 64)
    proof = I.Bounded(I.Program(compiled(fold)[name]), name, {X.RDI: source, X.RSI: target},
                      [I.Region("in", source, size_in), I.Region("out", target, size_out, writable=True)])
    (st,) = proof.paths()
    return proof, st


def digit(c):
    """(is a hex digit, its value)"""
    between = lambda lo, hi: conj(z.UGE(c, bv(ord(lo), 8)), z.ULE(c, bv(ord(hi), 8)))  # noqa: E731
    return (disj(between("0", "9"), between("a", "f"), between("A", "F")),
            z.If(between("0", "9"), c - bv(ord("0"), 8), z.If(between("a", "f"), c - bv(ord("a") - 10, 8), c - bv(ord("A") - 10, 8))))


def hex_decode():
    proof, st = straight("pare_hex_decode", 32, 20)
    c = [st.env.initial("in", i, 1) for i in range(32)]
    bad = st.env.read("out", 16, 4)
    for i in range(32):
        proof.claim(f"digit {i}", st, X.bit(bad, i) == z.Not(digit(c[i])[0]))
    for i in range(16):
        (ok1, high), (ok2, low) = digit(c[2 * i]), digit(c[2 * i + 1])
        proof.claim(f"byte {i}", st, z.Implies(conj(ok1, ok2), st.env.read("out", i, 1) == high << 4 | low))
    return proof.queries()


def hex_encode():
    proof, st = straight("pare_hex_encode", 32, 32)
    table = [st.env.initial("in", 16 + i, 1) for i in range(16)]
    for i in range(16):
        x = st.env.initial("in", i, 1)
        proof.claim(f"high {i}", st, st.env.read("out", 2 * i, 1) == X.mux(table, extract(7, 4, x)))
        proof.claim(f"low {i}", st, st.env.read("out", 2 * i + 1, 1) == X.mux(table, extract(3, 0, x)))
    return proof.queries()


def linear(t):
    """symbol -> coefficient modulo 2^32, for a sum of 32-bit terms. Anything that is no sum counts as a symbol."""
    kind = t.decl().kind()
    if z.is_bv_value(t):
        return collections.Counter({None: t.as_long()})
    if kind == z.Z3_OP_BADD:
        out = collections.Counter()
        for x in t.children():
            for k, c in linear(x).items():
                out[k] = (out[k] + c) % 2**32
        return out
    if kind == z.Z3_OP_BMUL and z.is_bv_value(t.arg(1)):
        return collections.Counter({k: c * t.arg(1).as_long() % 2**32 for k, c in linear(t.arg(0)).items()})
    return collections.Counter({t.get_id(): 1})


def adler4():
    """A block holds a[j] = A[j] + A[j + 4] and b[j] = S[j] + S[j + 4] + 8 (L[j] + L[j + 4]). After it the same sums stand for
    eight more turns. The loop starts with a[j] = A[j], b[j] = S[j] and zeros, and ends by adding up.

    The solvers show what the code adds to each lane. That these sums are eight turns is then a comparison of coefficients."""
    proof, st = straight("pare_adler4", 128, 96)
    byte = [z.ZeroExt(24, st.env.initial("in", k, 1)) for k in range(32)]
    old = [[st.env.initial("in", 32 + 32 * i + 4 * k, 4) for k in range(8)] for i in range(3)]
    new = [[], [], []]
    for k in range(8):  # lane k holds turns 0 to 3 of sum k, or turns 4 to 7 of sum k - 4
        mine = [(t, byte[4 * t + k % 4]) for t in (range(4) if k < 4 else range(4, 8))]
        new[0].append(functools.reduce(lambda x, y: x + y[1], mine, old[0][k]))
        new[1].append(functools.reduce(lambda x, y: x + y[1] * bv(8 - y[0], 32), mine, old[1][k]))
        new[2].append(old[2][k] + old[0][k])
        for i, what in enumerate("ASL"):
            proof.claim(f"{what} {k}", st, st.env.read("out", 32 * i + 4 * k, 4) == new[i][k])
    held = lambda x, j: (x[0][j] + x[0][j + 4], x[1][j] + x[1][j + 4] + (x[2][j] + x[2][j + 4]) * bv(8, 32))  # noqa: E731
    for j in range(4):
        a, b = held(old, j)
        for t in range(8):
            a = a + byte[4 * t + j]
            b = b + a
        for name, now, want in zip("ab", held(new, j), (a, b)):
            require(+linear(now) == +linear(want), f"the sums {name}[{j}] are not eight turns")
    return proof.queries()


def crc32c(name="pare_crc32c", size=8):
    proof, st = straight(name, 4 + size, 4)
    want = I.crc_update(st.env.initial("in", 0, 4), [st.env.initial("in", 4 + i, 1) for i in range(size)], POLY, True)
    I.affine_zero(proof, "crc", st.env.read("out", 0, 4) ^ want)
    return proof.queries()


# -- a CRC by folding ----------------------------------------------------------------------------------------------------

PARTS = ("start", "block", "end")
# Proved and compared with the processor whenever the kernels are. What a program has is proved when it is planned.
FOLDS = [(32, "lsb", 0xEDB88320), (32, "msb", 0x04C11DB7), (64, "lsb", 0xC96C5795D7870F42), (64, "msb", 0x42F0E1EBA9EA3693), (16, "lsb", 0xA001), (8, "msb", 0x07)]


def spelled(fold, by):
    """The last part of a kernel's name, and what the plugin wants in PARE_X86_KERNELS"""
    width, order, poly = fold
    return f"{width}{order}_{poly:x}" if by == "_" else f"{width}:{order}:{poly:x}"


def fold_part(fold, bits, part):
    """The counterexamples to one of the three claims."""
    width, order, poly = fold
    lsb, size = order == "lsb", width // 8
    proof, st = straight(f"pare_crc_{part}_{bits}_{spelled(fold, '_')}", {"start": 64 + size, "block": 128, "end": 64}[part], size if part == "end" else 64, fold)
    zero = bv(0, width)
    # The bytes of the lanes in the order of the message: the first bit is the lowest one of a lane, or the highest.
    place = lambda i: i if lsb else i ^ 15  # noqa: E731
    given = lambda at, n: [st.env.initial("in", at + i, 1) for i in range(n)]  # noqa: E731
    lanes = [st.env.initial("in", place(i), 1) for i in range(64)]
    after = [st.env.read("out", place(i), 1) for i in range(64)] if part != "end" else None
    crc = lambda state, message: I.crc_update(state, message, poly, lsb)  # noqa: E731
    if part == "start":
        have, want = crc(zero, after), crc(st.env.initial("in", 64, size), given(0, 64))
    elif part == "block":
        have, want = crc(zero, after), crc(zero, lanes + given(64, 64))
    else:
        have, want = st.env.read("out", 0, size), crc(zero, lanes)
    I.affine_zero(proof, part, have ^ want)
    return proof.queries()


def fold(spec, widths=(128, 256)):
    """All three claims, with registers of 128 and of 256 bits. A program uses one of the two, by what its processor has."""
    return solver.conclude(f"CRC fold {spelled(spec, ':')}, {' and '.join(map(str, widths))} bits", lambda: [q for bits in widths for part in PARTS for q in fold_part(spec, bits, part)],
                           {"code": hashlib.sha256(b"".join(compiled(spec)[k] for k in sorted(compiled(spec)))).hexdigest()})


def ensure_fold(spec):
    """The proofs for one polynomial with both widths of registers, from an earlier run if there is one. Raises if one of them fails."""
    tasks = [("fold", (spec, (bits,))) for bits in (128, 256)]
    rows = [known(t) or kept(t, one(t)) for t in tasks]
    d = {"key": together(tasks), "fold": spelled(spec, ":"), "proved": all(r["proved"] for r in rows), "queries": sum(r["queries"] for r in rows),
         "why": "; ".join(str(r["why"]) for r in rows if r["why"]), "code": hashlib.sha256(b"".join(compiled(spec)[k] for k in sorted(compiled(spec)))).hexdigest()}
    if not d["proved"]:
        raise solver.Reject(f"the fold for {spelled(spec, ':')} is not proved: {d['why']}")
    return d


SPECS = {"pare_hex_decode": hex_decode, "pare_hex_encode": hex_encode, "pare_adler4": adler4, "pare_crc32c": crc32c, "pare_crc32c_byte": lambda: crc32c("pare_crc32c_byte", 1)}


def block(name):
    return solver.conclude(name, SPECS[name], {"code": hashlib.sha256(compiled()[name]).hexdigest()})


def in_place():
    """Hex decoding may write over its own input when dst <= src. Turn t reads src + 2 t and src + 2 t + 1 after turns s < t
    wrote dst + s; the block that holds turn t reads before it writes. Both see the original bytes, since dst + s is
    neither of them. The numbers are offsets in one object, so nothing wraps."""
    src, dst, s, t = z.BitVecs("src dst s t", 64)
    small = [z.ULT(x, bv(1 << 60)) for x in (src, dst, s, t)]
    given = conj(*small, z.ULE(dst, src), z.ULT(s, t))
    return solver.conclude("hex decoding in place", lambda: [(f"digit {k}", conj(given, dst + s == src + bv(2) * t + bv(k))) for k in (0, 1)])


# -- instructions --------------------------------------------------------------------------------------------------------

def instructions():
    """Every instruction of every kernel -> its bytes"""
    out = {}
    code = [scan_code(n)[0] for n in kernels.CLASSES] + [elf.assemble("k", kernels.texts()["kMulAcc"])[0]]
    code += [c[:max(i.next_ip for i in I.Program(c).ins.values())] for f in (None, *FOLDS) for c in compiled(f).values()]
    show = iced.Formatter(iced.FormatterSyntax.INTEL)
    for c in code:
        for i in iced.Decoder(64, c, ip=0):
            require(not i.is_invalid, f"bytes of a kernel at {i.ip} that are no instruction")  # what follows would never be compared
            out.setdefault(show.format(i) if not i.is_ip_rel_memory_operand else re.sub(r"\[[^]]*\]", "[rip]", show.format(i)), c[i.ip:i.ip + i.len])
    return out


def against_cpu(trials=300):
    mc = binary_check.private("pare_x86_core.model_check")
    mc.X = X
    return mc.check_instructions(list(instructions().values()), trials)


# The instructions of the kernels on registers, with the registers that the template for x86-model has. Where the flags
# matter, the first instruction sets them and the last one shows them. In the kernels some of these read memory; what they
# do with the value is the same, and the reading itself was compared with the processor only.
FORMAL = """and ecx, 4095 | and rcx, -32 | and ecx, 7 | cmp rcx, r8; setae al | cmp ecx, 4064; seta al | xor ecx, -1; setne al | xor ecx, ecx
sub rcx, r8 | add rcx, r8 | test ecx, ecx; sete al | test rcx, rcx; setne al | shr rcx, 3 | dec rcx; setne al | shrx ecx, ecx, r8d | tzcnt ecx, ecx
cmp rcx, r8; cmova rcx, r8 | lea rcx, [r8 + 32] | mov rcx, r8 | mulx r8, rax, rcx | add al, -1; adcx rcx, r8; setb al | add al, 127; adox rcx, r8; seto al
crc32 rax, rcx | crc32 eax, cl | vpsrlw ymm1, ymm0, 4 | vpsllw ymm1, ymm0, 8 | vpshufb ymm2, ymm3, ymm0 | vpand ymm1, ymm1, ymm5 | vpor ymm2, ymm2, ymm1
vpxor ymm1, ymm8, ymm0 | vpxor xmm3, xmm3, xmm3 | vpcmpeqb ymm1, ymm1, ymm6 | vpmovmskb eax, ymm1 | vpsubb ymm1, ymm0, ymm3 | vpaddb ymm1, ymm0, ymm3
vpminub ymm2, ymm1, ymm4 | vextracti128 xmm1, ymm0, 1 | vpackuswb xmm0, xmm0, xmm1 | vpmaddubsw ymm0, ymm0, ymm1 | vpmaddwd ymm2, ymm2, ymm3
vpaddd ymm2, ymm1, ymm2 | vpmovzxbw ymm0, xmm1 | vgf2p8affineqb ymm1, ymm0, ymm2, 0 | vpbroadcastd ymm3, xmm1
vpclmullqlqdq xmm4, xmm0, xmm3 | vpclmulhqhqdq xmm4, xmm0, xmm3 | vpclmullqhqdq xmm4, xmm0, xmm3 | vpclmulhqlqdq xmm4, xmm0, xmm3
vpclmullqlqdq ymm3, ymm0, ymm2 | vpclmulhqhqdq ymm3, ymm0, ymm2 | vxorps xmm2, xmm2, xmm1 | vxorps ymm1, ymm1, ymm3
vpslldq xmm2, xmm2, 8 | vpsllq xmm2, xmm2, 32 | vpsllq xmm2, xmm2, 56 | vpshufd xmm1, xmm0, 238 | vpbroadcastq xmm1, xmm2
vmovd xmm2, eax | vmovq xmm2, rcx | vmovq rax, xmm0 | vpextrq rax, xmm0, 1 | movzx eax, cl | movzx eax, cx"""
MEMORY_OR_CONTROL = {"push", "pop", "ret", "nop", "vmovdqu", "vmovdqa", "vmovups", "vmovss", "vmovsd", "vbroadcasti128", "vzeroupper"}  # compared with the processor only


def model_cases():
    """The cases for x86-model. Raises if a kernel has an instruction that no case covers."""
    from pare_x86_audit import isa_x86model_check as formal
    lines = [x.strip() for x in FORMAL.replace("\n", "|").split("|")]
    known = {part.split()[0] for x in lines for part in x.split(";")}
    used = {t.split()[0] for t in instructions()}
    left = {m for m in used if m[0] != "j"} - known - MEMORY_OR_CONTROL
    require(not left, f"no formal case for {sorted(left)}")
    return [formal.Case(x, formal.SINGLE, [part.strip() for part in x.split(";")], [], []) for x in lines]


def against_model(part=(0, 1), count=2, seed=0, timeout=280):
    """({instruction: None or the complaint}, {instruction: was a wrong claim refused}). The claims are what this processor
    does; AnTT decodes the bytes, executes them in x86-model and accepts the result by `refl` or not. `antt-core` checks again."""
    from pare_x86_audit import isa_x86model_check as formal
    from pare_x86_core import model_check
    from pare_x86_core.antt_runner import run_antt_project
    cases, machine, good, bad = model_cases()[part[0]::part[1]], model_check.Machine(), {}, {}
    adx = lambda text: text.replace("Feature.bmi2", "Feature.bmi2, Feature.adx")  # noqa: E731  the template does without
    try:
        for i, c in enumerate(cases):
            rng, claims = random.Random(f"{seed}:{c.spec}"), []
            for _ in range(count):
                state = {**model_check._random_state(rng), "rsp": machine.data + 2048}
                claims.append((state, formal.trace(machine, c, state)))
            good[f"Case{i}"] = adx(formal.module(c, claims))
            state, after = claims[0]
            r = "rcx" if "gpr rcx" in good[f"Case{i}"] else f"ymm{re.search(r't.vec .(\d+) # 5', good[f'Case{i}'])[1]}"
            bad[f"Case{i}"] = adx(formal.module(c, [(state, after[:-1] + [{**after[-1], r: after[-1][r] ^ 1}])]))
    finally:
        machine.close()
    ok = run_antt_project("PareLowerForms", good, verify_core=True, jobs=1, timeout=timeout)
    control = run_antt_project("PareLowerControl", bad, verify_core=False, jobs=1, timeout=timeout)
    return ({c.spec: ok.errors.get(f"Case{i}") if ok.errors else (None if ok.passed else "not checked: " + ok.antt_output[-600:]) for i, c in enumerate(cases)},
            {c.spec: "agrees0" in control.errors.get(f"Case{i}", "") for i, c in enumerate(cases)})


# -- all of it ----------------------------------------------------------------------------------------------------------

def processor():
    """Which one this is: `against_cpu` says something about it and about no other."""
    lines = Path("/proc/cpuinfo").read_text().split("\n\n")[0].splitlines()
    return "\n".join(x for x in lines if x.startswith(("model name", "stepping", "microcode", "flags"))).encode()


def subject(task):
    """The bytes that this proof is about, as the processor gets them, and what else of the plugin is in it."""
    kind, arg = task
    if kind == "scan":
        code, spots = scan_code(arg)
        return [code, json.dumps([spots, sorted(clobbers()[arg])]).encode()]
    if kind == "mul_acc":
        return [elf.assemble("kernel", kernels.texts()["kMulAcc"])[0]]
    if kind == "block":
        return [compiled()[arg]]
    if kind == "fold":
        spec, widths = arg
        return [compiled(spec)[f"pare_crc_{part}_{bits}_{spelled(spec, '_')}"] for bits in widths for part in PARTS]
    if kind == "cpu":
        return [processor(), *sorted(instructions().values())]
    require(kind == "in_place", f"an unknown proof: {kind}")  # arithmetic, about no code
    return []


def prover_files(kind):
    """The files that a proof of this kind runs through."""
    more = [ROOT / "tools/pare_opt_x86/limbs.py"] if kind == "mul_acc" else []
    return [Path(__file__), Path(kernels.__file__), Path(kernels.byte_class.__file__), *sorted((ROOT / "tools/pare_x86_core").glob("*.py")), ROOT / "tools/pare_x86_audit/binary_check.py", *more]


@functools.lru_cache(None)
def prover(kind):
    """The digest of `prover_files`."""
    h = hashlib.sha256()
    for f in prover_files(kind):
        data = f.read_bytes()
        h.update(f"{f.name}:{len(data)}:".encode() + data)
    return h.hexdigest()


@functools.lru_cache(None)
def decoder():
    """It says which instructions the bytes are, so a proof is only as good as this version of it."""
    return "iced-x86 " + importlib.metadata.version("iced-x86")


def proof_key(task):
    """What a proof depends on: which claim, the kernel's machine code, the programs that prove, the decoder and the solvers. Not the plugin's source."""
    h = hashlib.sha256(json.dumps([task, prover(task[0]), decoder(), solver.solver_versions()]).encode())
    for data in subject(task):
        h.update(f":{len(data)}:".encode() + data)
    return h.hexdigest()


def known(task):
    """The row about this proof from an earlier run, or None."""
    row = solver.recall("pare_opt_x86", proof_key(task), OUT / "proofs")
    return row if row and row.get("proved") is True else None


def kept(task, row):
    """The row, written down if it says that something is proved. Nothing else is worth remembering."""
    if row["proved"]:
        solver.keep("pare_opt_x86", proof_key(task), OUT / "proofs", row)
    return row


def together(tasks):
    return hashlib.sha256("".join(map(proof_key, tasks)).encode()).hexdigest()


TASKS = [("mul_acc", "disjoint"), ("mul_acc", "same_base"), ("cpu", None)] + [("scan", n) for n in kernels.CLASSES] + [("block", n) for n in BLOCKS] + [("fold", (f, (bits,))) for f in FOLDS for bits in (128, 256)] + [("in_place", None)]


def one(task):
    """A row about one proof. Runs in a process of its own."""
    ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)  # PR_SET_DUMPABLE, 0
    kind, arg = task
    if kind == "cpu":
        began, cpu = time.time(), against_cpu()
        return {"name": f"{cpu['instructions']} instructions on this processor", "proved": not cpu["mismatches"], "queries": cpu["runs"], "seconds": round(time.time() - began, 1), "why": cpu["mismatches"]}
    r = in_place() if kind == "in_place" else {"scan": scan, "block": block, "mul_acc": mul_acc, "fold": lambda x: fold(*x)}[kind](arg)
    return {"name": r.property_name, "proved": r.verified, "queries": r.details.get("queries", 0), "seconds": round(r.elapsed_ms / 1000, 1), "why": r.details.get("error") or r.details.get("failed") or ""}


def prove(say=None, tasks=None):
    """Everything but x86-model, one row each, and all of it now. `say` gets a row as soon as it is there."""
    tasks = TASKS if tasks is None else tasks
    kernels.plugin()
    with concurrent.futures.ProcessPoolExecutor(JOBS) as pool:
        jobs = {pool.submit(one, t): t for t in tasks}
        for j in concurrent.futures.as_completed(jobs):
            kept(jobs[j], j.result())  # at once: whoever is stopped half way has these
            if say:
                say(j.result())
        return [j.result() for j in jobs]


def model(parts=JOBS):
    """x86-model in as many processes. The same two dictionaries as `against_model`."""
    with concurrent.futures.ProcessPoolExecutor(JOBS) as pool:
        rows = list(pool.map(against_model, [(i, parts) for i in range(parts)]))
    return {k: v for r in rows for k, v in r[0].items()}, {k: v for r in rows for k, v in r[1].items()}


def ensure():
    """The proofs of all kernels, and only those are done that are new. Raises if one of them fails: then nothing may be planned."""
    rows = {t: known(t) for t in TASKS}
    new = [t for t, r in rows.items() if r is None]
    if new:
        rows.update(zip(new, prove(tasks=new), strict=True))
    return keep(list(rows.values()))


def keep(rows):
    """Writes a summary for people and reports. Raises if one of the rows is not proved."""
    if not all(r["proved"] for r in rows):
        raise SystemExit("kernels without proof: " + "; ".join(f"{r['name']}: {r['why']}" for r in rows if not r["proved"]))
    d, path = {"key": together(TASKS), "kernels": kernels.digest(), "proofs": rows}, OUT / "kernel_proofs.json"
    data = json.dumps(d, indent=1).encode()
    if not path.exists() or path.read_bytes() != data:
        path.parent.mkdir(parents=True, exist_ok=True)
        solver.cache.publish(path, data)
    return d


def main(argv):
    ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)  # PR_SET_DUMPABLE, 0
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--no-model", action="store_true", help="skip x86-model")
    a = a.parse_args(argv)
    rows = prove(lambda r: print(f"{'proved' if r['proved'] else 'FAILED':7} {r['name']:52} {r['queries']:6} queries {r['seconds']:6.1f} s  {r['why'] or ''}", flush=True))
    ok = all(r["proved"] for r in rows)
    if ok:
        keep(rows)
    if not a.no_model:
        began = time.time()
        agreed, refused = model()
        for k, why in agreed.items():
            if why or not refused[k]:
                print(f"x86-model  {k}: {why or 'a wrong claim was not refused'}")
        print(f"x86-model agrees with this processor on {sum(v is None for v in agreed.values())} of {len(agreed)} cases, "
              f"and refuses {sum(refused.values())} wrong claims, {time.time() - began:.0f} s")
        ok &= all(v is None for v in agreed.values()) and all(refused.values())
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

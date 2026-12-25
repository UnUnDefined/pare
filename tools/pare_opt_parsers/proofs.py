#!/usr/bin/env python3
"""Proofs of the machine code that pare_x86_parsers.cpp puts into programs.

    python3 -B tools/pare_opt_parsers/proofs.py [--no-model]

For all inputs, by Bitwuzla and Z3, which both have to agree:

  scan     As in `pare_opt_x86/proofs.py`, whose proof this uses: the result k <= n, the k bytes in front of it are all idle,
           every load lies in one page with a byte that the loop reads. For nine classes of bytes and all their tables.
  copy     k >= 4 bytes from src to dst, for every k, if dst - src is 0 or, unsigned, at least k: every store lies in
           dst[0 .. k), every load in src[0 .. k), and each byte of dst[0 .. k) ends as what src had there at the start.
  rows     From the 256 entries of a table and a wanted entry: the tables of class `full` that stop exactly where the
           entry is another one.
  bits     Five laws in 64 turns at once, as llc compiles them: O2 (each mask has the bytes of its class) byte by byte, then
           s' = (s & k) ^ c for every bit, the marks and the turns to count. Where the code has PCLMULQDQ the proof goes on
           with any number P for which P = (P << 1) ^ C; that the instruction gives such a number is O3a, shown bit by bit.
  O1 - O5  `prefix_xor.py`

The meaning of the instructions comes from `pare_x86_core/x86sem.py`. Every instruction is compared with this processor, and
those that work on registers alone with x86-model in AnTT.

In a program LLVM compiles the block again, next to other code. That it does the same there is trusted, and tested.

Each proof is remembered by itself, under the machine code that it is about (`subject`), the files that prove, and the versions of the solvers.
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
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import iced_x86 as iced  # noqa: E402
import z3 as z  # noqa: E402
from pare_opt_parsers import kernels, prefix_xor  # noqa: E402
from pare_x86_audit import binary_check  # noqa: E402
from pare_x86_core import elf, solver  # noqa: E402
from pare_x86_core.solver import bv, byte_of, conj, extract, require  # noqa: E402

P = binary_check.private("pare_opt_x86.proofs")  # a copy for the kernels of this plugin
X, I, M = P.X, P.I, P.M
OUT = ROOT / "target/pare-parsers"
JOBS = solver.workers(1)  # EVIS_WORKERS or PARE_WORKERS, which the gate for processors sets
BLOCKS = ("pare_rows", "pare_bits_toggle", "pare_bits_latch", "pare_bits_parity", "pare_bits_two", "pare_bits_three")

P.kernels = types.SimpleNamespace(SOURCE=kernels.SOURCE, CLASSES=kernels.CLASSES, scan_text=kernels.run_text, texts=lambda: {**kernels.texts(), "kScan": kernels.texts()["kRun"]})
P.ROWS["nib"], P.CONSTANT["nib"] = 1, {}
_stops = P.stops


def _clobbers():
    from pare_opt_x86 import proofs
    ((count, changed),) = re.findall(r'\{"nib", kClass_nib, (\d), "([^"]*)"\}', kernels.SOURCE.read_text())
    require(int(count) == 1, "nib has one table")
    return {**proofs.clobbers(), "nib": {int(k) for k in re.findall(r"~\{ymm(\d+)\}", changed)}}


def _stops_too(name, rows, b):
    if name != "nib":
        return _stops(name, rows, b)
    return z.If(z.ULT(b, bv(128, 8)), X.mux([byte_of(rows[0], k) for k in range(16)], extract(3, 0, b)), bv(0, 8)) == b


P.clobbers, P.stops = functools.lru_cache(None)(_clobbers), _stops_too


# -- the copy -----------------------------------------------------------------------------------------------------------

@functools.lru_cache(None)
def copy_code():
    return elf.assemble("copy", kernels.texts()["kCopy"])[0]


class Copy:
    """One byte j < k that is held fixed stands for all. `old` is what src[j] held at the start, `now` what dst[j] holds. A
    loaded block is a value nobody knows, except that it has `old` where it covers byte j: right as long as nothing that was
    stored before lies under the load, which is a claim of its own."""

    def __init__(self, code=None, lowest=4, apart=True):
        self.code = copy_code() if code is None else code
        self.ins, self.claims, self.count = P.decode(self.code), [], 0
        self.d, self.s, self.k, self.j = z.BitVecs("dst src k j", 64)
        self.old = z.BitVec("old", 8)
        gap = self.d - self.s
        self.given = [z.UGE(self.k, bv(lowest)), z.ULE(self.k, bv(P.SPACE)), z.ULT(self.j, self.k)] + ([z.Or(gap == bv(0), z.UGE(gap, self.k))] if apart else [])
        heads = {i.near_branch_target for i in self.ins.values() if i.is_jcc_short_or_near and i.near_branch_target <= i.ip}
        require(len(heads) == 1, "not one loop")
        self.head = heads.pop()

    def fresh(self, what, bits=None):
        self.count += 1
        return z.Bool(f"{what}.{self.count}") if bits is None else z.BitVec(f"{what}.{self.count}", bits)

    def owe(self, what, st, goal):
        self.claims.append((f"copy: {what}.{len(self.claims)}", conj(*self.given, *st.pc, z.Not(goal))))

    class Memory(X.Env):
        def __init__(self, proof, now, stored=()):
            self.proof, self.now, self.stored = proof, now, list(stored)

        def fork(self):
            return Copy.Memory(self.proof, self.now, self.stored)

        def fresh(self, name, bits=None):
            return self.proof.fresh(name, bits)

        def inside(self, st, base, addr, n, ip, what):
            at = addr - base
            self.proof.owe(f"{what} inside@{ip:#x}", st, conj(z.ULE(bv(n), self.proof.k), z.ULE(at, self.proof.k - bv(n))))
            return at

        def load(self, st, addr, n, align, ip):
            me = self.proof
            require(align == 1, "an aligned load")
            at = self.inside(st, me.s, addr, n, ip, "load")
            for start, size in self.stored:  # `size` bytes from dst + start are no longer what they were
                a, b = me.fresh("a", 64), me.fresh("b", 64)
                me.owe(f"nothing stored under the load@{ip:#x}", st, z.Implies(conj(z.ULT(a, bv(n)), z.ULT(b, size)), addr + a != me.d + start + b))
            block = me.fresh("block", 8 * n)
            byte = X.mux([byte_of(block, i) for i in range(n)], extract(n.bit_length() - 2, 0, me.j - at))
            st.pc.append(z.Implies(z.ULT(me.j - at, bv(n)), byte == me.old))
            return block

        def store(self, st, addr, n, value, align, ip):
            me = self.proof
            require(align == 1, "an aligned store")
            at = self.inside(st, me.d, addr, n, ip, "store")
            byte = X.mux([byte_of(value, i) for i in range(n)], extract(n.bit_length() - 2, 0, me.j - at))
            self.now = z.If(z.ULT(me.j - at, bv(n)), byte, self.now)
            self.stored.append((at, bv(n)))

    def invariant(self, rax, now):
        """At the head of the loop: a whole number of blocks is done, and the next one lies in front of the last 32 bytes."""
        return [rax & bv(31) == bv(0), z.ULE(rax, self.k - bv(32)), z.Implies(z.ULT(self.j, rax), now == self.old)]

    def run(self):
        st = X.State.symbolic("at_entry_", Copy.Memory(self, z.BitVec("before", 8)))
        st.gpr[X.RDI], st.gpr[X.RSI], st.gpr[X.RDX] = self.d, self.s, self.k
        self.entry, work, seen = st.fork(), [(0, st, True)], False
        while work:
            ip, st, outside = work.pop()
            if ip == self.head:
                rax = st.gpr[X.RAX]
                self.owe("invariant", st, conj(*self.invariant(rax, st.env.now)))
                self.untouched(st)
                if not outside:
                    self.owe("ends", st, z.UGT(rax, self.turn))
                    self.owe("the bound of the loop stays", st, st.gpr[X.RCX] == self.bound)
                    self.owe("the last block stays", st, st.vec[1] == self.tail)
                    continue
                require(not seen and not st.env.stored, "the loop is entered twice, or after a store")
                seen = True  # any turn: rax, ymm0, the flags and dst[j] are what the invariant allows, and all else is what it is now
                self.bound, self.tail = st.gpr[X.RCX], st.vec[1]  # k - 32 and the last block of src: a turn has to leave both alone
                self.owe("the bound of the loop", st, self.bound == self.k - bv(32))
                self.turn, now = z.BitVec("rax", 64), z.BitVec("now", 8)
                st.gpr[X.RAX], st.vec[0], st.env.now = self.turn, z.BitVec("ymm0", 256), now
                for f in X.FLAGS:
                    st.flags[f] = z.Bool(f"flag.{f}")
                st.env.stored = [(bv(0), self.turn)]
                st.pc += self.invariant(self.turn, now)
            elif ip == len(self.code):
                self.owe("result", st, st.env.now == self.old)
                self.untouched(st)
                continue
            outs = X.execute(st, self.ins[ip])
            for cond, target in outs:
                branch = st.fork() if len(outs) > 1 else st
                if cond is not None:
                    branch.pc.append(cond)
                work.append((target, branch, outside and ip != self.head))
        require(seen, "no loop")
        return self.claims

    def untouched(self, st):
        """The plugin declares rax, rcx, ymm0 and ymm1. That a turn of the loop leaves rcx and ymm1 alone is a claim of its own, see `run`."""
        require(all(z.eq(st.gpr[i], self.entry.gpr[i]) for i in range(16) if i not in (X.RAX, X.RCX)), "another register changes")
        require(all(z.eq(st.vec[i], self.entry.vec[i]) for i in range(2, 16)), "another vector register changes")


def copy():
    return solver.conclude("copy", lambda: Copy().run(), {"code": hashlib.sha256(copy_code()).hexdigest()})


# -- kernels in LLVM IR ---------------------------------------------------------------------------------------------------

@functools.lru_cache(None)
def compiled():
    """kernel -> its machine code with the constants behind it"""
    with tempfile.TemporaryDirectory() as d:
        d, out = Path(d), {}
        (d / "stub.ll").write_text(P.STUB)
        run = lambda *a: subprocess.run([str(x) for x in a], check=True, capture_output=True)  # noqa: E731
        run(P.LLVM / "opt", "-load-pass-plugin", kernels.plugin(), "-mcpu=raptorlake", "-passes=pare-parsers-kernels,function(instcombine,early-cse)", d / "stub.ll", "-o", d / "k.bc")
        run(P.LLVM / "llc", "-O3", "-mcpu=raptorlake", "-function-sections", "-filetype=obj", d / "k.bc", "-o", d / "k.o")
        for name in BLOCKS:
            (d / "one.ld").write_text("SECTIONS { .text 0 : SUBALIGN(32) { *(.text.%s) *(.rodata*) } /DISCARD/ : { *(*) } }" % name)
            run("ld", "-T", d / "one.ld", "-e", name, d / "k.o", "-o", d / "k.elf")
            run("objcopy", "-O", "binary", "--only-section=.text", d / "k.elf", d / "k.bin")
            out[name] = (d / "k.bin").read_bytes()
        return out


def rows():
    """The entry of byte b is at row (b >= 0x80), low half b & 15, bit b >> 4 & 7: where class `full` looks it up."""
    require(all(128 * (b >> 7) + 16 * (b >> 4 & 7) + (b & 15) == b for b in range(256)), "the numbering")
    table, target, want = z.BitVec("table", 64), z.BitVec("out", 64), z.BitVec("want", 64)
    proof = I.Bounded(I.Program(compiled()["pare_rows"]), "rows", {X.RDI: table, X.RSI: want, X.RDX: target},
                      [I.Region("table", table, 256), I.Region("out", target, 64, writable=True)])
    (st,) = proof.paths()
    for half in range(2):
        for i in range(32):  # both lanes
            row = st.env.read("out", 32 * half + i, 1)
            proof.claim(f"row {half}, byte {i}", st, conj(*[X.bit(row, h) == (st.env.initial("table", 128 * half + 16 * h + i % 16, 1) != extract(7, 0, want)) for h in range(8)]))
    return proof.queries()


ANY = frozenset(range(256))
of = lambda text: frozenset(text.encode("latin1"))  # noqa: E731
NO = frozenset()
_ESCAPE = ([of("\\")], [of("\\")])
_QUOTE = ([ANY, ANY], [of('"'), NO])
# name -> (k and c of each layer by the earlier bits, marks by all bits, turns to count by all bits)
LAWS = {
    "pare_bits_toggle": ([([ANY], [of('"')])], [NO, NO], [[of(","), NO]]),
    "pare_bits_latch": ([([ANY - of("#\n")], [of("#")])], [NO, NO], [[NO, ANY]]),
    "pare_bits_parity": ([_ESCAPE], [NO, NO], [[NO, of("n")]]),
    "pare_bits_two": ([_ESCAPE, _QUOTE], [of("\\"), of("\\"), NO, NO], [[of(","), NO, NO, of("{}[]:,")]]),
    "pare_bits_three": ([_ESCAPE, _QUOTE, ([ANY - of("#\n"), ANY, ANY - of("\n\x80\xff"), ANY], [of("#"), NO, NO, NO])],
                        [of("\\"), of("\\"), NO, NO, of("\r"), NO, *[of("abcdefghijklmnopqrstuvwxyz")] * 2], []),
}


def bits(name, law=None, code=None):
    """The queries for one law. `law` and `code` can be others, for the tests."""
    layers, marks, counts = law or LAWS[name]
    program = I.Program(compiled()[name] if code is None else code)
    source, state, target = z.BitVecs("in state out", 64)
    proof = I.Bounded(program, name, {X.RDI: source, X.RSI: state, X.RDX: target},
                      [I.Region("in", source, 64), I.Region("state", state, 32, word=8, align=8), I.Region("out", target, 8 * (2 * len(layers) + 1 + len(counts)), writable=True)])
    st, ip, masks, given = proof.start, 0, [], []
    while ip != "ret":
        ins = program.ins[ip]
        if ins.mnemonic in (M.PCLMULQDQ, M.VPCLMULQDQ):  # P is any number that O3a allows
            require(ins.immediate(ins.op_count - 1) == 0 and ins.op_kind(ins.op_count - 2) == iced.OpKind.REGISTER, "another product")
            require(X.op_bits(ins, 0) == 128, "a product in each half of a ymm register")
            factor, ones = (extract(63, 0, st.vreg(ins.op_register(ins.op_count - i))) for i in (3, 2))
            if not z.is_true(z.simplify(ones == bv(X.MASK64))):
                factor, ones = ones, factor
            proof.claim("the other factor is all ones", st, ones == bv(X.MASK64))
            product, high = proof.fresh("P", 64), proof.fresh("high", 64)
            given.append(product == (product << 1) ^ factor)
            ((_, ip),) = X.execute(st, ins)
            st.set_vreg(ins.op0_register, z.Concat(high, product), X.vex(ins))  # only the VEX form clears the upper half
        elif ins.mnemonic == M.VPMOVMSKB:
            vector = st.vreg(ins.op1_register)
            require(vector.size() == 256, "half a mask")
            ((_, ip),) = X.execute(st, ins)
            m = proof.fresh("mask", 32)
            st.gpr[X.gpr_number(ins.op0_register)] = z.ZeroExt(32, m)
            masks.append((m, vector))
        else:
            ((cond, ip),) = X.execute(st, ins)
            require(cond is None, "a branch in a block")
    require(not st.dirty, "a ymm register is dirty at ret: missing vzeroupper")
    proof.claim("callee-saved", st, conj(*[st.gpr[r] == proof.entry[r] for r in X.CALLEE_SAVED]))

    # O2: which bytes set the first bit is found by trying, and then shown for all 32 bits at once.
    sets = []
    for m, vector in masks:
        first = extract(7, 7, vector)
        names, run = sorted(map(str, proof.symbols(first))), solver.Evaluator([first])
        found = {start: frozenset(b for b in range(256) if run.run({**dict.fromkeys(names, 0), f"in_{start}": b})[0]) for start in (0, 32) if f"in_{start}" in names}
        found = {start: f for start, f in found.items() if 0 < len(f) < 256}
        require(len(found) == 1, "a mask of other bytes")
        ((start, found),) = found.items()
        inside = lambda x: solver.lookup([int(b in found) for b in range(256)], x, 1)  # noqa: E731
        proof.claim(f"O2 {m}", st, conj(*[extract(8 * i + 7, 8 * i + 7, vector) == inside(z.BitVec(f"in_{start + i}", 8)) for i in range(32)]))
        sets.append((m, start, found))

    # Each byte is in one of these: bytes that every set treats alike.
    known = [s for k, c in layers for s in (*k, *c)] + list(marks) + [s for c in counts for s in c] + [s for _, _, s in sets]
    groups = {}
    for b in range(256):
        groups.setdefault(tuple(b in s for s in known), set()).add(b)
    atoms = [(z.BitVec(f"atom{i}", 64), g) for i, g in enumerate(groups.values())]
    word = lambda s: functools.reduce(lambda a, b: a | b, [a for a, g in atoms if g <= s], bv(0))  # noqa: E731
    given.append(word(ANY) == bv(X.MASK64))
    given += [a & b == bv(0) for i, (a, _) in enumerate(atoms) for b, _ in atoms[:i]]
    swap = [(m, extract(start + 31, start, word(s))) for m, start, s in sets]
    out = [z.substitute(st.env.read("out", 8 * i, 8), *swap) for i in range(2 * len(layers) + 1 + len(counts))]
    given = [z.substitute(g, *swap) for g in given]
    pad, s = st.env.initial("state", 24, 8), [st.env.initial("state", 8 * j, 8) for j in range(len(layers))]
    given += [z.ULE(x, bv(1)) for x in s]

    def pick(choices, before):
        total = bv(0)
        for row, c in enumerate(choices):
            v = word(c)
            for j, b in enumerate(before):
                v = v & (b if row >> j & 1 else ~b)
            total = total | v
        return total
    before, hide = [], []
    say = lambda what, goal: proof.owe(what, z.substitute(conj(*given, z.Not(goal)), *hide) if hide else conj(*given, z.Not(goal)))  # noqa: E731
    for j, (k, c) in enumerate(layers):
        after, first = out[2 * j], out[2 * j + 1]
        say(f"layer {j}: the state before each turn", first == (after << 1 | s[j]))
        say(f"layer {j}: s' = (s & k) ^ c", after == ((pick(k, before) | pad) & (after << 1 | s[j])) ^ (pick(c, before) & ~pad))
        before.append(after << 1 | s[j])
        # Later layers are right for any value of `after`, and `first` was just shown to be the same number shifted.
        any_ = z.BitVec(f"after{j}", 64)
        hide += [(first, any_ << 1 | s[j]), (after, any_)]
    say("marks", out[2 * len(layers)] == pick(marks, before) & ~pad)
    for i, c in enumerate(counts):
        say(f"count {i}", out[2 * len(layers) + 1 + i] == pick(c, before) & ~pad)
    return proof.queries()


def product():
    """O3a on the semantics of the instruction: the low half of clmul(C, all ones) is C ^ itself shifted by one."""
    c = z.BitVec("C", 64)
    low = extract(63, 0, X.clmul64(c, bv(X.MASK64)))
    return [(f"O3a bit {i}", extract(i, i, low) != ((extract(i - 1, i - 1, low) if i else bv(0, 1)) ^ extract(i, i, c))) for i in range(64)]


# -- instructions ----------------------------------------------------------------------------------------------------------

def _instructions():
    """Every instruction of every kernel -> its bytes"""
    out = {}
    code = [P.scan_code(n)[0] for n in kernels.CLASSES] + [copy_code()] + [c[:max(i.next_ip for i in I.Program(c).ins.values())] for c in compiled().values()]
    show = iced.Formatter(iced.FormatterSyntax.INTEL)
    for c in code:
        for i in iced.Decoder(64, c, ip=0):
            if i.is_invalid:
                break
            text = show.format(i) if not i.is_ip_rel_memory_operand else re.sub(r"\[[^]]*\]", "[rip]", show.format(i))
            out.setdefault("nop (xchg ax,ax)" if text == "xchg ax,ax" else text, c[i.ip:i.ip + i.len])
    return out


P.instructions = functools.lru_cache(None)(_instructions)
P.FORMAL = """and ecx, 4095 | and rcx, -32 | cmp rcx, r8; setae al | cmp ecx, 4064; seta al | cmp ecx, 32; setb al | xor ecx, ecx | xor rcx, r8 | or rcx, r8 | not rcx
sub rcx, r8 | add rcx, 32 | test ecx, ecx; sete al | shrx ecx, ecx, r8d | tzcnt ecx, ecx | cmp rcx, r8; cmova rcx, r8 | lea rcx, [r8 + 32] | lea rcx, [r8 + 2*rcx] | mov rcx, r8
shl rcx, 32 | shr rcx, 1 | neg rcx | andn rcx, r8, rax | add rcx, r8; setb al | add al, -1; adc rcx, r8; setb al | add al, 127; adc rcx, r8; setb al
shld rcx, r8, 63 | shrd rcx, r8, 1 | rol rcx, 32 | movzx ecx, al | dec ecx | shl rcx, 63
vpclmullqlqdq xmm1, xmm0, xmm2 | vmovq xmm1, rcx | vmovq rcx, xmm1 | vpcmpeqb ymm1, ymm1, ymm6 | vpcmpeqd ymm1, ymm1, ymm6 | vpmovmskb eax, ymm1 | vpshufb ymm2, ymm3, ymm0 | vpand ymm1, ymm1, ymm5
vpandn ymm1, ymm2, ymm5 | vpor ymm2, ymm2, ymm1 | vpxor ymm1, ymm8, ymm0 | vpxor xmm3, xmm3, xmm3 | vpsrlw ymm1, ymm0, 4 | vpsllw ymm1, ymm0, 2 | vpaddb ymm1, ymm0, ymm3 | vpsubb ymm1, ymm0, ymm3
vpminub ymm2, ymm1, ymm4 | vpbroadcastb ymm3, xmm1 | vpermq ymm1, ymm0, 0x4e | vmovd xmm1, ecx | vpcmpgtb ymm1, ymm1, ymm6 | vxorps ymm1, ymm8, ymm0
vpbroadcastd ymm3, xmm1 | vpbroadcastq ymm3, xmm1 | vgf2p8affineqb ymm1, ymm0, ymm2, 0"""
P.MEMORY_OR_CONTROL |= {"vperm2i128", "vpblendvb"}  # what the cases above say nothing about was compared with the processor


# -- all of it ---------------------------------------------------------------------------------------------------------------

@functools.lru_cache(None)
def prover():
    """The digest of the files that prove."""
    here, h = Path(__file__).parent, hashlib.sha256()
    for f in (*(here / n for n in ("proofs.py", "kernels.py", "prefix_xor.py")), ROOT / "tools/pare_opt_x86/proofs.py", ROOT / "tools/pare_opt_x86/kernels.py", ROOT / "tools/pare_opt_x86/byte_class.py",
              *sorted((ROOT / "tools/pare_x86_core").glob("*.py")), ROOT / "tools/pare_x86_audit/binary_check.py"):
        data = f.read_bytes()
        h.update(f"{f.parent.name}/{f.name}:{len(data)}:".encode() + data)
    return h.hexdigest()


def subject(task):
    """The bytes that a proof is about, as the processor gets them, and what else of the plugins is in it."""
    kind, arg = task
    if kind == "scan":
        code, spots = P.scan_code(arg)
        return [code, json.dumps([spots, sorted(P.clobbers()[arg])]).encode()]
    if kind == "cpu":
        return [P.processor(), *sorted(P.instructions().values())]
    if kind in ("copy", "rows", "bits"):
        return [copy_code() if kind == "copy" else compiled()["pare_rows" if kind == "rows" else arg]]
    require(kind in ("obligations", "product"), f"an unknown proof: {kind}")  # about laws and the meaning of an instruction, not about code
    return []


def proof_key(task):
    h = hashlib.sha256(json.dumps(["parsers", task, prover(), solver.solver_versions()]).encode())
    for data in subject(task):
        h.update(f":{len(data)}:".encode() + data)
    return h.hexdigest()


def key():
    """What the proofs depend on, all together."""
    return hashlib.sha256("".join(map(proof_key, TASKS)).encode()).hexdigest()


TASKS = [("obligations", None), ("cpu", None), ("copy", None), ("product", None), ("rows", None), *[("bits", n) for n in LAWS], *[("scan", n) for n in kernels.CLASSES]]


def one(task):
    """A row about one proof. Runs in a process of its own."""
    ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)  # PR_SET_DUMPABLE, 0
    kind, arg = task
    began = time.time()
    if kind == "obligations":
        r = prefix_xor.check()
        return {"name": f'O1 to O5, and {r["spoiled"]} spoiled ones refused', "proved": not r["failed"] and not r["accepted"], "queries": r["obligations"] + r["spoiled"], "seconds": round(time.time() - began, 1),
                "why": {**r["failed"], **r["accepted"]}, "solver_seconds": r["seconds"]}
    if kind == "cpu":
        cpu = P.against_cpu()
        return {"name": f"{cpu['instructions']} instructions on this processor", "proved": not cpu["mismatches"], "queries": cpu["runs"], "seconds": round(time.time() - began, 1), "why": cpu["mismatches"]}
    if kind in ("copy", "scan"):
        r = copy() if kind == "copy" else P.scan(arg)
    else:
        code = "" if kind == "product" else hashlib.sha256(compiled()["pare_rows" if kind == "rows" else arg]).hexdigest()
        r = solver.conclude(arg or kind, {"product": product, "rows": rows, "bits": lambda: bits(arg)}[kind], {"code": code})
    return {"name": r.property_name, "proved": r.verified, "queries": r.details.get("queries", 0), "seconds": round(time.time() - began, 1), "why": r.details.get("error") or r.details.get("failed") or ""}


def prove(tasks=TASKS):
    """Everything but x86-model, one row each, and all of it now. In up to JOBS processes."""
    kernels.plugin()
    rows, tasks = {}, list(tasks)

    def done(t, row):
        rows[t] = row
        if row["proved"]:  # at once: whoever is stopped half way has these
            solver.keep("pare_opt_parsers", proof_key(t), OUT / "proofs", row)
    if min(JOBS, len(tasks)) < 2:
        for t in tasks:
            done(t, one(t))
    else:
        with concurrent.futures.ProcessPoolExecutor(min(JOBS, len(tasks))) as pool:
            jobs = {pool.submit(one, t): t for t in tasks}
            for j in concurrent.futures.as_completed(jobs):
                done(jobs[j], j.result())
    return [rows[t] for t in tasks]


def known(task):
    """The row about this proof from an earlier run, or None."""
    row = solver.recall("pare_opt_parsers", proof_key(task), OUT / "proofs")
    return row if row and row.get("proved") is True else None


def ensure():
    """The proofs of all kernels, and only those are done that are new. Raises if one of them fails: then nothing may be planned."""
    rows = {t: known(t) for t in TASKS}
    new = [t for t, r in rows.items() if r is None]
    if new:
        rows.update(zip(new, prove(new), strict=True))
    d, path = {"key": key(), "kernels": kernels.digest(), "proofs": list(rows.values())}, OUT / "kernel_proofs.json"
    if not all(r["proved"] for r in d["proofs"]):
        raise SystemExit("kernels without proof: " + "; ".join(f"{r['name']}: {r['why']}" for r in d["proofs"] if not r["proved"]))
    data = json.dumps(d, indent=1).encode()
    if not path.exists() or path.read_bytes() != data:
        path.parent.mkdir(parents=True, exist_ok=True)
        solver.cache.publish(path, data)
    return d


def main(argv):
    ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)  # PR_SET_DUMPABLE, 0
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--no-model", action="store_true", help="skip x86-model")
    a.add_argument("--only", help="proofs whose name matches this pattern")
    a = a.parse_args(argv)
    ok = True
    for t in TASKS:
        if not a.only or re.search(a.only, f"{t[0]} {t[1]}"):
            (r,) = prove([t])
            ok &= r["proved"]
            print(f"{'proved' if r['proved'] else 'FAILED':7} {r['name']:44} {r['queries']:6} queries {r['seconds']:6.1f} s  {r['why'] or ''}", flush=True)
    if not a.no_model:
        began = time.time()
        agreed, refused = P.against_model()
        for k, why in agreed.items():
            if why or not refused[k]:
                print(f"x86-model  {k}: {why or 'a wrong claim was not refused'}")
        print(f"x86-model agrees with this processor on {sum(v is None for v in agreed.values())} of {len(agreed)} cases, "
              f"and refuses {sum(refused.values())} wrong claims, {time.time() - began:.0f} s")
        ok &= all(v is None for v in agreed.values()) and all(refused.values())
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

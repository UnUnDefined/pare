#!/usr/bin/env python3
"""Does the compiled function do what its Layer 1 contract says?

    python3 -B tools/pare_x86_audit/binary_check.py build [name ...]     (cargo -j2, into target/x86-audit)
    python3 -B tools/pare_x86_audit/binary_check.py run [name ...]       (both checks, after build)
    python3 -B tools/pare_x86_audit/binary_check.py mutate [name ...]    (one-bit damage, after run)

The contract comes from `pare_contract.cpp`, which reads LLVM IR in the middle of the pipeline. The bytes come
from the linked ELF file, after the rest of the optimizer, instruction selection, register allocation and the
linker. The two meet nowhere in between, so a mistake on either side shows up as a disagreement.

  run_natively    calls the bytes on made-up inputs and executes the contract on the same ones. Results, panics,
                  every byte of memory and the callee-saved registers have to agree. A test, not a proof. It
                  covers loops and calls too.
  prove           for a function without loops: all paths of the bytes, by `pare_x86_core/x86sem.py`, against the
                  contract, by `pare_contract/verify.py`, for every input. Both solvers have to agree.

What a proof takes for granted, beyond the two executors and the solvers:
  * the caller follows the System V calling convention, and rsp is 8 modulo 16 on entry
  * what LLVM IR lets a function assume: argument attributes, and no undefined behaviour in the source
  * nobody else has a pointer into the stack frame of the function, and nobody changes memory meanwhile
  * memcpy, memmove, memset, memcmp and bcmp do what the C standard says
  * the signature in the final LLVM IR (`define ...`) is the one the code was compiled with
Not covered: what is printed by a panic, unwinding, timing.
"""
import collections
import ctypes
import dataclasses
import functools
import hashlib
import importlib.util
import itertools
import json
import multiprocessing
import multiprocessing.connection
import os
import random
import re
import shutil
import signal
import struct
import subprocess
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import iced_x86 as iced  # noqa: E402
import z3 as z  # noqa: E402
from evis_cache.smt_cache import write_atomic  # noqa: E402
from pare_contract import census, schema, solvers, verify  # noqa: E402
from pare_x86_core import elf as assembler  # noqa: E402

OUT = ROOT / "target/x86-audit"
WORKERS = 2
MASK64 = (1 << 64) - 1
IMAGE, STACK = "elf image", "rsp on entry"  # symbols: where the file is loaded, and the stack pointer


class Unsupported(Exception):
    """This checker cannot say anything about the function. Never a verdict."""


def private(name):
    """A second copy of a module, so that what is added to it here stays here."""
    spec = importlib.util.find_spec(name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# -- the ELF file ----------------------------------------------------------------------------------

class Elf:
    """Sections, symbols and dynamic relocations of a linked x86-64 file (executable or shared object)."""

    def __init__(self, path):
        self.path, d = Path(path), Path(path).read_bytes()
        self.data = d
        if d[:7] != b"\x7fELF\x02\x01\x01" or struct.unpack_from("<HH", d, 16)[0] != 3 or struct.unpack_from("<H", d, 18)[0] != 62:
            raise ValueError(f"{path}: not a position-independent x86-64 ELF file")
        phoff, shoff = struct.unpack_from("<QQ", d, 32)
        phsize, phnum, shsize, shnum, shstr = struct.unpack_from("<HHHHH", d, 54)
        self.segments = [s for s in (struct.unpack_from("<IIQQQQQQ", d, phoff + i * phsize) for i in range(phnum)) if s[0] == 1]
        raw = [struct.unpack_from("<IIQQQQIIQQ", d, shoff + i * shsize) for i in range(shnum)]
        self.sections = {self._string(raw[shstr][4], s[0]): s for s in raw}
        self.size = max(s[3] + s[6] for s in self.segments)
        self.functions, self.names, self.objects, self.imports = {}, collections.defaultdict(list), {}, {}
        for kind in (11, 2):  # .dynsym, then .symtab
            for s in raw:
                if s[1] == kind:
                    self._symbols(s, raw[s[6]][4])
        dynstr = self.sections[".dynstr"][4]
        dynsym = self.sections[".dynsym"][4]
        self.relocations = {}  # address -> ("address", offset in the image) or ("import", name)
        for s in raw:
            if s[1] != 4 or not s[2] & 2:
                continue
            for at in range(s[4], s[4] + s[5], 24):
                where, info, addend = struct.unpack_from("<QQq", d, at)
                name, _, _, index, value, _ = struct.unpack_from("<IBBHQQ", d, dynsym + 24 * (info >> 32))
                kind = info & 0xFFFFFFFF
                if kind == 8:  # RELATIVE
                    self.relocations[where] = "address", addend
                elif kind in (1, 6, 7):  # 64, GLOB_DAT, JUMP_SLOT
                    self.relocations[where] = ("address", value + addend) if index else ("import", self._string(dynstr, name))
                elif info >> 32 or kind not in (16, 18):  # DTPMOD64 and TPOFF64: thread-local, which no contract covers
                    self.relocations[where] = "import", f"relocation of type {kind}"
        self.entries = sorted(self.names)

    def _string(self, table, at):
        end = self.data.index(b"\0", table + at)
        return self.data[table + at:end].decode()

    def _symbols(self, s, strings):
        for at in range(s[4], s[4] + s[5], 24):
            name, info, _, index, value, size = struct.unpack_from("<IBBHQQ", self.data, at)
            if not name or not index or info & 15 in (3, 4, 6):
                continue
            text = self._string(strings, name)
            if info & 15 == 2 and size:
                self.functions[text] = value, size
                if text not in self.names[value]:
                    self.names[value].append(text)
            elif index < 0xFF00:
                self.objects[text] = value

    def _file_offset(self, at, n):
        for _, _, off, va, _, filesz, _, _ in self.segments:
            if va <= at and at + n <= va + filesz:
                return off + at - va
        return None

    def read(self, at, n):
        """Bytes of the file image, before relocation. None where nothing is stored (.bss) or mapped."""
        off = self._file_offset(at, n)
        return None if off is None else self.data[off:off + n]

    def frozen(self, at, n):
        """Can the program never change these bytes? Read-only sections, and those that are read-only once the loader is done."""
        for name, s in self.sections.items():
            if s[2] & 2 and s[3] <= at and at + n <= s[3] + s[5]:
                return not s[2] & 1 or name in (".data.rel.ro", ".got", ".got.plt")
        return False

    def relocated(self, at, n):
        return any(at - 7 <= k < at + n for k in range(at - 7, at + n) if k in self.relocations)

    def code(self, name):
        at, size = self.functions[name]
        data = self.read(at, size)
        if data is None or not self.sections[".text"][3] <= at < self.sections[".text"][3] + self.sections[".text"][5]:
            raise Unsupported("the function is not in .text")
        return at, data

    def target(self, at):
        """Names of the function at an address: its own symbols, or for a PLT entry the import behind it."""
        if at in self.names:
            return self.names[at]
        code = self.read(at, 16)
        for ins in iced.Decoder(64, code, ip=at) if code else ():
            if ins.mnemonic == iced.Mnemonic.JMP and ins.is_ip_rel_memory_operand:
                return self.slot(ins.ip_rel_memory_address)
            if ins.mnemonic != iced.Mnemonic.ENDBR64:
                break
        return []

    def slot(self, at):
        """Names of the function a word of the global offset table points to."""
        kind, what = self.relocations.get(at, (None, None))
        return [what] if kind == "import" else self.target(what) if kind == "address" else []


# -- signatures and the calling convention ---------------------------------------------------------

TYPE = r"(?:void|ptr|i\d+|float|double|half|fp128|x86_fp80|<[^<>]*>|\{.*\}|\[.*\]|%\S+)"


def _split(text):
    out, depth, start = [], 0, 0
    for i, ch in enumerate(text):
        depth += (ch in "([{<") - (ch in ")]}>")
        if ch == "," and not depth:
            out.append(text[start:i])
            start = i + 1
    return [x.strip() for x in [*out, text[start:]] if x.strip()]


def _leading_type(text):
    m = re.match(r"(void|ptr|i\d+|float|double|half|fp128|x86_fp80|%\S+)(?=[\s,]|$)", text)
    if m:
        return m.group(1), text[m.end():]
    depth = 0
    for i, ch in enumerate(text):
        depth += (ch in "[{<") - (ch in "]}>")
        if not depth:
            return text[:i + 1], text[i + 1:]
    raise Unsupported("a type this checker cannot read")


def members(t):
    """Widths of the integers and pointers a type consists of. Anything else travels in other registers."""
    if t == "void":
        return []
    if t == "ptr":
        return [64]
    if re.fullmatch(r"i\d+", t):
        return [int(t[1:])]
    if t[0] == "{":
        return [w for x in _split(t[1:-1]) for w in members(x)]
    m = re.fullmatch(r"\[(\d+) x (.*)\]", t)
    if m and int(m.group(1)) <= 8:
        return members(m.group(2)) * int(m.group(1))
    raise Unsupported("floating point or vectors in the signature")


@dataclasses.dataclass
class Place:
    """Where one scalar of the contract lives: 64-bit pieces, each a register number or a stack slot."""
    width: int
    pieces: list  # ("reg", number) or ("stack", bytes above rsp on entry)
    extended: str  # "zero" or "sign" up to 32 bits by the caller, or "" for anything in the rest
    align: int = 1


ARGUMENTS, RESULTS = (7, 6, 2, 1, 8, 9), (0, 2, 1)  # rdi rsi rdx rcx r8 r9, and rax rdx rcx


@dataclasses.dataclass
class Signature:
    args: list
    results: list
    convention: str

    @classmethod
    def parse(cls, line):
        """From a `define` line of the final IR, the one instruction selection sees."""
        m = re.search(r'@(?:"(?:[^"])*"|[\w.$-]+)\(', line)
        head, rest = line[len("define"):m.start()], line[m.end():]
        depth, end = 1, 0
        while depth:
            depth += (rest[end] == "(") - (rest[end] == ")")
            end += 1
        head = head.strip()
        result = next(head[i:] for i in range(len(head)) if (i == 0 or head[i - 1] == " ") and re.fullmatch(TYPE, head[i:]) and _balanced(head[i:]))
        before = head[:len(head) - len(result)]
        if re.search(r"\bcc\s*\d+|_cc\b|\bcoldcc\b|\b\w+cc\b", before.replace("fastcc", "")):
            raise Unsupported("another calling convention")
        args, regs, stack = [], list(ARGUMENTS), 8
        for x in _split(rest[:end - 1]):
            if x == "...":
                raise Unsupported("a variadic function")
            t, attributes = _leading_type(x)
            if re.search(r"\b(byval|inreg|swiftself|swifterror|nest|inalloca|preallocated)\b", attributes):
                raise Unsupported("an argument with a rule of its own")
            align = re.search(r"\balign (\d+)", attributes)
            for w in members(t):
                need = -(-w // 64)
                if need > 2 or need == 2 and len(regs) < 2:
                    raise Unsupported("a wide argument on the stack")
                pieces = []
                for _ in range(need):
                    if regs:
                        pieces.append(("reg", regs.pop(0)))
                    else:
                        pieces.append(("stack", stack))
                        stack += 8
                args.append(Place(w, pieces, "zero" if " zeroext" in attributes else "sign" if " signext" in attributes else "", int(align.group(1)) if align and t == "ptr" else 1))
        results, regs = [], list(RESULTS)
        for w in members(result):
            need = -(-w // 64)
            if need > len(regs):
                raise Unsupported("too many results for registers")
            results.append(Place(w, [("reg", regs.pop(0)) for _ in range(need)], "zero" if re.search(r"\bzeroext\b", before) and w == 1 else ""))
        return cls(args, results, "fastcc" if "fastcc" in before else "ccc")


def _balanced(t):
    depth = 0
    for i, ch in enumerate(t):
        depth += (ch in "[{<(") - (ch in "]}>)")
        if not depth and i < len(t) - 1 and t[0] in "[{<":
            return False
    return not depth


def read_signatures(paths):
    out = {}
    for path in paths:
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                if line.startswith("define "):
                    m = re.search(r'@(?:"((?:[^"])*)"|([\w.$-]+))\(', line)
                    out[m.group(1) or m.group(2)] = line
    return out


# -- x86 semantics: a private copy of x86sem.py with more instructions -------------------------------

X = private("pare_x86_core.x86sem")
SHARED = frozenset(X._EXEC)  # what x86sem.py knows by itself
_M, _R, _OK = iced.Mnemonic, iced.Register, iced.OpKind
bv, extract, widen, lanes, from_bytes = X.bv, X.extract, X.widen, X.lanes, X.from_bytes


def _effective_address(st, ins):
    """As in x86sem.py, which refuses rsp because no kernel uses the stack. Compiled functions do."""
    X.require(ins.segment_prefix == _R.NONE, "segment override")
    X.require(not ins.is_vsib, "vector index")
    X.require(ins.memory_base != _R.EIP, "an address of 32 bits")
    if ins.is_ip_rel_memory_operand:
        return st.env.code_address(ins.ip_rel_memory_address)
    base, index = ins.memory_base, ins.memory_index
    X.require(base != _R.NONE or index != _R.NONE, "absolute address")
    addr = bv(ins.memory_displacement)
    for reg, scale in ((base, 1), (index, ins.memory_index_scale)):
        if reg != _R.NONE:
            X.require(X._REG.is_gpr64(reg), "address register is not 64-bit")
            term = st.reg(reg)
            addr = addr + (term if scale == 1 else term * bv(scale))
    return st.tidy(addr)


class State(X.State):
    """With ah, bh, ch and dh."""

    def reg(self, reg):
        if reg not in X._HIGH_BYTE:
            return super().reg(reg)
        self.trace.r.add(("g", X.gpr_number(reg)))
        return extract(15, 8, self.gpr[X.gpr_number(reg)])

    def set_reg(self, reg, value):
        if reg not in X._HIGH_BYTE:
            return super().set_reg(reg, value)
        full = X.gpr_number(reg)
        self.trace.w.add(("g", full))
        old = self.gpr[full]
        self.gpr[full] = self.tidy(z.Concat(extract(63, 16, old), value, extract(7, 0, old)))


def _by_cl(kind, plain):
    def run(st, ins):
        if ins.op1_kind == _OK.IMMEDIATE8:
            return plain(st, ins)
        bits = X.op_bits(ins, 0)
        a = X.read_op(st, ins, 0, bits)
        full = z.ZeroExt(56, st.reg(_R.CL)) & bv(63 if bits == 64 else 31)
        zero, n = full == bv(0), extract(bits - 1, 0, full)  # at most 31 for the narrow ones, so nothing is lost
        r = {"shl": a << n, "shr": z.LShR(a, n), "sar": a >> n}[kind]
        wide = {"shl": z.ZeroExt(64, a) << z.ZeroExt(bits, full), "shr": z.LShR(z.Concat(a, bv(0, 64)), z.ZeroExt(bits, full)),
                "sar": z.Concat(a, bv(0, 64)) >> z.ZeroExt(bits, full)}[kind]
        last = X.bit(wide, bits if kind == "shl" else 63)
        old = {f: st.peek(f) for f in X.FLAGS}
        beyond = z.UGT(full, bv(bits)) if kind != "sar" else z.BoolVal(False)
        lost = st.env.fresh("undef_CF")
        st.set_flag("CF", z.If(zero, old["CF"], z.If(beyond, lost, last)))
        for f, value in (("ZF", r == bv(0, bits)), ("SF", X.msb(r)), ("PF", X.parity(r))):
            st.set_flag(f, z.If(zero, old[f], value))
        for f in ("OF", "AF"):  # defined for some counts; saying less is safe
            st.set_flag(f, None)
        X.write_op(st, ins, r)
        return X._fall(ins)
    return run


def _shift_x(kind):
    def run(st, ins):
        bits = X.op_bits(ins, 0)
        a = X.read_op(st, ins, 1, bits)
        n = st.reg(ins.op2_register) & bv(bits - 1, bits)
        st.set_reg(ins.op0_register, {"shl": a << n, "shr": z.LShR(a, n), "sar": a >> n}[kind])
        return X._fall(ins)
    return run


def _rotated(a, n, left):
    bits = a.size()
    n = n % bits
    n = n if left else (bits - n) % bits
    return a if not n else z.Concat(extract(bits - n - 1, 0, a), extract(bits - 1, bits - n, a))


def _rotate(left):
    def run(st, ins):
        X.require(ins.op1_kind == _OK.IMMEDIATE8, "rotation by a register")
        bits = X.op_bits(ins, 0)
        count = ins.immediate(1) & (63 if bits == 64 else 31)
        X.require(0 < count < bits, "rotation count")
        r = _rotated(X.read_op(st, ins, 0, bits), count, left)
        carry = X.bit(r, 0) if left else X.msb(r)
        st.set_flag("CF", carry)
        st.set_flag("OF", (z.Xor(X.msb(r), carry) if left else z.Xor(X.msb(r), X.bit(r, bits - 2))) if count == 1 else None)
        X.write_op(st, ins, r)
        return X._fall(ins)
    return run


def _rorx(st, ins):
    bits = X.op_bits(ins, 0)
    st.set_reg(ins.op0_register, _rotated(X.read_op(st, ins, 1, bits), ins.immediate(2), False))
    return X._fall(ins)


def _leading(kind):
    def run(st, ins):
        bits = X.op_bits(ins, 0)
        a = X.read_op(st, ins, 1, bits)
        zero, r = a == bv(0, bits), bv(bits, bits)
        for i in range(bits):
            r = z.If(X.bit(a, i), bv(i if kind == "bsr" else bits - 1 - i, bits), r)
        st.set_flag("ZF", zero if kind == "bsr" else X.msb(a))
        st.set_flag("CF", None if kind == "bsr" else zero)
        for f in ("OF", "SF", "AF", "PF"):
            st.set_flag(f, None)
        st.set_reg(ins.op0_register, r)
        if kind == "bsr":
            full = X.gpr_number(ins.op0_register)
            st.gpr[full] = st.tidy(z.If(zero, st.env.fresh("bsr_of_zero", 64), st.gpr[full]))
        return X._fall(ins)
    return run


def _bit_test(change):
    def run(st, ins):
        bits = X.op_bits(ins, 0)
        X.require(ins.op0_kind == _OK.REGISTER or ins.op1_kind != _OK.REGISTER, "bit string in memory")
        a = X.read_op(st, ins, 0, bits)
        n = (st.reg(ins.op1_register) if ins.op1_kind == _OK.REGISTER else bv(ins.immediate(1), bits)) & bv(bits - 1, bits)
        one = bv(1, bits) << n
        st.set_flag("CF", extract(0, 0, z.LShR(a, n)) == bv(1, 1))
        for f in ("OF", "SF", "AF", "PF"):
            st.set_flag(f, None)
        if change:
            X.write_op(st, ins, {"set": a | one, "reset": a & ~one, "flip": a ^ one}[change])
        return X._fall(ins)
    return run


def _movbe(st, ins):
    bits = X.op_bits(ins, 0)
    X.write_op(st, ins, from_bytes(lanes(X.read_op(st, ins, 1, bits), 8)[::-1]))
    return X._fall(ins)


def _double_shift(left):
    def run(st, ins):
        bits = X.op_bits(ins, 0)
        X.require(ins.op2_kind == _OK.IMMEDIATE8 and bits > 16, "double shift form")
        n = ins.immediate(2) & (bits - 1)
        X.require(n > 0, "double shift by zero")
        a, b = X.read_op(st, ins, 0, bits), st.reg(ins.op1_register)
        r = z.Concat(extract(bits - n - 1, 0, a), extract(bits - 1, bits - n, b)) if left else z.Concat(extract(n - 1, 0, b), extract(bits - 1, n, a))
        st.set_flag("CF", X.bit(a, bits - n if left else n - 1))
        st.set_flag("OF", z.Xor(X.msb(a), X.msb(r)) if n == 1 else None)
        st.set_flag("AF", None)
        st.result_flags(r)
        X.write_op(st, ins, r)
        return X._fall(ins)
    return run


def _bmi(kind):
    def run(st, ins):
        bits, one = X.op_bits(ins, 0), bv(1, X.op_bits(ins, 0))
        a = st.reg(ins.op1_register) if kind == "andn" else X.read_op(st, ins, 1, bits)
        if kind == "andn":
            r = ~a & X.read_op(st, ins, 2, bits)
            carry = z.BoolVal(False)
        elif kind == "bzhi":
            n = extract(7, 0, st.reg(ins.op2_register))
            whole = z.UGE(n, bv(bits, 8))
            r, carry = z.If(whole, a, a & ((one << z.ZeroExt(bits - 8, n)) - one)), whole
        else:
            r, carry = {"blsr": (a & (a - one), a == bv(0, bits)), "blsi": (a & -a, a != bv(0, bits)), "blsmsk": (a ^ (a - one), a == bv(0, bits))}[kind]
        st.set_flag("CF", carry)
        st.set_flag("OF", z.BoolVal(False))
        st.set_flag("ZF", z.BoolVal(False) if kind == "blsmsk" else r == bv(0, bits))
        st.set_flag("SF", X.msb(r))
        for f in ("AF", "PF"):
            st.set_flag(f, None)
        st.set_reg(ins.op0_register, r)
        return X._fall(ins)
    return run


def _multiply(signed, imul):
    def run(st, ins):
        if ins.op_count != 1:
            return imul(st, ins)
        bits = X.op_bits(ins, 0)
        X.require(bits in (32, 64), "8 or 16-bit multiplication")
        low, high = (_R.RAX, _R.RDX) if bits == 64 else (_R.EAX, _R.EDX)
        p = widen(st.reg(low), bits, signed) * widen(X.read_op(st, ins, 0, bits), bits, signed)
        lo, hi = extract(bits - 1, 0, p), extract(2 * bits - 1, bits, p)
        st.set_reg(low, lo)
        st.set_reg(high, hi)
        over = p != z.SignExt(bits, lo) if signed else hi != bv(0, bits)
        for f in ("CF", "OF"):
            st.set_flag(f, over)
        for f in ("SF", "ZF", "AF", "PF"):
            st.set_flag(f, None)
        return X._fall(ins)
    return run


def _sign_fill(source, target, half):
    """cwde, cdqe: extend within rax. cdq, cqo: rdx is all sign bits."""
    def run(st, ins):
        a = st.reg(source)
        st.set_reg(target, z.SignExt(a.size(), a) if half else a >> bv(a.size() - 1, a.size()))
        return X._fall(ins)
    return run


def _xchg(st, ins):
    X.require(ins.op0_kind == ins.op1_kind == _OK.REGISTER, "locked exchange")
    a, b = st.reg(ins.op0_register), st.reg(ins.op1_register)
    st.set_reg(ins.op0_register, b)
    st.set_reg(ins.op1_register, a)
    return X._fall(ins)


def _move_low(width):
    """movss and movsd: a load clears the rest of the register, a move between registers keeps it."""
    def run(st, ins):
        if ins.op0_kind == _OK.MEMORY:
            X.store(st, ins, extract(width - 1, 0, st.vreg(ins.op1_register)))
        elif ins.op1_kind == _OK.MEMORY:
            st.set_vreg(ins.op0_register, z.ZeroExt(128 - width, X.load(st, ins)), X.vex(ins))
        else:
            rest = st.vreg(ins.op1_register if ins.op_count == 3 else ins.op0_register)
            st.set_vreg(ins.op0_register, z.Concat(extract(127, width, rest), extract(width - 1, 0, st.vreg(ins.op_register(ins.op_count - 1)))), X.vex(ins))
        return X._fall(ins)
    return run


def _crc32(st, ins):
    """The manual's words: both operands bit-reflected, the remainder modulo 0x11EDC6F41, reflected back. Reflecting
    everything once more leaves a division from the lowest bit up."""
    bits = X.op_bits(ins, 1)
    crc = extract(31, 0, X.read_op(st, ins, 0, X.op_bits(ins, 0)))
    data = X.read_op(st, ins, 1, bits)
    rest = z.ZeroExt(32, data) ^ z.ZeroExt(bits, crc)
    for i in range(bits):
        rest = rest ^ (z.SignExt(bits + 31, extract(i, i, rest)) & bv(1 << i | 0x82F63B78 << i + 1, bits + 32))
    X.write_op(st, ins, z.ZeroExt(X.op_bits(ins, 0) - 32, extract(bits + 31, bits, rest)))
    return X._fall(ins)


def _insert(width):
    def run(st, ins):
        at = ins.op_count - 2
        parts = lanes(st.vreg(ins.op_register(at - 1)), width)
        reg = ins.op_kind(at) == _OK.REGISTER
        value = extract(width - 1, 0, st.reg(ins.op_register(at))) if reg else X.load(st, ins)
        parts[ins.immediate(at + 1) % len(parts)] = value
        st.set_vreg(ins.op0_register, from_bytes(parts), X.vex(ins))
        return X._fall(ins)
    return run


def _pextr_low(width):
    def run(st, ins):
        parts = lanes(st.vreg(ins.op1_register), width)
        value = parts[ins.immediate(2) % len(parts)]
        if ins.op0_kind == _OK.MEMORY:
            X.store(st, ins, value)
        else:
            st.set_reg(ins.op0_register, z.ZeroExt(X._REG.size(ins.op0_register) * 8 - width, value))
        return X._fall(ins)
    return run


def _permute4(st, ins):
    parts, order = lanes(X._vec_source(st, ins, 1, 256), 64), ins.immediate(2)
    st.set_vreg(ins.op0_register, from_bytes([parts[order >> 2 * i & 3] for i in range(4)]), True)
    return X._fall(ins)


def _select(width):
    """pblendw, vpblendd: elements chosen by an immediate."""
    def run(st, ins):
        a, b = X._sources(st, ins, 1)
        pick = ins.immediate(ins.op_count - 1)
        st.set_vreg(ins.op0_register, from_bytes([y if pick >> i % 8 & 1 else x for i, (x, y) in enumerate(zip(lanes(a, width), lanes(b, width)))]), X.vex(ins))
        return X._fall(ins)
    return run


def _extend(source, target, signed):
    def run(st, ins):
        bits = X.op_bits(ins, 0)
        need = bits // target * source
        value = X.load(st, ins) if ins.op1_kind == _OK.MEMORY else extract(need - 1, 0, st.vreg(ins.op1_register))
        X.require(value.size() == need, "widening load width")
        st.set_vreg(ins.op0_register, from_bytes([widen(x, target - source, signed) for x in lanes(value, source)]), X.vex(ins))
        return X._fall(ins)
    return run


def _pack(width, signed):
    """packsswb and its family: saturate to half the width, the second operand on top, in each 128-bit lane."""
    half = width // 2
    low, top = (-(1 << half - 1), (1 << half - 1) - 1) if signed else (0, (1 << half) - 1)

    def one(x):
        return extract(half - 1, 0, z.If(x > bv(top, width), bv(top, width), z.If(x < bv(low, width), bv(low, width), x)))
    return lambda a, b: from_bytes([one(x) for p, q in zip(lanes(a, 128), lanes(b, 128)) for x in lanes(p, width) + lanes(q, width)])


def _shuffle_words(high):
    def run(st, ins):
        bits, order, out = X.op_bits(ins, 0), ins.immediate(2), []
        for lane in lanes(X._vec_source(st, ins, 1, bits, X._legacy_align(ins, 1)), 128):
            w = lanes(lane, 16)
            part = [w[(4 if high else 0) + (order >> 2 * i & 3)] for i in range(4)]
            out += w[:4] + part if high else part + w[4:]
        st.set_vreg(ins.op0_register, from_bytes(out), X.vex(ins))
        return X._fall(ins)
    return run


def _shuffle_two(width):
    """shufps, shufpd: the lower half of each lane from the first source, the upper half from the second."""
    def run(st, ins):
        a, b = X._sources(st, ins, 1)
        order, out, n = ins.immediate(ins.op_count - 1), [], 128 // width
        for k, (p, q) in enumerate(zip(lanes(a, 128), lanes(b, 128))):
            for i in range(n):
                part = lanes(p if i < n // 2 else q, width)
                out.append(part[order >> 2 * i & 3] if width == 32 else part[order >> i + 2 * k & 1])
        st.set_vreg(ins.op0_register, from_bytes(out), X.vex(ins))
        return X._fall(ins)
    return run


def _align_bytes(st, ins):
    a, b = X._sources(st, ins, 1)
    n, out = ins.immediate(ins.op_count - 1), []
    for p, q in zip(lanes(a, 128), lanes(b, 128)):
        out += (lanes(q, 8) + lanes(p, 8) + [bv(0, 8)] * 256)[n:n + 16]
    st.set_vreg(ins.op0_register, from_bytes(out), X.vex(ins))
    return X._fall(ins)


def _ptest(st, ins):
    bits = X.op_bits(ins, 0)
    a, b = st.vreg(ins.op0_register), X._vec_source(st, ins, 1, bits, X._legacy_align(ins, 1))
    st.set_flag("ZF", a & b == bv(0, bits))
    st.set_flag("CF", ~a & b == bv(0, bits))
    for f in ("OF", "AF", "PF", "SF"):
        st.set_flag(f, z.BoolVal(False))
    return X._fall(ins)


def _sign_mask(width):
    def run(st, ins):
        signs = from_bytes([extract(width - 1, width - 1, x) for x in lanes(st.vreg(ins.op1_register), width)])
        st.set_reg(ins.op0_register, z.ZeroExt(X._REG.size(ins.op0_register) * 8 - signs.size(), signs))
        return X._fall(ins)
    return run


def _arithmetic_right(width):
    def run(st, ins):
        last = ins.op_count - 1
        X.require(ins.op_kind(last) == _OK.IMMEDIATE8, "vector shift by a register")
        n = bv(min(ins.immediate(last), width - 1), width)
        st.set_vreg(ins.op0_register, from_bytes([x >> n for x in lanes(X._vec_source(st, ins, last - 1, X.op_bits(ins, 0)), width)]), X.vex(ins))
        return X._fall(ins)
    return run


def _unpack_double(st, ins):
    a, b = X._sources(st, ins)
    st.set_vreg(ins.op0_register, X._unpack(64, False)(a, b), X.vex(ins))
    return X._fall(ins)


def _install():
    """Add the instructions above to the private copy. `forms` below lists an example of each for the hardware check."""
    X.effective_address = _effective_address
    table, both = X._EXEC, X._binary
    for name in ("shl", "shr", "sar"):
        table[getattr(_M, name.upper())] = _by_cl(name, table[getattr(_M, name.upper())])
        table[getattr(_M, name.upper() + "X")] = _shift_x(name)
    table.update({_M.ROL: _rotate(True), _M.ROR: _rotate(False), _M.RORX: _rorx, _M.LZCNT: _leading("lzcnt"), _M.BSR: _leading("bsr"), _M.MOVBE: _movbe,
                  _M.BT: _bit_test(""), _M.BTS: _bit_test("set"), _M.BTR: _bit_test("reset"), _M.BTC: _bit_test("flip"), _M.SHLD: _double_shift(True), _M.SHRD: _double_shift(False),
                  _M.MUL: _multiply(False, None), _M.IMUL: _multiply(True, table[_M.IMUL]), _M.XCHG: _xchg, _M.CWDE: _sign_fill(_R.AX, _R.EAX, True), _M.CDQE: _sign_fill(_R.EAX, _R.RAX, True),
                  _M.CDQ: _sign_fill(_R.EAX, _R.EDX, False), _M.CQO: _sign_fill(_R.RAX, _R.RDX, False), _M.VPERMQ: _permute4, _M.VPERMPD: _permute4, _M.VPBLENDD: _select(32),
                  _M.VINSERTF128: table[_M.VINSERTI128], _M.VEXTRACTF128: table[_M.VEXTRACTI128], _M.VBROADCASTF128: table[_M.VBROADCASTI128],
                  _M.VBROADCASTSS: table[_M.VPBROADCASTD], _M.VBROADCASTSD: table[_M.VPBROADCASTQ]})
    for name in ("andn", "bzhi", "blsr", "blsi", "blsmsk"):
        table[getattr(_M, name.upper())] = _bmi(name)
    more = {"MOVUPS": X._movdq(False), "MOVUPD": X._movdq(False), "MOVAPS": X._movdq(True), "MOVAPD": X._movdq(True), "MOVSS": _move_low(32), "PALIGNR": _align_bytes, "PTEST": _ptest,
            "PINSRB": _insert(8), "PINSRW": _insert(16), "PINSRD": _insert(32), "PINSRQ": _insert(64), "PEXTRB": _pextr_low(8), "PEXTRW": _pextr_low(16), "PBLENDW": _select(16),
            "PACKSSWB": both(_pack(16, True)), "PACKSSDW": both(_pack(32, True)), "PACKUSWB": both(_pack(16, False)), "PACKUSDW": both(_pack(32, False)),
            "PSHUFLW": _shuffle_words(False), "PSHUFHW": _shuffle_words(True), "SHUFPS": _shuffle_two(32), "SHUFPD": _shuffle_two(64), "MOVMSKPS": _sign_mask(32), "MOVMSKPD": _sign_mask(64),
            "PSRAW": _arithmetic_right(16), "PSRAD": _arithmetic_right(32), "MOVLHPS": _unpack_double,
            "PMULLW": both(X._each(16, lambda x, y: x * y)), "PMULLD": both(X._each(32, lambda x, y: x * y)),
            "PMULUDQ": both(X._each(64, lambda x, y: z.ZeroExt(32, extract(31, 0, x)) * z.ZeroExt(32, extract(31, 0, y))))}
    for name, op, zeroing in (("AND", lambda a, b: a & b, False), ("ANDN", lambda a, b: ~a & b, False), ("OR", lambda a, b: a | b, False), ("XOR", lambda a, b: a ^ b, True)):
        for kind in ("PS", "PD"):
            more[name + kind] = both(op, zeroing)
    for n, width in (("W", 16), ("D", 32), ("B", 8)):
        for sign, less in (("U", z.ULT), ("S", lambda x, y: x < y)):
            for op, first in (("MIN", True), ("MAX", False)):
                more.setdefault(f"P{op}{sign}{n}", both(X._each(width, lambda x, y, less=less, first=first: z.If(less(x, y) == first, x, y))))
    for a, source in (("B", 8), ("W", 16), ("D", 32)):
        for b, target in (("W", 16), ("D", 32), ("Q", 64)):
            if source < target:
                for sign in "SZ":
                    more[f"PMOV{sign}X{a}{b}"] = _extend(source, target, sign == "S")
    for name, handler in more.items():
        for prefix in ("", "V"):
            m = getattr(_M, prefix + name, None)
            if m is not None:
                table.setdefault(m, handler)
    table.setdefault(_M.VMOVSD, _move_low(64))  # without a V this mnemonic is a string instruction too
    table.setdefault(_M.CRC32, _crc32)


_install()


def forms():
    """Assembly for the instructions added here, to be compared with the processor (`check_forms`)."""
    regs = {8: ("bl", "r9b"), 16: ("bx", "r9w"), 32: ("ebx", "r9d"), 64: ("rbx", "r9")}
    size = {8: "byte", 16: "word", 32: "dword", 64: "qword", 128: "xmmword", 256: "ymmword"}
    mem = lambda bits: f"{size[bits]} ptr [rsi + 4*rdi + 24]"  # noqa: E731
    out = ["mov rbx, qword ptr [rsp + 24]", "mov byte ptr [rsp + 9], bl", "lea rbx, [rsp + 40]", "movzx ebx, ah", "mov ah, 7", "add bh, cl", "mov byte ptr [rsi + 4*rdi + 24], bh",
           "cwde", "cdqe", "cdq", "cqo"]
    for bits, (a, b) in regs.items():
        out += [f"{op} {x}, cl" for op in ("shl", "shr", "sar") for x in (a, mem(bits))] + [f"{op} {a}, {n}" for op in ("rol", "ror") for n in (1, 5, bits - 1)]
        if bits > 8:
            out += [f"xchg {a}, {b}", f"bsr {a}, {b}", f"lzcnt {a}, {b}", f"movbe {a}, {mem(bits)}", f"movbe {mem(bits)}, {a}"]
            out += [f"{op} {a}, {b}" for op in ("bt", "bts", "btr", "btc")] + [f"{op} {x}, 7" for op in ("bt", "bts", "btr", "btc") for x in (a, mem(bits))]
        if bits > 16:
            out += [f"{op} {a}, {x}, {regs[bits][1]}" for op in ("shlx", "shrx", "sarx", "bzhi") for x in ("e" + "cx" if bits == 32 else "rcx", mem(bits))]
            out += [f"rorx {a}, {b}, 11", f"rorx {a}, {mem(bits)}, 7", f"andn {a}, {b}, {a}", f"andn {a}, {b}, {mem(bits)}", f"mul {b}", f"mul {mem(bits)}", f"imul {b}"]
            out += [f"{op} {a}, {x}" for op in ("blsr", "blsi", "blsmsk") for x in (b, mem(bits))] + [f"{op} {a}, {b}, {n}" for op in ("shld", "shrd") for n in (1, 13, bits - 1)]
    pairs = ["packsswb", "packssdw", "packuswb", "packusdw", "pmullw", "pmulld", "pmuludq", "andps", "andnps", "orps", "xorps", "andpd", "andnpd", "orpd", "xorpd"]
    pairs += [f"p{op}{s}{n}" for op in ("min", "max") for s in "us" for n in "bwd"]
    chosen = [("palignr", (0, 5, 16, 21, 40)), ("pblendw", (0x5a,)), ("shufps", (0x1b, 0xe4)), ("shufpd", (1, 6))]
    for op in pairs:
        out += [f"{op} xmm3, xmm9", f"v{op} xmm3, xmm1, xmm2", f"v{op} ymm3, ymm1, ymm2", f"v{op} ymm3, ymm1, {mem(256)}"]
    for op, picks in chosen:
        out += [f"{x}, {n}" for n in picks for x in (f"{op} xmm3, xmm9", f"v{op} xmm3, xmm1, xmm2", f"v{op} ymm3, ymm1, ymm2")]
    for op in ("movups", "movaps", "movupd", "movapd"):
        out += [f"{v}{op} {x}" for v in ("", "v") for x in ("xmm3, xmm9", f"xmm3, {mem(128)}", f"{mem(128)}, xmm9")] + [f"v{op} ymm3, {mem(256)}", f"v{op} {mem(256)}, ymm9"]
    for v in ("", "v"):
        two = "xmm3, xmm1" if v else "xmm3"
        out += [f"{v}movss xmm3, {mem(32)}", f"{v}movss {mem(32)}, xmm9", f"{v}movss {two}, xmm9", f"{v}movlhps {two}, xmm9", f"{v}ptest xmm3, xmm9", f"{v}ptest xmm3, {mem(128)}"]
        out += [f"{v}pinsr{n} {two}, {r}, {k}" for n, r, k in (("b", "ebx", 5), ("w", "ebx", 3), ("d", "ebx", 2), ("q", "rbx", 1), ("w", mem(16), 6), ("b", mem(8), 15))]
        out += [f"{v}pextr{n} {r}, xmm9, 3" for n, r in (("b", "ebx"), ("w", "ebx"), ("b", mem(8)), ("w", mem(16)))]
        out += [f"{v}pshuflw xmm3, xmm9, 0x1b", f"{v}pshufhw xmm3, {mem(128)}, 0xb1", f"{v}movmskps ebx, xmm9", f"{v}movmskpd ebx, xmm9"]
        out += [f"{v}psraw {two if v else 'xmm3'}, {n}" for n in (3, 40)] + [f"{v}psrad {two if v else 'xmm3'}, {n}" for n in (31, 32)]
        out += [f"{v}pmov{s}x{t} xmm3, {x}" for s in "sz" for t, m in (("bw", 64), ("bd", 32), ("bq", 16), ("wd", 64), ("wq", 32), ("dq", 64)) for x in ("xmm9", mem(m))]
    out += ["vpshuflw ymm3, ymm9, 0x1b", "vpshufhw ymm3, ymm9, 0x72", "vptest ymm3, ymm9", "vmovmskps ebx, ymm9", "vpmovzxbd ymm3, xmm9", "vpmovsxdq ymm3, xmm9", "vpmovzxwd ymm3, xmm9", "vpsraw ymm3, ymm9, 5"]
    out += [f"{op} ymm3, {x}, {n}" for op in ("vpermq", "vpermpd") for x in ("ymm9", mem(256)) for n in (0x1b, 0xd8, 0x4e)] + ["vpblendd xmm3, xmm1, xmm2, 5", "vpblendd ymm3, ymm1, ymm2, 0xa6"]
    out += ["vinsertf128 ymm3, ymm1, xmm2, 1", "vextractf128 xmm3, ymm9, 1", f"vbroadcastf128 ymm3, {mem(128)}", "vbroadcastss ymm3, xmm9", "vbroadcastsd ymm3, xmm9", f"vbroadcastss xmm3, {mem(32)}"]
    out += [f"vmovsd xmm3, {mem(64)}", f"vmovsd {mem(64)}, xmm9", "vmovsd xmm3, xmm1, xmm9"]
    out += [f"crc32 {to}, {x}" for to, sizes in (("ebx", (8, 16, 32)), ("rbx", (8, 64))) for n in sizes for x in (regs[n][1], mem(n))]
    return out


def check_forms(trials=120, seed=0):
    """Every added instruction against the processor, with the machinery of `pare_x86_core/model_check.py`."""
    mc = private("pare_x86_core.model_check")
    mc.X, mc.Evaluator = X, BridgeEvaluator  # so that the translation to `verify` terms is tested too
    aligned = mc._needs_alignment
    mc._needs_alignment = lambda ins: aligned(ins) or ins.mnemonic in (_M.VMOVAPS, _M.VMOVAPD)
    keep, X.State = X.State, State
    try:
        code, _ = assembler.assemble("forms", "\n".join(forms()))
        got = mc.check_instructions(mc.encodings_of(code), trials, seed=seed)
    finally:
        X.State = keep
    covered = {ins.mnemonic for ins in iced.Decoder(64, code, ip=0)}
    return dict(got, untested=sorted(X.MNEMONIC[m] for m in set(X._EXEC) - SHARED - covered))


# -- running the bytes ------------------------------------------------------------------------------

NATIVE = r"""
#define _GNU_SOURCE
#include <setjmp.h>
#include <signal.h>
#include <stdint.h>
#include <sys/time.h>
#include <ucontext.h>
#define HIDDEN __attribute__((visibility("hidden")))
struct state { uint64_t gpr[16]; unsigned char ymm[16][32]; };
struct state state_in, state_out;
HIDDEN struct state *const unused = 0;
HIDDEN uint64_t target, host_stack, stopped_at;
HIDDEN void enter(void), leave(void), stopped(void);
static sigjmp_buf back;
static volatile sig_atomic_t running;
uint64_t fault_address, fault_at;
asm(".text\n.globl enter\n.hidden enter\nenter:\n"
    "push %rbx\npush %rbp\npush %r12\npush %r13\npush %r14\npush %r15\n"
    "mov %rsp, host_stack(%rip)\nmov state_in@GOTPCREL(%rip), %rax\n"
#define V(i) "vmovdqu 128+32*" #i "(%rax), %ymm" #i "\n"
    V(0) V(1) V(2) V(3) V(4) V(5) V(6) V(7) V(8) V(9) V(10) V(11) V(12) V(13) V(14) V(15)
    "mov 8(%rax), %rcx\nmov 16(%rax), %rdx\nmov 24(%rax), %rbx\nmov 32(%rax), %rsp\nmov 40(%rax), %rbp\nmov 48(%rax), %rsi\nmov 56(%rax), %rdi\n"
    "mov 64(%rax), %r8\nmov 72(%rax), %r9\nmov 80(%rax), %r10\nmov 88(%rax), %r11\nmov 96(%rax), %r12\nmov 104(%rax), %r13\nmov 112(%rax), %r14\nmov 120(%rax), %r15\n"
    "mov (%rax), %rax\njmp *target(%rip)\n"
    ".globl stopped\n.hidden stopped\nstopped:\nmov %rax, stopped_at(%rip)\n"
    ".globl leave\n.hidden leave\nleave:\npush %rax\nmov state_out@GOTPCREL(%rip), %rax\n"
    "mov %rcx, 8(%rax)\nmov %rdx, 16(%rax)\nmov %rbx, 24(%rax)\nmov %rbp, 40(%rax)\nmov %rsi, 48(%rax)\nmov %rdi, 56(%rax)\n"
    "mov %r8, 64(%rax)\nmov %r9, 72(%rax)\nmov %r10, 80(%rax)\nmov %r11, 88(%rax)\nmov %r12, 96(%rax)\nmov %r13, 104(%rax)\nmov %r14, 112(%rax)\nmov %r15, 120(%rax)\n"
    "pop %rcx\nmov %rcx, (%rax)\nmov %rsp, 32(%rax)\nmov host_stack(%rip), %rsp\nvzeroupper\npush $0x202\npopfq\n"
    "pop %r15\npop %r14\npop %r13\npop %r12\npop %rbp\npop %rbx\nret\n");
static void caught(int number, siginfo_t *info, void *context) {
  asm volatile("sub $128, %%rsp\n\tpush $0x202\n\tpopfq\n\tadd $128, %%rsp" ::: "cc", "memory"); /* the code may have set the alignment check */
  if (!running) { signal(number, SIG_DFL); raise(number); return; }
  fault_address = (uint64_t)info->si_addr;
  greg_t *g = ((ucontext_t *)context)->uc_mcontext.gregs;
  static const int order[] = {REG_RAX, REG_RCX, REG_RDX, REG_RBX, REG_RSP, REG_RBP, REG_RSI, REG_RDI, REG_R8, REG_R9, REG_R10, REG_R11, REG_R12, REG_R13, REG_R14, REG_R15};
  for (int i = 0; i < 16; i++) state_out.gpr[i] = g[order[i]];
  fault_at = g[REG_RIP];
  siglongjmp(back, number);
}
uint64_t address_of(int which) { return which ? (uint64_t)stopped : (uint64_t)leave; }
/* -1: it returned. 0 and up: it reached the stub with that number. -100 - n: signal n. */
int64_t run(uint64_t entry) {
  static char other_stack[65536];
  static const int numbers[] = {SIGSEGV, SIGBUS, SIGILL, SIGFPE, SIGTRAP, SIGALRM};
  struct sigaction now = {0}, old[6];
  stack_t mine = {.ss_sp = other_stack, .ss_size = sizeof other_stack}, before;
  sigaltstack(&mine, &before);
  now.sa_sigaction = caught;
  now.sa_flags = SA_SIGINFO | SA_ONSTACK;
  for (int i = 0; i < 6; i++) sigaction(numbers[i], &now, &old[i]);
  struct itimerval limit = {{0, 0}, {2, 0}}, rest;
  target = entry;
  stopped_at = -1;
  int number = sigsetjmp(back, 1);
  if (!number) {
    setitimer(ITIMER_REAL, &limit, &rest);
    running = 1;
    enter();
  }
  running = 0;
  setitimer(ITIMER_REAL, &rest, 0);
  for (int i = 0; i < 6; i++) sigaction(numbers[i], &old[i], 0);
  sigaltstack(&before, 0);
  return number ? -100 - number : (int64_t)stopped_at;
}
"""
IMAGE_AT, ARENA, STACK_AT, STUBS, SLOTS, SLOTS_END = 0x10000000000, 0x20000000000, 0x30000000000, 0x38000000000, 0x7FF000000000, 0x800000000000
WINDOW, WINDOWS, STACK_SIZE = 1 << 16, 24, 1 << 18  # the arena: one window per pointer that nothing else may point into, the last 8 for the rest
SHARED_AT, ARENA_SIZE = ARENA + 16 * WINDOW, WINDOWS * WINDOW
LIBC = ("memcpy", "memmove", "memset", "memcmp", "bcmp", "memchr", "strlen")
SAVED = (3, 5, 12, 13, 14, 15)  # rbx rbp r12-r15
PAGE = 4096


@functools.lru_cache(None)
def native_library():
    """The C part above. Built once, before any worker is started."""
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"native_{hashlib.sha256(NATIVE.encode()).hexdigest()[:12]}.so"
    if not path.exists():
        temporary = OUT / f"native_{os.getpid()}.so"
        subprocess.run(["cc", "-O1", "-w", "-mavx2", "-shared", "-fPIC", "-x", "c", "-", "-o", temporary], input=NATIVE.encode(), check=True)
        temporary.rename(path)
    lib = ctypes.CDLL(str(path))
    lib.run.restype, lib.run.argtypes = ctypes.c_int64, [ctypes.c_uint64]
    lib.address_of.restype, lib.address_of.argtypes = ctypes.c_uint64, [ctypes.c_int]
    return lib


class Image:
    """What the loader would make of the file at IMAGE_AT. An import is the C library's own memcpy and so on, or a stub
    that stops the run and says which name was called."""

    def __init__(self, elf):
        self.elf, self.names = elf, []
        self.memory = bytearray(elf.size + PAGE & -PAGE)
        for _, _, off, va, _, filesz, _, _ in elf.segments:
            self.memory[va:va + filesz] = elf.data[off:off + filesz]
        for where, (kind, what) in elf.relocations.items():
            value = IMAGE_AT + what if kind == "address" else self.imported(what)
            self.memory[where:where + 8] = value.to_bytes(8, "little")

    def stub(self, name):
        if name not in self.names:
            self.names.append(name)
        return STUBS + 32 * self.names.index(name)

    def imported(self, name):
        if name in LIBC:
            return ctypes.cast(getattr(ctypes.CDLL(None), name), ctypes.c_void_p).value
        return self.stub(name)

    @staticmethod
    def jump(number, target):
        """mov rax, number; mov r11, target; jmp r11"""
        return b"\x48\xb8" + number.to_bytes(8, "little") + b"\x49\xbb" + target.to_bytes(8, "little") + b"\x41\xff\xe3"


libc = ctypes.CDLL(None, use_errno=True)
libc.mmap.restype, libc.mmap.argtypes = ctypes.c_void_p, [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
libc.mprotect.argtypes, libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int], [ctypes.c_void_p, ctypes.c_size_t]


_mapped = {}


def _map(at, size):
    if at in _mapped:  # an earlier function in this process
        libc.munmap(at, _mapped[at])
    _mapped[at] = size
    got = libc.mmap(at, size, 3, 0x100022, -1, 0)  # private, anonymous, exactly there or not at all
    if got != at:
        raise OSError(ctypes.get_errno(), f"cannot map {at:#x}")


class Native:
    """One function, ready to be called again and again. To be used in a process of its own."""

    def __init__(self, image, entry, code, stops):
        """`code` replaces the bytes at `entry`. The functions in `stops` (name -> address) end the run."""
        self.lib, self.image, self.entry = native_library(), image, IMAGE_AT + entry
        size = len(image.memory)
        _map(IMAGE_AT, size)
        ctypes.memmove(IMAGE_AT, bytes(image.memory), size)
        self._put(entry, code)
        stopped = self.lib.address_of(1)
        for name, at in stops.items():
            image.stub(name)
            self._put(at, image.jump(image.names.index(name), stopped))
        for kind, flags, _, va, _, _, memsz, _ in image.elf.segments:
            low = va & -PAGE
            libc.mprotect(IMAGE_AT + low, (va + memsz + PAGE - 1 & -PAGE) - low, (flags >> 2 & 1) | (flags & 2) | (flags & 1) << 2)
        _map(STUBS, PAGE * 64)
        stubs = b"".join(image.jump(i, stopped).ljust(32, b"\xcc") for i in range(len(image.names)))
        ctypes.memmove(STUBS, stubs, len(stubs))
        libc.mprotect(STUBS, PAGE * 64, 5)
        _map(ARENA, ARENA_SIZE)
        _map(STACK_AT, STACK_SIZE)
        self.input = ctypes.c_char_p.in_dll(self.lib, "state_in")
        self.a_in = ctypes.addressof(ctypes.c_char.in_dll(self.lib, "state_in"))
        self.a_out = ctypes.addressof(ctypes.c_char.in_dll(self.lib, "state_out"))

    @staticmethod
    def _put(at, data):
        ctypes.memmove(IMAGE_AT + at, bytes(data), len(data))

    def run(self, registers, vectors, stack, arena):
        """(how it ended, registers, arena, address of a fault). `stack` starts at the return address, which is filled in here."""
        top = STACK_AT + STACK_SIZE - PAGE + 8
        ctypes.memmove(STACK_AT, stack[1], STACK_SIZE)
        ctypes.memmove(top, self.lib.address_of(0).to_bytes(8, "little") + stack[0], 8 + len(stack[0]))
        registers = list(registers)
        registers[4] = top
        ctypes.memmove(self.a_in, struct.pack("<16Q", *registers) + vectors, 128 + 512)
        ctypes.memmove(ARENA, arena, ARENA_SIZE)
        ended = self.lib.run(self.entry)
        out = struct.unpack("<16Q", ctypes.string_at(self.a_out, 128))
        return ended, out, ctypes.string_at(ARENA, ARENA_SIZE), [ctypes.c_uint64.in_dll(self.lib, n).value for n in ("fault_at", "fault_address")], top


# -- running the contract ----------------------------------------------------------------------------

V = private("pare_contract.verify")  # a copy whose regions say when a run is undefined behaviour in the source


class Undefined(Exception):
    """The source program makes no promise for this input."""


class Outside(Exception):
    """The input leads out of the memory that was prepared. Another one is needed."""


def poison_free(region, step):
    """Facts the compiler uses and a contract does not list: the source never stores, returns or branches on poison.

    LLVM marks operations with promises (`nuw`, `exact`, ...). If a promise is broken the result is poison, and code that
    lets poison out may do anything. The contract keeps the marks on its operators but computes the plain result, and says
    only for addresses that the promise holds. So it can demand a result for an input for which the source demands none.
    Example: a `bool` in memory with the value 2, read as `trunc nuw i8 %x to i1`."""
    b, value, memo = region.b, lambda n: region.value(n, step.memo, region.frame), {}
    yes = b.const(1, 1)
    for i, n in enumerate(region.nodes):  # memo[i]: node i is not poison
        a, op = n.get("a", ()), n["op"]
        if not a or op == "freeze":
            memo[i] = yes
            continue
        if op == "ite":
            memo[i] = yes if all(memo[k] is yes for k in a) else b.and_(memo[a[0]], b.ite(value(a[0]), memo[a[1]], memo[a[2]]))
            continue
        fine = b.all(memo[k] for k in a)
        if op in ("and", "or") and n["w"] == 1 and fine is not yes:  # one side may settle it, and then the other is not looked at
            settles = [b.and_(memo[k], value(k) if op == "or" else b.inv(value(k))) for k in a]
            fine = b.any([fine, *settles])
        if n.get("f"):
            x = [value(k) for k in a]
            fine = b.and_(fine, b.no_poison(op, n["w"], x, n["f"]))
            if "exact" in n["f"]:
                rest = b.apply("sub", n["w"], [x[0], b.mul(b.apply(op, n["w"], x), x[1])]) if op in ("udiv", "sdiv") else b.sub(b.apply("shl", n["w"], [b.apply(op, n["w"], x), x[1]]), x[0])
                fine = b.and_(fine, b.eq(rest, b.const(n["w"], 0)))
        memo[i] = fine
    out = []
    for e in region.c["effects"]:
        out.append(memo[e["guard"]])
        if e["kind"] == "store":
            out.append(b.implies(value(e["guard"]), memo[e["value"]]))
        out += [b.implies(value(e["guard"]), memo[a]) for a in e.get("args", ())]
    for x in region.c["exits"]:
        out.append(memo[x["cond"]])
        out += [b.implies(value(x["cond"]), memo[v]) for v in x.get("values", ())]
    return [f for f in dict.fromkeys(out) if f is not yes]


def copies_apart(region, step):
    """Another promise the contract drops. `llvm.memcpy` of a few bytes is written out as loads followed by stores, which
    is right for `memmove` too. But the two sides of a memcpy are equal or do not overlap, and machine code relies on it."""
    b, value, out = region.b, lambda n: region.value(n, step.memo, region.frame), []
    for _, group in itertools.groupby(region.c["effects"], key=lambda e: (e["block"], e["inst"])):
        group = list(group)
        loads, stores = ([e for e in group if e["kind"] == kind] for kind in ("load", "store"))
        if len(loads) > 1 and [(e["value"], e["bytes"]) for e in loads] == [(e["value"], e["bytes"]) for e in stores]:
            size, far = b.const(64, sum(e["bytes"] for e in loads)), b.sub(value(stores[0]["addr"]), value(loads[0]["addr"]))
            apart = b.and_(b.ule(size, far), b.ule(size, b.sub(b.const(64, 0), far)))
            out.append(b.implies(value(loads[0]["guard"]), b.or_(b.eq(far, b.const(64, 0)), apart)))
    return out


def promises(region, step):
    return poison_free(region, step) + copies_apart(region, step)


class Watched(V.Region):
    ended = []  # names of the panics of the current run, innermost first
    undefined = 0  # stands for every undefined value
    careful = False  # also respect `promises`

    def _leaf(self, i, n, frame):
        return self.b.const(n["w"], Watched.undefined) if n["op"] == "undef" else super()._leaf(i, n, frame)

    def step(self, phis, k, memory):
        s = super().step(phis, k, memory)
        for f in s.facts + self.entry_hypotheses() + (promises(self, s) if Watched.careful else []):
            if f.op != "const" or not f.val:
                raise Undefined
        if any(x["target_kind"] == "noreturn_panic" and not x["noreturn_callee"] and t.op == "const" and t.val for x, t in zip(self.c["exits"], s.exits)):
            raise Undefined  # an `unreachable` instruction, which the contract lists as a panic without a name
        Watched.ended += [x.get("noreturn_callee", "") for x, t in zip(self.c["exits"], s.exits) if x["target_kind"] == "noreturn_panic" and t.op == "const" and t.val]
        return s


V.Region = V.Loop = Watched


class World(dict):
    """Memory of one input. A word gets a value when it is looked at first: a pointer, a small number, a constant of
    the function or noise."""

    def __init__(self, rng, constants, image):
        super().__init__()
        self.rng, self.constants, self.image, self.before = rng, constants, image, {}

    def word(self, pointers=0.35):
        r = self.rng
        kind = r.random()
        if kind < pointers:
            return SHARED_AT + r.randrange(1, 60) * 8192 + 8 * r.randrange(8)
        if kind < 0.7:
            return r.randrange(40)
        if kind < 0.8 and self.constants:
            return r.choice(self.constants) + r.choice((-1, 0, 0, 1)) & MASK64
        if kind < 0.9:
            return int.from_bytes(bytes(r.randrange(32, 127) for _ in range(8)), "little")
        return r.getrandbits(64)

    def __missing__(self, at):
        if ARENA <= at < ARENA + ARENA_SIZE:
            base = at & -8
            for i, v in enumerate(self.word().to_bytes(8, "little")):
                if base + i not in self:
                    self.before[base + i] = v
                    super().__setitem__(base + i, v)
            return self[at]
        if IMAGE_AT <= at < IMAGE_AT + len(self.image.memory):
            return self.image.memory[at - IMAGE_AT]
        if SLOTS <= at < SLOTS_END:  # a stack slot that nothing was written to yet
            raise Undefined
        raise Outside

    def __setitem__(self, at, v):
        if IMAGE_AT <= at < IMAGE_AT + len(self.image.memory):
            raise Unsupported("a global variable is written")
        if not SLOTS <= at < SLOTS_END:
            self[at]  # remembers what was there
        super().__setitem__(at, v)


def whole(contract):
    """The part of a contract that describes a whole function."""
    return contract.get("function", {}) if contract["kind"] == "loop" else contract


def _arguments(contract, world):
    """Made-up arguments that respect the attributes of the signature."""
    r, out, taken, plain = world.rng, [], 0, []
    for a in whole(contract)["args"]:
        w = a["w"]
        if a["ptr"]:
            align = max(1, a.get("align", 1))
            step = align if align > 1 or r.random() < 0.4 else 8
            size = a.get("dereferenceable", 0)
            if a.get("noalias"):
                need = size // WINDOW + 1
                if taken + need > 16:
                    raise Unsupported("an argument larger than the memory of a run")
                v = ARENA + taken * WINDOW + (-(-r.randrange(64, 4096) // step) * step if size + 8192 < need * WINDOW else 0)
                taken += need
            elif plain and r.random() < 0.5:
                v = r.choice(plain) + r.randrange(0, 48) // align * align
            else:
                v = SHARED_AT + r.randrange(1, 60) * 8192 + r.randrange(512) // step * step
                plain.append(v)
            if not a["nonnull"] and not size and r.random() < 0.05:
                v = 0
        else:
            v = world.word(0.03) & verify.mask(w)
        if "range" in a:
            lo, hi = (int(x) for x in a["range"])
            span = hi - lo & verify.mask(w)
            if span and (v - lo & verify.mask(w)) >= span:
                v = lo + r.randrange(min(span, 1 << r.choice((3, 16, 64)))) & verify.mask(w)
        out.append(v)
    return out


def _harvest(contract):
    return sorted({int(n["v"]) for n in contract["body"]["nodes"] if n["op"] == "const" and n["w"] > 1 and int(n["v"]) > 2 and int(n["v"]) <= MASK64})


def places_of(contract, elf, code_at, code):
    """Offsets in the image of the globals a contract mentions: by name, or by contents for a constant without a symbol."""
    out, said = {}, None
    for x, g in enumerate(contract["globals"]):
        name = schema.global_name(contract, x)
        if g["name"] and g["name"] in elf.objects or g["name"] in elf.functions:
            out[name] = elf.objects.get(g["name"]) if g["name"] in elf.objects else elf.functions[g["name"]][0]
        elif g["bytes"]:
            data, found = bytes.fromhex(g["bytes"]), []
            for _, s in elf.sections.items():
                if s[2] & 2 and not s[2] & 1 and s[1] != 8:
                    at = elf.data.find(data, s[4], s[4] + s[5])
                    while at >= 0 and len(found) < 4096:
                        found.append(at - s[4] + s[3])
                        at = elf.data.find(data, at + 1, s[4] + s[5])
            if len(found) > 1:  # then the one this function talks about
                said = {i.ip_rel_memory_address for i in iced.Decoder(64, code, ip=code_at) if i.is_ip_rel_memory_operand} if said is None else said
                found = [f for f in found if any(f <= s < f + max(1, len(data)) for s in said)]
            if len(found) == 1:
                out[name] = found[0]
    return out


def callees_of(contract, children=None):
    """Every function whose call ends the contract, here or in a contract it uses."""
    out = {x["noreturn_callee"] for c in [contract, *(children or {}).values()] for x in c["exits"] if x.get("noreturn_callee")}
    return out | {e["callee"] for c in [contract, *(children or {}).values()] for e in c.get("function", {}).get("effects", ()) if e.get("noreturn") and e.get("callee")}


def _run_contract(contract, args, world, places, children):
    """(returned values or None for a panic, name of the panic, memory). What depends on an undefined value is None."""
    runs, undefined = [], any(n["op"] == "undef" for c in (contract, *(children or {}).values()) for n in c["body"]["nodes"])
    for Watched.undefined in (0, -1) if undefined else (0,):
        again = World(world.rng, world.constants, world.image)
        for p, v in world.before.items():
            again.before[p] = v
            dict.__setitem__(again, p, v)
        Watched.ended = []
        runs.append((V.run_concrete(contract, args, again, places, 3000, children), Watched.ended[:1], again))
        world.before = again.before
    (want, ended, memory), (other, _, second) = runs[0], runs[-1]
    if want is not None:
        want = [x if x == y else None for x, y in zip(want, other)]
    return want, ended, {p: v if v == second[p] else None for p, v in memory.items() if p in memory.before}, memory.before


def run_natively(contract, image, name, line, children=None, samples=48, seed=0, code=None, tries=1500, careful=False, seconds=8.0):
    """Compare the function and its contract on `samples` inputs, or as many as fit into the time.
    {"status": "agrees", "differs" or "no inputs", ...}. With `careful`, inputs that break `promises` are left out."""
    Watched.careful, until = careful, time.monotonic() + seconds
    elf, sig = image.elf, Signature.parse(line)
    at, original = elf.code(name)
    code = original if code is None else code
    ends = whole(contract)["args"]
    if [a["w"] for a in ends] != [p.width for p in sig.args]:
        raise Unsupported("the signature changed after the contract was taken")
    if any(p.width > 64 and p.pieces[0][0] == "stack" for p in sig.args):
        raise Unsupported("a wide argument on the stack")
    places = {k: IMAGE_AT + v for k, v in places_of(contract, elf, at, original).items()}
    for c in (children or {}).values():
        places.update({k: IMAGE_AT + v for k, v in places_of(c, elf, at, original).items()})
    for x in range(len(contract["body"]["opaque"])):
        places[x] = 0x7FFF00000000 + 0x1000000 * x
    stops = {n: elf.functions[n][0] for n in callees_of(contract, children) if n in elf.functions and n != name}
    machine, rng = Native(image, at, code, stops), random.Random(f"{seed}:{name}")
    constants, seen = _harvest(contract), collections.Counter()
    out = {"status": "agrees", "samples": 0, "panics": 0, "tries": 0}
    noise = [rng.randbytes(ARENA_SIZE) for _ in range(2)]
    stacks = [rng.randbytes(STACK_SIZE) for _ in range(2)]
    while out["samples"] < samples and out["tries"] < tries and (time.monotonic() < until or not out["samples"] and time.monotonic() < until + seconds):
        out["tries"] += 1
        world = World(rng, constants, image)
        args = _arguments(contract, world)
        try:
            want, ended, final, before = _run_contract(contract, args, world, places, children)
        except (Undefined, Outside, OverflowError):
            continue
        except RuntimeError as e:
            if str(e) != "iteration limit":
                raise
            continue
        except V.Unsupported as e:
            seen[str(e)] += 1
            if seen.total() > 100:
                raise Unsupported(f"the contract cannot be run: {seen.most_common(1)[0][0]}")
            continue
        for turn in range(2):  # everything the contract does not mention is different the second time
            arena, after = bytearray(noise[turn]), bytearray(noise[turn])
            for p, v in before.items():
                arena[p - ARENA] = v
                after[p - ARENA] = v if final[p] is None else final[p]
            registers = [rng.getrandbits(64) for _ in range(16)]
            above = bytearray(rng.randbytes(256))
            for p, v in zip(sig.args, args):
                v |= rng.getrandbits(64) << p.width if p.width % 64 and not p.extended else 0
                if p.extended and p.width < 32:
                    v = (v if p.extended == "zero" or not v >> p.width - 1 else v - (1 << p.width)) & 0xFFFFFFFF | rng.getrandbits(32) << 32
                for i, (kind, n) in enumerate(p.pieces):
                    part = v >> 64 * i & MASK64
                    if kind == "reg":
                        registers[n] = part
                    else:
                        above[n - 8:n] = part.to_bytes(8, "little")
            how, regs, memory, fault, top = machine.run(registers, rng.randbytes(512), (bytes(above), stacks[turn]), bytes(arena))
            problem = _compare(sig, want, ended, how, regs, registers, top, image)
            for p in [p for p, v in final.items() if v is None]:
                after[p - ARENA] = memory[p - ARENA]
            if problem is None and memory != after:
                i = next(i for i in range(ARENA_SIZE) if memory[i] != after[i])
                problem = f"memory at {ARENA + i:#x} is {memory[i]:#x}, the contract says {after[i]:#x}{'' if ARENA + i in before else ' (never touched)'}"
            if problem and problem.startswith("called "):
                raise Unsupported(f"{problem}, which is not in this file")
            if problem:
                shown = f" at {fault[0] - IMAGE_AT:#x}, address {fault[1]:#x}" if how <= -100 else ""
                out.update(status="differs", why=problem + shown, args=[hex(a) for a in args], want=None if want is None else [None if v is None else hex(v) for v in want],
                           got=[hex(r) for r in regs], turn=turn)
                return out
        out["samples"] += 1
        out["panics"] += want is None
    if not out["samples"]:
        out["status"] = "no inputs"
    return out


def _compare(sig, want, ended, how, regs, before, top, image):
    if how >= 0:
        name = image.names[how]
        if want is None and (not ended or not ended[0] or name in ended or set(ended) & set(image.elf.names.get(image.elf.functions.get(name, (0,))[0], ()))):
            return None
        return f"it panics in {name}, the contract does not" if want is not None and name in image.elf.functions else f"it panics in {name}, the contract in {ended[0]}" if ended else f"called {name}"
    if how <= -100:
        if want is None and ended in (["llvm.trap"], [""]) and how == -100 - signal.SIGILL:
            return None
        return f"signal {-100 - how}"
    if want is None:
        return "it returns, the contract panics"
    for i, (p, v) in enumerate(zip(sig.results, want)):
        got = sum(regs[n] << 64 * j for j, (_, n) in enumerate(p.pieces))
        w = 8 if p.extended else p.width
        if v is not None and got & verify.mask(w) != v:
            return f"result {i} is {got & verify.mask(w):#x}, the contract says {v:#x}"
    if any(regs[r] != before[r] for r in SAVED) or regs[4] != top + 8:
        return "a callee-saved register or rsp is changed"
    return None


# -- real code -------------------------------------------------------------------------------------

LIBRARIES = ("num-bigint", "http", "fdeflate", "crc32fast", "rust-snappy", "httparse", "semver", "qoi", "pulldown-cmark", "roxmltree", "yazi",
             "rust-base64", "adler2", "image-gif", "lzma-rs", "hound", "claxon")
OPTIONS = {"FUNCTION": 1, "ACYCLIC": 2000, "CALLS": 1}  # complete functions, loops or not, and calls between them
RELEASE = "x86_64-unknown-linux-gnu/release"


def _crates(name):
    return [p.split("/")[0] for p in census.RUNTIME.values()] if name == "workloads" else [name]


@functools.lru_cache(None)
def _rustc():
    return subprocess.run(["rustc", "-vV"], capture_output=True, check=True).stdout


def _stamp(name):
    """What a build depends on. A build with another stamp is out of date."""
    parts = [_rustc(), *(f.name.encode() + f.read_bytes() for f in census.plugin_sources()), (ROOT / "tools/pare_contract/workloads.rs").read_bytes(), repr(OPTIONS).encode()]
    for c in _crates(name):
        repo = census.checkout(c)
        if repo is None:
            raise FileNotFoundError(f"{c}: missing Train checkout")
        if c in census.CACHED:
            parts.append(str(repo).encode())
        else:
            # An invalid checkout must not silently inherit the enclosing worktree's revision.
            parts.append(subprocess.run(["git", "-C", repo, "--git-dir=.git", "rev-parse", "--verify", "HEAD"],
                                        capture_output=True, check=True).stdout)
    return hashlib.sha256(b"\0".join(parts)).hexdigest()


def ready(name):
    stamp = OUT / name / "stamp"
    try:
        return stamp.read_bytes() == _stamp(name).encode()
    except (FileNotFoundError, subprocess.CalledProcessError):
        return False


def not_ready(names):
    """What to say about builds that are missing or out of date, or "". An audit of nothing, or of old bytes, must not look like one that found no mistake."""
    missing = [n for n in names if n not in ("workloads", *LIBRARIES) or not ready(n)]
    return f"no build, or not one of these sources, for {', '.join(missing)}. Known: workloads, {', '.join(LIBRARIES)}. First: binary_check.py build" if missing else ""


def save(path, text):
    """All of it or nothing: `mutate` and people read these files later."""
    write_atomic(path, text.encode())


def build(name):
    """Compile one library crate, or "workloads" (a program that uses 12 of them), with the contract plugin. The sources
    are a `git archive` of the checkout, which is only read. LTO is off, so that the .rlib holds machine code."""
    w = OUT / name
    crates = _crates(name)
    dirty = {c: census.dirty(census.checkout(c)) for c in crates}
    if w.exists():
        shutil.rmtree(w)
    sources = {c: census.export(c, w / "src") for c in crates}
    flags, root = "-C codegen-units=1 --emit=llvm-ir", sources[crates[0]]
    if name == "workloads":
        root, flags = w / "bin", "-C target-cpu=x86-64-v3 --emit=llvm-ir"
        (root / "src").mkdir(parents=True)
        shutil.copy(ROOT / "tools/pare_contract/workloads.rs", root / "src/main.rs")
        (root / "Cargo.toml").write_text('[package]\nname = "workloads"\nversion = "0.1.0"\nedition = "2021"\n[dependencies]\n' + "".join(
            f'{k} = {{ path = "../src/{v}" }}\n' for k, v in census.RUNTIME.items()) + "[profile.release]\ndebug = 0\ncodegen-units = 1\nlto = false\n[workspace]\n")
    before = os.environ.get("CARGO_PROFILE_RELEASE_LTO")
    os.environ["CARGO_PROFILE_RELEASE_LTO"] = "off"
    try:
        r, wall, _ = census.cargo(root, w / "target", "extract", w / "contracts", jobs=2, options=OPTIONS, flags=flags)
    finally:  # what else this process builds is none of our business
        if before is None:
            del os.environ["CARGO_PROFILE_RELEASE_LTO"]
        else:
            os.environ["CARGO_PROFILE_RELEASE_LTO"] = before
    if r.returncode:
        raise RuntimeError(f"{name}: cargo failed\n{r.stderr[-2000:]}")
    now = {c: census.dirty(census.checkout(c)) for c in crates}
    if now != dirty:
        raise RuntimeError(f"{name}: a checkout changed: {now}")
    link(w)
    save(w / "stamp", _stamp(name))
    return wall, sorted(c for c, d in now.items() if d)


def link(w):
    """Turn every .rlib into an ELF file of its own, so that all its functions have an address and a symbol."""
    (w / "so").mkdir(exist_ok=True)
    libraries = sorted((w / "target" / RELEASE / "build").glob("*/*/out/*.rlib"))
    if not libraries:
        raise RuntimeError(f"{w.name}: cargo left no .rlib where they are expected, so there is no machine code to look at")
    for lib in libraries:
        r = subprocess.run(["cc", "-shared", "-nostdlib", "-o", w / "so" / (lib.stem + ".so"), "-Wl,--whole-archive", lib, "-Wl,--no-whole-archive", "-Wl,-z,notext",
                            "-Wl,--unresolved-symbols=ignore-all"], capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(f"{lib.name}: {r.stderr[-500:]}")


@dataclasses.dataclass
class Target:
    crate: str
    name: str  # of the function, mangled
    contract: dict
    children: dict
    image: Image
    line: str
    key: str  # same key: same contract and same bytes


def compile_text(name, source, level=3):
    """Compile one Rust file with the plugin. [Target] for its functions."""
    out = OUT / "text" / name
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    (out / "in.rs").write_text(source)
    env = {k: v for k, v in os.environ.items() if not k.startswith("PARE_")}
    env.update(PARE_CONTRACT_OUT=str(out / "contracts"), **{f"PARE_CONTRACT_{k}": str(v) for k, v in OPTIONS.items()})
    (out / "contracts").mkdir()
    r = subprocess.run(["rustc", "--edition=2021", "--crate-type=cdylib", "--cap-lints=allow", "-Cpanic=abort", "-Ccodegen-units=1", f"-Copt-level={level}", f"-Zllvm-plugins={census.plugin()}",
                        f"--emit=link={out / 'in.so'},llvm-ir={out / 'in.ll'}", out / "in.rs"], env=env, capture_output=True, text=True, stdin=subprocess.DEVNULL)
    if r.returncode:
        raise RuntimeError(r.stderr[-3000:])
    return _targets(name, out / "contracts", [out / "in.so"], [out / "in.ll"])[0]


def targets(name, kinds=("acyclic_function", "function", "loop")):
    """(the functions of one build that have a complete contract and an address, numbers about the rest)."""
    w = OUT / name
    return _targets(name, w / "contracts", [p for p in [w / "target" / RELEASE / "workloads", *sorted((w / "so").glob("*.so"))] if p.exists()],
                    sorted((w / "target" / RELEASE / "build").glob("*/*/out/*.ll")), kinds)


def _targets(name, directory, files, texts, kinds=("acyclic_function", "function", "loop")):
    counts, images, lines = collections.Counter(), [Image(Elf(p)) for p in files], read_signatures(texts)
    known, order = {}, {"acyclic_function": 0, "function": 1, "loop": 2}
    contracts = []
    for c in schema.load(directory, check=False).contracts:
        try:
            contracts.append(schema.validate(c))
        except schema.SchemaError as e:
            counts[f"refused by schema.py: {e}"] += 1
    for c in contracts:
        known.setdefault(c["metadata"]["module"], {})[c["metadata"]["region_id"]] = c
    out, done = [], set()
    for c in sorted((c for c in contracts if c["kind"] in kinds), key=lambda c: order[c["kind"]]):
        f = c["metadata"]["function"]
        if not schema.full(c) or c["kind"] == "loop" and not whole(c).get("complete"):
            continue
        if (c["metadata"]["module"], f) in done:  # a loop of a function that is described as a whole already
            continue
        done.add((c["metadata"]["module"], f))
        counts["contracts"] += 1
        image = next((i for i in images if f in i.elf.functions), None)
        if image is None:
            counts["not in the ELF file (inlined everywhere)"] += 1
            continue
        if f not in lines:
            counts["not in the final IR"] += 1
            continue
        children, todo = {}, [c]
        while todo:
            for e in todo.pop()["effects"]:
                if e["kind"] in schema.CALLS:
                    r = e["child" if e["kind"] == "loop_call" else "callee"]
                    child = known[c["metadata"]["module"]].get(r)
                    if child is not None and r not in children:
                        children[r] = child
                        todo.append(child)
        said = json.dumps([{k: v for k, v in x.items() if k != "metadata"} for x in (c, *children.values())], sort_keys=True)
        out.append(Target(name, f, c, children, image, lines[f], hashlib.sha256(said.encode() + image.elf.code(f)[1]).hexdigest()))
    return out, counts


# -- from the terms of the executor to the terms of the checker -------------------------------------

class Bridge:
    """Z3 terms, which x86sem.py makes, to `verify.Builder` terms, which the contract is lowered to. `check_forms` runs
    every instruction through it and compares the result with the processor."""

    def __init__(self, b):
        self.b, self.memo, self.names = b, {}, {}

    def bind(self, symbol, term):
        self.names[symbol.decl().name()] = term
        return symbol

    def fresh(self, name, term):
        """A Z3 symbol that stands for a term of the checker."""
        return self.bind(z.BitVec(f"{name}#{len(self.names)}", term.w), term)

    def term(self, e):
        stack = [e]
        while stack:
            x = stack[-1]
            if x.get_id() in self.memo:
                stack.pop()
                continue
            todo = [a for a in x.children() if a.get_id() not in self.memo]
            if todo:
                stack.extend(todo)
                continue
            self.memo[x.get_id()] = x, self._one(x, [self.memo[a.get_id()][1] for a in x.children()])  # keeps x alive, so that its id is not used again
        return self.memo[e.get_id()][1]

    def _one(self, x, a):
        b, kind = self.b, x.decl().kind()
        w = x.size() if z.is_bv(x) else 1
        if kind == z.Z3_OP_UNINTERPRETED and not a:
            name = x.decl().name()
            return self.names[name] if name in self.names else b.sym(name, w)
        if kind in (z.Z3_OP_BNUM, z.Z3_OP_TRUE, z.Z3_OP_FALSE):
            return b.const(w, x.as_long() if kind == z.Z3_OP_BNUM else kind == z.Z3_OP_TRUE)
        if kind in _NARY:
            return functools.reduce(lambda p, q: b.apply(_NARY[kind], w, [p, q]), a)
        if kind in _COMPARE:
            return b.apply(_COMPARE[kind], 1, a)
        if kind in (z.Z3_OP_BNOT, z.Z3_OP_NOT):
            return b.inv(a[0])
        if kind == z.Z3_OP_BNEG:
            return b.scale(a[0], -1)
        if kind == z.Z3_OP_CONCAT:
            return b.concat(*a)
        if kind == z.Z3_OP_EXTRACT:
            return b.ext(a[0], x.params()[1], w)
        if kind in (z.Z3_OP_ZERO_EXT, z.Z3_OP_SIGN_EXT):
            return (b.zext if kind == z.Z3_OP_ZERO_EXT else b.sext)(a[0], w)
        if kind == z.Z3_OP_ITE:
            return b.ite(*a)
        if kind == z.Z3_OP_DISTINCT and len(a) == 2:
            return b.inv(b.eq(*a))
        if kind == z.Z3_OP_IMPLIES:
            return b.implies(*a)
        raise Unsupported(f"no translation for {x.decl().name()}")


_NARY = {z.Z3_OP_BADD: "add", z.Z3_OP_BSUB: "sub", z.Z3_OP_BMUL: "mul", z.Z3_OP_BAND: "and", z.Z3_OP_BOR: "or", z.Z3_OP_BXOR: "xor", z.Z3_OP_AND: "and", z.Z3_OP_OR: "or",
         z.Z3_OP_XOR: "xor", z.Z3_OP_BSHL: "shl", z.Z3_OP_BLSHR: "lshr", z.Z3_OP_BASHR: "ashr", z.Z3_OP_BUDIV: "udiv", z.Z3_OP_BUREM: "urem", z.Z3_OP_BSDIV: "sdiv", z.Z3_OP_BSREM: "srem"}
_COMPARE = {z.Z3_OP_EQ: "eq", z.Z3_OP_IFF: "eq", z.Z3_OP_ULT: "ult", z.Z3_OP_ULEQ: "ule", z.Z3_OP_UGT: "ugt", z.Z3_OP_UGEQ: "uge", z.Z3_OP_SLT: "slt", z.Z3_OP_SLEQ: "sle",
            z.Z3_OP_SGT: "sgt", z.Z3_OP_SGEQ: "sge"}


class BridgeEvaluator:
    """In place of the evaluator of `model_check.py`: Python integers through the checker's terms."""

    def __init__(self, terms):
        self.b = verify.Builder()
        bridge = Bridge(self.b)
        self.terms = [bridge.term(t) for t in terms]

    def run(self, values):
        return verify.run_terms(self.terms, lambda t: int(values[t.val]), None)


def fixed(b, elf, a, n):
    """The value of n bytes at a known place of the file that never changes, or None."""
    c, atoms = b._parts(a)
    if atoms != {b.sym(IMAGE, 64): 1} or not elf.frozen(c, n):
        return None
    if elf.relocated(c, n):
        kind, what = elf.relocations.get(c, (None, None))
        if n % 8 or kind is None:
            raise Unsupported("part of a relocated address")
        if n > 8:
            return b.concat(fixed(b, elf, b.add(a, b.const(64, 8)), n - 8), fixed(b, elf, a, 8))
        return b.add(b.sym(IMAGE, 64), b.const(64, what)) if kind == "address" else b.sym(f"import {what}", 64)
    return b.const(8 * n, int.from_bytes(elf.read(c, n), "little"))


class Plain(verify.Memory):
    """A read of exactly what was written last gives the value back as it was. Byte by byte, a sum falls apart."""

    def read(self, guard, addr, n):
        for e in reversed(self.log):
            d = self.b.sub(addr, e[1])
            size = e[2].w // 8 if len(e) == 3 else e[2].val if e[2].op == "const" else None
            if d.op != "const" or size is None:
                if self.apart(addr, e[1]):
                    continue
                break
            if d.val >= size and d.val + n <= 1 << 64:
                continue
            if not d.val and n == size and len(e) == 3 and e[0].op == "const":
                return e[2]
            break
        return super().read(guard, addr, n)

    def apart(self, p, q):
        return False

    def _then(self, entry):
        return type(self)(self.b, self.name, super()._then(entry).log)


# -- all paths of the bytes --------------------------------------------------------------------------

@dataclasses.dataclass
class Heap:
    """What one path did so far. The stack frame is a memory of its own: addresses in it are distances from rsp on entry."""
    memory: verify.Memory
    stack: verify.Memory
    hyps: list  # conditions of the path
    reads: list  # (address, bytes) outside the frame and the constants
    writes: list
    duties: list  # (goal, what it is for): what the processor or the ABI demands on the way


class Env(X.Env):
    def __init__(self, run, heap):
        self.run, self.heap = run, heap

    def fork(self):
        h = self.heap
        return Env(self.run, Heap(h.memory, h.stack, list(h.hyps), list(h.reads), list(h.writes), list(h.duties)))

    def fresh(self, name, bits=None):
        self.run.unknowns += 1  # one counter for all paths
        label = f"{name}.{self.run.unknowns}"
        return z.Bool(label) if bits is None else z.BitVec(label, bits)

    def code_address(self, offset):
        return self.run.image_symbol + bv(offset)

    def load(self, st, addr, n, align, ip):
        a = self.run.bridge.term(addr)
        self._aligned(a, align)
        return self.run.bridge.fresh("load", self.read(a, n))

    def store(self, st, addr, n, value, align, ip):
        a = self.run.bridge.term(addr)
        self._aligned(a, align)
        self.write(a, self.run.bridge.term(value))

    def _aligned(self, a, align):
        if align > 1:
            b = self.run.b
            self.heap.duties.append((b.eq(b.ext(a, 0, align.bit_length() - 1), b.const(align.bit_length() - 1, 0)), "an aligned access"))

    def read(self, a, n):
        r, h = self.run, self.heap
        d = r.in_frame(a)
        if d is not None:
            return h.stack.read(r.one, d, n)
        fixed = r.constant(a, n, h.hyps)
        if fixed is not None:
            return fixed
        h.reads.append((a, n))
        return h.memory.read(r.one, a, n)

    def write(self, a, value):
        r, h = self.run, self.heap
        d = r.in_frame(a)
        if d is not None:
            if d.op != "const" or not verify.signed(d.val, 64) < 0 and not 8 <= d.val < 256:
                raise Unsupported("a write to the stack at a computed place" if d.op != "const" else "a write over the return address")
            h.stack = h.stack.write(r.one, d, value)
            return
        h.writes.append((a, value.w // 8))
        h.memory = h.memory.write(r.one, a, value)

    def bulk(self, dst, src, n, value=None):
        """memcpy, memmove and memset, in and between the two memories."""
        r, h, b = self.run, self.heap, self.run.b
        to, at = r.in_frame(dst), r.in_frame(src) if src is not None else None
        if src is not None:
            source, start = (h.stack, at) if at is not None else (h.memory, src)
            c, atoms = b._parts(src)
            if at is None and r.image not in atoms:
                h.reads.append((src, n))
            elif at is None and not (len(atoms) == 1 and n.op == "const" and r.elf.frozen(c, n.val)):
                raise Unsupported("a copy from a computed place among the constants")
            byte, what = (lambda d: source.byte(b.add(start, d))), f"copy {start.id} {source.key()}"
        else:
            byte, what = (lambda d: value), f"fill {value.id}"
        entry = r.one, to if to is not None else dst, n, byte, what
        if to is not None:
            if to.op != "const" or n.op != "const" or verify.signed(to.val, 64) + n.val > 0:
                raise Unsupported("a bulk write of unknown extent to the stack")
            h.stack = h.stack._then(entry)
        else:
            h.writes.append((dst, n))
            h.memory = h.memory._then(entry)


@dataclasses.dataclass
class End:
    how: str  # "return", "stop" (a function that does not come back) or "trap"
    names: list
    heap: Heap
    state: object


class Run:
    """Every path through the machine code of one function."""
    PATHS, STEPS = 192, 12000

    def __init__(self, b, elf, at, code, tables=(), untold=()):
        """`tables`: places and contents of the constant tables the contract knows, as (address, bytes). `untold`: places and
        sizes of the globals whose contents it does not give."""
        self.b, self.elf, self.at, self.code, self.tables, self.untold = b, elf, at, code, tables, untold
        self.bridge, self.one, self.unknowns = Bridge(b), b.const(1, 1), 0
        self.image, self.top = b.sym(IMAGE, 64), b.sym(STACK, 64)
        self.image_symbol = self.bridge.bind(z.BitVec(IMAGE, 64), self.image)
        self.stats, self.ends, self.visited, self.steps = verify.Stats(), [], set(), 0

    def in_frame(self, a):
        """Distance from rsp on entry, for an address computed from rsp, else None."""
        _, atoms = self.b._parts(a)
        if self.top in atoms:
            if atoms[self.top] != 1 or self.image in atoms:
                raise Unsupported("arithmetic on a stack address")
            return self.b.sub(a, self.top)
        if any(t is self.top for x in atoms for t in verify._closure([x])):
            raise Unsupported("an address that is on the stack or not")
        return None

    def constant(self, a, n, hyps):
        """The value read from a place that never changes, or None."""
        b, (c, atoms) = self.b, self.b._parts(a)
        if self.image not in atoms:
            if any(t is self.image for x in atoms for t in verify._closure([x])):
                raise Unsupported("one of several constants, depending on the input")
            return None
        atoms.pop(self.image)
        if not atoms:
            return fixed(b, self.elf, a, n)  # None for a global variable
        offset = b.sub(a, self.image)
        for start, size in self.untold:  # the contract reads it as memory, so that is what it is here as well
            if verify.prove(b, hyps, b.ult(b.sub(offset, b.const(64, start)), b.const(64, size - n + 1)), self.stats, 0):
                return None
        for start, data in self.tables:  # a table of the contract, whatever displacement the compiler folded into it
            d = b.sub(offset, b.const(64, start))
            if verify.prove(b, hyps, b.ult(d, b.const(64, len(data))), self.stats, 0) and self.elf.frozen(start, len(data)) and not self.elf.relocated(start, len(data)):
                return b.lut(data, n, self._narrow(d, hyps))
        if len(atoms) != 1 or not self.elf.frozen(c, n):
            raise Unsupported("a table with a computed index")
        (x, k), = atoms.items()
        for m in range(1, 13):
            count = 1 << m
            while count and (k >= 1 << 32 or not self.elf.frozen(c, k * (count - 1) + n) or self.elf.relocated(c, k * (count - 1) + n)):
                count -= 1  # the constants end here
            if count and verify.prove(b, hyps, b.ult(x, b.const(64, count)), self.stats, 0):
                return b.lut(self.elf.read(c, k * (count - 1) + n), n, b.scale(b.zext(b.ext(x, 0, m), 64), k))
        raise Unsupported("a table whose index has no bound that fits")

    def _narrow(self, d, hyps):
        """The same offset with an index of few bits, which the solvers need to see."""
        b, (c, atoms) = self.b, self.b._parts(d)
        if len(atoms) == 1:
            (x, k), = atoms.items()
            if x.op != "zext" or x.args[0].w > 12:
                m = next((m for m in (4, 8, 12) if verify.prove(b, hyps, b.ult(x, b.const(64, 1 << m)), self.stats, 2)), None)
                if m:
                    return b.add(b.const(64, c), b.scale(b.zext(b.ext(x, 0, m), 64), k))
        return d

    def possible(self, hyps):
        """False only if both solvers say that no input gets here."""
        b = self.b
        hyps = verify._literals(b, hyps)[0]
        if any(h.op == "const" and not h.val for h in hyps):
            return False
        if any(all(b.sample(j, [h])[0] for h in hyps) for j in range(verify.SAMPLES)):
            return True
        return verify._ask(b, hyps, b.const(1, 0), self.stats, 3000) != "unsat"

    def explore(self, registers, hyps, stack, stops, alone):
        """`registers`: terms for the 16 registers on entry. `stops`: names of functions that end the path."""
        b = self.b
        gpr = [self.bridge.bind(z.BitVec(n, 64), t) for n, t in zip(X.GPR_NAMES, registers)]
        st = State(gpr, [z.BitVec(f"ymm{i} on entry", 256) for i in range(16)], {f: z.Bool(f"{f} on entry") for f in X.FLAGS},
                   Env(self, Heap(Space(b, alone=alone, elf=self.elf), stack, list(hyps), [], [], [])))
        todo = [(self.at, st)]
        while todo:
            ip, st = todo.pop()
            entered = self.at if self.steps == 0 else None
            while ip is not None:
                self.steps += 1
                if self.steps > self.STEPS or len(self.ends) + len(todo) > self.PATHS:
                    raise Unsupported("too many paths")
                if ip != entered and (ip in self.elf.names or not self.at <= ip < self.at + len(self.code)) and self.elf.target(ip):
                    ip = entered = self._call(st, self.elf.target(ip), stops, None, ip)  # a jump to another function
                    continue
                entered = None
                ins = self.decode(ip)
                self.visited.add(ip)
                ip, more = self._one(st, ins, stops)
                todo += more

    def decode(self, ip):
        here = self.at <= ip < self.at + len(self.code)
        return iced.Decoder(64, self.code[ip - self.at:ip - self.at + 15] if here else self.elf.read(ip, 15) or b"", ip=ip).decode()

    def _end(self, st, how, names=()):
        self.ends.append(End(how, list(names), st.env.heap, st))

    def _one(self, st, ins, stops):
        """One instruction: (next address or None, other paths)."""
        m, b = ins.mnemonic, self.b
        if m in (_M.UD2, _M.INT3) or ins.is_invalid:
            self._end(st, "trap")
            return None, []
        if m in (_M.CALL, _M.JMP) and ins.op0_kind != _OK.NEAR_BRANCH64 or m == _M.CALL:
            if not (ins.op0_kind == _OK.NEAR_BRANCH64 or ins.op0_kind == _OK.REGISTER and iced.RegisterExt.is_gpr64(ins.op0_register) or
                    ins.op0_kind == _OK.MEMORY and ins.memory_size == iced.MemorySize.QWORD_OFFSET and ins.segment_prefix == iced.Register.NONE and ins.memory_base != iced.Register.EIP):
                raise Unsupported("a far call or jump, or one with an unusual operand")  # one bit away from the usual one
            to = None
            if ins.op0_kind == _OK.NEAR_BRANCH64:
                to = ins.near_branch_target
                names = self.elf.target(to)
            else:
                if ins.is_ip_rel_memory_operand:
                    names = self.elf.slot(ins.ip_rel_memory_address)
                else:
                    if ins.op0_kind == _OK.MEMORY:
                        t = self.bridge.term(st.env.load(st, X.effective_address(st, ins), 8, 1, ins.ip))
                    else:
                        t = self.bridge.term(st.reg(ins.op0_register))
                    names = self._pointer(t)
                    if names is None:
                        if m == _M.CALL:
                            raise Unsupported("an indirect call")
                        return self._switch(st, t)
            return self._call(st, names, stops, ins.next_ip if m == _M.CALL else None, to), []
        got = X.execute(st, ins)
        if got[0][1] == "ret":
            d = self.in_frame(self.bridge.term(st.gpr[4]))
            back = b.sub(st.env.heap.stack.read(self.one, d, 8), self.image) if d is not None and d.op == "const" and d.val else None
            if back is None or back.op != "const":
                self._end(st, "return")
                return None, []
            st.gpr[4] = st.gpr[4] + bv(8)  # the end of a function that was called from here
            return back.val, []
        if len(got) == 1:
            return got[0][1], []
        ways = []
        for cond, to in got:
            c = self.bridge.term(cond)
            c = b.rebuild(c, verify._literals(b, st.env.heap.hyps)[1], {})
            if c.op == "const":
                if c.val:
                    return to, []
                continue
            ways.append((to, c))
        ways = [(to, c) for to, c in ways if self.possible(st.env.heap.hyps + [c])]
        return self._fork(st, ways)

    def _fork(self, st, ways):
        if not ways:
            return None, []  # no input gets here
        others = []
        for to, c in ways[1:]:
            other = st.fork()
            other.env.heap.hyps.append(c)
            others.append((to, other))
        st.env.heap.hyps.append(ways[0][1])
        return ways[0][0], others

    def _pointer(self, t):
        """The function a term points to, or None."""
        if t.op == "sym" and str(t.val).startswith("import "):
            return [t.val[7:]]
        c, atoms = self.b._parts(t)
        return self.elf.target(c) if atoms == {self.image: 1} and c in self.elf.names else None

    def _switch(self, st, t):
        """A jump table: one path per target."""
        b, hyps = self.b, st.env.heap.hyps
        luts = [x for x in verify._closure([t]) if x.op == "lut"]
        found = verify._entries(luts[0]) if len(luts) == 1 else None
        if found is None:
            raise Unsupported("an indirect jump")
        y, where = found[0], {}
        known = verify._literals(b, hyps)[1]
        for v in range(1 << y.w):
            to = b.sub(b.rebuild(t, {y.id: b.const(y.w, v)}, {}), self.image)
            case = b.eq(y, b.const(y.w, v))
            if any(h.op == "const" and not h.val for h in verify._literals(b, [b.rebuild(h, {y.id: b.const(y.w, v)}, {}) for h in hyps])[0]) or known.get(case.id) is b.const(1, 0):
                continue
            where.setdefault(to.val if to.op == "const" else None, []).append(case)
        ways = [(to, b.any(cases)) for to, cases in where.items()]
        ways = [(to, c) for to, c in ways if self.possible(hyps + [c])]
        if any(to is None for to, _ in ways):
            raise Unsupported("an indirect jump")
        return self._fork(st, ways)

    def _call(self, st, names, stops, back, to):
        """A call, or with `back` None a jump in tail position. Returns where the path goes on: a function of the same
        file is executed like the rest."""
        b, h = self.b, st.env.heap
        if set(names) & stops:
            self._end(st, "stop", names)
            return None
        known = [n for n in names if n in LIBC]
        d = self.in_frame(self.bridge.term(st.gpr[4]))
        if d is None or d.op != "const":
            raise Unsupported("rsp is not known")
        h.duties.append((b.const(1, d.val % 16 == (8 if back is not None else 0)), "the stack alignment at a call"))  # rsp is 8 modulo 16 on entry
        if not known:
            entry = next((self.elf.functions[n][0] for n in names if n in self.elf.functions), None)
            if entry is None:
                raise Unsupported(f"a call of {names[0] if names else 'an unknown function'}")
            if back is not None:
                st.gpr[4] = st.gpr[4] - bv(8)
                h.stack = h.stack.write(self.one, b.sub(d, b.const(64, 8)), b.add(self.image, b.const(64, back)))
            return entry
        di, si, dx = (self.bridge.term(st.gpr[i]) for i in (7, 6, 2))
        name, result = known[0], None
        if name in ("memcpy", "memmove"):
            if name == "memcpy" and (self.in_frame(di) is None) == (self.in_frame(si) is None) and not h.memory.apart(di, si):
                h.duties.append((b.any([b.eq(di, si), b.and_(b.ule(dx, b.sub(di, si)), b.ule(dx, b.sub(si, di)))]), "memcpy without overlap"))
            st.env.bulk(di, si, dx)
            result = di
        elif name == "memset":
            st.env.bulk(di, None, dx, b.ext(si, 0, 8))
            result = di
        elif name in ("memcmp", "bcmp"):
            if any(self.in_frame(p) is not None for p in (di, si)) or any(self.image in b._parts(p)[1] for p in (di, si)):
                raise Unsupported(f"{name} of the stack or a constant")
            self.unknowns += 1
            result, facts = h.memory.compare(f"machine {self.unknowns}", 32, self.one, di, si, dx, name == "memcmp")
            h.hyps += facts
            h.reads += [(di, dx), (si, dx)]
            result = b.concat(b.sym(f"upper half {self.unknowns}", 32), result)
        else:
            raise Unsupported(f"a call of {name}")
        for r in (0, 1, 2, 6, 7, 8, 9, 10, 11):
            st.gpr[r] = st.env.fresh("after a call", 64)
        st.gpr[0] = self.bridge.fresh("result", result)
        st.vec = [st.env.fresh("after a call", 256) for _ in range(16)]
        st.flags = {f: st.env.fresh("after a call") for f in X.FLAGS}
        if back is None:
            self._end(st, "return")
        return back


# -- the proof -----------------------------------------------------------------------------------------

def beyond_shared(run):
    """What the shared x86sem.py cannot execute among the instructions a run visited."""
    missing = set()
    for ip in sorted(run.visited):
        ins = run.decode(ip)
        name = X.MNEMONIC.get(ins.mnemonic, "?")
        if ins.mnemonic == _M.CALL:
            missing.add("CALL")
        elif ins.mnemonic in (_M.UD2, _M.INT3):
            missing.add(name)
        elif ins.mnemonic == _M.JMP and ins.op0_kind != _OK.NEAR_BRANCH64:
            missing.add("JMP through a register")
        else:
            env = _MC.RecordingEnv()
            try:
                PLAIN.execute(PLAIN.State.symbolic("", env), ins)
            except Exception as e:  # noqa: BLE001  (its Reject, of whatever module copy)
                missing.add("an operand relative to rsp" if "stack-relative" in str(e) else f"{name} (this form)" if ins.mnemonic in SHARED else name)
    return missing


PLAIN = private("pare_x86_core.x86sem")
_MC = private("pare_x86_core.model_check")


class Space(Plain):
    """Memory in which some things are known to be apart, so that no solver has to find out. A local variable is an object
    of its own: nothing else can point into it, because its address is never stored (that is checked) nor given away. And
    what is reached through a `noalias` argument is reached in no other way, if anybody writes to it."""

    def __init__(self, b, name="M", log=(), alone=(), slots=None, outer=None, elf=None):
        super().__init__(b, name, log)
        self.alone, self.slots, self.outer, self.elf = alone, slots or {}, outer, elf

    def _with(self, **change):
        return Space(**{**dict(b=self.b, name=self.name, log=self.log, alone=self.alone, slots=self.slots, outer=self.outer, elf=self.elf), **change})

    def under(self, outer):
        """The same memory. From now on writes happen only if `outer` holds."""
        return self._with(outer=outer)

    def local(self, *terms):
        """The local variables whose addresses these terms contain."""
        return {t for t in verify._closure([t for t in terms if t is not None]) if t in self.slots}

    def _split(self, addr):
        atoms = self.b._parts(addr)[1]
        found = self.local(addr)
        if not found:
            return None, addr
        slot, *more = found
        if more or atoms.get(slot) != 1 or self.local(*(x for x in atoms if x is not slot)):
            raise Unsupported("a pointer to one of several local variables")
        return slot, self.b.sub(addr, slot)

    def _put(self, guard, addr, *rest):
        guard = guard if self.outer is None else self.b.and_(guard, self.outer)
        slot, at = self._split(addr)
        if self.local(guard, *(x for x in rest if isinstance(x, verify.Term) and slot is None)):
            raise Unsupported("the address of a local variable is given away")
        if slot is None:
            return self._with(log=super()._then((guard, at, *rest)).log)
        inner = self.slots[slot]
        return self._with(slots={**self.slots, slot: inner._with(log=verify.Memory._then(inner, (guard, at, *rest)).log)})

    def _then(self, entry):
        return self._put(*entry)

    def byte(self, addr):
        slot, at = self._split(addr)
        if slot is not None:
            return self.slots[slot].byte(at)
        known = fixed(self.b, self.elf, addr, 1) if self.elf else None
        return known if known is not None else verify.Memory(self.b, self.name, [e for e in self.log if not self.apart(addr, e[1])]).byte(addr)

    def read(self, guard, addr, n):
        slot, at = self._split(addr)
        if slot is not None:
            return self.slots[slot].read(guard, at, n)
        known = fixed(self.b, self.elf, addr, n) if self.elf else None
        return known if known is not None else super().read(guard, addr, n)

    def apart(self, p, q):
        x, y = self.b._parts(p)[1], self.b._parts(q)[1]
        return any((a in x) != (a in y) for a in self.alone)

    def compare(self, tag, w, guard, p, q, n, ordered):
        if self.local(p, q):
            raise Unsupported("a comparison with a local variable")
        return super().compare(tag, w, guard, p, q, n, ordered)

    def find(self, guard, p, c, n):
        if self.local(p):
            raise Unsupported("a search in a local variable")
        return super().find(guard, p, c, n)


class Whole(verify.Region):
    """A contract together with those of the functions it calls, as long as none of them has a loop."""

    def __init__(self, contract, b, children, elf, places, tag=""):
        super().__init__(contract, b, tag)
        self.children, self.elf, self.where, self.inner = children, elf, places, []
        for i, n in enumerate(self.nodes):
            name = schema.global_name(contract, n["x"]) if n["op"] == "global" else None
            if name in places:
                self.base[i] = b.add(b.sym(IMAGE, 64), b.const(64, places[name]))

    def step(self, phis, k, memory):
        self.inner = []
        mine = [self.b.sym(f"{self.tag}opaque{o['opaque']}", 64) for o in self.c["objects"] if o["kind"] == "alloca" and "opaque" in o]
        memory = memory._with(slots={**memory.slots, **{t: Space(self.b, f"local_{t.id}") for t in mine}})
        s = super().step(phis, k, memory)
        s.reads, s.writes = ([x for x in xs if x[1] is None or not memory.local(x[1])] for xs in (s.reads, s.writes))
        s.reads, s.writes = ([x for x in xs if x[1] is not None] for xs in (s.reads, s.writes))  # those of a call come from the callee
        self.ends = []  # (condition, name) for every way to panic
        called = {e["inst"] for e in self.c["effects"] if e["kind"] == "fn_call"}
        for x, t in zip(self.c["exits"], s.exits):
            if x["target_kind"] == "noreturn_panic" and x.get("in_call") not in called:
                self.ends.append((t, x["noreturn_callee"]))
        self.sizes = [(g, a, _size(self.b, self.c["effects"][i], n)) for g, a, n, i in s.writes], [(g, a, self.b.const(64, n) if isinstance(n, int) else n) for g, a, n, _ in s.reads]
        self.facts, self.promises = self.entry_hypotheses() + s.facts, promises(self, s)
        for guard, r in self.inner:
            both = lambda xs: [(self.b.and_(guard, x[0]), *x[1:]) for x in xs]  # noqa: E731
            self.ends += both(r.ends)
            self.sizes = tuple(a + both(c) for a, c in zip(self.sizes, r.sizes))
            self.facts += [self.b.implies(guard, f) for f in r.facts]
            self.promises += [self.b.implies(guard, f) for f in r.promises]
        return s

    def _call(self, i, e, guard, args, calls, k, memory):
        b, child = self.b, self.children.get(e.get("callee"))
        if e["kind"] != "fn_call" or child is None or child["kind"] != "acyclic_function" or not schema.full(child) or len(self.tag) > 60:
            raise Unsupported("the contract calls a function with a loop, or one without a contract")
        r = Whole(child, b, self.children, self.elf, self.where, f"{self.tag}{i}.")
        r.args = {j: t for j, (a, t) in enumerate(zip(child["args"], args)) if a["w"]}
        s = r.step([], None, memory.under(guard if memory.outer is None else b.and_(memory.outer, guard)))
        back, values = verify._returns(r, s)
        for n, t in zip(schema.results(e), [back] * len(e["selectors"]) + values):
            calls[self.nodes[n]["op"], self.nodes[n]["x"]] = t
        self.inner.append((guard, r))
        return s.memory.under(memory.outer)


def _hypotheses(contract, region, sig, terms):
    """What the source program and the caller guarantee. The first group is listed in the contract."""
    b = region.b
    out = region.facts + [b.inv(t) for t, name in region.ends if not name]  # an `unreachable` instruction is not reached
    for a, t in zip(contract["args"], terms):
        if a["ptr"]:
            low = max(1, a.get("align", 1)).bit_length() - 1
            if low:
                out.append(b.eq(b.ext(t, 0, low), b.const(low, 0)))
            if a.get("dereferenceable"):
                out.append(b.ule(t, b.const(64, -a["dereferenceable"])))
    out.append(b.eq(b.ext(b.sym(STACK, 64), 0, 4), b.const(4, 8)))
    out.append(b.eq(b.ext(b.sym(IMAGE, 64), 0, 12), b.const(12, 0)))
    return out


def _apart(contract, region, terms):
    """`noalias` once more, as facts about addresses, for questions that `Space` cannot settle by itself."""
    b, out = region.b, []
    sizes = [(*x, True) for x in region.sizes[0]] + [(*x, False) for x in region.sizes[1]]
    for t, a in zip(terms, contract["args"]):
        if t is None or not a.get("noalias"):
            continue
        based = [t in b._parts(x[1])[1] for x in sizes]
        for i, (g, p, n, w) in enumerate(sizes):
            for j, (h, q, m, v) in enumerate(sizes):
                if based[i] and not based[j] and (w or v) and len(out) < 400:
                    out.append(b.implies(b.and_(g, h), b.any([b.eq(n, b.const(64, 0)), b.eq(m, b.const(64, 0)), b.and_(b.ule(n, b.sub(q, p)), b.ule(m, b.sub(p, q)))])))
    return out


def _size(b, effect, n):
    return b.const(64, n.w // 8) if effect["kind"] == "store" else n


def _covered(b, a, n, wide, ranges):
    """Goal: every byte of [a, a + n) lies in one of the ranges (guard, start, size)."""
    if isinstance(n, int):
        spots = [b.add(a, b.const(64, i)) for i in range(n)]
        return b.all(b.any(b.and_(g, b.ult(b.sub(x, p), m)) for g, p, m in ranges) for x in spots)
    return b.implies(b.ult(wide, n), b.any(b.and_(g, b.ult(b.sub(b.add(a, wide), p), m)) for g, p, m in ranges))


def _fits(b, a, n, ranges):
    """Is one range enough, by its shape alone?"""
    for g, p, m in ranges:
        if g.op == "const" and g.val:
            d = b.sub(a, p)
            if d is b.const(64, 0) and m is n or isinstance(n, int) and d.op == m.op == "const" and d.val + n <= m.val:
                return True
    return False


@dataclasses.dataclass
class Proof:
    status: str  # proved, refuted (the solver has a counterexample), open (it gave no answer) or unsupported
    why: str = ""
    paths: int = 0
    instructions: int = 0
    queries: int = 0  # answered by both solvers
    rewritten: int = 0  # settled by the rewriting of verify.Builder alone
    beyond: tuple = ()  # what the shared x86sem.py lacks for this function
    model: str = ""


def prove(contract, elf, name, line, children=None, code=None, careful=False):
    """Does the machine code do what the contract says, for every input? With `careful`, given `promises` as well."""
    b, sig = verify.Builder(), Signature.parse(line)
    at, original = elf.code(name)
    code = original if code is None else code
    if contract["kind"] != "acyclic_function" or not schema.full(contract):
        raise Unsupported("not a complete contract of a function without loops")
    if any(x.get("effects_on_the_way") for c in (contract, *(children or {}).values()) for x in c["exits"]):
        raise Unsupported("a panic path does more than panic")
    if [a["w"] for a in contract["args"]] != [p.width for p in sig.args]:
        raise Unsupported("the signature changed after the contract was taken")
    if any(schema.has_float(c) for c in (contract, *(children or {}).values())):
        raise Unsupported("floating point")
    if any(_frozen_undefined(c) for c in (contract, *(children or {}).values())):
        raise Unsupported("an undefined value is frozen")
    places = {}
    for c in (contract, *(children or {}).values()):
        places.update(places_of(c, elf, at, original))
    region = Whole(contract, b, children or {}, elf, places)
    terms = [b.sym(f"arg{i}", a["w"]) if a["w"] else None for i, a in enumerate(contract["args"])]
    region.args = {i: t for i, t in enumerate(terms) if t is not None}
    alone = tuple(t for t, a in zip(terms, contract["args"]) if a["ptr"] and a.get("noalias"))
    step = region.step([], None, Space(b, alone=alone, elf=elf))
    hyps = _hypotheses(contract, region, sig, terms) + (region.promises if careful else [])
    if not verify.satisfiable(b, hyps):
        raise Unsupported("the hypotheses of the contract contradict each other")
    # the state on entry
    registers = [b.sym(f"{n} on entry", 64) for n in X.GPR_NAMES]
    registers[4] = b.sym(STACK, 64)
    stack = Plain(b, "S")
    for i, (p, t) in enumerate(zip(sig.args, terms)):
        for k, (kind, n) in enumerate(p.pieces):
            part = b.ext(t, 64 * k, min(64, p.width - 64 * k))
            if part.w < 32 and p.extended:
                part = (b.zext if p.extended == "zero" else b.sext)(part, 32)
            if part.w < 64:
                part = b.concat(b.sym(f"garbage above argument {i}", 64 - part.w), part)
            if kind == "reg":
                registers[n] = part
            else:
                stack = stack.write(b.const(1, 1), b.const(64, n), part)
    stack = stack.write(b.const(1, 1), b.const(64, 0), b.sym("return address", 64))
    known = [(places[schema.global_name(c, x)], g) for c in (contract, *(children or {}).values()) for x, g in enumerate(c["globals"]) if schema.global_name(c, x) in places]
    tables, untold = [(p, bytes.fromhex(g["bytes"])) for p, g in known if g["bytes"]], [(p, g["size"]) for p, g in known if not g["bytes"] and g["size"]]
    run, stops = Run(b, elf, at, code, tables, untold), callees_of(contract, children)
    try:
        run.explore(registers, hyps, stack, stops, alone)
    except X.Reject as e:
        raise Unsupported(str(e)) from None
    out = Proof("proved", paths=len(run.ends), instructions=len(run.visited), beyond=tuple(sorted(beyond_shared(run))))
    stats = verify.Stats()
    for number, end in enumerate(run.ends):
        for more, goal, what in _goals(contract, region, step, sig, terms, registers, run, end):
            *given, goal = _narrow_tables(b, end.heap.hyps + more + [goal])
            if goal.op == "const" and goal.val:
                stats.rewritten += 1
            elif not verify.prove(b, given, goal, stats):
                asserts = [h for h in given if h.op != "const" or not h.val] + [b.inv(goal)]
                try:
                    answer = solvers._run_bitwuzla(verify.smtlib(asserts, True), 20000) if goal.op != "const" or asserts[:-1] else "sat"
                except verify.Unsupported:
                    answer = "unknown"
                if any(t.op == "sym" and str(t.val).startswith(("global:", "table")) for t in verify._closure([goal])):
                    raise Unsupported("a constant without a symbol whose contents the contract does not give")
                out.status, out.why = "refuted" if answer == "sat" else "open", f"path {number} ({end.how}): {what}"
                if answer != "sat":  # "unsat" here: only one of the two solvers could prove it in time
                    out.why += f", Bitwuzla alone says {answer}"
                break
        if out.status != "proved":
            break
    if not run.ends:
        out.status, out.why = "open", "no path reaches an end"
    out.queries, out.rewritten = stats.queries + run.stats.queries, stats.rewritten + run.stats.rewritten
    return out


def _frozen_undefined(contract):
    """`freeze` picks one value that every use agrees on, so `_any_will_do` would be wrong after it."""
    loose = set()
    for i, n in enumerate(contract["body"]["nodes"]):
        if n["op"] == "undef" or loose & set(n.get("a", ())):
            if n["op"] == "freeze":
                return True
            loose.add(i)
    return False


def _any_will_do(b, t, g):
    """The term t of the contract with a choice for its undefined bits: those that the machine code has there, taken from
    g. Every use of an undefined value may see other bits, so any choice is allowed. Only where such bits are moved and not
    computed with; elsewhere they stay unknown, and the proof fails."""
    if not any(str(x.val).startswith("undef") for x in verify._closure([t]) if x.op == "sym"):
        return t
    if t.op == "sym":
        return g if str(t.val).startswith("undef") else t
    if t.op == "ite":
        return b.ite(t.args[0], _any_will_do(b, t.args[1], g), _any_will_do(b, t.args[2], g))
    if t.op == "concat":
        out, at = [], t.w
        for x in t.args:
            at -= x.w
            out.append(_any_will_do(b, x, b.ext(g, at, x.w)))
        return b.concat(*out)
    if t.op == "ext":
        x, lo = t.args[0], t.val
        return b.ext(_any_will_do(b, x, b.apply("shl", x.w, [b.zext(g, x.w), b.const(x.w, lo)])), lo, t.w)
    if t.op == "zext":
        return b.zext(_any_will_do(b, t.args[0], b.ext(g, 0, t.args[0].w)), t.w)
    if t.op == "or":
        return b.or_(*(_any_will_do(b, x, g) for x in t.args))
    if t.op == "lin" and all(k & k - 1 == 0 for k in t.val[1]):
        out = b.const(t.w, t.val[0])
        for x, k in zip(t.args, t.val[1]):
            out = b.add(out, b.scale(_any_will_do(b, x, b.apply("lshr", t.w, [g, b.const(t.w, k.bit_length() - 1)])), k))
        return out
    return t


def _narrow_tables(b, ts):
    """The same terms, with every table index cut down to the bits that the table needs. verify.py asks the solvers only
    about such tables. A lookup outside the table is 0 by definition (`verify.table_value`), so nothing is lost."""
    known = {}
    for t in sorted((t for t in verify._closure(ts) if t.op == "lut" and verify._entries(t) is None), key=lambda t: t.id):  # inner ones first
        digest, data = t.val
        at, bits = b.rebuild(t.args[0], known, {}), len(data).bit_length()
        if bits <= 12:
            known[t.id] = b.ite(b.ult(at, b.const(at.w, 1 << bits)), b.lut(data, t.w // 8, b.zext(b.ext(at, 0, bits), at.w)), b.const(t.w, 0))
    return [b.rebuild(t, known, {}) for t in ts] if known else ts


def _goals(contract, region, step, sig, terms, registers, run, end):
    """(extra hypotheses, goal, what it says) for one path of the machine code."""
    b, h, one = region.b, end.heap, region.b.const(1, 1)
    for goal, what in h.duties:
        yield [], goal, what
    if end.how == "trap":  # only right where the source has undefined behaviour or a trap
        yield [], b.any(t for t, name in region.ends if name == "llvm.trap"), "a trap"
        return
    if end.how == "stop":
        yield [], b.any(t for t, name in region.ends if name in end.names), f"it ends in {end.names[0]}"
    else:
        returns, values = verify._returns(region, step)
        if step.memory.local(*values):
            raise Unsupported("the address of a local variable is given away")
        yield [], returns, "it returns"
        if len(values) != len(sig.results) or any(v.w != p.width for v, p in zip(values, sig.results)):
            raise Unsupported("the results changed after the contract was taken")
        for i, (p, v) in enumerate(zip(sig.results, values)):
            got = b.concat(*(run.bridge.term(end.state.gpr[n]) for _, n in reversed(p.pieces)))
            w = 8 if p.extended else p.width
            got = b.ext(got, 0, w)
            yield [], b.eq(got, _any_will_do(b, b.zext(v, w), got)), f"result {i}"
        for r in SAVED:
            yield [], b.eq(run.bridge.term(end.state.gpr[r]), registers[r]), f"{X.GPR_NAMES[r]} is restored"
        yield [], b.eq(run.bridge.term(end.state.gpr[4]), registers[4]), "rsp points to the return address"
        yield [], b.eq(h.stack.read(one, b.const(64, 0), 8), b.sym("return address", 64)), "the return address"
    lent = [(one, t, b.const(64, a["dereferenceable"])) for a, t in zip(contract["args"], terms) if a["ptr"] and a.get("dereferenceable")]
    known = verify._literals(b, h.hyps)[1]
    wrote, read = ([(b.rebuild(g, known, {}), a, n) for g, a, n in xs] for xs in region.sizes)
    yield from _memory_goals(b, step.memory, h.memory, lambda: _apart(contract, region, terms))
    wide = b.sym("any distance", 64)
    for kind, mine, theirs in (("write", h.writes, wrote), ("read", h.reads, read + wrote + lent)):
        for a, n in dict.fromkeys(mine):
            if not _fits(b, a, n, theirs):
                yield [], _covered(b, a, n, wide, theirs), f"a {kind} the contract does not list"


def _memory_goals(b, want, got, apart):
    """Both memories hold the same bytes. Bytes that neither side writes are the same anyway, so it is enough to look at
    every byte that is written, if they can be counted."""
    if want.key() == got.key():
        return
    entries = [(e[1], e[2].w // 8 if len(e) == 3 else e[2].val if e[2].op == "const" else None) for m in (want, got) for e in m.log]
    if all(n is not None for _, n in entries) and sum(n for _, n in entries) <= 4096:
        done = set()
        for p, n in dict.fromkeys(entries):
            for lo in range(0, n, 8):
                spots = [b.add(p, b.const(64, i)) for i in range(lo, min(n, lo + 8))]
                spots = [x for x in spots if x.id not in done]
                done.update(x.id for x in spots)
                if spots:
                    there = b.concat(*(got.byte(x) for x in spots))
                    yield [], b.eq(_any_will_do(b, b.concat(*(want.byte(x) for x in spots)), there), there), "memory"
        return
    x = b.sym("any address", 64)
    yield apart(), b.eq(want.byte(x), got.byte(x)), "memory at any address"


# -- both checks on many functions --------------------------------------------------------------------

GIVEN = " given promises"  # the check passes if `promises` hold, which the source guarantees and the contract does not say


CRASHED = "crashed twice"


def in_children(fn, jobs, n=WORKERS):
    """Yield (job, fn(job)), each in a process of its own. This machine sometimes kills a process for no reason, so a job
    whose process died is tried once more. The second time the result is CRASHED. An exception ends the whole run."""
    waiting, live = [(j, 0) for j in reversed(jobs)], {}

    def work(job, to):
        census.isolate()
        try:
            to.send((True, fn(job)))
        except Exception:  # noqa: BLE001  (shown and raised by the parent)
            to.send((False, traceback.format_exc()))
    try:
        while waiting or live:
            while waiting and len(live) < n:
                job, tries = waiting.pop()
                mine, theirs = multiprocessing.Pipe(False)
                p = multiprocessing.get_context("fork").Process(target=work, args=(job, theirs))
                p.start()
                theirs.close()
                live[mine] = p, job, tries
            for pipe in multiprocessing.connection.wait(list(live)):
                p, job, tries = live[pipe]
                try:
                    fine, result = pipe.recv()
                except (EOFError, OSError):  # OSError: it died in the middle of its answer
                    fine, result = True, CRASHED
                p.join()
                pipe.close()
                del live[pipe]
                if not fine:
                    raise RuntimeError(f"job {str(job)[:200]}\n{result}")
                if result == CRASHED and not tries:
                    waiting.append((job, 1))
                else:
                    yield job, result
    finally:  # after an exception, or if the caller wants no more
        for pipe, (p, *_) in live.items():
            pipe.close()
            p.kill()
            p.join()


def _within(seconds, fn):
    """fn() as a dictionary, whatever happens."""
    began = time.monotonic()
    try:
        r, late = census.limited(fn, seconds)
        r = {"status": "timeout"} if late else r if isinstance(r, dict) else dataclasses.asdict(r)
    except Unsupported as e:
        r = {"status": "unsupported", "why": str(e)}
    return dict(r, seconds=round(time.monotonic() - began, 2))


def check(t, samples=48, seconds=15.0, code=None, contract=None, proof=True, run=True):
    """Both checks on one function: {"run": ..., "proof": ...}. What fails is tried again with `promises`."""
    c, out = contract or t.contract, {}
    tests = {"run": lambda careful: run_natively(c, t.image, t.name, t.line, t.children, samples, code=code, careful=careful, seconds=min(4.0, seconds)),
             "proof": lambda careful: prove(c, t.image.elf, t.name, t.line, t.children, code=code, careful=careful)}
    for kind, wanted in (("run", run), ("proof", proof and c["kind"] == "acyclic_function")):
        if not wanted:
            continue
        r = _within(seconds, lambda: tests[kind](False))
        if r["status"] in ("differs", "refuted", "open"):
            again = _within(seconds, lambda: tests[kind](True))
            if again["status"] in ("agrees", "proved"):
                r = dict(again, status=again["status"] + GIVEN, why=r["why"])
            else:
                r["with promises"] = again["status"]
        out[kind] = r
    return out


def distinct(names, kinds=("acyclic_function", "function", "loop")):
    """The functions of several builds, the same contract with the same bytes only once, and numbers about the rest."""
    out, seen, counts = [], set(), {}
    for name in names:
        found, counts[name] = targets(name, kinds)
        counts[name]["with an address"] = len(found)
        for t in found:
            if t.key not in seen:
                seen.add(t.key)
                out.append(t)
    return out, counts


# -- damage -------------------------------------------------------------------------------------------

SWAPS = {"add": "sub", "sub": "add", "and": "or", "or": "and", "xor": "or", "mul": "add", "ult": "ule", "ule": "ult", "ugt": "uge", "uge": "ugt", "slt": "sle", "sle": "slt",
         "sgt": "sge", "sge": "sgt", "eq": "ne", "ne": "eq", "shl": "lshr", "lshr": "shl", "ashr": "lshr", "zext": "sext", "sext": "zext", "umin": "umax", "umax": "umin",
         "smin": "smax", "smax": "smin", "gep": "sub", "not": "abs"}
DANGEROUS = (b"\x0f\x05", b"\x0f\x34", b"\xcd")  # syscall, sysenter, int: never run


def damaged_code(code, at, rng):
    """(one bit of an instruction turned over, where), padding left out."""
    places = [i.ip - at + k for i in iced.Decoder(64, code, ip=at) if i.mnemonic not in (_M.NOP, _M.INT3) for k in range(i.len)]
    where, bit = rng.choice(places), rng.randrange(8)
    out = bytearray(code)
    out[where] ^= 1 << bit
    return bytes(out), f"bit {bit} of byte {where:#x}"


def damaged_contract(contract, rng):
    """(a valid contract with one operator or one bit of a constant changed, what). Only nodes the behaviour depends on."""
    nodes, used = contract["body"]["nodes"], set()
    todo = [x["cond"] for x in contract["exits"]] + [v for x in contract["exits"] for v in x.get("values", ())]
    todo += [e[k] for e in contract["effects"] for k in ("guard", "addr", "value") if e["kind"] == "store" or k == "addr" and "addr" in e]
    while todo:
        i = todo.pop()
        if i not in used and i >= 0:
            used.add(i)
            todo += nodes[i].get("a", ())
    sites = sorted(i for i in used if nodes[i]["op"] in SWAPS or nodes[i]["op"] == "const" and nodes[i]["w"] > 1)
    rng.shuffle(sites)
    for i in sites:
        new, n = json.loads(json.dumps(contract)), nodes[i]
        if n["op"] == "const":
            bit = rng.randrange(min(n["w"], 8))
            new["body"]["nodes"][i]["v"], what = str(int(n["v"]) ^ 1 << bit), f"node {i}: constant {n['v']} with bit {bit} turned over"
        else:
            new["body"]["nodes"][i]["op"], what = SWAPS[n["op"]], f"node {i}: {n['op']} becomes {SWAPS[n['op']]}"
            new["body"]["nodes"][i].pop("f", None)
        try:
            return schema.validate(new), what
        except schema.SchemaError:
            continue
    return None, "nothing to change"


def verdict(r):
    """What became of a damaged function."""
    run, proof = r.get("run", {}).get("status", "not run"), r["proof"]["status"]
    good, bad = proof.startswith("proved"), run == "differs"
    if bad and good:
        return "CONTRADICTION"
    if bad and proof == "refuted":
        return "caught by both"
    if bad:
        return "caught by running it"
    if proof == "refuted":
        return "caught by the proof"
    if good:
        return "no effect, proved"
    return "refused" if proof == "unsupported" else "undecided"


def mutate(t, seed, what, samples=48, seconds=15.0):
    """Damage the code or the contract once and check again. {"verdict", "change", "run", "proof"}."""
    rng = random.Random(f"{seed}:{what}:{t.name}")
    at, code = t.image.elf.code(t.name)
    if what == "code":
        bad, change = damaged_code(code, at, rng)
        r = check(t, samples, seconds, code=bad, run=not any(x in bad and x not in code for x in DANGEROUS))
    else:
        bad, change = damaged_contract(t.contract, rng)
        if bad is None:
            return {"verdict": "nothing to change", "change": change}
        r = check(t, samples, seconds, contract=bad)
    return dict(r, verdict=verdict(r), change=change)


# -- command line ---------------------------------------------------------------------------------------

def report(rows, counts):
    """The numbers of a run, as text."""
    out = [f"{name:16} " + ", ".join(f"{v} {k}" for k, v in c.items()) for name, c in counts.items()]
    for kind in ("acyclic_function", "function", "loop"):
        for test in ("run", "proof"):
            got = collections.Counter(r[test]["status"] for r in rows if r["kind"] == kind and test in r)
            if got:
                out.append(f"{kind:17} {test:6} {got.total():4}: " + ", ".join(f"{v} {k}" for k, v in got.most_common()))
    out.append(f"inputs compared: {sum(r['run'].get('samples', 0) for r in rows)}, of these {sum(r['run'].get('panics', 0) for r in rows)} ended in a panic")
    proved = [r for r in rows if r.get("proof", {}).get("status", "").startswith("proved")]
    out.append(f"goals of the proofs: {sum(r['proof']['queries'] for r in proved)} by both solvers, {sum(r['proof']['rewritten'] for r in proved)} by rewriting; "
               f"{sum(not r['proof']['beyond'] for r in proved)} of {len(proved)} proved functions use only what x86sem.py knows")
    for test in ("run", "proof"):
        for why, n in collections.Counter(re.sub(r"0x[0-9a-f]+|\d+", "N", r[test].get("why", "")) for r in rows if r.get(test, {}).get("status") == "unsupported").most_common(12):
            out.append(f"  {test} not possible, {n}: {why}")
    lacking = collections.Counter(m for r in rows for m in r.get("proof", {}).get("beyond", ()))
    out.append("x86sem.py lacks, by functions that need it: " + ", ".join(f"{k} {v}" for k, v in lacking.most_common()))
    return out


def main(argv):
    if not argv or argv[0] not in ("build", "run", "mutate"):
        print(__doc__)
        return 2
    names = argv[1:] or ["workloads", *LIBRARIES]
    census.isolate()
    if argv[0] == "build":
        if unknown := [n for n in names if n not in ("workloads", *LIBRARIES)]:
            print(f"unknown build: {', '.join(unknown)}", file=sys.stderr)
            return 2
        for name in names:
            wall, dirty = build(name)
            print(f"{name}: {wall:.0f} s, checkouts as before" + (f" (already changed: {dirty})" if dirty else ", all clean"), flush=True)
        return 0
    if problem := not_ready(names):
        print(problem, file=sys.stderr)
        return 2
    native_library()
    ts, counts = distinct(names)
    if not ts:
        print("no functions with matching code and contracts", file=sys.stderr)
        return 2
    verify.TIMEOUT_MS = 10000
    wrong = []
    if argv[0] == "run":
        rows = []
        for i, r in in_children(lambda i: check(ts[i]), list(range(len(ts)))):
            t = ts[i]
            r = {"run": {"status": CRASHED}} if r == CRASHED else r
            rows.append(dict(r, crate=t.crate, name=t.name, kind=t.contract["kind"], bytes=len(t.image.elf.code(t.name)[1]), key=t.key))
            bad = {k: v for k, v in r.items() if v["status"] in ("differs", "refuted", "open", CRASHED)}
            if bad:
                print(t.crate, t.name, {k: (v["status"], v.get("why"), "with promises: " + v.get("with promises", "-")) for k, v in bad.items()}, flush=True)
            wrong += [k for k, v in bad.items() if v["status"] in ("differs", "refuted", CRASHED)]
        save(OUT / f"checked_{'all' if not argv[1:] else '_'.join(names)[:80]}.json", json.dumps(dict(rows=rows, counts=counts)))
        print("\n".join(report(rows, counts)))
    else:
        done = {r["key"]: r for f in OUT.glob("checked_*.json") for r in json.loads(f.read_text())["rows"]}
        ts = [t for t in ts if done.get(t.key, {}).get("proof", {}).get("status") == "proved" and done[t.key]["proof"]["seconds"] < 5]
        if not ts:
            print("no function that `run` has proved, so there is nothing to damage", file=sys.stderr)
            return 2
        for what in ("code", "contract"):
            seen = collections.Counter()
            for (i, seed), r in in_children(lambda j: mutate(ts[j[0]], j[1], what), [(i, seed) for i in range(len(ts)) for seed in range(3)]):
                seen[CRASHED if r == CRASHED else r["verdict"]] += 1
                if r != CRASHED and r["verdict"] in ("CONTRADICTION", "undecided"):
                    print(what, ts[i].crate, ts[i].name, r["verdict"], r["change"], r["run"].get("why") if "run" in r else "", r["proof"].get("why", r["proof"]["status"]), flush=True)
            wrong += ["contradiction"] * (seen["CONTRADICTION"] + seen[CRASHED])
            print(f"{what}: {seen.total()} changes to {len(ts)} proved functions: " + ", ".join(f"{v} {k}" for k, v in seen.most_common()))
    return bool(wrong)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

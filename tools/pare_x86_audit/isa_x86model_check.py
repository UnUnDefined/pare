#!/usr/bin/env python3
"""Is `pare_contract/isa.py` right about the instructions it names?

    python3 -B tools/pare_x86_audit/isa_x86model_check.py [isa.py | candidates | definition | case ...]

Three descriptions of the same instructions meet here on concrete numbers:

  isa.py       a formula for each entry, which `laws.check_cover` trusts
  x86-model    Anthropic's formal model in AnTT: the bytes are decoded and executed inside the proof checker, and
               `refl` accepts the claimed result or refuses it. `antt-core` checks the result again
  the CPU      this machine, one instruction at a time (`pare_x86_core/model_check.py`)

Many entries of isa.py are not one instruction but a short sequence (`IDIOM`). For those every instruction of the
sequence is checked in the model and on the CPU by itself, with the state after each one, and the formula is compared
with the result of the whole sequence.

These are tests on chosen numbers. A formula that is wrong only for inputs nobody tried would pass.

CANDIDATE_ISA_SPECS has formulas for instructions isa.py does not know yet, in the same form, checked in the same way.
"""
import ctypes
import dataclasses
import functools
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import iced_x86 as iced  # noqa: E402
from pare_contract import isa, verify  # noqa: E402
from pare_x86_audit import binary_check  # noqa: E402
from pare_x86_core import elf as assembler  # noqa: E402

SINGLE, CONSTANT, IDIOM = "one instruction", "one instruction with a constant operand", "a sequence"


# -- formulas for instructions that isa.py does not have ---------------------------------------------

def _pext_any(b, w, a):
    """pext with a mask that is only known at run time. The formula of isa.py needs a constant one."""
    x, m = a
    isa.need(x.w == m.w == w and w in (32, 64), "two words")
    out, at = b.const(w, 0), b.const(w, 0)  # bit i goes to the place that the number of mask bits below i says
    for i in range(w):
        bit = b.and_(b.ext(x, i, 1), b.ext(m, i, 1))
        out = b.xor(out, b.apply("shl", w, [b.zext(bit, w), at]))
        at = b.add(at, b.zext(b.ext(m, i, 1), w))
    return out


def _pdep_any(b, w, a):
    x, m = a
    isa.need(x.w == m.w == w and w in (32, 64), "two words")
    out, at = [], b.const(w, 0)
    for i in range(w):
        out.append(b.and_(b.ext(m, i, 1), b.ext(b.apply("lshr", w, [x, at]), 0, 1)))
        at = b.add(at, b.zext(b.ext(m, i, 1), w))
    return b.concat(*reversed(out))


def _crc32_of(n):
    def spec(b, w, a):
        x, y = a
        isa.need(x.w == 32 and y.w == n and w == 32, f"a 32-bit state and {n} bits of data")
        return b.apply("crc32c", 32, [x, y])
    return spec


def _dpbusd(b, w, a):
    """vpdpbusd: to each 32-bit lane of the first input add four products of an unsigned and a signed byte, modulo 2^32."""
    s, x, y = a
    isa.need(s.w == x.w == y.w == w and w % 32 == 0, "three vectors")
    out = []
    for lane in range(0, w, 32):
        total = b.ext(s, lane, 32)
        for i in range(lane, lane + 32, 8):
            total = b.add(total, b.mul(b.zext(b.ext(x, i, 8), 32), b.sext(b.ext(y, i, 8), 32)))
        out.append(total)
    return b.concat(*reversed(out))


def _phminposuw(b, w, a):
    """The smallest of eight unsigned 16-bit words, and above it the number of the first word that has this value."""
    x, = a
    isa.need(x.w == 128 and w <= 128, "eight words")
    best, at = b.ext(x, 0, 16), b.const(3, 0)
    for i in range(1, 8):
        word = b.ext(x, 16 * i, 16)
        less = b.ult(word, best)
        best, at = b.ite(less, word, best), b.ite(less, b.const(3, i), at)
    return isa.fit(b, b.concat(at, best), w)


def _pmulhrsw(b, w, a):
    """Product of signed 16-bit words as fractions, rounded: ((x * y >> 14) + 1) >> 1."""
    x, y = a
    isa.need(x.w == y.w == w and w % 16 == 0, "two vectors")
    out = []
    for i in range(0, w, 16):
        p = b.mul(b.sext(b.ext(x, i, 16), 32), b.sext(b.ext(y, i, 16), 32))
        out.append(b.ext(b.add(b.ext(p, 14, 18), b.const(18, 1)), 1, 16))
    return b.concat(*reversed(out))


def _pshufb_any(b, w, a):
    """vpshufb with a table that is an input: sixteen bytes to choose from, per 128-bit lane, or 0 where bit 7 is set."""
    t, x = a
    isa.need(t.w == x.w == w and w % 128 == 0, "a table and as many indices")
    out = []
    for i in range(0, w, 8):
        lane, pick = i // 128 * 128, b.ext(x, i, 8)
        row = [b.ext(t, lane + 8 * k, 8) for k in range(16)]
        for bit in range(4):
            row = [b.ite(b.ext(pick, bit, 1), hi, lo) for lo, hi in zip(row[::2], row[1::2])]
        out.append(b.ite(b.ext(pick, 7, 1), b.const(8, 0), row[0]))
    return b.concat(*reversed(out))


def _clmul_lanes(b, w, a, select=0):
    """vpclmulqdq: in each 128-bit lane, the product of one half of x and one half of y. Bits 0 and 4 of `select`."""
    x, y = a
    isa.need(x.w == y.w == w and w % 128 == 0 and not select & ~0x11, "two vectors")
    halves = [(b.ext(x, i + 64 * (select & 1), 64), b.ext(y, i + 64 * (select >> 4), 64)) for i in range(0, w, 128)]
    return b.concat(*(isa.SPECS["pclmulqdq"](b, 128, list(h)) for h in reversed(halves)))


@functools.lru_cache(None)
def aes_sbox():
    """The inverse in GF(2^8), then the affine map of the standard."""
    def times(x, y):
        r = 0
        while y:
            r ^= x if y & 1 else 0
            x, y = x << 1 ^ (0x11B if x & 0x80 else 0), y >> 1
        return r
    out = []
    for x in range(256):
        inverse = next((y for y in range(256) if times(x, y) == 1), 0)
        out.append(functools.reduce(lambda r, k: r ^ (inverse << k | inverse >> 8 - k) & 255, range(1, 5), inverse) ^ 0x63)
    return bytes(out)


def _aesenc(b, w, a, last=False):
    """One round of AES encryption: ShiftRows, SubBytes, MixColumns (not in the last round), then xor with the round key."""
    x, k = a
    isa.need(x.w == k.w == w == 128, "a block and a round key")
    double = lambda t: b.xor(b.concat(b.ext(t, 0, 7), b.const(1, 0)), b.ite(b.ext(t, 7, 1), b.const(8, 0x1B), b.const(8, 0)))  # noqa: E731
    state = [b.lut(aes_sbox(), 1, b.zext(b.ext(x, 8 * ((i + 4 * (i % 4)) % 16), 8), 64)) for i in range(16)]
    if not last:
        mixed = []
        for i in range(16):
            c = [state[i // 4 * 4 + (i + j) % 4] for j in range(4)]
            mixed.append(b.xor(double(c[0]), double(c[1]), c[1], c[2], c[3]))
        state = mixed
    return b.xor(b.concat(*reversed(state)), k)


def _sha256rnds2(b, w, a):
    """Two rounds of SHA-256. The inputs are C,D,G,H (`cdgh`, high to low), A,B,E,F (`abef`), and two words of message plus
    constant in the low half of the third. The result is the new A,B,E,F."""
    cdgh, abef, wk = a
    isa.need(cdgh.w == abef.w == w == 128 and wk.w >= 64, "two halves of the state and two words")
    word = lambda t, i: b.ext(t, 32 * i, 32)  # noqa: E731
    turn = lambda t, *ns: b.xor(*(b.apply("fshr", 32, [t, t, b.const(32, n)]) for n in ns))  # noqa: E731
    (h, g, d, c), (f, e, b_, a_) = ([word(t, i) for i in range(4)] for t in (cdgh, abef))
    for i in range(2):
        choose = b.xor(b.and_(e, f), b.and_(b.inv(e), g))
        most = b.xor(b.and_(a_, b_), b.and_(a_, c), b.and_(b_, c))
        t = b.add(b.add(b.add(h, turn(e, 6, 11, 25)), choose), word(wk, i))
        a_, b_, c, d, e, f, g, h = b.add(t, b.add(turn(a_, 2, 13, 22), most)), a_, b_, c, b.add(d, t), e, f, g
    return b.concat(a_, b_, e, f)


CANDIDATE_ISA_SPECS = {
    "pext_any": _pext_any, "pdep_any": _pdep_any, "crc32_u8": _crc32_of(8), "crc32_u32": _crc32_of(32), "crc32_u64": _crc32_of(64), "vpdpbusd": _dpbusd,
    "vphminposuw": _phminposuw, "vpmulhrsw": _pmulhrsw, "vpshufb_lut16": _pshufb_any, "vpclmulqdq": _clmul_lanes, "aesenc": _aesenc, "sha256rnds2": _sha256rnds2,
}


# -- which instructions each entry stands for --------------------------------------------------------

@dataclasses.dataclass
class Case:
    spec: str
    kind: str
    asm: list
    args: list  # (register, lowest bit, width): the inputs of the formula in the state before
    out: list  # the same for the result, least significant part first
    params: dict = dataclasses.field(default_factory=dict)
    fixed: dict = dataclasses.field(default_factory=dict)  # registers that hold constants
    small: tuple = ()  # registers whose value is drawn below 100 most of the time
    on_cpu: bool = True
    note: str = ""
    label: str = ""

    @property
    def name(self):
        return self.spec + (f" {self.label}" if self.label else "")


def _repeat(byte, n=32):
    return int.from_bytes(bytes([byte]) * n, "little")


def _bytes(*xs):
    return int.from_bytes(bytes(xs), "little")


HEX = tuple(b"0123456789abcdef")
MATRIX = (0b10000001, 0b11, 0b110, 0b1100, 0b11000, 0b110000, 0b1100000, 0b11000001)
WEIGHTS = (10, 1, -7, 63)
x64, y64, x32, y32 = ("rcx", 0, 64), ("rdx", 0, 64), ("rcx", 0, 32), ("rdx", 0, 32)
RAX, EAX, BIT = [("rax", 0, 64)], [("rax", 0, 32)], [("rax", 0, 1)]
XMM = lambda n, lo=0, w=128: (f"ymm{n}", lo, w)  # noqa: E731
X0 = [XMM(0)]


def _bytes_of(n, count):
    return [XMM(n, 8 * i, 8) for i in range(count)]


def _pairs(count, w):
    return [t for i in range(count) for t in (XMM(1, w * i, w), XMM(2, w * i, w))]


CASES = [
    Case("popcnt", SINGLE, ["popcnt rax, rcx"], [x64], RAX), Case("popcnt", SINGLE, ["popcnt eax, ecx"], [x32], EAX, label="32"),
    Case("tzcnt", SINGLE, ["tzcnt rax, rcx"], [x64], RAX), Case("tzcnt", SINGLE, ["tzcnt eax, ecx"], [x32], EAX, label="32"),
    Case("lzcnt", SINGLE, ["lzcnt rax, rcx"], [x64], RAX), Case("lzcnt", SINGLE, ["lzcnt eax, ecx"], [x32], EAX, label="32"),
    Case("bswap", SINGLE, ["bswap rax"], [("rax", 0, 64)], RAX), Case("bswap", SINGLE, ["bswap eax"], [("rax", 0, 32)], EAX, label="32"),
    Case("rol", SINGLE, ["rol rax, cl"], [("rax", 0, 64), ("rcx", 0, 8)], RAX), Case("rol", CONSTANT, ["rol eax, 7"], [("rax", 0, 32)], EAX, {"count": 7}, label="by 7"),
    Case("andn", SINGLE, ["andn rax, rcx, rdx"], [x64, y64], RAX), Case("blsi", SINGLE, ["blsi rax, rcx"], [x64], RAX), Case("blsr", SINGLE, ["blsr rax, rcx"], [x64], RAX),
    Case("blsmsk", SINGLE, ["blsmsk rax, rcx"], [x64], RAX), Case("bzhi", SINGLE, ["bzhi rax, rcx, rdx"], [x64, y64], RAX, small=("rdx",)),
    Case("bextr", CONSTANT, ["bextr rax, rcx, rdx"], [x64], RAX, {"start": 9, "length": 23}, {"rdx": 9 | 23 << 8}, note="the field is a constant in a register"),
    Case("pext", CONSTANT, ["pext rax, rcx, rdx"], [x64], RAX, {"mask": 0x7F7F0F0F80010203}, {"rdx": 0x7F7F0F0F80010203}, note="the mask is a constant in a register"),
    Case("pdep", CONSTANT, ["pdep rax, rcx, rdx"], [x64], RAX, {"mask": 0x7F7F0F0F80010203}, {"rdx": 0x7F7F0F0F80010203}, note="the mask is a constant in a register"),
    Case("mulx", SINGLE, ["mulx r8, rax, rcx"], [x64, y64], [("rax", 0, 64), ("r8", 0, 64)]),
    Case("adc", IDIOM, ["add r8b, -1", "adc rax, rcx"], [("rax", 0, 64), x64, ("r8", 0, 1)], RAX, small=("r8 bit",), note="adc alone, once the carry is in the flag"),
    Case("adc_carry", IDIOM, ["add r8b, -1", "adc rax, rcx", "setb al"], [("rax", 0, 64), x64, ("r8", 0, 1)], BIT, small=("r8 bit",), note="the flag that adc leaves"),
    Case("sbb", IDIOM, ["add r8b, -1", "sbb rax, rcx"], [("rax", 0, 64), x64, ("r8", 0, 1)], RAX, small=("r8 bit",), note="sbb alone, once the borrow is in the flag"),
    Case("sbb_borrow", IDIOM, ["add r8b, -1", "sbb rax, rcx", "setb al"], [("rax", 0, 64), x64, ("r8", 0, 1)], BIT, small=("r8 bit",), note="the flag that sbb leaves"),
    Case("add_sat", SINGLE, ["vpaddusb xmm0, xmm1, xmm2"], [XMM(1), XMM(2)], X0, {"lane": 8}, note="lanes of 8 or 16 bits"),
    Case("add_sat", SINGLE, ["vpaddsw xmm0, xmm1, xmm2"], [XMM(1), XMM(2)], X0, {"lane": 16, "signed": True}, label="signed 16"),
    Case("add_sat", IDIOM, ["add ecx, edx", "sbb eax, eax", "or eax, ecx"], [x32, y32], EAX, label="scalar"),
    Case("sub_sat", SINGLE, ["vpsubusb xmm0, xmm1, xmm2"], [XMM(1), XMM(2)], X0, {"lane": 8}, note="lanes of 8 or 16 bits"),
    Case("sub_sat", SINGLE, ["vpsubsw xmm0, xmm1, xmm2"], [XMM(1), XMM(2)], X0, {"lane": 16, "signed": True}, label="signed 16"),
    Case("sub_sat", IDIOM, ["xor eax, eax", "sub rcx, rdx", "cmovae rax, rcx"], [x64, y64], RAX, label="scalar"),
    Case("min", SINGLE, ["vpminub xmm0, xmm1, xmm2"], [XMM(1), XMM(2)], X0, {"lane": 8}, note="lanes of 8, 16 or 32 bits"),
    Case("min", SINGLE, ["vpminsd xmm0, xmm1, xmm2"], [XMM(1), XMM(2)], X0, {"lane": 32, "signed": True}, label="signed 32"),
    Case("min", IDIOM, ["cmp rcx, rdx", "mov rax, rdx", "cmovb rax, rcx"], [x64, y64], RAX, label="scalar"),
    Case("max", SINGLE, ["vpmaxsw xmm0, xmm1, xmm2"], [XMM(1), XMM(2)], X0, {"lane": 16, "signed": True}, note="lanes of 8, 16 or 32 bits"),
    Case("max", SINGLE, ["vpmaxud xmm0, xmm1, xmm2"], [XMM(1), XMM(2)], X0, {"lane": 32}, label="unsigned 32"),
    Case("max", IDIOM, ["cmp rcx, rdx", "mov rax, rdx", "cmovg rax, rcx"], [x64, y64], RAX, {"signed": True}, label="scalar"),
    Case("abs", SINGLE, ["vpabsd xmm0, xmm1"], [XMM(1, 0, 32)], [XMM(0, 0, 32)], note="one lane of 8, 16 or 32 bits"),
    Case("abs", IDIOM, ["mov rax, rcx", "neg rax", "cmovs rax, rcx"], [x64], RAX, label="scalar"),
    Case("cmov", IDIOM, ["test r8b, 1", "mov rax, rdx", "cmovne rax, rcx"], [("r8", 0, 1), x64, y64], RAX, note="cmov alone, once the condition is in a flag"),
    Case("pclmulqdq", SINGLE, ["vpclmulqdq xmm0, xmm1, xmm2, 0"], [XMM(1, 0, 64), XMM(2, 0, 64)], X0),
    Case("pclmulqdq", CONSTANT, ["vpclmulqdq xmm0, xmm1, xmm2, 0"], [XMM(1, 0, 64)], X0, {"by": 0x1DB710641}, {"ymm2": 0x1DB710641}, label="by a constant"),
    Case("gf2p8affineqb", CONSTANT, ["vgf2p8affineqb xmm0, xmm1, xmm2, 0x63"], [XMM(1)], X0, {"matrix": MATRIX, "constant": 0x63},
         {"ymm2": _bytes(*reversed(MATRIX), *reversed(MATRIX))}, note="row i of the formula is byte 7-i of the matrix operand"),
    Case("pshufb", CONSTANT, ["vpshufb xmm0, xmm1, xmm2"], [XMM(2)], X0, {"table": HEX}, {"ymm1": _bytes(*HEX)}, note="the table is a constant in a register"),
    Case("pshufb", IDIOM, ["vpand xmm2, xmm2, xmm3", "vpshufb xmm0, xmm1, xmm2"], [XMM(2)], X0, {"table": HEX, "nibble": "low"}, {"ymm1": _bytes(*HEX), "ymm3": _repeat(15)}, label="low half"),
    Case("pshufb", IDIOM, ["vpsrlw xmm2, xmm2, 4", "vpand xmm2, xmm2, xmm3", "vpshufb xmm0, xmm1, xmm2"], [XMM(2)], X0, {"table": HEX, "nibble": "high"},
         {"ymm1": _bytes(*HEX), "ymm3": _repeat(15)}, label="high half"),
    Case("pshufb_pair", IDIOM, ["vpand xmm1, xmm2, xmm3", "vpshufb xmm0, xmm4, xmm1", "vpsrlw xmm2, xmm2, 4", "vpand xmm2, xmm2, xmm3", "vpshufb xmm1, xmm5, xmm2", "vpand xmm0, xmm0, xmm1"],
         [XMM(2)], X0, {"low": HEX, "high": tuple(reversed(HEX))}, {"ymm3": _repeat(15), "ymm4": _bytes(*HEX), "ymm5": _bytes(*reversed(HEX))}),
    Case("pshufb_pair", IDIOM, ["vpand xmm1, xmm2, xmm3", "vpshufb xmm0, xmm4, xmm1", "vpsrlw xmm2, xmm2, 4", "vpand xmm2, xmm2, xmm3", "vpshufb xmm1, xmm5, xmm2", "vpand xmm0, xmm0, xmm1",
                                "vpxor xmm1, xmm1, xmm1", "vpcmpeqb xmm0, xmm0, xmm1", "vpmovmskb eax, xmm0", "xor eax, 0xffff"],
         [XMM(2)], [("rax", 0, 16)], {"low": (1, 2, 4, 8) * 4, "high": (1, 0, 2, 0, 4, 8, 0, 0) * 2, "test": True},
         {"ymm3": _repeat(15), "ymm4": _bytes(*(1, 2, 4, 8) * 4), "ymm5": _bytes(*(1, 0, 2, 0, 4, 8, 0, 0) * 2)}, label="as a test"),
    Case("vpternlog", SINGLE, ["vpternlogd xmm0, xmm1, xmm2, 0xca"], [XMM(0), XMM(1), XMM(2)], X0, {"imm": 0xCA}, on_cpu=False, note="needs AVX-512, which this processor does not have"),
    Case("vpternlog", SINGLE, ["vpternlogd xmm0, xmm1, xmm2, 0x1e"], [XMM(0), XMM(1), XMM(2)], X0, {"imm": 0x1E}, on_cpu=False, label="0x1e"),
    Case("pmaddubsw", IDIOM, ["vpmaddubsw xmm0, xmm1, xmm2", "vpmaddwd xmm0, xmm0, xmm3"], _bytes_of(1, 4), [XMM(0, 0, 32)], {"weights": WEIGHTS},
         {"ymm2": _bytes(*(k & 255 for k in WEIGHTS * 4)), "ymm3": _bytes(*(1, 0) * 8)}, note="a sum of four bytes; vpmaddubsw alone gives two"),
    Case("pmaddubsw", CONSTANT, ["vpmaddubsw xmm0, xmm1, xmm2"], _bytes_of(1, 2), [XMM(0, 0, 16)], {"weights": (10, -64)}, {"ymm2": _bytes(*(10, 192) * 8)}, label="two bytes"),
    Case("pmaddwd", IDIOM, ["vpmaddwd xmm0, xmm1, xmm2", "vphaddd xmm0, xmm0, xmm0"], _pairs(4, 16), [XMM(0, 0, 32)], note="a sum of four products; vpmaddwd alone gives two"),
    Case("psadbw", SINGLE, ["vpsadbw xmm0, xmm1, xmm2"], _pairs(8, 8), [XMM(0, 0, 16)], note="eight pairs of bytes; for fewer the rest has to be cleared first"),
    Case("psadbw_zero", CONSTANT, ["vpsadbw xmm0, xmm1, xmm2"], [XMM(1, 0, 64)], [XMM(0, 0, 16)], {}, {"ymm2": 0}, note="against a register of zeros"),
    Case("pavg", SINGLE, ["vpavgb xmm0, xmm1, xmm2"], [XMM(1, 0, 8), XMM(2, 0, 8)], [XMM(0, 0, 8)]), Case("pavg", SINGLE, ["vpavgw xmm0, xmm1, xmm2"], [XMM(1, 0, 16), XMM(2, 0, 16)], [XMM(0, 0, 16)], label="16"),
    Case("pavg", IDIOM, ["vpxor xmm1, xmm1, xmm3", "vpxor xmm2, xmm2, xmm3", "vpavgb xmm0, xmm1, xmm2", "vpxor xmm0, xmm0, xmm3"], [XMM(1, 0, 8), XMM(2, 0, 8)], [XMM(0, 0, 8)],
         {"down": True}, {"ymm3": _repeat(255)}, label="rounded down"),
    Case("paddb", SINGLE, ["vpaddb xmm0, xmm1, xmm2"], [XMM(1), XMM(2)], X0), Case("psubb", SINGLE, ["vpsubb xmm0, xmm1, xmm2"], [XMM(1), XMM(2)], X0),
    Case("absdiff", IDIOM, ["vpsubusb xmm0, xmm1, xmm2", "vpsubusb xmm3, xmm2, xmm1", "vpor xmm0, xmm0, xmm3"], [XMM(1, 0, 8), XMM(2, 0, 8)], [XMM(0, 0, 8)]),
    Case("any_byte_equal", IDIOM, ["vpbroadcastb xmm2, xmm2", "vpcmpeqb xmm0, xmm1, xmm2", "vpmovmskb eax, xmm0", "test eax, eax", "setne al"], [XMM(1), XMM(2, 0, 8)], BIT),
    Case("any_byte_high", IDIOM, ["vpmovmskb eax, xmm1", "test eax, eax", "setne al"], [XMM(1)], BIT), Case("pmovmskb", SINGLE, ["vpmovmskb eax, ymm1"], [("ymm1", 0, 256)], EAX),
    Case("in_range", IDIOM, ["sub ecx, 0x30", "cmp ecx, 9", "setbe al"], [x32], BIT, {"lo": 0x30, "hi": 0x39}, small=("rcx",)),
    Case("bt", IDIOM, ["cmp rcx, 64", "setb r8b", "bt rdx, rcx", "setb al", "and al, r8b"], [x64], BIT, {"mask": 0x03FF000100002600}, {"rdx": 0x03FF000100002600}, small=("rcx",)),
    Case("crc32", SINGLE, ["crc32 rax, rcx"], [("rax", 0, 32), x64], EAX), Case("crc32", SINGLE, ["crc32 eax, cl"], [("rax", 0, 32), ("rcx", 0, 8)], EAX, label="u8"),
]
Y = lambda n: ("ymm%d" % n, 0, 256)  # noqa: E731
CANDIDATES = [
    Case("pext_any", SINGLE, ["pext rax, rcx, rdx"], [x64, y64], RAX), Case("pext_any", SINGLE, ["pext eax, ecx, edx"], [x32, y32], EAX, label="32"),
    Case("pdep_any", SINGLE, ["pdep rax, rcx, rdx"], [x64, y64], RAX), Case("pdep_any", SINGLE, ["pdep eax, ecx, edx"], [x32, y32], EAX, label="32"),
    Case("crc32_u8", SINGLE, ["crc32 eax, cl"], [("rax", 0, 32), ("rcx", 0, 8)], EAX), Case("crc32_u32", SINGLE, ["crc32 eax, ecx"], [("rax", 0, 32), x32], EAX),
    Case("crc32_u64", SINGLE, ["crc32 rax, rcx"], [("rax", 0, 32), x64], EAX), Case("vpdpbusd", SINGLE, ["{vex} vpdpbusd ymm0, ymm1, ymm2"], [Y(0), Y(1), Y(2)], [Y(0)]),
    Case("vphminposuw", SINGLE, ["vphminposuw xmm0, xmm1"], [XMM(1)], X0), Case("vpmulhrsw", SINGLE, ["vpmulhrsw ymm0, ymm1, ymm2"], [Y(1), Y(2)], [Y(0)]),
    Case("vpshufb_lut16", SINGLE, ["vpshufb xmm0, xmm1, xmm2"], [XMM(1), XMM(2)], X0), Case("vpshufb_lut16", SINGLE, ["vpshufb ymm0, ymm1, ymm2"], [Y(1), Y(2)], [Y(0)], label="256"),
    Case("vpclmulqdq", SINGLE, ["vpclmulqdq ymm0, ymm1, ymm2, 0"], [Y(1), Y(2)], [Y(0)]), Case("vpclmulqdq", SINGLE, ["vpclmulqdq ymm0, ymm1, ymm2, 0x11"], [Y(1), Y(2)], [Y(0)], {"select": 0x11}, label="0x11"),
    Case("aesenc", SINGLE, ["vaesenc xmm0, xmm1, xmm2"], [XMM(1), XMM(2)], X0), Case("aesenc", SINGLE, ["vaesenclast xmm0, xmm1, xmm2"], [XMM(1), XMM(2)], X0, {"last": True}, label="last round"),
    Case("sha256rnds2", SINGLE, ["sha256rnds2 xmm1, xmm2"], [XMM(1), XMM(2), XMM(0)], [XMM(1)], note="xmm0 holds the two words"),
]


# -- isa.py and the processor --------------------------------------------------------------------------

@functools.lru_cache(None)
def encodings(asm):
    """The bytes of each instruction of a sequence."""
    code, _ = assembler.assemble("sequence", "\n".join(asm))
    return tuple(code[i.ip:i.ip + i.len] for i in iced.Decoder(64, code, ip=0))


def _state(rng, case, base):
    from pare_x86_core import model_check
    state = model_check._random_state(rng)
    for r in case.small:
        r, bit = r.split()[0], r.endswith("bit")
        state[r] = rng.getrandbits(1) if bit else rng.randrange(100) if rng.random() < 0.8 else rng.getrandbits(64)
    state.update(case.fixed, rsp=base + 2048)
    return state


def _part(state, places):
    out, at = 0, 0
    for r, lo, w in places:
        out |= (state[r] >> lo & verify.mask(w)) << at
        at += w
    return out


def formula(case, specs):
    """The formula as a function on machine states."""
    b = verify.Builder()
    w = sum(p[2] for p in case.out)
    t = specs[case.spec](b, w, [b.sym(str(i), p[2]) for i, p in enumerate(case.args)], **case.params)
    if t.w != w:
        raise ValueError(f"{case.name}: the formula has {t.w} bits, not {w}")
    return lambda state: verify.run_terms([t], lambda s: _part(state, [case.args[int(s.val)]]), None)[0]


def trace(machine, case, state):
    """The states after each instruction, on the processor."""
    out = []
    for raw in encodings(tuple(case.asm)):
        machine.install(raw)
        after, _ = machine.run(state, bytes(4096))
        state = {**after, "rsp": state["rsp"]}
        out.append(state)
    return out


def against_cpu(cases, specs, trials=200, seed=0):
    """Case name -> None, or the first input on which the formula and the processor differ."""
    from pare_x86_core import model_check
    machine, out = model_check.Machine(), {}
    try:
        for case in cases:
            if not case.on_cpu:
                continue
            value, rng = formula(case, specs), random.Random(f"{seed}:{case.name}")
            out[case.name] = None
            for _ in range(trials):
                state = _state(rng, case, machine.data)
                got, want = _part(trace(machine, case, state)[-1], case.out), value(state)
                if got != want:
                    out[case.name] = {"inputs": [hex(_part(state, [p])) for p in case.args], "processor": hex(got), "isa.py": hex(want)}
                    break
    finally:
        machine.close()
    return out


# -- x86-model -------------------------------------------------------------------------------------------

FEATURES = ("sse sse2 sse3 ssse3 cmov popcnt lzcnt bmi1 bmi2 movbe sse41 sse42 avx avx2 fma f16c gfni pclmulqdq vpclmulqdq avxVnni aes vaes sha").split()
AVX512 = ("avx512f", "avx512vl")
HEAD = """use X86.Base.Bits
use X86.Base.Table
use X86.Config.Config.{CpuModel, Vendor}
use X86.Config.Feature
use X86.Decode.Encodable.{decodeBytes}
use X86.Encode.Portable.{baseline}
use X86.Init.{Bool, List, Nat, Option, [], addBits, addNat, eqBits, false, none, refl, some, true, ◌#◌, ◌+◌, ◌∷◌, ◌≡◌}
use X86.Insn.Instr.{dispatch}
use X86.Machine.Prog
use X86.Machine.Prog.{Prog}
use X86.Machine.Prog.Prog.{ask, exit, ret}
use X86.Machine.Request.{Req}
use X86.State.Mode.{Mode}
use X86.Syntax.Instr.{Instr}
use X86.State.Mxcsr
use X86.State.Regs.{Regs, eqGpr}
use X86.State.Regs.Gpr.{rax, rcx, rdx, r8}

unfoldable pub resolve0 : {α : Type 0} → Prog α → Prog α
resolve0 (ret x) = ret x
resolve0 (exit e) = exit e
resolve0 (ask (Req.choice _) k) = resolve0 (k false)
resolve0 (ask (Req.any _) k) = resolve0 (k 0)
resolve0 (ask q k) = ask q λ x. resolve0 (k x)

unfoldable pub join : List Nat → List Nat → List Nat
join [] ys = ys
join (x ∷ xs) ys = x ∷ join xs ys

unfoldable pub then : (Regs → List Nat) → Prog Regs → List Nat
then k (ret t) = k t
then k (exit _) = []
then k (ask _ _) = []

unfoldable pub shown : Regs → List Nat
shown t = [ SHOWN ]

unfoldable pub one : CpuModel → Regs → Instr → Nat → Prog Regs
one c r i n = resolve0 (Prog.bind (dispatch i (record { cpu = record c { vendor = Vendor.intel }; start = r }) (record r { rip = r.rip + Bits.ofNat 64 n })) λ x. ret x.1)

unfoldable pub go : CpuModel → Regs → List (Option Instr) → List Nat
go c r [] = []
go c r (none ∷ _) = []
go c r (some i ∷ is) = then (λ t. join (shown t) (go c t is)) (one c r i 4)

unfoldable pub start : Regs → Regs
start r = record r {
  cr0.em = false; cr0.ts = false; cr4.osfxsr = true; cr4.osxsave = true;
  xcr0.sse = true; xcr0.avx = true; xcr0.zmmHi256 = ZMM; xcr0.hi16Zmm = ZMM; xcr0.opmask = ZMM; mxcsr = Mxcsr.initial;
}
"""
CLAIM = """
unfoldable pub before{k} : Regs → Regs
before{k} r = record (start r) {{
  gpr = {gpr};
  vec = {vec};
}}

pub agrees{k} : (c : CpuModel) (r : Regs) → go c (before{k} r) [ {code} ] ≡ [ {want} ]
unfolding X86.Proofs.Unfold.all resolve0 join then shown one go start before{k}
agrees{k} c r = refl
"""
GPR = ("rax", "rcx", "rdx", "r8")


def module(case, claims):
    """AnTT source: one claim per (state before, states after each instruction)."""
    used = {p[0] for p in case.args + case.out} | set(case.fixed)
    info = iced.InstructionInfoFactory()
    for raw in encodings(tuple(case.asm)):
        for u in info.info(iced.Decoder(64, raw, ip=0).decode()).used_registers():
            full = iced.RegisterExt.full_register(u.register)
            name = binary_check.X.GPR_NAMES[iced.RegisterExt.number(full)] if iced.RegisterExt.is_gpr(full) else f"ymm{iced.RegisterExt.number(full)}"
            used.add(name)
    gprs, vecs = [r for r in GPR if r in used], sorted(r for r in used if r[:3] == "ymm")
    if used - set(gprs) - set(vecs):
        raise ValueError(f"{case.name}: registers {used - set(gprs) - set(vecs)} are not in the template")
    shown = [f"Bits.field (Table.get t.gpr {r}) 0 64" for r in gprs] + [f"Bits.field (Table.get t.vec ({r[3:]} # 5)) 0 256" for r in vecs]
    features = [*FEATURES, *([] if case.on_cpu else AVX512)]
    text = HEAD.replace("SHOWN", ", ".join(shown)).replace("ZMM", "false" if case.on_cpu else "true")
    code = ", ".join("decodeBytes (baseline Mode.long64 [ {} ]) [ {} ]".format(", ".join("Feature." + f for f in features), ", ".join(f"0x{x:02X} # 8" for x in raw)) for raw in encodings(tuple(case.asm)))
    for k, (state, after) in enumerate(claims):
        gpr = functools.reduce(lambda t, r: f"Table.set ({t}) {r} (0x{state[r]:x} # 64)", gprs, "r.gpr")
        vec = functools.reduce(lambda t, r: f"Table.set ({t}) ({r[3:]} # 5) (0x{state[r]:x} # 512)", vecs, "r.vec")
        text += CLAIM.format(k=k, gpr=gpr, vec=vec, code=code, want=", ".join(f"0x{s[r]:x}" for s in after for r in gprs + vecs))
    return text


def claims_for(case, specs, count, seed=0):
    """States before and after, from the processor, with the value of the formula in place of the result."""
    from pare_x86_core import model_check
    value, rng, out = formula(case, specs), random.Random(f"{seed}:model:{case.name}"), []
    machine = model_check.Machine()
    try:
        for _ in range(count):
            state = _state(rng, case, machine.data)
            after = trace(machine, case, state) if case.on_cpu else [dict(state)]
            last, at = dict(after[-1]), 0
            for r, lo, w in case.out:  # what isa.py says, in the registers of the last state
                part = value(state) >> at & verify.mask(w)
                last[r] = last[r] & ~(verify.mask(w) << lo) | part << lo
                if not case.on_cpu:
                    last[r] &= verify.mask(128)  # the upper part is cleared, as for every such instruction
                at += w
            out.append((state, after[:-1] + [last]))
    finally:
        machine.close()
    return out


def spoiled(case, claims):
    """The same claims with one bit of the result turned over. The model has to refuse them."""
    r, lo, w = case.out[0]
    return [(s, after[:-1] + [{**after[-1], r: after[-1][r] ^ 1 << lo + k * 7 % w}]) for k, (s, after) in enumerate(claims[:1])]


def against_model(cases, specs, count=2, seed=0, core=True, timeout=280):
    """({case: None or what AnTT said}, {case: was the spoiled claim refused as it should?}, AnTT's own result)."""
    from pare_x86_model_engine.antt_runner import run_antt_project
    names = {f"Case{i}": c for i, c in enumerate(cases)}
    claims = {m: claims_for(c, specs, count, seed) for m, c in names.items()}
    good = run_antt_project("PareIsaAudit", {m: module(c, claims[m]) for m, c in names.items()}, verify_core=core, jobs=1, timeout=timeout)
    bad = run_antt_project("PareIsaControl", {m: module(c, spoiled(c, claims[m])) for m, c in names.items()}, verify_core=False, jobs=1, timeout=timeout)
    agreed = {c.name: good.errors.get(m) for m, c in names.items()}
    refused = {c.name: "agrees0" in bad.errors.get(m, "") for m, c in names.items()}
    return agreed, refused, good


def broken(specs, name):
    """The same table with the lowest bit of one definition turned over. Every check has to notice."""
    def lower(b, w, args, **params):
        return b.xor(specs[name](b, w, args, **params), b.const(w, 1))
    return {**specs, name: lower}


def main(argv):
    """Everything against the processor and x86-model, 12 cases at a time. Arguments select a table (isa.py or candidates),
    definitions or cases. A whole table goes to target/x86-audit/isa_<table>.json."""
    ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)  # PR_SET_DUMPABLE, 0
    wanted, total = {a for a in argv if a[0] != "-"}, 0
    binary_check.OUT.mkdir(parents=True, exist_ok=True)
    for title, cases, specs in (("isa.py", CASES, isa.SPECS), ("candidates", CANDIDATES, CANDIDATE_ISA_SPECS)):
        whole = not wanted or title in wanted
        cases = [c for c in cases if whole or c.name in wanted or c.spec in wanted]
        if not cases:
            continue
        out, axioms, bad, spent, start = [], set(), 0, [0.0, 0.0], time.monotonic()
        cpu = against_cpu(cases, specs, 2000)
        native = time.monotonic() - start
        for i in range(0, len(cases), 12):
            part = cases[i:i + 12]
            agreed, refused, result = against_model(part, specs)
            axioms |= {result.axioms if result.passed else "antt-core did not pass"} - {"none"}
            spent = [spent[0] + result.elapsed_check_s, spent[1] + result.elapsed_core_s]
            for c in part:
                row = dict(table=title, case=c.name, spec=c.spec, kind=c.kind, asm=list(c.asm), processor="not available here" if not c.on_cpu else cpu[c.name] or "agrees",
                           model=agreed[c.name] or "agrees", control="refused" if refused[c.name] else "NOT REFUSED")
                bad += cpu.get(c.name) is not None or agreed[c.name] is not None or not refused[c.name]
                out.append(row)
                print(f"{title:10} {c.spec:22} {c.kind:9} {'; '.join(c.asm)[:70]:70} cpu {row['processor']}  model {str(row['model'])[:300]}  control {row['control']}", flush=True)
        print(f"{title}: {len(out)} cases for {len({r['spec'] for r in out})} definitions, {bad} wrong, axioms {sorted(axioms) or 'none'}; "
              f"processor {native:.0f} s, antt {spent[0]:.0f} s, antt-core {spent[1]:.0f} s")
        if whole:
            (binary_check.OUT / f"isa_{title.split('.')[0]}.json").write_text(json.dumps(dict(rows=out, axioms=sorted(axioms)), indent=1))
        total += bad + len(axioms)
    return bool(total)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

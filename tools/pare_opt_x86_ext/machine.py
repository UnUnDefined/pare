"""The blocks of a survey as machine code, and the meaning of the instructions that `pare_x86_core` and `pare_x86_audit` lack."""
import collections
import ctypes
import functools
import hashlib
import importlib.util
import os
import re
import struct
import subprocess
import sys
import tempfile
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import iced_x86 as iced  # noqa: E402
import z3 as z  # noqa: E402
from pare_opt_x86_ext import kernels, turns  # noqa: E402
from pare_x86_audit import binary_check  # noqa: E402
from pare_x86_core import solver  # noqa: E402
from pare_x86_core.solver import bv, extract, from_bytes, require  # noqa: E402

X = binary_check.X  # x86sem with more instructions
_spec = importlib.util.spec_from_file_location("pare_x86_core.inductive_for_ext", ROOT / "tools/pare_x86_core/inductive.py")
I = sys.modules[_spec.name] = importlib.util.module_from_spec(_spec)  # noqa: E741  a copy of its own, on top of that
_spec.loader.exec_module(I)
I.X = X
M, OK = iced.Mnemonic, iced.OpKind
OUT = ROOT / "target/pare-opt-x86-ext"
Z3 = turns.OnZ3()


# -- instructions -------------------------------------------------------------------------------------------------------

def lanes(v, w):
    return X.lanes(v, w)


def _put(st, ins, parts):
    st.set_vreg(ins.op0_register, from_bytes(parts), X.vex(ins))
    return X._fall(ins)


def _scalar_source(st, ins, i, w):
    """The lowest element of operand i, a register or w bits of memory."""
    if ins.op_kind(i) == OK.REGISTER:
        return extract(w - 1, 0, st.vreg(ins.op_register(i)))
    v = X.load(st, ins)
    require(v.size() == w, "scalar operand width")
    return v


def _packed(name, w):
    """vaddps and its family: one function per lane, named by the operation."""
    def run(st, ins):
        a, b = X._sources(st, ins)
        return _put(st, ins, [Z3.ieee(name, w, [x, y]) for x, y in zip(lanes(a, w), lanes(b, w))])
    return run


def _single(name, w):
    """vaddss and its family: the other lanes come from the first source."""
    def run(st, ins):
        require(X.vex(ins), "only VEX forms of scalar floating point")
        a = st.vreg(ins.op1_register)
        return _put(st, ins, [Z3.ieee(name, w, [extract(w - 1, 0, a), _scalar_source(st, ins, 2, w)]), extract(127, w, a)])
    return run


def _root(w):
    def run(st, ins):
        return _put(st, ins, [Z3.ieee("fsqrt", w, [x]) for x in lanes(X._vec_source(st, ins, 1, X.op_bits(ins, 0)), w)])
    return run


def _fused(order, w, product=False, addend=False):
    """vfmaddXYZps a, b, c: X * Y + Z where 1, 2, 3 are a, b, c. `product` and `addend` say which of the two is negated first. For the
    product that is the sign of X. A turn that negates Y instead means the same, but this is not known to the proofs: they refuse it."""
    def run(st, ins):
        bits = X.op_bits(ins, 0)
        v = [st.vreg(ins.op0_register), st.vreg(ins.op1_register), X._vec_source(st, ins, 2, bits)]
        x, y, t = (lanes(v[int(k) - 1], w) for k in order)
        minus = lambda some, yes: [e ^ bv(1 << w - 1, w) for e in some] if yes else some  # noqa: E731
        return _put(st, ins, [Z3.ieee("fma", w, list(p)) for p in zip(minus(x, product), y, minus(t, addend))])
    return run


def _horizontal(name, w):
    """vhaddps, vhsubps: neighbours, in each 128-bit lane first those of the first source and then those of the second."""
    def run(st, ins):
        a, b = X._sources(st, ins)
        halves = [lanes(v, w) for pair in zip(lanes(a, 128), lanes(b, 128)) for v in pair]
        return _put(st, ins, [Z3.ieee(name, w, [e[i], e[i + 1]]) for e in halves for i in range(0, len(e), 2)])
    return run


# vcmpps by immediate, as in `turns.FCMP`: less, greater, equal, unordered. Signalling or quiet makes no difference to the result.
CMP = {0: 4, 1: 1, 2: 5, 3: 8, 4: 11, 5: 14, 6: 10, 7: 7, 8: 12, 9: 9, 10: 13, 11: 0, 12: 3, 13: 6, 14: 2, 15: 15}


def _compare(w):
    def run(st, ins):
        a, b = X._sources(st, ins, 1)
        relation = CMP[ins.immediate(ins.op_count - 1) & 15]
        return _put(st, ins, [z.SignExt(w - 1, turns.compare(Z3, relation, x, y)) for x, y in zip(lanes(a, w), lanes(b, w))])
    return run


def _extreme(least, w):
    """vminps a, b: a < b ? a : b, and b if one of them is no number. For vmaxps the other way round."""
    def run(st, ins):
        a, b = X._sources(st, ins)
        less = lambda x, y: Z3.ieee("less", 1, [x, y] if least else [y, x]) == bv(1, 1)  # noqa: E731
        return _put(st, ins, [z.If(less(x, y), x, y) for x, y in zip(lanes(a, w), lanes(b, w))])
    return run


def _convert(name, source, target):
    """One element after the other, from the lower part of the source if that one is narrower."""
    def run(st, ins):
        bits = X.op_bits(ins, 0)
        if source <= target:
            need = bits // target * source
            v = X.load(st, ins) if ins.op1_kind == OK.MEMORY else extract(need - 1, 0, st.vreg(ins.op1_register))
            require(v.size() == need, "conversion width")
            return _put(st, ins, [Z3.ieee(name, target, [x]) for x in lanes(v, source)])
        v = X.load(st, ins) if ins.op1_kind == OK.MEMORY else st.vreg(ins.op1_register)
        out = [Z3.ieee(name, target, [x]) for x in lanes(v, source)]
        return _put(st, ins, out + [bv(0, bits - target * len(out))] if target * len(out) < bits else out)
    return run


def _blend(w):
    """vblendvps: the highest bit of each lane of the mask chooses."""
    def run(st, ins):
        a, b = X._sources(st, ins, 1)
        mask = st.vreg(ins.op_register(3))
        return _put(st, ins, [z.If(X.msb(m), y, x) for x, y, m in zip(lanes(a, w), lanes(b, w), lanes(mask, w))])
    return run


def _permute(w):
    """vpermd, vpermps: any lane of the last operand to any place. The numbers come from the first source."""
    def run(st, ins):
        order, v = X._sources(st, ins)
        table = lanes(v, w)
        return _put(st, ins, [X.mux(table, extract(2, 0, k)) for k in lanes(order, w)])
    return run


def _halves(st, ins):
    """vperm2i128: each half is one of four, or zero."""
    a, b = X._sources(st, ins, 1)
    k, four = ins.immediate(ins.op_count - 1), lanes(a, 128) + lanes(b, 128)
    return _put(st, ins, [bv(0, 128) if k >> s & 8 else four[k >> s & 3] for s in (0, 4)])


def _variable(w, op):
    """vpsllvd and its family: a count of its own for each lane."""
    def run(st, ins):
        a, n = X._sources(st, ins)
        return _put(st, ins, [op(x, k) for x, k in zip(lanes(a, w), lanes(n, w))])
    return run


def _dot(st, ins):
    """vpdpwssd: two signed products of 16 bits each, added to a sum of 32."""
    bits = X.op_bits(ins, 0)
    s, a, b = st.vreg(ins.op0_register), st.vreg(ins.op1_register), X._vec_source(st, ins, 2, bits)
    wide = lambda v: [z.SignExt(16, x) for x in lanes(v, 16)]  # noqa: E731
    p = [x * y for x, y in zip(wide(a), wide(b))]
    return _put(st, ins, [t + p[2 * i] + p[2 * i + 1] for i, t in enumerate(lanes(s, 32))])


def _absolute(w):
    def run(st, ins):
        return _put(st, ins, [z.If(X.msb(x), -x, x) for x in lanes(X._vec_source(st, ins, 1, X.op_bits(ins, 0)), w)])
    return run


def _saturated(w, op, signed):
    """vpaddusb and its family."""
    def one(x, y):
        wide = (z.SignExt if signed else z.ZeroExt)(2, x), (z.SignExt if signed else z.ZeroExt)(2, y)
        r = wide[0] + wide[1] if op == "add" else wide[0] - wide[1]
        low, top = (-(1 << w - 1), (1 << w - 1) - 1) if signed else (0, (1 << w) - 1)
        return extract(w - 1, 0, z.If(r > bv(top, w + 2), bv(top, w + 2), z.If(r < bv(low, w + 2), bv(low, w + 2), r)))
    return X._binary(X._each(w, one))


def _high(signed):
    """vpmulhw, vpmulhuw: the upper half of each product."""
    wide = z.SignExt if signed else z.ZeroExt
    return X._binary(X._each(16, lambda x, y: extract(31, 16, wide(16, x) * wide(16, y))))


def _rounded(st, ins):
    """vpmulhrsw"""
    a, b = X._sources(st, ins)
    out = [extract(16, 1, extract(31, 14, z.SignExt(16, x) * z.SignExt(16, y)) + bv(1, 18)) for x, y in zip(lanes(a, 16), lanes(b, 16))]
    return _put(st, ins, out)


def _mean(w):
    """vpavgb"""
    return X._binary(X._each(w, lambda x, y: extract(w, 1, z.ZeroExt(1, x) + z.ZeroExt(1, y) + bv(1, w + 1))))


def _signed_product(st, ins):
    """vpmuldq: the lower halves of 64-bit lanes as signed numbers."""
    a, b = X._sources(st, ins)
    return _put(st, ins, [z.SignExt(32, extract(31, 0, x)) * z.SignExt(32, extract(31, 0, y)) for x, y in zip(lanes(a, 64), lanes(b, 64))])


def _duplicate(w, odd):
    """vmovsldup, vmovshdup, vmovddup"""
    def run(st, ins):
        if w == 64 and X.op_bits(ins, 0) == 128:  # this one reads eight bytes of memory, not sixteen
            return _put(st, ins, [_scalar_source(st, ins, 1, 64)] * 2)
        parts = lanes(X._vec_source(st, ins, 1, X.op_bits(ins, 0)), w)
        return _put(st, ins, [parts[i | 1 if odd else i & ~1] for i in range(len(parts))])
    return run


def _by_count(w, op, plain):
    """vpsllw and its family, one count for all lanes. An immediate is left to `plain`. A register or memory holds 128 bits: the lower 64
    are the count, one number without a sign, and the upper 64 mean nothing. From w on no bit is left, only zeros or copies of the sign,
    which is what `op` gives for any count that does not fit; so all counts that need more than w bits become the largest one."""
    def run(st, ins):
        last = ins.op_count - 1
        if ins.op_kind(last) == OK.IMMEDIATE8:
            return plain(st, ins)
        a, n = X._vec_source(st, ins, last - 1, X.op_bits(ins, 0)), extract(63, 0, X._vec_source(st, ins, last, 128, X._legacy_align(ins, last)))
        if w < 64:
            high, n = st.tidy(extract(63, w, n)), extract(w - 1, 0, n)
            if not z.is_bv_value(high) or high.as_long():
                n = z.If(high == bv(0, 64 - w), n, bv(-1, w))
        return _put(st, ins, [op(x, n) for x in lanes(a, w)])
    return run


def _field_product(st, ins):
    """vgf2p8mulb: bytes as polynomials over GF(2), multiplied modulo x^8 + x^4 + x^3 + x + 1."""
    def one(x, y):
        x, y = (y, x) if z.is_bv_value(x) else (x, y)
        out = bv(0, 8)
        for i in range(8):  # x is what the byte was, times x^i
            if not z.is_bv_value(y):
                out = out ^ z.If(X.bit(y, i), x, bv(0, 8))
            elif y.as_long() >> i & 1:
                out = out ^ x
            x = x << bv(1, 8) ^ z.If(X.msb(x), bv(0x1B, 8), bv(0, 8))
        return out
    a, b = X._sources(st, ins)
    return _put(st, ins, [one(st.tidy(x), st.tidy(y)) for x, y in zip(lanes(a, 8), lanes(b, 8))])


def _insert_single(st, ins):
    """vinsertps: bits 7 and 6 of the immediate choose an element of the second source, which memory does not have, 5 and 4 the place that
    it goes to, and 3 to 0 the places that are zero in the end."""
    at = ins.op_count - 2
    k, out = ins.immediate(at + 1), lanes(st.vreg(ins.op_register(at - 1)), 32)
    out[k >> 4 & 3] = X.load(st, ins) if ins.op_kind(at) == OK.MEMORY else lanes(st.vreg(ins.op_register(at)), 32)[k >> 6 & 3]
    return _put(st, ins, [bv(0, 32) if k >> i & 1 else x for i, x in enumerate(out)])


def _permute_inside(w):
    """vpermilps, vpermilpd: elements stay in their 128-bit lane. The order is an immediate, or in the second source: bits 1 and 0 of
    each element for four of them, bit 1, not bit 0, for two."""
    def run(st, ins):
        bits, n = X.op_bits(ins, 0), 128 // w
        if ins.op2_kind == OK.IMMEDIATE8:
            parts, k = lanes(X._vec_source(st, ins, 1, bits), w), ins.immediate(2)
            return _put(st, ins, [parts[i // n * n + (k >> 2 * (i % 4) & 3 if w == 32 else k >> i & 1)] for i in range(len(parts))])
        a, order = X._sources(st, ins)
        parts = lanes(a, w)
        return _put(st, ins, [X.mux(parts[i // n * n:i // n * n + n], extract(1, 0 if w == 32 else 1, c)) for i, c in enumerate(lanes(order, w))])
    return run


def _with_sign(w):
    """vpsignb: the first source, negated where the second is negative, zero where that is zero. The least number stays what it is."""
    return X._binary(X._each(w, lambda x, y: z.If(X.msb(y), -x, z.If(y == bv(0, w), bv(0, w), x))))


def _masked_move(w):
    """vpmaskmovd and its family: only the elements whose place in the mask has its highest bit set. A load gives zero for the others, a
    store leaves them alone. The processor does not touch those at all, they may even lie in a page without access. Here the whole
    operand counts as read, and for a store as written with what it held. That asks for more: a proof only passes if all these bytes
    may be read, and written."""
    def run(st, ins):
        mask = lanes(st.vreg(ins.op1_register), w)
        if ins.op0_kind != OK.MEMORY:
            return _put(st, ins, [z.If(X.msb(m), x, bv(0, w)) for x, m in zip(lanes(X.load(st, ins), w), mask)])
        old = st.env.load(st, X.effective_address(st, ins), X.mem_bytes(ins), 1, ins.ip)  # not in the trace: for iced this is a store and nothing else
        X.store(st, ins, from_bytes([z.If(X.msb(m), y, x) for x, y, m in zip(lanes(old, w), lanes(st.vreg(ins.op2_register), w), mask)]))
        return X._fall(ins)
    return run


def _move_half(high):
    """vmovlps, vmovhps: eight bytes of memory and one half of a register. The other half comes from the first source."""
    def run(st, ins):
        require(X.vex(ins), "only VEX forms of moves to one half")
        if ins.op0_kind == OK.MEMORY:
            X.store(st, ins, lanes(st.vreg(ins.op1_register), 64)[high])
            return X._fall(ins)
        parts = lanes(st.vreg(ins.op1_register), 64)
        parts[high] = X.load(st, ins)
        return _put(st, ins, parts)
    return run


def _high_to_low(st, ins):
    """vmovhlps"""
    require(X.vex(ins), "only VEX forms of moves to one half")
    return _put(st, ins, [extract(127, 64, st.vreg(ins.op2_register)), extract(127, 64, st.vreg(ins.op1_register))])


def _least_word(st, ins):
    """vphminposuw: the least of eight words without a sign, behind it the number of the first lane that holds it, then zeros. `reduce_isa.agree`
    has both solvers compare this with a second one and with the definition."""
    require(X.vex(ins), "only VEX forms")
    words = lanes(X._vec_source(st, ins, 1, 128), 16)
    least, at = words[0], bv(0, 3)
    for i, x in enumerate(words[1:], 1):
        less = z.ULT(x, least)
        least, at = z.If(less, x, least), z.If(less, bv(i, 3), at)
    st.set_vreg(ins.op0_register, z.Concat(bv(0, 109), at, least), True)
    return X._fall(ins)


def _sign_test(w):
    """vtestps, vtestpd: like vptest, but only the highest bit of each lane counts."""
    def run(st, ins):
        bits = X.op_bits(ins, 0)
        a, b = st.vreg(ins.op0_register), X._vec_source(st, ins, 1, bits, 1)
        top = bv(sum(1 << i for i in range(w - 1, bits, w)), bits)
        st.set_flag("ZF", a & b & top == bv(0, bits))
        st.set_flag("CF", ~a & b & top == bv(0, bits))
        for f in ("OF", "AF", "PF", "SF"):
            st.set_flag(f, z.BoolVal(False))
        return X._fall(ins)
    return run


SECOND = (iced.Register.AH, iced.Register.BH, iced.Register.CH, iced.Register.DH)


def _second_byte(plain):
    """movzx, and AH, BH, CH, DH as its source: bits 8 to 15 of RAX, RBX, RCX, RDX. LLVM likes `movzx edx, dh` for the upper half of a mask."""
    def run(st, ins):
        if ins.op1_kind != OK.REGISTER or ins.op1_register not in SECOND:
            return plain(st, ins)
        require(iced.RegisterExt.size(ins.op0_register) == 4, "a second byte goes to 32 bits")
        st.set_reg(ins.op0_register, X.widen(extract(15, 8, st.reg(iced.RegisterExt.full_register(ins.op1_register))), 24, False))
        return X._fall(ins)
    return run


# The eight instructions of AVX2 that load elements from places of their own. strided_isa.py has the witnesses: this processor and x86-model.
R, NUMBER = iced.Register, iced.RegisterExt.number
# {mnemonic: (bits of an index, bits of an element)}
GATHERS = {M.VPGATHERDD: (32, 32), M.VPGATHERDQ: (32, 64), M.VPGATHERQD: (64, 32), M.VPGATHERQQ: (64, 64),
           M.VGATHERDPS: (32, 32), M.VGATHERDPD: (32, 64), M.VGATHERQPS: (64, 32), M.VGATHERQPD: (64, 64)}


def _register_bits(reg):
    return 8 * iced.RegisterExt.size(reg)


def gather_count(ins):
    """How many elements the instruction loads at most"""
    index, element = GATHERS[ins.mnemonic]
    return min(_register_bits(ins.op0_register) // element, _register_bits(ins.memory_index) // index)


def gather_distinct(ins):
    """No two of destination, index and mask are the same register."""
    return len({NUMBER(r) for r in (ins.op0_register, ins.memory_index, ins.op2_register)}) == 3


def gather(signed=True, clear=True, above=True):
    """Lane i of the destination takes the element at base + sext64(index[i]) * scale + displacement if the highest bit of lane i of the mask is set, and
    stays otherwise. The mask is zero afterwards, and so is everything of the destination above the last lane. Every lane that may be loaded asks the
    memory for permission, also if its mask is a symbol. The arguments are for `strided_isa.wrong` only."""
    def run(st, ins):
        w, element = GATHERS[ins.mnemonic]
        require(ins.encoding == iced.EncodingKind.VEX and ins.is_vsib and ins.op_count == 3, "not a gather of AVX2")
        require(gather_distinct(ins), "#UD: two of destination, index and mask are the same register")
        require(ins.segment_prefix == R.NONE, "segment override")
        require(iced.RegisterExt.is_gpr64(ins.memory_base) and ins.memory_base != R.RSP, "a gather needs a base register of 64 bits that is not rsp")
        require(iced.MemorySizeExt.size(ins.memory_size) * 8 == element, "element width")
        base, n = st.reg(ins.memory_base) + bv(ins.memory_displacement), gather_count(ins)
        old, masks = lanes(st.vreg(ins.op0_register), element), lanes(st.vreg(ins.op2_register), element)
        places, out = lanes(st.vreg(ins.memory_index), w)[:n], []
        for i in range(n):
            wanted = z.simplify(X.msb(masks[i]))
            if z.is_false(wanted):
                out.append(old[i])
                continue
            index = places[i] if w == 64 else (z.SignExt if signed else z.ZeroExt)(32, places[i])
            st.trace.mem.append(("r", element // 8))
            got = st.env.load(st, st.tidy(base + index * bv(ins.memory_index_scale)), element // 8, 1, ins.ip)
            out.append(got if z.is_true(wanted) else z.If(wanted, got, old[i]))
        out += [bv(0, element) if above else x for x in old[n:]]
        st.set_vreg(ins.op0_register, from_bytes(out), True)
        if clear:
            st.set_vreg(ins.op2_register, bv(0, _register_bits(ins.op2_register)), True)
        else:
            st.set_vreg(ins.op2_register, from_bytes(masks), True)
        return X._fall(ins)
    return run


_one_place = X.footprint


def footprint(ins, trace):
    """iced-x86 lists the memory of a gather once, with a vector as its index. The rule loads one element after the other."""
    if ins.mnemonic in GATHERS:
        one = ("r", iced.MemorySizeExt.size(ins.memory_size))
        require(len(trace.mem) <= gather_count(ins) and all(m == one for m in trace.mem), "a gather loads more than its lanes")
        whole, trace = trace, X.Trace()
        for name in X.Trace.__slots__:
            setattr(trace, name, getattr(whole, name))
        trace.mem = [one]
    return _one_place(ins, trace)


footprint._handles_gather = True  # whoever else has one for them must not put it on top of this: the list would be shortened twice


def _install():
    """All rules that the proofs of this package need, here and nowhere else: what an instruction means does not depend on what was imported before.
    ifconv_isa, reduce_isa, bitops_isa, strided_isa and dynout_isa only look at these, in other words, and put nothing on top."""
    shifts = {"SLL": lambda x, k: x << k, "SRL": z.LShR, "SRA": lambda x, k: x >> k}
    replaced = {getattr(M, f"{v}P{op}{n}"): (w, run) for op, run in shifts.items() for n, w in (("W", 16), ("D", 32), ("Q", 64)) for v in ("", "V") if op + n != "SRAQ"}
    replaced = {k: _by_count(w, op, X._EXEC[k]) for k, (w, op) in replaced.items()}
    replaced[M.MOVZX] = _second_byte(X._EXEC[M.MOVZX])
    X._EXEC.update(replaced)  # instead of those that only know immediates, or no second byte
    more = {M.VGF2P8MULB: _field_product, M.VINSERTPS: _insert_single, M.VEXTRACTPS: X._EXEC[M.VPEXTRD], M.VPERMILPS: _permute_inside(32), M.VPERMILPD: _permute_inside(64),
            M.VPSIGNB: _with_sign(8), M.VPSIGNW: _with_sign(16), M.VPSIGND: _with_sign(32),
            M.VPMASKMOVD: _masked_move(32), M.VPMASKMOVQ: _masked_move(64), M.VMASKMOVPS: _masked_move(32), M.VMASKMOVPD: _masked_move(64),
            M.VTESTPS: _sign_test(32), M.VTESTPD: _sign_test(64), M.VMOVDDUP: _duplicate(64, False), M.VMOVHLPS: _high_to_low, M.VPHMINPOSUW: _least_word, **dict.fromkeys(GATHERS, gather()),
            M.VMOVLPS: _move_half(0), M.VMOVLPD: _move_half(0), M.VMOVHPS: _move_half(1), M.VMOVHPD: _move_half(1),
            M.VPERMD: _permute(32), M.VPERMPS: _permute(32), M.VPERM2I128: _halves, M.VPERM2F128: _halves, M.VPDPWSSD: _dot,
            M.VPMULHW: _high(True), M.VPMULHUW: _high(False), M.VPMULHRSW: _rounded, M.VPAVGB: _mean(8), M.VPAVGW: _mean(16), M.VPMULDQ: _signed_product,
            M.VMOVSLDUP: _duplicate(32, False), M.VMOVSHDUP: _duplicate(32, True),
            M.VCVTDQ2PS: _convert("sitofp", 32, 32), M.VCVTDQ2PD: _convert("sitofp", 32, 64), M.VCVTPS2PD: _convert("fpext", 32, 64), M.VCVTPD2PS: _convert("fptrunc", 64, 32),
            M.VUNPCKLPS: X._binary(X._unpack(32, False)), M.VUNPCKHPS: X._binary(X._unpack(32, True)), M.VUNPCKLPD: X._binary(X._unpack(64, False)), M.VUNPCKHPD: X._binary(X._unpack(64, True))}
    for w, d in ((32, "D"), (64, "Q")):
        more[getattr(M, "VPSLLV" + d)] = _variable(w, lambda x, k: x << k)
        more[getattr(M, "VPSRLV" + d)] = _variable(w, z.LShR)
    more[M.VPSRAVD] = _variable(32, lambda x, k: x >> k)
    for w, n in ((8, "B"), (16, "W"), (32, "D")):
        more[getattr(M, "VPABS" + n)] = _absolute(w)
        if w < 32:
            for op, name in (("add", "VPADD"), ("sub", "VPSUB")):
                more[getattr(M, name + "S" + n)] = _saturated(w, op, True)
                more[getattr(M, name + "US" + n)] = _saturated(w, op, False)
    for w, p in ((32, "S"), (64, "D")):
        for name in ("add", "sub", "mul", "div"):
            more[getattr(M, f"V{name.upper()}P{p}")] = _packed("f" + name, w)
            more[getattr(M, f"V{name.upper()}S{p}")] = _single("f" + name, w)
        more[getattr(M, "VSQRTP" + p)] = _root(w)
        more[getattr(M, "VCMPP" + p)] = _compare(w)
        more[getattr(M, "VMINP" + p)], more[getattr(M, "VMAXP" + p)] = _extreme(True, w), _extreme(False, w)
        more[getattr(M, "VBLENDVP" + p)] = _blend(w)
        more[getattr(M, "VBLENDP" + p)] = binary_check._select(w)
        for name in ("add", "sub"):
            more[getattr(M, f"VH{name.upper()}P{p}")] = _horizontal("f" + name, w)
        for order in ("132", "213", "231"):
            for name, signs in (("MADD", (False, False)), ("MSUB", (False, True)), ("NMADD", (True, False)), ("NMSUB", (True, True))):
                more[getattr(M, f"VF{name}{order}P{p}")] = _fused(order, w, *signs)
    for k, run in more.items():
        X._EXEC.setdefault(k, run)
    if not getattr(X.footprint, "_handles_gather", False):
        X.footprint = footprint
    return {k for k, run in more.items() if X._EXEC[k] is run} | set(replaced)


ADDED = _install()
FLOAT = {k for k in ADDED if re.search(r"^VH?(ADD|SUB|MUL|DIV|SQRT|MIN|MAX|CMP)[PS][SD]$|^VCVT|^VFN?M(ADD|SUB)", X.MNEMONIC.get(k, ""))}  # functions without a meaning


# -- which rules these are ------------------------------------------------------------------------------------------------

_CODES = {}  # {id: (code, its hash)}. Code never changes: whoever puts another function somewhere brings other code


def _code(c):
    if id(c) not in _CODES:
        parts = [c.co_name, c.co_code.hex(), c.co_exceptiontable.hex(), c.co_flags, c.co_argcount, c.co_posonlyargcount, c.co_kwonlyargcount, c.co_names, c.co_varnames, c.co_freevars, c.co_cellvars, _cells(c.co_consts)]
        _CODES[id(c)] = c, hashlib.sha256(repr(parts).encode()).hexdigest()
    return _CODES[id(c)][1]


def _cells(x, above=()):
    """What a rule is made of, as text that is the same in every process: its code, and all that it was given when it was made, one inside of the other. Nothing in it is
    an address, and a thing that this knows no text for is an error."""
    if x is None or x is Ellipsis or isinstance(x, (bool, int, float, str, bytes)):
        return f"{type(x).__name__} {x!r}"
    if isinstance(x, types.CodeType):
        return f"code {_code(x)}"
    if isinstance(x, Path):
        return f"path {_where(x)}"
    if id(x) in above:
        return f"above {len(above) - above.index(id(x))}"
    more = lambda y: _cells(y, (*above, id(x)))  # noqa: E731
    if isinstance(x, types.FunctionType):
        inside = []
        for name, cell in zip(x.__code__.co_freevars, x.__closure__ or ()):
            try:
                inside.append((name, more(cell.cell_contents)))
            except ValueError:  # nothing in it yet
                inside.append((name, None))
        return f"function {x.__module__} {x.__qualname__} {_code(x.__code__)} {inside} {more(x.__defaults__)} {more(x.__kwdefaults__)}"
    if isinstance(x, (tuple, list)):
        return f"{type(x).__name__} {[more(y) for y in x]}"
    if isinstance(x, (set, frozenset)):
        return f"{type(x).__name__} {sorted(more(y) for y in x)}"
    if isinstance(x, dict):
        return f"dict {sorted((more(k), more(v)) for k, v in x.items())}"
    if isinstance(x, types.ModuleType):
        return f"module {x.__name__}"
    if isinstance(x, (type, types.BuiltinFunctionType)):
        return f"{type(x).__name__} {x.__module__} {x.__qualname__}"
    if isinstance(x, types.MethodType):
        return f"method {more(x.__func__)} {more(x.__self__)}"
    if z.is_expr(x):
        return f"term {x.sexpr()}"
    if hasattr(x, "__dict__"):
        return f"object {type(x).__module__} {type(x).__qualname__} {more(vars(x))}"
    raise TypeError(f"a rule that is made of a {type(x).__name__}")


def _where(f):
    """Another worktree has the same file in another place."""
    return str(f.relative_to(ROOT)) if f.is_relative_to(ROOT) else f.name


def functions_of(module):
    """Every function that this module has now, also those inside of its classes, as [(name, `_cells`)]. A helper that somebody has replaced is another one. One that is made
    of things without a text is another one each time."""
    out = []

    def add(name, f):
        try:
            out.append((name, _cells(f)))
        except TypeError:
            out.append((name, os.urandom(16).hex()))
    for name, x in list(vars(module).items()):
        if isinstance(x, type) and x.__module__ == module.__name__:
            for k, f in vars(x).items():
                if isinstance(f, types.FunctionType):
                    add(f"{name}.{k}", f)
        elif isinstance(x, types.FunctionType):
            add(name, x)
    return sorted(out)


def rules_digest():
    """What all instructions mean, right now: every rule in `X._EXEC` with what it was made from, every function of the modules that they come from, and every file
    behind them, with `meaning` and `turns`. Worked out again each time, because anybody may put another rule there while the program runs. It is part of the key of every
    proof: what was proved about other rules is not found again."""
    h, files, modules = hashlib.sha256(), {__file__, turns.__file__, str(Path(__file__).with_name("meaning.py"))}, {__name__, turns.__name__, X.__name__}
    for name, rule in sorted((X.MNEMONIC.get(m, str(m)), f"{f.__module__} {f.__qualname__} {_cells(f)}") for m, f in X._EXEC.items()):
        h.update(f"{name} {rule}\n".encode())
    for f in X._EXEC.values():
        modules.add(f.__module__)
        if isinstance(f, types.FunctionType):
            files.add(f.__code__.co_filename)
    for name in sorted(modules & set(sys.modules)):
        h.update(f"{name} {functions_of(sys.modules[name])}\n".encode())
        if getattr(sys.modules[name], "__file__", None):
            files.add(sys.modules[name].__file__)
    for f in sorted({Path(f).resolve() for f in files if Path(f).exists()}, key=_where):
        h.update(f"{_where(f)} {hashlib.sha256(f.read_bytes()).hexdigest()}\n".encode())
    return h.hexdigest()


# -- blocks as machine code -----------------------------------------------------------------------------------------------

def run(*command, **more):
    r = subprocess.run([str(x) for x in command], capture_output=True, **more)
    if r.returncode:
        raise SystemExit(f"{command[0]}: {r.stderr.decode(errors='replace')[-2000:]}")
    return r.stdout


def compiled(path, names=None):
    """{function: machine code with the constants behind it} for the module of blocks at `path`, as LLVM compiles it for this
    processor. The target features stand in the functions, so both flavours of a build have blocks of their own."""
    text = Path(path).read_bytes()
    store = OUT / "blocks" / hashlib.sha256(text + Path(__file__).read_bytes()).hexdigest()[:24]
    names = [n for n in re.findall(r"^define [^@]*@(pare_ext_\w+)\(", text.decode(), re.M) if names is None or n in names]
    todo = [n for n in names if not (store / n).exists()]
    if todo:
        store.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            run(kernels.LLVM / "opt", "-passes=default<O3>", path, "-o", d / "k.bc")
            run(kernels.LLVM / "llc", "-O3", "-function-sections", "-filetype=obj", d / "k.bc", "-o", d / "k.o")
            for n in todo:
                (d / "one.ld").write_text("SECTIONS { .text 0 : SUBALIGN(32) { *(.text.%s) *(.rodata*) } /DISCARD/ : { *(*) } }" % n)
                run("ld", "--unresolved-symbols=ignore-all", "-T", d / "one.ld", "-e", n, d / "k.o", "-o", d / "k.elf")  # what it calls is not here, see `usable`
                run("objcopy", "-O", "binary", "--only-section=.text", d / "k.elf", d / "k.bin")
                stripped = strip_unreferenced_rodata((d / "k.bin").read_bytes())
                fd, part = tempfile.mkstemp(dir=store, prefix=f".{n}.")
                try:
                    with os.fdopen(fd, "wb") as f:
                        f.write(stripped)
                    os.replace(part, store / n)
                except BaseException:
                    Path(part).unlink(missing_ok=True)
                    raise
    return {n: (store / n).read_bytes() for n in names}


_INFO = iced.InstructionInfoFactory()
_READ = (iced.OpAccess.READ, iced.OpAccess.READ_WRITE, iced.OpAccess.COND_READ, iced.OpAccess.READ_COND_WRITE)
_WRITE = (iced.OpAccess.WRITE, iced.OpAccess.READ_WRITE, iced.OpAccess.COND_WRITE, iced.OpAccess.READ_COND_WRITE)
_PURE_READ = (iced.OpAccess.READ, iced.OpAccess.COND_READ)
_ALIGNED_LOADS = frozenset((M.MOVDQA, M.VMOVDQA, M.MOVAPS, M.VMOVAPS, M.MOVAPD, M.VMOVAPD))
_UNALIGNED_LEGACY_16 = frozenset((M.MOVDQU, M.MOVUPS, M.MOVUPD, M.LDDQU))
_FLOW = iced.FlowControl


def strip_unreferenced_rodata(code):
    """Canonicalize a linked block binary by stripping unreferenced `.rodata` and compacting only referenced
    RIP-relative read-only constants into 32-byte-aligned slots in first-seen IP order, patching `disp32` in place.

    Falls back conservatively to returning raw `code` untouched whenever control flow is unexpected (calls,
    indirect/out-of-range branches, tail-call jumps to 0), any RIP-relative `LEA` or write appears, an aligned
    instruction targets a misaligned address, or post-patch decode self-verification fails.
    """
    if not isinstance(code, (bytes, bytearray)) or not code:
        return code
    raw = bytes(code)
    n_bytes = len(raw)
    insns, work, has_return = {}, [0], False
    while work:
        ip = work.pop()
        if ip in insns:
            continue
        if not (0 <= ip < n_bytes):
            return raw
        dec = iced.Decoder(64, raw[ip:min(n_bytes, ip + 15)], ip=ip)
        ins = dec.decode()
        if ins.is_invalid or ins.len <= 0 or ip + ins.len > n_bytes:
            return raw
        insns[ip] = (ins, dec.get_constant_offsets(ins))
        if len(insns) > 5000:
            return raw
        fc = ins.flow_control
        if fc == _FLOW.RETURN:
            has_return = True
        elif fc == _FLOW.NEXT:
            work.append(ins.next_ip)
        elif fc == _FLOW.UNCONDITIONAL_BRANCH:
            if ins.op0_kind != OK.NEAR_BRANCH64:
                return raw
            target = ins.near_branch_target
            if target <= 0 or target >= n_bytes:
                return raw
            work.append(target)
        elif fc == _FLOW.CONDITIONAL_BRANCH:
            if ins.op0_kind != OK.NEAR_BRANCH64:
                return raw
            target = ins.near_branch_target
            if target <= 0 or target >= n_bytes:
                return raw
            work.append(target)
            work.append(ins.next_ip)
        else:
            return raw
    if not has_return or not insns:
        return raw
    ordered = sorted(insns.values(), key=lambda p: p[0].ip)
    for (a, _), (b, _) in zip(ordered, ordered[1:]):
        if a.next_ip > b.ip:
            return raw
    code_end = ordered[-1][0].next_ip

    refs = []
    for ins, offsets in ordered:
        if not (ins.is_ip_rel_memory_operand or ins.memory_base in (iced.Register.RIP, iced.Register.EIP)):
            continue
        if not ins.is_ip_rel_memory_operand or ins.memory_base != iced.Register.RIP:
            return raw
        if ins.mnemonic == M.LEA or ins.is_vsib or ins.memory_index != iced.Register.NONE or ins.segment_prefix != iced.Register.NONE:
            return raw
        if ins.encoding not in (iced.EncodingKind.VEX, iced.EncodingKind.LEGACY):
            return raw
        mems = _INFO.info(ins).used_memory()
        if len(mems) != 1 or mems[0].access not in _PURE_READ:
            return raw
        size = iced.MemorySizeExt.size(ins.memory_size)
        if size not in (1, 2, 4, 8, 16, 32):
            return raw
        target = ins.ip_rel_memory_address
        if target < code_end or target + size > n_bytes:
            return raw
        if ins.mnemonic in _ALIGNED_LOADS:
            req_align = size
        elif ins.encoding == iced.EncodingKind.LEGACY and size == 16 and ins.mnemonic not in _UNALIGNED_LEGACY_16:
            req_align = 16
        else:
            req_align = 1
        if req_align > 1 and target % req_align != 0:
            return raw
        if not offsets.has_displacement or offsets.displacement_size != 4:
            return raw
        disp_pos = ins.ip + offsets.displacement_offset
        if disp_pos < ins.ip or disp_pos + 4 > ins.next_ip:
            return raw
        if ins.next_ip + struct.unpack_from("<i", raw, disp_pos)[0] != target:
            return raw
        refs.append((ins, disp_pos, size, raw[target:target + size]))

    if not refs:
        return raw[:code_end]

    rodata_base = (code_end + 31) & ~31
    out = bytearray(raw[:code_end])
    slots = {}
    for ins, disp_pos, _size, data in refs:
        at = slots.get(data)
        if at is None:
            pad = (-len(out)) & 31
            if pad:
                out.extend(b"\x00" * pad)
            at = len(out)
            slots[data] = at
            out.extend(data)
        new_disp = at - ins.next_ip
        if not (-0x80000000 <= new_disp <= 0x7FFFFFFF):
            return raw
        struct.pack_into("<i", out, disp_pos, new_disp)
    result = bytes(out)

    # Self-check: every patched instruction decodes to the exact same opcode/length and reads byte-identical constant data.
    for ins, _disp_pos, size, data in refs:
        chk = iced.Decoder(64, result[ins.ip:min(len(result), ins.ip + 15)], ip=ins.ip).decode()
        if chk.is_invalid or chk.code != ins.code or chk.len != ins.len or not chk.is_ip_rel_memory_operand:
            return raw
        at = chk.ip_rel_memory_address
        if at < rodata_base or at + size > len(result) or result[at:at + size] != data:
            return raw
    return result


def decode(code):
    """The instructions up to the return. Blocks have no branches."""
    out = []
    for ins in iced.Decoder(64, code, ip=0):
        if ins.is_invalid:
            raise ValueError("a block that cannot be decoded")
        if ins.flow_control == iced.FlowControl.RETURN:
            return out
        if ins.flow_control != iced.FlowControl.NEXT:
            raise ValueError("a block with a branch")
        out.append(ins)
    raise ValueError("a block without an end")


def usable(turn, codes):
    """A turn of a survey without the blocks that LLVM has made a call or a branch of. Many turns that all write one value are a call of `memset`:
    nothing can be proved about that here, and nothing is gained by it."""
    def straight(name):
        try:
            return decode(codes[name]) is not None
        except ValueError:
            return False
    return {**turn, "blocks": [b if not isinstance(b, dict) or all(straight(b[k]) for k in ("name", "fold") if k in b) else f"{b['lanes']} turns at once are a call or have a branch"
                               for b in turn["blocks"]]}


def cost(code, streams):
    """Instructions of a block that have to be done again for every block. What only depends on constants, on tables and on numbers
    from before the loop is computed in front of it, or folded into an operand, as long as there are registers."""
    ins = decode(code)
    base = iced.RegisterExt.full_register
    moving = {base(r) for r in (iced.Register.RSI, iced.Register.RDX, iced.Register.RCX, iced.Register.R8, iced.Register.R9)[:streams]}
    out = 0
    for i in ins:
        if i.mnemonic in (M.VZEROUPPER, M.NOP, M.PUSH, M.POP):
            continue
        used = _INFO.info(i).used_registers()
        reads, writes = {base(u.register) for u in used if u.access in _READ}, {base(u.register) for u in used if u.access in _WRITE}
        if reads & moving or any(m.access in _WRITE for m in _INFO.info(i).used_memory()):
            out += 1
            moving |= writes
        else:
            moving -= writes
    return out


def census(folder):
    """mnemonic -> how often, over all blocks of a survey, for those without a meaning here."""
    out = collections.Counter()
    for m in kernels.survey(folder):
        if m["blocks"].exists():
            for n, code in compiled(m["blocks"]).items():
                out.update(X.MNEMONIC.get(i.mnemonic, "?") for i in decode(code) if not X.modelled(i))
    return out


@functools.lru_cache(None)
def quiet():
    ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)  # PR_SET_DUMPABLE, 0

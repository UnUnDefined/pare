"""Hand-written x86-64 semantics for the instructions the codec kernels use.

This file is trusted: both solvers are handed formulas it produces, so two solvers
do not protect against a mistake here.  Three independent checks stand against it:

  * `footprint`: after every executed instruction the registers, flags and memory
    widths this model touched are compared with iced-x86's own operand database.
    A register read that was never written, a byte load modelled where the
    encoding says word, or a dropped index register is a mismatch and a rejection.
  * `tools/test_pare_x86_codec_opt.py` executes every distinct kernel instruction
    natively from random register, flag and memory states and compares all 16
    general registers, all 16 ymm registers, the status flags and the bytes
    written with this model's values.
  * the kernels as a whole are run natively against guard pages.

Anything not listed in `_EXEC` is rejected, never approximated.
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Sequence, Tuple

import iced_x86 as iced
import z3 as z

MASK64 = (1 << 64) - 1
RAX, RCX, RDX, RBX, RSP, RBP, RSI, RDI = range(8)
R8, R9, R10, R11, R12, R13, R14, R15 = range(8, 16)
CALLEE_SAVED = (RBX, RSP, RBP, R12, R13, R14, R15)
GPR_NAMES = ("rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi",
             "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15")
FLAGS = ("CF", "PF", "AF", "ZF", "SF", "OF")
_FLAG_BITS = {"CF": iced.RflagsBits.CF, "PF": iced.RflagsBits.PF, "AF": iced.RflagsBits.AF,
              "ZF": iced.RflagsBits.ZF, "SF": iced.RflagsBits.SF, "OF": iced.RflagsBits.OF}
_KNOWN_FLAG_MASK = sum(_FLAG_BITS.values())

MNEMONIC = {v: k for k, v in vars(iced.Mnemonic).items() if isinstance(v, int)}
_REG = iced.RegisterExt
_OK = iced.OpKind
_CC = iced.ConditionCode


class Reject(ValueError):
    """The code is outside the model, or a check failed.  Never a soft warning."""


def require(test: bool, why: str) -> None:
    if not test:
        raise Reject(why)


def conj(*parts) -> z.BoolRef:
    """A conjunction that is never a one-argument `and`: Bitwuzla's reader refuses those."""
    return z.BoolVal(True) if not parts else parts[0] if len(parts) == 1 else z.And(*parts)


def disj(*parts) -> z.BoolRef:
    return z.BoolVal(False) if not parts else parts[0] if len(parts) == 1 else z.Or(*parts)


def bv(value: int, bits: int = 64) -> z.BitVecNumRef:
    return z.BitVecVal(value & ((1 << bits) - 1), bits)


def byte_of(value: z.BitVecRef, i: int) -> z.BitVecRef:
    return z.Extract(8 * i + 7, 8 * i, value)


def from_bytes(parts: Sequence[z.BitVecRef]) -> z.BitVecRef:
    """Little-endian: parts[0] is the lowest byte."""
    return parts[0] if len(parts) == 1 else z.Concat(*reversed(list(parts)))


def msb(value: z.BitVecRef) -> z.BoolRef:
    n = value.size()
    return z.Extract(n - 1, n - 1, value) == bv(1, 1)


def parity(value: z.BitVecRef) -> z.BoolRef:
    low = z.Extract(7, 0, value)
    x = low ^ z.LShR(low, 4)
    x = x ^ z.LShR(x, 2)
    x = x ^ z.LShR(x, 1)
    return z.Extract(0, 0, x) == bv(0, 1)


class Trace:
    """What one instruction touched, for the comparison with iced-x86."""

    __slots__ = ("r", "w", "mem", "fr", "fw", "fu")

    def __init__(self) -> None:
        self.r: set = set()
        self.w: set = set()
        self.mem: List[Tuple[str, int]] = []
        self.fr: set = set()
        self.fw: set = set()
        self.fu: set = set()


class State:
    """Sixteen 64-bit registers, sixteen 256-bit registers, six status flags."""

    def __init__(self, gpr, vec, flags, env, dirty=False):
        self.gpr: List[z.BitVecRef] = list(gpr)
        self.vec: List[z.BitVecRef] = list(vec)
        self.flags: Dict[str, z.BoolRef] = dict(flags)
        self.env = env
        self.dirty = dirty          # a ymm register was written since the last vzeroupper
        self.pc: List[z.BoolRef] = []
        self.trace = Trace()

    def fork(self) -> "State":
        other = State(self.gpr, self.vec, self.flags, self.env.fork(), self.dirty)
        other.pc = list(self.pc)
        return other

    def tidy(self, value):
        """The environment decides whether, and on whose authority, a term is folded."""
        return self.env.tidy(value)

    # -- general registers -------------------------------------------------
    def reg(self, reg: int) -> z.BitVecRef:
        require(_REG.is_gpr(reg), f"not a general register: {reg}")
        full = _REG.number(reg)
        size = _REG.size(reg)
        require(size in (1, 4, 8), "16-bit and high-byte registers are not modelled")
        if size == 1:
            require(reg not in (iced.Register.AH, iced.Register.BH, iced.Register.CH,
                                iced.Register.DH), "high-byte register")
        self.trace.r.add(("g", full))
        value = self.gpr[full]
        return value if size == 8 else z.Extract(size * 8 - 1, 0, value)

    def set_reg(self, reg: int, value: z.BitVecRef) -> None:
        require(_REG.is_gpr(reg), f"not a general register: {reg}")
        full = _REG.number(reg)
        size = _REG.size(reg)
        require(size in (4, 8) and value.size() == size * 8, "register write width")
        self.trace.w.add(("g", full))
        self.gpr[full] = self.tidy(value if size == 8 else z.ZeroExt(32, value))

    # -- vector registers --------------------------------------------------
    def vreg(self, reg: int) -> z.BitVecRef:
        require(_REG.is_xmm(reg) or _REG.is_ymm(reg), "not an xmm/ymm register")
        n = _REG.number(reg)
        require(n < 16, "xmm16+ needs EVEX")
        self.trace.r.add(("v", n))
        return self.vec[n] if _REG.is_ymm(reg) else z.Extract(127, 0, self.vec[n])

    def set_vreg(self, reg: int, value: z.BitVecRef, vex: bool) -> None:
        require(_REG.is_xmm(reg) or _REG.is_ymm(reg), "not an xmm/ymm register")
        n = _REG.number(reg)
        require(n < 16, "xmm16+ needs EVEX")
        self.trace.w.add(("v", n))
        if _REG.is_ymm(reg):
            require(vex and value.size() == 256, "ymm write")
            self.vec[n] = self.tidy(value)
            self.dirty = True
        else:
            require(value.size() == 128, "xmm write")
            # VEX.128 zeroes bits 255:128; a legacy encoding leaves them alone.
            upper = bv(0, 128) if vex else z.Extract(255, 128, self.vec[n])
            self.vec[n] = self.tidy(z.Concat(upper, value))

    # -- flags ---------------------------------------------------------------
    def flag(self, name: str) -> z.BoolRef:
        self.trace.fr.add(name)
        return self.flags[name]

    def set_flag(self, name: str, value: Optional[z.BoolRef]) -> None:
        if value is None:
            self.trace.fu.add(name)
            self.flags[name] = self.env.fresh_bool("undef_" + name)
        else:
            self.trace.fw.add(name)
            self.flags[name] = self.tidy(value)

    def result_flags(self, result: z.BitVecRef) -> None:
        self.set_flag("ZF", result == bv(0, result.size()))
        self.set_flag("SF", msb(result))
        self.set_flag("PF", parity(result))


# ---------------------------------------------------------------------------
# Operands
# ---------------------------------------------------------------------------


def effective_address(st: State, ins: iced.Instruction) -> z.BitVecRef:
    require(ins.segment_prefix == iced.Register.NONE, "segment override")
    require(not ins.is_vsib, "vector index")
    if ins.is_ip_rel_memory_operand:
        return st.env.code_address(ins.ip_rel_memory_address)
    base, index = ins.memory_base, ins.memory_index
    require(base != iced.Register.NONE or index != iced.Register.NONE, "absolute address")
    addr = bv(ins.memory_displacement)
    for reg, scale in ((base, 1), (index, ins.memory_index_scale)):
        if reg == iced.Register.NONE:
            continue
        require(_REG.is_gpr64(reg), "address register is not 64-bit")
        require(_REG.number(reg) not in (RSP, RBP), "stack-relative memory operand")
        term = st.reg(reg)
        addr = addr + (term if scale == 1 else term * bv(scale))
    return st.tidy(addr)


def mem_bytes(ins: iced.Instruction) -> int:
    n = iced.MemorySizeExt.size(ins.memory_size)
    require(n in (1, 2, 4, 8, 16, 32), f"memory operand of {n} bytes")
    return n


def load(st: State, ins: iced.Instruction, align: int = 1) -> z.BitVecRef:
    n = mem_bytes(ins)
    addr = effective_address(st, ins)
    st.trace.mem.append(("r", n))
    return st.env.load(st, addr, n, align, ins.ip)


def store(st: State, ins: iced.Instruction, value: z.BitVecRef, align: int = 1) -> None:
    n = mem_bytes(ins)
    require(value.size() == n * 8, "store width")
    addr = effective_address(st, ins)
    st.trace.mem.append(("w", n))
    st.env.store(st, addr, n, st.tidy(value), align, ins.ip)


def op_bits(ins: iced.Instruction, i: int) -> int:
    kind = ins.op_kind(i)
    if kind == _OK.REGISTER:
        return _REG.size(ins.op_register(i)) * 8
    if kind == _OK.MEMORY:
        return mem_bytes(ins) * 8
    raise Reject("operand has no size of its own")


def read_op(st: State, ins: iced.Instruction, i: int, bits: int) -> z.BitVecRef:
    kind = ins.op_kind(i)
    if kind == _OK.REGISTER:
        value = st.reg(ins.op_register(i))
    elif kind == _OK.MEMORY:
        value = load(st, ins)
    elif kind in (_OK.IMMEDIATE8, _OK.IMMEDIATE32, _OK.IMMEDIATE8TO32, _OK.IMMEDIATE8TO64,
                  _OK.IMMEDIATE32TO64, _OK.IMMEDIATE64):
        value = bv(ins.immediate(i), bits)     # iced sign-extends the "TO" kinds
    else:
        raise Reject(f"operand kind {kind}")
    require(value.size() == bits, "operand width")
    return value


def vex(ins: iced.Instruction) -> bool:
    require(ins.encoding in (iced.EncodingKind.VEX, iced.EncodingKind.LEGACY), "encoding")
    return ins.encoding == iced.EncodingKind.VEX


def condition(st: State, cc: int) -> z.BoolRef:
    f = st.flag
    if cc in (_CC.E, _CC.NE):
        value = f("ZF")
    elif cc in (_CC.B, _CC.AE):
        value = f("CF")
    elif cc in (_CC.BE, _CC.A):
        value = z.Or(f("CF"), f("ZF"))
    elif cc in (_CC.S, _CC.NS):
        value = f("SF")
    elif cc in (_CC.O, _CC.NO):
        value = f("OF")
    elif cc in (_CC.P, _CC.NP):
        value = f("PF")
    elif cc in (_CC.L, _CC.GE):
        value = f("SF") != f("OF")
    elif cc in (_CC.LE, _CC.G):
        value = z.Or(f("ZF"), f("SF") != f("OF"))
    else:
        raise Reject(f"condition code {cc}")
    negated = cc in (_CC.NE, _CC.AE, _CC.A, _CC.NS, _CC.NO, _CC.NP, _CC.GE, _CC.G)
    return st.tidy(z.Not(value) if negated else value)


# ---------------------------------------------------------------------------
# Integer instructions
# ---------------------------------------------------------------------------

Next = List[Tuple[Optional[z.BoolRef], object]]


def _fall(ins: iced.Instruction) -> Next:
    return [(None, ins.next_ip)]


def _write_int(st: State, ins: iced.Instruction, value: z.BitVecRef) -> None:
    if ins.op0_kind == _OK.REGISTER:
        st.set_reg(ins.op0_register, value)
    else:
        store(st, ins, value)


def _add_flags(st: State, a, b, r) -> None:
    st.set_flag("CF", z.ULT(r, a))
    st.set_flag("OF", z.And(msb(a) == msb(b), msb(r) != msb(a)))
    st.set_flag("AF", z.Extract(4, 4, a ^ b ^ r) == bv(1, 1))
    st.result_flags(r)


def _sub_flags(st: State, a, b, r) -> None:
    st.set_flag("CF", z.ULT(a, b))
    st.set_flag("OF", z.And(msb(a) != msb(b), msb(r) != msb(a)))
    st.set_flag("AF", z.Extract(4, 4, a ^ b ^ r) == bv(1, 1))
    st.result_flags(r)


def _mov(st, ins) -> Next:
    if ins.op0_kind == _OK.MEMORY:                       # mov [m8], r8
        require(ins.op1_kind == _OK.REGISTER and mem_bytes(ins) == 1, "store form")
        store(st, ins, st.reg(ins.op1_register))
    else:
        bits = op_bits(ins, 0)
        require(bits in (32, 64), "mov width")
        st.set_reg(ins.op0_register, read_op(st, ins, 1, bits))
    return _fall(ins)


def _movzx(st, ins) -> Next:
    require(ins.op0_kind == _OK.REGISTER and ins.op1_kind == _OK.MEMORY, "movzx form")
    bits = op_bits(ins, 0)
    value = load(st, ins)
    st.set_reg(ins.op0_register, z.ZeroExt(bits - value.size(), value))
    return _fall(ins)


def _lea(st, ins) -> Next:
    require(_REG.is_gpr64(ins.op0_register), "lea width")
    st.set_reg(ins.op0_register, effective_address(st, ins))
    return _fall(ins)


def _arith(kind: str) -> Callable:
    def run(st, ins) -> Next:
        bits = op_bits(ins, 0)
        require(bits in (32, 64) and ins.op0_kind == _OK.REGISTER, f"{kind} form")
        if (kind == "xor" and ins.op1_kind == _OK.REGISTER
                and ins.op0_register == ins.op1_register):
            # The zeroing idiom.  The result does not depend on the register, and
            # iced-x86 agrees that it is not read.
            for name, value in (("CF", False), ("OF", False), ("SF", False),
                                ("ZF", True), ("PF", True)):
                st.set_flag(name, z.BoolVal(value))
            st.set_flag("AF", None)
            st.set_reg(ins.op0_register, bv(0, bits))
            return _fall(ins)
        a = read_op(st, ins, 0, bits)
        b = read_op(st, ins, 1, bits)
        if kind in ("add", "sub", "cmp"):
            r = a + b if kind == "add" else a - b
            (_add_flags if kind == "add" else _sub_flags)(st, a, b, r)
        else:
            r = {"or": a | b, "and": a & b, "xor": a ^ b, "test": a & b}[kind]
            st.set_flag("CF", z.BoolVal(False))
            st.set_flag("OF", z.BoolVal(False))
            st.set_flag("AF", None)
            st.result_flags(r)
        if kind not in ("cmp", "test"):
            st.set_reg(ins.op0_register, r)
        return _fall(ins)
    return run


def _unary(kind: str) -> Callable:
    def run(st, ins) -> Next:
        bits = op_bits(ins, 0)
        require(bits in (32, 64) and ins.op0_kind == _OK.REGISTER, f"{kind} form")
        a = st.reg(ins.op0_register)
        low = z.Extract(3, 0, a)
        if kind == "neg":
            r = -a
            st.set_flag("CF", a != bv(0, bits))
            st.set_flag("OF", a == bv(1 << (bits - 1), bits))
            st.set_flag("AF", low != bv(0, 4))
        elif kind == "inc":
            r = a + bv(1, bits)
            st.set_flag("OF", a == bv((1 << (bits - 1)) - 1, bits))
            st.set_flag("AF", low == bv(15, 4))
        else:
            r = a - bv(1, bits)
            st.set_flag("OF", a == bv(1 << (bits - 1), bits))
            st.set_flag("AF", low == bv(0, 4))
        st.result_flags(r)
        st.set_reg(ins.op0_register, r)
        return _fall(ins)
    return run


def _shl(st, ins) -> Next:
    bits = op_bits(ins, 0)
    require(bits in (32, 64) and ins.op0_kind == _OK.REGISTER, "shl form")
    require(ins.op1_kind == _OK.IMMEDIATE8, "shl by a register")
    count = ins.immediate(1) & (63 if bits == 64 else 31)
    a = st.reg(ins.op0_register)
    if count == 0:
        st.set_reg(ins.op0_register, a)
        return _fall(ins)
    r = a << bv(count, bits)
    carry = z.Extract(bits - count, bits - count, a) == bv(1, 1)
    st.set_flag("CF", carry)
    st.set_flag("OF", z.Xor(msb(r), carry) if count == 1 else None)
    st.set_flag("AF", None)
    st.result_flags(r)
    st.set_reg(ins.op0_register, r)
    return _fall(ins)


def _cmov(st, ins) -> Next:
    bits = op_bits(ins, 0)
    require(bits == 64 and ins.op1_kind == _OK.REGISTER, "cmov form")
    cond = condition(st, ins.condition_code)
    source = st.reg(ins.op1_register)
    old = st.reg(ins.op0_register)
    st.set_reg(ins.op0_register, z.If(cond, source, old))
    return _fall(ins)


def _jcc(st, ins) -> Next:
    cond = condition(st, ins.condition_code)
    return [(cond, ins.near_branch_target), (st.tidy(z.Not(cond)), ins.next_ip)]


def _jmp(st, ins) -> Next:
    require(ins.op0_kind == _OK.NEAR_BRANCH64, "indirect jump")
    return [(None, ins.near_branch_target)]


def _ret(st, ins) -> Next:
    require(ins.op_count == 0, "ret imm16")
    st.trace.r.add(("g", RSP))
    st.trace.w.add(("g", RSP))
    st.trace.mem.append(("r", 8))
    return [(None, "ret")]


def _nop(st, ins) -> Next:
    return _fall(ins)


# ---------------------------------------------------------------------------
# Vector instructions
# ---------------------------------------------------------------------------


def _vec_source(st, ins, i: int, bits: int, align: int = 1) -> z.BitVecRef:
    if ins.op_kind(i) == _OK.REGISTER:
        value = st.vreg(ins.op_register(i))
    else:
        require(ins.op_kind(i) == _OK.MEMORY, "vector source")
        value = load(st, ins, align)
    require(value.size() == bits, "vector operand width")
    return value


def _legacy_align(ins, i: int) -> int:
    """A 16-byte memory operand of a legacy-SSE instruction must be 16-aligned."""
    return 16 if (not vex(ins) and ins.op_kind(i) == _OK.MEMORY) else 1


def _movdq(aligned: bool) -> Callable:
    def run(st, ins) -> Next:
        if ins.op0_kind == _OK.MEMORY:
            value = st.vreg(ins.op1_register)
            store(st, ins, value, value.size() // 8 if aligned else 1)
        else:
            bits = _REG.size(ins.op0_register) * 8
            st.set_vreg(ins.op0_register,
                        _vec_source(st, ins, 1, bits, bits // 8 if aligned else 1), vex(ins))
        return _fall(ins)
    return run


def _movd_q(bits: int) -> Callable:
    def run(st, ins) -> Next:
        require(ins.op0_kind == _OK.REGISTER and _REG.is_xmm(ins.op0_register),
                "only the load forms of movd/movq are modelled")
        if ins.op1_kind == _OK.REGISTER:
            require(_REG.is_gpr(ins.op1_register) and _REG.size(ins.op1_register) * 8 == bits,
                    "movd/movq source register")
            value = st.reg(ins.op1_register)
        else:
            value = load(st, ins)
            require(value.size() == bits, "movd/movq memory width")
        st.set_vreg(ins.op0_register, z.ZeroExt(128 - bits, value), vex(ins))
        return _fall(ins)
    return run


def _three(st, ins) -> Tuple[z.BitVecRef, z.BitVecRef]:
    """(first source, second source) of a two-operand legacy or three-operand VEX form."""
    require(_REG.is_xmm(ins.op0_register), "128-bit form only")
    if vex(ins):
        require(ins.op_count == 3, "VEX operand count")
        return st.vreg(ins.op1_register), _vec_source(st, ins, 2, 128)
    require(ins.op_count == 2, "legacy operand count")
    return st.vreg(ins.op0_register), _vec_source(st, ins, 1, 128, _legacy_align(ins, 1))


def _punpckl(width: int) -> Callable:
    def run(st, ins) -> Next:
        a, b = _three(st, ins)
        parts = []
        for i in range(64 // width):
            parts.append(z.Extract(width * i + width - 1, width * i, a))
            parts.append(z.Extract(width * i + width - 1, width * i, b))
        st.set_vreg(ins.op0_register, z.Concat(*reversed(parts)), vex(ins))
        return _fall(ins)
    return run


def _por(st, ins) -> Next:
    a, b = _three(st, ins)
    st.set_vreg(ins.op0_register, a | b, vex(ins))
    return _fall(ins)


def shuffle_bytes(st: State, data: z.BitVecRef, control: z.BitVecRef) -> z.BitVecRef:
    """PSHUFB on each 128-bit lane: control bit 7 gives zero, else data[lane][control & 15]."""
    out = []
    for lane in range(0, data.size() // 8, 16):
        lane_bytes = [byte_of(data, lane + k) for k in range(16)]
        for i in range(16):
            c = st.tidy(byte_of(control, lane + i))
            if z.is_bv_value(c):
                value = c.as_long()
                out.append(bv(0, 8) if value & 0x80 else lane_bytes[value & 15])
                continue
            picked = lane_bytes[15]
            index = z.Extract(3, 0, c)
            for k in range(14, -1, -1):
                picked = z.If(index == bv(k, 4), lane_bytes[k], picked)
            out.append(z.If(z.Extract(7, 7, c) == bv(1, 1), bv(0, 8), picked))
    return from_bytes(out)


def _pshufb(st, ins) -> Next:
    dst = ins.op0_register
    bits = _REG.size(dst) * 8
    if vex(ins):
        require(ins.op_count == 3, "VEX operand count")
        data = st.vreg(ins.op1_register)
        control = _vec_source(st, ins, 2, bits)
    else:
        require(ins.op_count == 2 and bits == 128, "legacy pshufb form")
        data = st.vreg(dst)
        control = _vec_source(st, ins, 1, 128, _legacy_align(ins, 1))
    require(data.size() == bits, "pshufb width")
    st.set_vreg(dst, shuffle_bytes(st, data, control), vex(ins))
    return _fall(ins)


def _vinserti128(st, ins) -> Next:
    require(vex(ins) and _REG.is_ymm(ins.op0_register) and ins.op_count == 4, "vinserti128 form")
    base = st.vreg(ins.op1_register)
    part = _vec_source(st, ins, 2, 128)
    require(base.size() == 256, "vinserti128 source")
    if ins.immediate(3) & 1:
        value = z.Concat(part, z.Extract(127, 0, base))
    else:
        value = z.Concat(z.Extract(255, 128, base), part)
    st.set_vreg(ins.op0_register, value, True)
    return _fall(ins)


def _vpbroadcast(width: int) -> Callable:
    def run(st, ins) -> Next:
        require(vex(ins) and ins.op1_kind == _OK.MEMORY, "broadcast from a register")
        element = load(st, ins)
        require(element.size() == width, "broadcast element width")
        bits = _REG.size(ins.op0_register) * 8
        st.set_vreg(ins.op0_register, z.Concat(*([element] * (bits // width))), True)
        return _fall(ins)
    return run


def _vzeroupper(st, ins) -> Next:
    for n in range(16):
        st.vec[n] = st.tidy(z.ZeroExt(128, z.Extract(127, 0, st.vec[n])))
    st.dirty = False
    return _fall(ins)


_M = iced.Mnemonic
_EXEC: Dict[int, Callable] = {
    _M.MOV: _mov, _M.MOVZX: _movzx, _M.LEA: _lea,
    _M.ADD: _arith("add"), _M.SUB: _arith("sub"), _M.CMP: _arith("cmp"),
    _M.TEST: _arith("test"), _M.OR: _arith("or"), _M.AND: _arith("and"), _M.XOR: _arith("xor"),
    _M.NEG: _unary("neg"), _M.INC: _unary("inc"), _M.DEC: _unary("dec"),
    _M.SHL: _shl, _M.JMP: _jmp, _M.RET: _ret, _M.NOP: _nop,
    _M.MOVDQU: _movdq(False), _M.VMOVDQU: _movdq(False),
    _M.MOVDQA: _movdq(True), _M.VMOVDQA: _movdq(True),
    _M.MOVD: _movd_q(32), _M.VMOVD: _movd_q(32), _M.MOVQ: _movd_q(64), _M.VMOVQ: _movd_q(64),
    _M.PUNPCKLDQ: _punpckl(32), _M.VPUNPCKLDQ: _punpckl(32),
    _M.PUNPCKLQDQ: _punpckl(64), _M.VPUNPCKLQDQ: _punpckl(64),
    _M.POR: _por, _M.VPOR: _por, _M.PSHUFB: _pshufb, _M.VPSHUFB: _pshufb,
    _M.VINSERTI128: _vinserti128,
    _M.VPBROADCASTB: _vpbroadcast(8), _M.VPBROADCASTW: _vpbroadcast(16),
    _M.VPBROADCASTD: _vpbroadcast(32), _M.VPBROADCASTQ: _vpbroadcast(64),
    _M.VZEROUPPER: _vzeroupper,
}


def modelled(ins: iced.Instruction) -> bool:
    name = MNEMONIC.get(ins.mnemonic, "")
    return ins.mnemonic in _EXEC or name.startswith("CMOV") or ins.is_jcc_short_or_near


# ---------------------------------------------------------------------------
# Footprint comparison with iced-x86
# ---------------------------------------------------------------------------

_INFO = iced.InstructionInfoFactory()
_WRITES = (iced.OpAccess.WRITE, iced.OpAccess.READ_WRITE, iced.OpAccess.COND_WRITE,
           iced.OpAccess.READ_COND_WRITE)
_READS = (iced.OpAccess.READ, iced.OpAccess.READ_WRITE, iced.OpAccess.COND_READ,
          iced.OpAccess.READ_COND_WRITE)


def _slot(reg: int) -> Optional[Tuple[str, int]]:
    if _REG.is_gpr(reg):
        return ("g", _REG.number(reg))
    if _REG.is_vector_register(reg):
        return ("v", _REG.number(reg))
    if _REG.is_ip(reg) or _REG.is_segment_register(reg):
        return None
    raise Reject(f"instruction uses register {reg}")


def _flag_names(mask: int) -> set:
    require(mask & ~_KNOWN_FLAG_MASK == 0, "instruction touches a flag outside the model")
    return {name for name, bit in _FLAG_BITS.items() if mask & bit}


def footprint(ins: iced.Instruction, trace: Trace) -> None:
    """Reject when the model and iced-x86 disagree about what `ins` touches."""
    name = MNEMONIC.get(ins.mnemonic, "?")
    info = _INFO.info(ins)
    reads, writes, soft = set(), set(), set()
    for used in info.used_registers():
        slot = _slot(used.register)
        if slot is None:
            continue
        if used.access in _READS:
            reads.add(slot)
        if used.access in _WRITES:
            writes.add(slot)
        if used.access in (iced.OpAccess.COND_WRITE, iced.OpAccess.READ_COND_WRITE):
            soft.add(slot)       # the model reads the old value to keep it
    memory = []
    for used in info.used_memory():
        if used.access == iced.OpAccess.NO_MEM_ACCESS:
            continue
        require(used.access in (iced.OpAccess.READ, iced.OpAccess.WRITE),
                f"{name}: read-modify-write or conditional memory access")
        memory.append(("r" if used.access == iced.OpAccess.READ else "w",
                       iced.MemorySizeExt.size(used.memory_size)))
    if ins.mnemonic == _M.VZEROUPPER:
        return
    problems = []
    if trace.w != writes:
        problems.append(f"writes {sorted(trace.w)} != {sorted(writes)}")
    if not (reads <= trace.r <= reads | soft):
        problems.append(f"reads {sorted(trace.r)} != {sorted(reads)}")
    if sorted(trace.mem) != sorted(memory):
        problems.append(f"memory {trace.mem} != {memory}")
    defined = _flag_names(ins.rflags_written | ins.rflags_cleared | ins.rflags_set)
    undefined = _flag_names(ins.rflags_undefined)
    if trace.fw != defined or trace.fu != undefined:
        problems.append(f"flags written {sorted(trace.fw)}/{sorted(trace.fu)} != "
                        f"{sorted(defined)}/{sorted(undefined)}")
    if trace.fr != _flag_names(ins.rflags_read):
        problems.append(f"flags read {sorted(trace.fr)} != {sorted(_flag_names(ins.rflags_read))}")
    require(not problems, f"model footprint differs from iced-x86 at {ins.ip:#x} {name}: "
            + "; ".join(problems))


def execute(st: State, ins: iced.Instruction) -> Next:
    """One instruction.  Returns [(condition or None, next offset or "ret")]."""
    require(not ins.is_invalid, f"undecodable bytes at {ins.ip:#x}")
    require(not (ins.has_lock_prefix or ins.has_rep_prefix or ins.has_repne_prefix),
            "prefixed instruction")
    st.trace = Trace()
    name = MNEMONIC.get(ins.mnemonic, "")
    if ins.is_jcc_short_or_near:
        out = _jcc(st, ins)
    elif name.startswith("CMOV"):
        out = _cmov(st, ins)
    else:
        handler = _EXEC.get(ins.mnemonic)
        require(handler is not None, f"unmodelled instruction {name} at {ins.ip:#x}")
        out = handler(st, ins)
    footprint(ins, st.trace)
    return out

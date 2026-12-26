"""x86-64 semantics of the instructions the synthesized kernels use.

This file is written by hand and trusted: both solvers are handed formulas it
produces, so two solvers do not protect against a mistake here.  Three independent
checks stand against it:

  * `footprint`: after every executed instruction the registers, flags and memory
    widths this model touched are compared with iced-x86's own operand database.
    A register read that was never written, a byte load modelled where the
    encoding says word, or a dropped index register is a mismatch and a rejection.
  * `model_check.py` runs instructions natively from random register, flag and
    memory states and compares every register, flag, address and stored byte with
    this model's values.
  * the kernels as a whole are run natively against guard pages by their packages.

Anything not listed in `_EXEC` is rejected, never approximated.
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

import iced_x86 as iced
import z3 as z

from . import smt_emit

smt_emit.install()                               # before anything takes a name from solver.py: EVIS_RUST_SYMEX
from .solver import Reject, bv, byte_of, extract, from_bytes, require, widen  # noqa: E402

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
_IMMEDIATES = (_OK.IMMEDIATE8, _OK.IMMEDIATE16, _OK.IMMEDIATE32, _OK.IMMEDIATE64, _OK.IMMEDIATE8TO16,
               _OK.IMMEDIATE8TO32, _OK.IMMEDIATE8TO64, _OK.IMMEDIATE32TO64)
_HIGH_BYTE = (iced.Register.AH, iced.Register.BH, iced.Register.CH, iced.Register.DH)


def gpr_number(reg: int) -> int:
    """0..15 for any width.  iced-x86 numbers byte registers differently: r9b is 13."""
    return _REG.number(_REG.full_register(reg))


# ---------------------------------------------------------------------------
# Terms
# ---------------------------------------------------------------------------


def bit(value: z.BitVecRef, i: int) -> z.BoolRef:
    return extract(i, i, value) == bv(1, 1)


def msb(value: z.BitVecRef) -> z.BoolRef:
    return bit(value, value.size() - 1)


def parity(value: z.BitVecRef) -> z.BoolRef:
    """PF: the low byte has an even number of one bits."""
    low = extract(7, 0, value)
    x = low ^ z.LShR(low, 4)
    x = x ^ z.LShR(x, 2)
    x = x ^ z.LShR(x, 1)
    return extract(0, 0, x) == bv(0, 1)


def flag_bit(flag: z.BoolRef, bits: int) -> z.BitVecRef:
    """A flag as a `bits`-wide 0 or 1."""
    if z.is_true(flag) or z.is_false(flag):
        return bv(int(z.is_true(flag)), bits)
    return z.If(flag, bv(1, bits), bv(0, bits))


def lanes(value: z.BitVecRef, width: int) -> List[z.BitVecRef]:
    """The `width`-bit elements of `value`, lowest first."""
    return [extract(i + width - 1, i, value) for i in range(0, value.size(), width)]


def mux(level: Sequence[z.BitVecRef], index: z.BitVecRef) -> z.BitVecRef:
    """`level[index]`, for a power of two of entries and an index known to be below it."""
    level, at = list(level), 0
    while len(level) > 1:
        pick = bit(index, at)
        level = [lo if z.eq(lo, hi) else z.If(pick, hi, lo) for lo, hi in zip(level[::2], level[1::2])]
        at += 1
    return level[0]


def clmul64(a: z.BitVecRef, b: z.BitVecRef) -> z.BitVecRef:
    """The 128-bit carry-less product.  With a constant factor only its one bits appear."""
    if z.is_bv_value(b):
        a, b = b, a
    out = bv(0, 128)
    for i in range(64):
        shifted = z.Concat(*([bv(0, 64 - i), b] + ([bv(0, i)] if i else [])))
        if z.is_bv_value(a):
            out = out ^ shifted if a.as_long() >> i & 1 else out
        else:
            out = out ^ z.If(bit(a, i), shifted, bv(0, 128))
    return out


# ---------------------------------------------------------------------------
# Machine state
# ---------------------------------------------------------------------------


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


class Env:
    """Memory, and the policy for folding terms.  Subclasses decide what is allowed."""

    counter = 0

    def fork(self) -> "Env":
        raise Reject("this run does not fork")

    def tidy(self, value):
        """The environment decides whether, and on whose authority, a term is folded."""
        return value

    def fresh(self, name: str, bits: Optional[int] = None):
        """An unconstrained value, for a result the manual leaves undefined."""
        self.counter += 1
        label = f"{name}.{self.counter}"        # never "a!N": that is Z3's own let syntax
        return z.Bool(label) if bits is None else z.BitVec(label, bits)

    def multiply(self, a: z.BitVecRef, b: z.BitVecRef) -> z.BitVecRef:
        """The full unsigned product, twice as wide as its factors."""
        return z.ZeroExt(a.size(), a) * z.ZeroExt(b.size(), b)

    def code_address(self, offset: int) -> z.BitVecRef:
        raise NotImplementedError

    def load(self, st, addr, n: int, align: int, ip: int) -> z.BitVecRef:
        raise NotImplementedError

    def store(self, st, addr, n: int, value, align: int, ip: int) -> None:
        raise NotImplementedError


class State:
    """Sixteen 64-bit registers, sixteen 256-bit registers, six status flags."""

    def __init__(self, gpr, vec, flags, env: Env, dirty: bool = False):
        self.gpr: List[z.BitVecRef] = list(gpr)
        self.vec: List[z.BitVecRef] = list(vec)
        # A flag may be a function returning its value: most flags are never read.
        self.flags: Dict[str, Union[z.BoolRef, Callable[[], z.BoolRef]]] = dict(flags)
        self.env = env
        self.dirty = dirty          # a ymm register was written since the last vzeroupper
        self.pc: List[z.BoolRef] = []
        self.trace = Trace()

    @classmethod
    def symbolic(cls, tag: str, env: Env) -> "State":
        """Every register and flag an unconstrained symbol."""
        return cls([z.BitVec(f"{tag}{n}", 64) for n in GPR_NAMES],
                   [z.BitVec(f"{tag}ymm{i}", 256) for i in range(16)],
                   {f: z.Bool(f"{tag}{f}") for f in FLAGS}, env)

    def fork(self) -> "State":
        other = State(self.gpr, self.vec, self.flags, self.env.fork(), self.dirty)
        other.pc = list(self.pc)
        return other

    def tidy(self, value):
        return self.env.tidy(value)

    # -- general registers -------------------------------------------------
    def reg(self, reg: int) -> z.BitVecRef:
        require(_REG.is_gpr(reg) and reg not in _HIGH_BYTE, f"not a general register: {reg}")
        full, size = gpr_number(reg), _REG.size(reg)
        self.trace.r.add(("g", full))
        value = self.gpr[full]
        return value if size == 8 else extract(size * 8 - 1, 0, value)

    def set_reg(self, reg: int, value: z.BitVecRef) -> None:
        require(_REG.is_gpr(reg) and reg not in _HIGH_BYTE, f"not a general register: {reg}")
        full, bits = gpr_number(reg), _REG.size(reg) * 8
        require(value.size() == bits, "register write width")
        self.trace.w.add(("g", full))
        if bits == 32:                      # a 32-bit write clears the upper half
            value = z.ZeroExt(32, value)
        elif bits < 32:                     # a narrower one leaves the rest alone
            value = z.Concat(extract(63, bits, self.gpr[full]), value)
        self.gpr[full] = self.tidy(value)

    # -- vector registers --------------------------------------------------
    def vreg(self, reg: int) -> z.BitVecRef:
        require(_REG.is_xmm(reg) or _REG.is_ymm(reg), "not an xmm/ymm register")
        n = _REG.number(reg)
        require(n < 16, "xmm16+ needs EVEX")
        self.trace.r.add(("v", n))
        return self.vec[n] if _REG.is_ymm(reg) else extract(127, 0, self.vec[n])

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
            upper = bv(0, 128) if vex else extract(255, 128, self.vec[n])
            self.vec[n] = self.tidy(z.Concat(upper, value))

    # -- flags ---------------------------------------------------------------
    def peek(self, name: str) -> z.BoolRef:
        value = self.flags[name]
        if not isinstance(value, z.ExprRef):
            value = self.flags[name] = self.tidy(value())
        return value

    def flag(self, name: str) -> z.BoolRef:
        self.trace.fr.add(name)
        return self.peek(name)

    def set_flag(self, name: str, value) -> None:
        """`value` is a term, a function returning one, or None for "undefined"."""
        if value is None:
            self.trace.fu.add(name)
            self.flags[name] = self.env.fresh("undef_" + name)
        else:
            self.trace.fw.add(name)
            self.flags[name] = value

    def result_flags(self, result: z.BitVecRef) -> None:
        self.set_flag("ZF", lambda: result == bv(0, result.size()))
        self.set_flag("SF", lambda: msb(result))
        self.set_flag("PF", lambda: parity(result))


# ---------------------------------------------------------------------------
# Operands
# ---------------------------------------------------------------------------


def effective_address(st: State, ins: iced.Instruction) -> z.BitVecRef:
    require(ins.segment_prefix == iced.Register.NONE, "segment override")
    require(not ins.is_vsib, "vector index")
    require(ins.memory_base != iced.Register.EIP, "an address of 32 bits")  # iced counts [eip + disp] as ip-relative too
    if ins.is_ip_rel_memory_operand:
        return st.env.code_address(ins.ip_rel_memory_address)
    base, index = ins.memory_base, ins.memory_index
    require(base != iced.Register.NONE or index != iced.Register.NONE, "absolute address")
    addr = bv(ins.memory_displacement)
    for reg, scale in ((base, 1), (index, ins.memory_index_scale)):
        if reg == iced.Register.NONE:
            continue
        require(_REG.is_gpr64(reg), "address register is not 64-bit")
        require(_REG.number(reg) != RSP, "stack-relative memory operand")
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
    elif kind in _IMMEDIATES:
        value = bv(ins.immediate(i), bits)     # iced sign-extends the "TO" kinds
    else:
        raise Reject(f"operand kind {kind}")
    require(value.size() == bits, "operand width")
    return value


def write_op(st: State, ins: iced.Instruction, value: z.BitVecRef, i: int = 0) -> None:
    if ins.op_kind(i) == _OK.REGISTER:
        st.set_reg(ins.op_register(i), value)
    else:
        store(st, ins, value)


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


def _aux(a, b, r) -> Callable[[], z.BoolRef]:
    return lambda: bit(a ^ b ^ r, 4)


def _add_flags(st: State, a, b, r) -> None:
    st.set_flag("CF", lambda: z.ULT(r, a))
    st.set_flag("OF", lambda: z.And(msb(a) == msb(b), msb(r) != msb(a)))
    st.set_flag("AF", _aux(a, b, r))
    st.result_flags(r)


def _sub_flags(st: State, a, b, r) -> None:
    st.set_flag("CF", lambda: z.ULT(a, b))
    st.set_flag("OF", lambda: z.And(msb(a) != msb(b), msb(r) != msb(a)))
    st.set_flag("AF", _aux(a, b, r))
    st.result_flags(r)


def add_wide(a, b, carry: z.BoolRef) -> z.BitVecRef:
    """a + b + carry with one extra bit: the carry out is the top bit."""
    n = a.size() + 1
    return z.ZeroExt(1, a) + z.ZeroExt(1, b) + flag_bit(carry, n)


def sub_wide(a, b, borrow: z.BoolRef) -> z.BitVecRef:
    """a - b - borrow with one extra bit: the borrow out is the top bit."""
    n = a.size() + 1
    return z.ZeroExt(1, a) - z.ZeroExt(1, b) - flag_bit(borrow, n)


def _logic_flags(st: State, r) -> None:
    st.set_flag("CF", z.BoolVal(False))
    st.set_flag("OF", z.BoolVal(False))
    st.set_flag("AF", None)
    st.result_flags(r)


def _same_register(ins: iced.Instruction, i: int, j: int) -> bool:
    return (ins.op_kind(i) == ins.op_kind(j) == _OK.REGISTER
            and ins.op_register(i) == ins.op_register(j))


def _mov(st, ins) -> Next:
    bits = op_bits(ins, 0)
    write_op(st, ins, read_op(st, ins, 1, bits))
    return _fall(ins)


def _extend(signed: bool) -> Callable:
    def run(st, ins) -> Next:
        value = read_op(st, ins, 1, op_bits(ins, 1))
        extra = op_bits(ins, 0) - value.size()
        require(ins.op0_kind == _OK.REGISTER and extra >= 0, "extension form")
        st.set_reg(ins.op0_register, widen(value, extra, signed))
        return _fall(ins)
    return run


def _lea(st, ins) -> Next:
    bits = op_bits(ins, 0)
    require(bits in (32, 64), "lea width")
    st.set_reg(ins.op0_register, extract(bits - 1, 0, effective_address(st, ins)))
    return _fall(ins)


def _arith(kind: str) -> Callable:
    def run(st, ins) -> Next:
        bits = op_bits(ins, 0)
        if kind in ("xor", "sub") and _same_register(ins, 0, 1):
            # The zeroing idiom.  The result does not depend on the register, and
            # iced-x86 agrees that it is not read.
            for name in ("CF", "OF", "SF", "ZF", "PF"):
                st.set_flag(name, z.BoolVal(name in ("ZF", "PF")))
            st.set_flag("AF", None if kind == "xor" else z.BoolVal(False))
            st.set_reg(ins.op0_register, bv(0, bits))
            return _fall(ins)
        a = read_op(st, ins, 0, bits)
        b = read_op(st, ins, 1, bits)
        if kind == "add":
            r = a + b
            _add_flags(st, a, b, r)
        elif kind in ("sub", "cmp"):
            r = a - b
            _sub_flags(st, a, b, r)
        elif kind in ("adc", "sbb"):
            wide = (add_wide if kind == "adc" else sub_wide)(a, b, st.flag("CF"))
            r = st.tidy(extract(bits - 1, 0, wide))
            differ = kind == "sbb"
            st.set_flag("CF", lambda: msb(wide))
            st.set_flag("OF", lambda: z.And((msb(a) != msb(b)) == differ, msb(r) != msb(a)))
            st.set_flag("AF", _aux(a, b, r))
            st.result_flags(r)
        else:
            r = {"or": a | b, "and": a & b, "xor": a ^ b, "test": a & b}[kind]
            _logic_flags(st, r)
        if kind not in ("cmp", "test"):
            write_op(st, ins, r)
        return _fall(ins)
    return run


def _carry_chain(flag: str) -> Callable:
    """ADCX and ADOX: add with one flag as carry, leaving every other flag alone."""
    def run(st, ins) -> Next:
        bits = op_bits(ins, 0)
        a, b = read_op(st, ins, 0, bits), read_op(st, ins, 1, bits)
        wide = add_wide(a, b, st.flag(flag))
        st.set_flag(flag, lambda: msb(wide))
        st.set_reg(ins.op0_register, extract(bits - 1, 0, wide))
        return _fall(ins)
    return run


def _mulx(st, ins) -> Next:
    bits = op_bits(ins, 0)
    factor = st.reg(iced.Register.RDX if bits == 64 else iced.Register.EDX)
    product = st.env.multiply(factor, read_op(st, ins, 2, bits))
    st.set_reg(ins.op1_register, extract(bits - 1, 0, product))
    st.set_reg(ins.op0_register, extract(2 * bits - 1, bits, product))   # written last: it wins
    return _fall(ins)


def _imul(st, ins) -> Next:
    require(ins.op_count in (2, 3), "one-operand imul")
    bits = op_bits(ins, 0)
    a = read_op(st, ins, ins.op_count - 2, bits)
    b = read_op(st, ins, ins.op_count - 1, bits)
    r = a * b
    def overflow():
        return z.SignExt(bits, a) * z.SignExt(bits, b) != z.SignExt(bits, r)
    st.set_flag("CF", overflow)
    st.set_flag("OF", overflow)
    for name in ("SF", "ZF", "AF", "PF"):
        st.set_flag(name, None)
    st.set_reg(ins.op0_register, r)
    return _fall(ins)


def _bswap(st, ins) -> Next:
    require(op_bits(ins, 0) in (32, 64), "bswap width")
    st.set_reg(ins.op0_register, from_bytes(lanes(st.reg(ins.op0_register), 8)[::-1]))
    return _fall(ins)


def _unary(kind: str) -> Callable:
    def run(st, ins) -> Next:
        bits = op_bits(ins, 0)
        a = read_op(st, ins, 0, bits)
        low, least = extract(3, 0, a), bv(1 << (bits - 1), bits)
        if kind == "not":
            r = ~a
        elif kind == "neg":
            r = -a
            st.set_flag("CF", lambda: a != bv(0, bits))
            st.set_flag("OF", lambda: a == least)
            st.set_flag("AF", lambda: low != bv(0, 4))
        elif kind == "inc":
            r = a + bv(1, bits)
            st.set_flag("OF", lambda: r == least)
            st.set_flag("AF", lambda: low == bv(15, 4))
        else:
            r = a - bv(1, bits)
            st.set_flag("OF", lambda: a == least)
            st.set_flag("AF", lambda: low == bv(0, 4))
        if kind != "not":
            st.result_flags(r)
        write_op(st, ins, r)
        return _fall(ins)
    return run


def _shift(kind: str) -> Callable:
    def run(st, ins) -> Next:
        bits = op_bits(ins, 0)
        require(ins.op1_kind == _OK.IMMEDIATE8, "shift by a register")
        count = ins.immediate(1) & (63 if bits == 64 else 31)
        a = read_op(st, ins, 0, bits)
        require(count < bits, "shift count reaches the operand width")
        if count == 0:
            write_op(st, ins, a)
            return _fall(ins)
        n = bv(count, bits)
        r = {"shl": a << n, "shr": z.LShR(a, n), "sar": a >> n}[kind]
        out = bits - count if kind == "shl" else count - 1
        first = {"shl": lambda: z.Xor(msb(r), bit(a, out)), "shr": lambda: msb(a),
                 "sar": z.BoolVal(False)}[kind]
        st.set_flag("CF", lambda: bit(a, out))
        st.set_flag("OF", first if count == 1 else None)
        st.set_flag("AF", None)
        st.result_flags(r)
        write_op(st, ins, r)
        return _fall(ins)
    return run


def _bit_count(kind: str) -> Callable:
    def run(st, ins) -> Next:
        bits = op_bits(ins, 0)
        a = read_op(st, ins, 1, bits)
        zero = a == bv(0, bits)
        if kind == "popcnt":
            r = bv(0, bits)
            for one in lanes(a, 1):
                r = r + z.ZeroExt(bits - 1, one)
            for name in ("CF", "OF", "SF", "AF", "PF"):
                st.set_flag(name, z.BoolVal(False))
            st.set_flag("ZF", zero)
        else:
            r = bv(bits, bits)
            for i in reversed(range(bits)):
                r = z.If(bit(a, i), bv(i, bits), r)
            st.set_flag("ZF", bit(a, 0) if kind == "tzcnt" else zero)
            st.set_flag("CF", zero if kind == "tzcnt" else None)
            for name in ("OF", "SF", "AF", "PF"):
                st.set_flag(name, None)
        st.set_reg(ins.op0_register, r)
        if kind == "bsf":            # a zero source leaves the whole register undefined
            full = gpr_number(ins.op0_register)
            st.gpr[full] = st.tidy(z.If(zero, st.env.fresh("bsf_of_zero", 64), st.gpr[full]))
        return _fall(ins)
    return run


def _cmov(st, ins) -> Next:
    bits = op_bits(ins, 0)
    cond = condition(st, ins.condition_code)
    source = read_op(st, ins, 1, bits)
    st.set_reg(ins.op0_register, z.If(cond, source, st.reg(ins.op0_register)))
    return _fall(ins)


def _setcc(st, ins) -> Next:
    write_op(st, ins, flag_bit(condition(st, ins.condition_code), 8))
    return _fall(ins)


def _stack(st, delta: int) -> z.BitVecRef:
    """The address of the 8-byte slot, with rsp moved by `delta`."""
    old = st.reg(iced.Register.RSP)
    st.set_reg(iced.Register.RSP, old + bv(delta))
    return st.gpr[RSP] if delta < 0 else old


def _push(st, ins) -> Next:
    require(op_bits(ins, 0) == 64 and ins.op0_kind == _OK.REGISTER, "push form")
    value = st.reg(ins.op0_register)
    st.trace.mem.append(("w", 8))
    st.env.store(st, _stack(st, -8), 8, value, 1, ins.ip)
    return _fall(ins)


def _pop(st, ins) -> Next:
    require(op_bits(ins, 0) == 64 and ins.op0_kind == _OK.REGISTER, "pop form")
    st.trace.mem.append(("r", 8))
    value = st.env.load(st, _stack(st, 8), 8, 1, ins.ip)
    st.set_reg(ins.op0_register, value)
    return _fall(ins)


def _branch(st, ins, cond) -> Next:
    return [(cond, ins.near_branch_target), (st.tidy(z.Not(cond)), ins.next_ip)]


def _jcc(st, ins) -> Next:
    return _branch(st, ins, condition(st, ins.condition_code))


def _jrcxz(st, ins) -> Next:
    return _branch(st, ins, st.tidy(st.reg(iced.Register.RCX) == bv(0)))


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
            bits = op_bits(ins, 0)
            st.set_vreg(ins.op0_register,
                        _vec_source(st, ins, 1, bits, bits // 8 if aligned else 1), vex(ins))
        return _fall(ins)
    return run


def _movd_q(bits: int) -> Callable:
    def run(st, ins) -> Next:
        dst, src = ins.op0_register, ins.op1_register
        if ins.op1_kind == _OK.REGISTER and _REG.is_xmm(src):
            value = extract(bits - 1, 0, st.vreg(src))
        else:
            value = read_op(st, ins, 1, bits)
        if ins.op0_kind == _OK.REGISTER and _REG.is_xmm(dst):
            st.set_vreg(dst, z.ZeroExt(128 - bits, value), vex(ins))
        else:
            write_op(st, ins, value)
        return _fall(ins)
    return run


def _sources(st, ins, extra: int = 0) -> Tuple[z.BitVecRef, z.BitVecRef]:
    """(first, second) source of a two-operand legacy or a three-operand VEX form."""
    bits = op_bits(ins, 0)
    first = 1 if vex(ins) else 0
    require(ins.op_count == first + 2 + extra, "vector operand count")
    require(bits == 128 or first, "256-bit legacy form")
    return (_vec_source(st, ins, first, bits),
            _vec_source(st, ins, first + 1, bits, _legacy_align(ins, first + 1)))


def _binary(op: Callable, zeroing: bool = False) -> Callable:
    """`op(a, b)`.  With `zeroing`, equal source registers give zero and are not read."""
    def run(st, ins) -> Next:
        first = 1 if vex(ins) else 0
        if zeroing and _same_register(ins, first, first + 1):
            value = bv(0, op_bits(ins, 0))
        else:
            value = op(*_sources(st, ins))
        st.set_vreg(ins.op0_register, value, vex(ins))
        return _fall(ins)
    return run


def _each(width: int, op: Callable) -> Callable:
    """`op` on corresponding `width`-bit elements."""
    return lambda a, b: z.Concat(*reversed([op(x, y) for x, y in zip(lanes(a, width), lanes(b, width))]))


def _mask(cond: z.BoolRef, width: int) -> z.BitVecRef:
    return z.If(cond, bv(-1, width), bv(0, width))


def _unpack(width: int, high: bool) -> Callable:
    def op(a, b):
        out = []
        for x, y in zip(lanes(a, 128), lanes(b, 128)):
            pairs = list(zip(lanes(x, width), lanes(y, width)))
            half = len(pairs) // 2
            out += [e for pair in (pairs[half:] if high else pairs[:half]) for e in pair]
        return z.Concat(*reversed(out))
    return op


def _clamp16(value: z.BitVecRef) -> z.BitVecRef:
    top, low = bv(0x7FFF, value.size()), bv(-0x8000, value.size())
    return extract(15, 0, z.If(value > top, top, z.If(value < low, low, value)))


def _madd(unsigned_bytes: bool) -> Callable:
    """PMADDWD, or PMADDUBSW with its unsigned first source and saturation."""
    def op(a, b):
        width = 8 if unsigned_bytes else 16
        extra = 10 if unsigned_bytes else 16      # 18 bits hold the exact byte sum
        parts = [widen(x, extra, not unsigned_bytes) * widen(y, extra, True)
                 for x, y in zip(lanes(a, width), lanes(b, width))]
        sums = [x + y for x, y in zip(parts[::2], parts[1::2])]
        return z.Concat(*reversed([_clamp16(s) for s in sums] if unsigned_bytes else sums))
    return op


def _sad(a, b):
    """PSADBW: per 8 bytes, the sum of absolute differences, zero-extended to 64 bits."""
    out = []
    for x, y in zip(lanes(a, 64), lanes(b, 64)):
        total = bv(0, 16)
        for p, q in zip(lanes(x, 8), lanes(y, 8)):
            total = total + z.ZeroExt(8, z.If(z.ULT(p, q), q - p, p - q))
        out.append(z.ZeroExt(48, total))
    return from_bytes(out)


def shuffle_bytes(st: State, data: z.BitVecRef, control: z.BitVecRef) -> z.BitVecRef:
    """PSHUFB on each 128-bit lane: control bit 7 gives zero, else data[lane][control & 15]."""
    out = []
    control = st.tidy(control)
    known = control.as_long() if z.is_bv_value(control) else None
    for lane in range(0, data.size() // 8, 16):
        lane_bytes = [byte_of(data, lane + k) for k in range(16)]
        for i in range(16):
            if known is not None:
                c = bv(known >> 8 * (lane + i), 8)
            else:
                c = st.tidy(byte_of(control, lane + i))
            if z.is_bv_value(c):
                value = c.as_long()
                out.append(bv(0, 8) if value & 0x80 else lane_bytes[value & 15])
            else:
                out.append(z.If(bit(c, 7), bv(0, 8), mux(lane_bytes, c)))
    return from_bytes(out)


def _pshufb(st, ins) -> Next:
    st.set_vreg(ins.op0_register, shuffle_bytes(st, *_sources(st, ins)), vex(ins))
    return _fall(ins)


def _pshufd(st, ins) -> Next:
    bits = op_bits(ins, 0)
    source = lanes(_vec_source(st, ins, 1, bits, _legacy_align(ins, 1)), 32)
    order = ins.immediate(2)
    st.set_vreg(ins.op0_register, from_bytes(
        [source[base + (order >> 2 * i & 3)] for base in range(0, len(source), 4) for i in range(4)]),
        vex(ins))
    return _fall(ins)


def _pclmul(st, ins) -> Next:
    a, b = _sources(st, ins, 1)
    pick = ins.immediate(ins.op_count - 1)
    out = []
    for x, y in zip(lanes(a, 128), lanes(b, 128)):
        out.append(clmul64(st.tidy(lanes(x, 64)[pick & 1]), st.tidy(lanes(y, 64)[pick >> 4 & 1])))
    st.set_vreg(ins.op0_register, from_bytes(out), vex(ins))
    return _fall(ins)


def _gf2_affine(st, ins) -> Next:
    a, b = _sources(st, ins, 1)
    constant = ins.immediate(ins.op_count - 1)
    out = []
    for i, x in enumerate(lanes(a, 8)):
        matrix = lanes(lanes(b, 64)[i // 8], 8)
        for k in range(8):                       # result bit k uses matrix byte 7 - k
            row = st.tidy(matrix[7 - k]) & x
            parity_bit = bv(constant >> k & 1, 1)
            for one in lanes(row, 1):
                parity_bit = parity_bit ^ one
            out.append(parity_bit)
    st.set_vreg(ins.op0_register, from_bytes(out), vex(ins))
    return _fall(ins)


def _byte_shift(left: bool) -> Callable:
    def run(st, ins) -> Next:
        bits, source = op_bits(ins, 0), ins.op_count - 2
        count = min(ins.immediate(ins.op_count - 1), 16)
        out = []
        for lane in lanes(_vec_source(st, ins, source, bits), 128):
            data, gap = lanes(lane, 8), [bv(0, 8)] * count
            out += gap + data[:16 - count] if left else data[count:] + gap
        st.set_vreg(ins.op0_register, from_bytes(out), vex(ins))
        return _fall(ins)
    return run


def _element_shift(width: int, left: bool) -> Callable:
    def run(st, ins) -> Next:
        bits, last = op_bits(ins, 0), ins.op_count - 1
        require(ins.op_kind(last) == _OK.IMMEDIATE8, "vector shift by a register")
        count = ins.immediate(last)
        source = _vec_source(st, ins, last - 1, bits)
        if count >= width:
            value = bv(0, bits)
        else:
            n = bv(count, width)
            value = from_bytes([x << n if left else z.LShR(x, n) for x in lanes(source, width)])
        st.set_vreg(ins.op0_register, value, vex(ins))
        return _fall(ins)
    return run


def _pmovmskb(st, ins) -> Next:
    source = st.vreg(ins.op1_register)
    signs = from_bytes([extract(7, 7, b) for b in lanes(source, 8)])
    dst = ins.op0_register
    st.set_reg(dst, z.ZeroExt(_REG.size(dst) * 8 - signs.size(), signs)
               if signs.size() < _REG.size(dst) * 8 else signs)
    return _fall(ins)


def _pextr(width: int) -> Callable:
    def run(st, ins) -> Next:
        parts = lanes(st.vreg(ins.op1_register), width)
        write_op(st, ins, parts[ins.immediate(2) % len(parts)])
        return _fall(ins)
    return run


def _pmov_words(signed: bool) -> Callable:
    """PMOVSXBW and PMOVZXBW: the low bytes widened to 16 bits."""
    def run(st, ins) -> Next:
        bits = op_bits(ins, 0)
        if ins.op1_kind == _OK.REGISTER:
            source = extract(bits // 2 - 1, 0, st.vreg(ins.op1_register))
        else:
            source = load(st, ins)
            require(source.size() == bits // 2, "widening load width")
        st.set_vreg(ins.op0_register, from_bytes([widen(b, 8, signed) for b in lanes(source, 8)]), vex(ins))
        return _fall(ins)
    return run


def _blendv(st, ins) -> Next:
    require(vex(ins) and ins.op_count == 4, "only the VEX form of pblendvb is modelled")
    bits = op_bits(ins, 0)
    a, b = _vec_source(st, ins, 1, bits), _vec_source(st, ins, 2, bits)
    pick = _vec_source(st, ins, 3, bits)
    st.set_vreg(ins.op0_register, from_bytes(
        [z.If(bit(m, 7), y, x) for x, y, m in zip(lanes(a, 8), lanes(b, 8), lanes(pick, 8))]), True)
    return _fall(ins)


def _vinserti128(st, ins) -> Next:
    base = lanes(_vec_source(st, ins, 1, 256), 128)
    base[ins.immediate(3) & 1] = _vec_source(st, ins, 2, 128)
    st.set_vreg(ins.op0_register, from_bytes(base), vex(ins))
    return _fall(ins)


def _vextracti128(st, ins) -> Next:
    part = lanes(st.vreg(ins.op1_register), 128)[ins.immediate(2) & 1]
    if ins.op0_kind == _OK.REGISTER:
        st.set_vreg(ins.op0_register, part, vex(ins))
    else:
        store(st, ins, part)
    return _fall(ins)


def _broadcast(width: int) -> Callable:
    def run(st, ins) -> Next:
        if ins.op1_kind == _OK.REGISTER:
            element = extract(width - 1, 0, st.vreg(ins.op1_register))
        else:
            element = load(st, ins)
        require(element.size() == width, "broadcast element width")
        copies = op_bits(ins, 0) // width
        st.set_vreg(ins.op0_register, z.Concat(*([element] * copies)), vex(ins))
        return _fall(ins)
    return run


def _vzeroupper(st, ins) -> Next:
    for n in range(16):
        st.vec[n] = st.tidy(z.ZeroExt(128, extract(127, 0, st.vec[n])))
    st.dirty = False
    return _fall(ins)


_M = iced.Mnemonic
_EXEC: Dict[int, Callable] = {
    _M.MOV: _mov, _M.MOVZX: _extend(False), _M.MOVSX: _extend(True), _M.MOVSXD: _extend(True),
    _M.LEA: _lea, _M.ADD: _arith("add"), _M.SUB: _arith("sub"), _M.CMP: _arith("cmp"),
    _M.ADC: _arith("adc"), _M.SBB: _arith("sbb"), _M.TEST: _arith("test"), _M.OR: _arith("or"),
    _M.AND: _arith("and"), _M.XOR: _arith("xor"), _M.ADCX: _carry_chain("CF"),
    _M.ADOX: _carry_chain("OF"), _M.MULX: _mulx, _M.IMUL: _imul, _M.BSWAP: _bswap, _M.NEG: _unary("neg"),
    _M.NOT: _unary("not"), _M.INC: _unary("inc"), _M.DEC: _unary("dec"), _M.SHL: _shift("shl"),
    _M.SHR: _shift("shr"), _M.SAR: _shift("sar"), _M.TZCNT: _bit_count("tzcnt"),
    _M.BSF: _bit_count("bsf"), _M.POPCNT: _bit_count("popcnt"), _M.PUSH: _push, _M.POP: _pop,
    _M.JRCXZ: _jrcxz, _M.JMP: _jmp, _M.RET: _ret, _M.NOP: _nop, _M.VZEROUPPER: _vzeroupper,
    _M.VINSERTI128: _vinserti128, _M.VEXTRACTI128: _vextracti128, _M.VPBLENDVB: _blendv,
    _M.VBROADCASTI128: _broadcast(128), _M.VPBROADCASTB: _broadcast(8),
    _M.VPBROADCASTW: _broadcast(16), _M.VPBROADCASTD: _broadcast(32),
    _M.VPBROADCASTQ: _broadcast(64),
}
# Mnemonics that exist as `pX` and as `vpX` (or `movX` and `vmovX`) with one meaning.
_BOTH: Dict[str, Callable] = {
    "MOVDQU": _movdq(False), "MOVDQA": _movdq(True), "MOVD": _movd_q(32), "MOVQ": _movd_q(64),
    "PAND": _binary(lambda a, b: a & b), "PANDN": _binary(lambda a, b: ~a & b),
    "POR": _binary(lambda a, b: a | b), "PXOR": _binary(lambda a, b: a ^ b, True),
    "PSHUFB": _pshufb, "PSHUFD": _pshufd, "PCLMULQDQ": _pclmul, "GF2P8AFFINEQB": _gf2_affine,
    "PSLLDQ": _byte_shift(True), "PSRLDQ": _byte_shift(False), "PMOVMSKB": _pmovmskb,
    "PEXTRD": _pextr(32), "PEXTRQ": _pextr(64), "PMOVSXBW": _pmov_words(True),
    "PMOVZXBW": _pmov_words(False), "PMADDWD": _binary(_madd(False)),
    "PMADDUBSW": _binary(_madd(True)), "PSADBW": _binary(_sad),
    "PMAXUB": _binary(_each(8, lambda x, y: z.If(z.UGT(x, y), x, y))),
    "PMINUB": _binary(_each(8, lambda x, y: z.If(z.ULT(x, y), x, y))),
    "PSUBUSB": _binary(_each(8, lambda x, y: z.If(z.UGT(x, y), x - y, bv(0, 8))), True),
}
for _name, _width in (("B", 8), ("W", 16), ("D", 32), ("Q", 64)):
    _BOTH["PADD" + _name] = _binary(_each(_width, lambda x, y: x + y))
    _BOTH["PSUB" + _name] = _binary(_each(_width, lambda x, y: x - y), True)
    _BOTH["PCMPEQ" + _name] = _binary(_each(_width, lambda x, y, w=_width: _mask(x == y, w)))
    _BOTH["PCMPGT" + _name] = _binary(_each(_width, lambda x, y, w=_width: _mask(x > y, w)))
    if _width > 8:
        _BOTH["PSLL" + _name] = _element_shift(_width, True)
        _BOTH["PSRL" + _name] = _element_shift(_width, False)
for _name, _width in (("BW", 8), ("WD", 16), ("DQ", 32), ("QDQ", 64)):
    _BOTH["PUNPCKL" + _name] = _binary(_unpack(_width, False))
    _BOTH["PUNPCKH" + _name] = _binary(_unpack(_width, True))
for _name, _run in _BOTH.items():
    _EXEC[getattr(_M, _name)] = _run
    _EXEC[getattr(_M, "V" + _name)] = _run


def handler(ins: iced.Instruction) -> Optional[Callable]:
    if ins.is_jcc_short_or_near:
        return _jcc
    if ins.mnemonic in _EXEC:
        return _EXEC[ins.mnemonic]
    name = MNEMONIC.get(ins.mnemonic, "")
    if ins.condition_code != _CC.NONE:
        return _cmov if name.startswith("CMOV") else _setcc if name.startswith("SET") else None
    return None


def modelled(ins: iced.Instruction) -> bool:
    return handler(ins) is not None


# ---------------------------------------------------------------------------
# Footprint comparison with iced-x86
# ---------------------------------------------------------------------------

_INFO = iced.InstructionInfoFactory()
_ACCESS = iced.OpAccess
_WRITES = (_ACCESS.WRITE, _ACCESS.READ_WRITE, _ACCESS.COND_WRITE, _ACCESS.READ_COND_WRITE)
_READS = (_ACCESS.READ, _ACCESS.READ_WRITE, _ACCESS.COND_READ, _ACCESS.READ_COND_WRITE)
_MEMORY = {_ACCESS.READ: "r", _ACCESS.WRITE: "w", _ACCESS.READ_WRITE: "rw", _ACCESS.NO_MEM_ACCESS: ""}


def _slot(reg: int) -> Optional[Tuple[str, int]]:
    if _REG.is_gpr(reg):
        return ("g", gpr_number(reg))
    if _REG.is_vector_register(reg):
        return ("v", _REG.number(reg))
    if _REG.is_ip(reg) or _REG.is_segment_register(reg):
        return None
    raise Reject(f"instruction uses register {reg}")


def _flag_names(mask: int) -> set:
    require(mask & ~_KNOWN_FLAG_MASK == 0, "instruction touches a flag outside the model")
    return {name for name, flag in _FLAG_BITS.items() if mask & flag}


def footprint(ins: iced.Instruction, trace: Trace) -> None:
    """Reject when the model and iced-x86 disagree about what `ins` touches."""
    if ins.mnemonic == _M.VZEROUPPER:
        return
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
        if used.access in (_ACCESS.COND_WRITE, _ACCESS.READ_COND_WRITE):
            soft.add(slot)       # the model reads the old value to keep it
    memory = []
    for used in info.used_memory():
        require(used.access in _MEMORY, "conditional memory access")
        memory += [(way, iced.MemorySizeExt.size(used.memory_size)) for way in _MEMORY[used.access]]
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
    require(not problems, f"model footprint differs from iced-x86 at {ins.ip:#x} "
            f"{MNEMONIC.get(ins.mnemonic, '?')}: " + "; ".join(problems))


def execute(st: State, ins: iced.Instruction) -> Next:
    """One instruction.  Returns [(condition or None, next offset or "ret")]."""
    require(not ins.is_invalid, f"undecodable bytes at {ins.ip:#x}")
    require(not (ins.has_lock_prefix or ins.has_rep_prefix or ins.has_repne_prefix),
            "prefixed instruction")
    run = handler(ins)
    require(run is not None,
            f"unmodelled instruction {MNEMONIC.get(ins.mnemonic, '?')} at {ins.ip:#x}")
    st.trace = Trace()
    out = run(st, ins)
    footprint(ins, st.trace)
    return out


smt_emit.attach()

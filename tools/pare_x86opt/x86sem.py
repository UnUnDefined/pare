"""Bit-vector semantics of the general-purpose x86-64 subset that rewrites may touch.

This is the fast, universally quantified side of the argument. It is not the
authority: every rewrite the optimizer applies is also checked against the
formal x86 model in AnTT (`antt.py`), on the same bytes, so a mistake here can
reject a sound rewrite or propose an unsound one, but cannot get one applied.

Conventions that keep it on the safe side:
- an undefined flag or result becomes a fresh constant, never shared between
  the two programs, so nothing live may depend on it;
- a load is a fresh constant shared by position, and the two programs must
  make the same loads, of the same sizes, from provably equal addresses;
- anything not listed raises `Unmodelled`, which makes an instruction a
  barrier that no rewrite window may contain.
"""

import iced_x86 as ic
import z3 as z

GPRS = ("rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi",
        "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15")
FLAGS = ("cf", "pf", "af", "zf", "sf", "of")


def _names(module):
    return {v: k for k, v in vars(module).items() if isinstance(v, int) and not k.startswith("_")}


REG_NAME = _names(ic.Register)
MNEMONIC = _names(ic.Mnemonic)
OPKIND = _names(ic.OpKind)
M = ic.Mnemonic
CC = ic.ConditionCode

# iced register -> (full register name, low bit, width)
REG = {}
for _value, _name in REG_NAME.items():
    if _value and ic.RegisterExt.is_gpr(_value):
        _full = REG_NAME[ic.RegisterExt.full_register(_value)].lower()
        if _full in GPRS:
            REG[_value] = (_full, 8 if _name in ("AH", "CH", "DH", "BH") else 0,
                           ic.RegisterExt.size(_value) * 8)

IMMEDIATES = {ic.OpKind.IMMEDIATE8, ic.OpKind.IMMEDIATE16, ic.OpKind.IMMEDIATE32,
              ic.OpKind.IMMEDIATE64, ic.OpKind.IMMEDIATE8TO16, ic.OpKind.IMMEDIATE8TO32,
              ic.OpKind.IMMEDIATE8TO64, ic.OpKind.IMMEDIATE32TO64}


class Unmodelled(Exception):
    pass


def bv(value, width):
    return z.BitVecVal(value & ((1 << width) - 1), width)


def bit(x, i):
    return z.Extract(i, i, x) == 1


def msb(x):
    return bit(x, x.size() - 1)


def parity(x):
    acc = z.Extract(0, 0, x)
    for i in range(1, 8):
        acc = acc ^ z.Extract(i, i, x)
    return acc == 0


def as_bv(cond, width):
    return z.If(cond, bv(1, width), bv(0, width))


def rotl(x, n):
    """Rotate left by a count below the width. A shift by the full width is zero in SMT-LIB."""
    return (x << n) | z.LShR(x, bv(x.size(), x.size()) - n)


def initial():
    """One symbolic start state, shared by the two programs being compared."""
    return ({g: z.BitVec(g, 64) for g in GPRS}, {f: z.Bool("flag_" + f) for f in FLAGS})


class Memory:
    """What memory held before either program ran, read a byte at a time.

    The solvers are given bit vectors and nothing else, so memory is not a function symbol:
    every byte read from the start state is a constant of its own, and `consistent` says what
    makes those constants one memory (bytes at equal addresses are equal)."""

    def __init__(self):
        self.bytes = []       # (address, constant)

    def byte(self, address):
        for known, value in self.bytes:
            if known.eq(address):
                return value
        value = z.BitVec(f"memory_{len(self.bytes)}", 8)
        self.bytes.append((address, value))
        return value

    def consistent(self):
        return [z.Implies(a == b, x == y)
                for i, (a, x) in enumerate(self.bytes) for b, y in self.bytes[i + 1:]]


class Machine:
    def __init__(self, start, tag, memory=None):
        self.r = dict(start[0])
        self.f = dict(start[1])
        self.tag = tag
        self.loads = []       # (width, address)
        self.fresh_count = 0
        self.undefined = []   # constants that stand for undefined results
        # With a `Memory`, a store is modelled and a load reads what was stored. Without one
        # a load is an opaque value and a store has no semantics here.
        self.memory = memory
        self.stores = []      # (address, bytes, value), oldest first
        self.accesses = []    # (kind, width in bits, address, index of the instruction)
        self.at = 0

    def byte(self, address):
        """The byte at an address now: the newest store that covers it, else the start state."""
        value = self.memory.byte(z.simplify(address))
        for base, count, stored in self.stores:
            for k in range(count):
                value = z.If(address == base + k, z.Extract(8 * k + 7, 8 * k, stored), value)
        return value

    def load(self, address, width):
        parts = [self.byte(address + k) for k in range(width // 8)]
        return z.Concat(*reversed(parts)) if len(parts) > 1 else parts[0]

    # --- state access -------------------------------------------------------
    def fresh(self, what, width=None):
        self.fresh_count += 1
        name = f"undef_{self.tag}_{self.fresh_count}_{what}"
        value = z.Bool(name) if width is None else z.BitVec(name, width)
        self.undefined.append(value)
        return value

    def reg(self, register):
        if register not in REG:
            raise Unmodelled("register " + REG_NAME.get(register, str(register)))
        full, lo, width = REG[register]
        value = self.r[full]
        return value if width == 64 else z.Extract(lo + width - 1, lo, value)

    def set_reg(self, register, value):
        if register not in REG:
            raise Unmodelled("register " + REG_NAME.get(register, str(register)))
        full, lo, width = REG[register]
        old = self.r[full]
        assert value.size() == width
        if width == 64:
            new = value
        elif width == 32:
            new = z.ZeroExt(32, value)          # a 32-bit write clears the upper half
        elif width == 16:
            new = z.Concat(z.Extract(63, 16, old), value)
        elif lo == 0:
            new = z.Concat(z.Extract(63, 8, old), value)
        else:
            new = z.Concat(z.Extract(63, 16, old), value, z.Extract(7, 0, old))
        self.r[full] = new

    def address(self, ins):
        if (ins.is_ip_rel_memory_operand or ins.segment_prefix != ic.Register.NONE
                or ins.memory_segment in (ic.Register.FS, ic.Register.GS) or ins.is_vsib):
            raise Unmodelled("address form")
        addr = bv(ins.memory_displacement, 64)
        for register, scale in ((ins.memory_base, 1), (ins.memory_index, ins.memory_index_scale)):
            if register == ic.Register.NONE:
                continue
            if register not in REG or REG[register][2] != 64:
                raise Unmodelled("address register")
            addr = addr + self.reg(register) * bv(scale, 64)
        return addr

    def width(self, ins, i):
        kind = ins.op_kind(i)
        if kind == ic.OpKind.REGISTER:
            if ins.op_register(i) not in REG:
                raise Unmodelled("operand register")
            return REG[ins.op_register(i)][2]
        if kind == ic.OpKind.MEMORY:
            size = ic.MemorySizeExt.size(ins.memory_size) * 8
            if size not in (8, 16, 32, 64):
                raise Unmodelled("memory width")
            return size
        raise Unmodelled("operand width")

    def read(self, ins, i, width):
        kind = ins.op_kind(i)
        if kind == ic.OpKind.REGISTER:
            value = self.reg(ins.op_register(i))
        elif kind == ic.OpKind.MEMORY:
            address = self.address(ins)
            if self.memory is not None:
                value = self.load(address, width)
                self.accesses.append(("r", width, address, self.at))
            else:
                value = z.BitVec(f"load_{len(self.loads)}_{width}", width)
                self.loads.append((width, address))
        elif kind in IMMEDIATES:
            return bv(ins.immediate(i), width)
        else:
            raise Unmodelled("operand kind " + OPKIND.get(kind, str(kind)))
        if value.size() != width:
            raise Unmodelled("operand width mismatch")
        return value

    def write(self, ins, i, value):
        if ins.op_kind(i) == ic.OpKind.MEMORY and self.memory is not None:
            address = self.address(ins)
            if value.size() not in (8, 16, 32, 64):
                raise Unmodelled("memory width")
            self.stores.append((address, value.size() // 8, value))
            self.accesses.append(("w", value.size(), address, self.at))
            return
        if ins.op_kind(i) != ic.OpKind.REGISTER:
            raise Unmodelled("memory destination")
        self.set_reg(ins.op_register(i), value)

    def szp(self, result):
        self.f["zf"] = result == 0
        self.f["sf"] = msb(result)
        self.f["pf"] = parity(result)

    def undef(self, *flags):
        for flag in flags:
            self.f[flag] = self.fresh(flag)

    def cond(self, code):
        f = self.f
        table = {
            CC.O: f["of"], CC.NO: z.Not(f["of"]), CC.B: f["cf"], CC.AE: z.Not(f["cf"]),
            CC.E: f["zf"], CC.NE: z.Not(f["zf"]), CC.BE: z.Or(f["cf"], f["zf"]),
            CC.A: z.Not(z.Or(f["cf"], f["zf"])), CC.S: f["sf"], CC.NS: z.Not(f["sf"]),
            CC.P: f["pf"], CC.NP: z.Not(f["pf"]), CC.L: z.Xor(f["sf"], f["of"]),
            CC.GE: z.Not(z.Xor(f["sf"], f["of"])),
            CC.LE: z.Or(f["zf"], z.Xor(f["sf"], f["of"])),
            CC.G: z.Not(z.Or(f["zf"], z.Xor(f["sf"], f["of"]))),
        }
        if code not in table:
            raise Unmodelled("condition")
        return table[code]

    # --- instruction families ----------------------------------------------
    def alu(self, ins, name):
        w = self.width(ins, 0)
        a, b = self.read(ins, 0, w), self.read(ins, 1, w)
        f = self.f
        if name in ("ADD", "ADC"):
            carry = as_bv(f["cf"], w + 1) if name == "ADC" else bv(0, w + 1)
            wide = z.ZeroExt(1, a) + z.ZeroExt(1, b) + carry
            r = z.Extract(w - 1, 0, wide)
            f["cf"], f["of"] = bit(wide, w), msb((a ^ r) & (b ^ r))
            f["af"] = bit(a ^ b ^ r, 4)
        elif name in ("SUB", "SBB", "CMP"):
            borrow = as_bv(f["cf"], w + 1) if name == "SBB" else bv(0, w + 1)
            wide = z.ZeroExt(1, a) - z.ZeroExt(1, b) - borrow
            r = z.Extract(w - 1, 0, wide)
            f["cf"], f["of"] = bit(wide, w), msb((a ^ b) & (a ^ r))
            f["af"] = bit(a ^ b ^ r, 4)
        else:
            r = {"AND": a & b, "TEST": a & b, "OR": a | b, "XOR": a ^ b}[name]
            f["cf"] = f["of"] = z.BoolVal(False)
            self.undef("af")
        self.szp(r)
        if name not in ("CMP", "TEST"):
            self.write(ins, 0, r)

    def unary(self, ins, name):
        w = self.width(ins, 0)
        a = self.read(ins, 0, w)
        f = self.f
        if name == "NOT":
            self.write(ins, 0, ~a)
            return
        low, high = bv((1 << (w - 1)) - 1, w), bv(1 << (w - 1), w)
        if name == "INC":
            r = a + 1
            f["of"], f["af"] = a == low, bit(a ^ r, 4)
        elif name == "DEC":
            r = a - 1
            f["of"], f["af"] = a == high, bit(a ^ r, 4)
        else:  # NEG
            r = -a
            f["cf"], f["of"], f["af"] = a != 0, a == high, bit(a ^ r, 4)
        self.szp(r)
        self.write(ins, 0, r)

    def count(self, ins, i, w):
        """The masked shift count as a `w`-bit vector, and as a Python int when constant."""
        mask = 63 if w == 64 else 31
        if ins.op_kind(i) in IMMEDIATES:
            n = ins.immediate(i) & mask
            return bv(n, w), n
        if ins.op_kind(i) != ic.OpKind.REGISTER or ins.op_register(i) != ic.Register.CL:
            raise Unmodelled("shift count")
        low = z.Extract(7, 0, self.r["rcx"]) & bv(mask, 8)
        return (low if w == 8 else z.ZeroExt(w - 8, low)), None

    def choose(self, flag, changed, defined, value):
        """A flag that keeps its value unless `changed`, and is undefined unless `defined`."""
        old = self.f[flag]
        new = value if z.is_true(defined) else z.If(defined, value, self.fresh(flag))
        self.f[flag] = new if z.is_true(changed) else z.If(changed, new, old)

    def shift(self, ins, name):
        w = self.width(ins, 0)
        a = self.read(ins, 0, w)
        n, const = self.count(ins, 1, w)
        if const == 0:
            self.write(ins, 0, a)       # flags untouched; a 32-bit destination is still rewritten
            return
        size = bv(w, w)
        true = z.BoolVal(True)
        if const is not None:
            changed, one, inside = true, z.BoolVal(const == 1), z.BoolVal(const < w)
        else:
            # A masked count can reach the operand width only below 32 bits. SHL and SHR
            # leave CF undefined there (SDM 2B, SAL/SAR/SHL/SHR).
            changed, one, inside = n != 0, n == 1, (z.ULT(n, size) if w < 32 else true)
        if name in ("SHL", "SAL", "SHR", "SAR"):
            if name in ("SHL", "SAL"):
                r = a << n
                carry = msb(a << (n - 1))
                overflow, carry_ok = z.Xor(msb(r), carry), inside
            elif name == "SHR":
                r = z.LShR(a, n)
                carry, overflow, carry_ok = bit(z.LShR(a, n - 1), 0), msb(a), inside
            else:
                r = a >> n
                carry, overflow, carry_ok = bit(a >> (n - 1), 0), z.BoolVal(False), true
            self.choose("cf", changed, carry_ok, carry)
            self.choose("of", changed, one, overflow)
            self.choose("af", changed, z.BoolVal(False), z.BoolVal(False))
            for flag, value in (("zf", r == 0), ("sf", msb(r)), ("pf", parity(r))):
                self.choose(flag, changed, true, value)
        else:  # ROL, ROR
            amount = z.URem(n, size) if w < 32 else n
            if name == "ROL":
                r = rotl(a, amount)
                carry = bit(r, 0)
                overflow = z.Xor(msb(r), carry)
            else:
                r = rotl(a, z.URem(size - amount, size))
                carry = msb(r)
                overflow = z.Xor(msb(r), bit(r, w - 2))
            self.choose("cf", changed, true, carry)
            self.choose("of", changed, one, overflow)
        self.write(ins, 0, r)

    def bmi(self, ins, name):
        w = self.width(ins, 0)
        f = self.f
        if name in ("SHLX", "SHRX", "SARX"):
            a, n = self.read(ins, 1, w), self.read(ins, 2, w) & bv(w - 1, w)
            self.write(ins, 0, {"SHLX": a << n, "SHRX": z.LShR(a, n), "SARX": a >> n}[name])
            return
        if name == "RORX":
            a = self.read(ins, 1, w)
            n = ins.immediate(2) & (w - 1)
            self.write(ins, 0, rotl(a, bv((w - n) % w, w)))
            return
        if name == "ANDN":
            r = ~self.read(ins, 1, w) & self.read(ins, 2, w)
            f["zf"], f["sf"] = r == 0, msb(r)
            f["cf"] = f["of"] = z.BoolVal(False)
            self.undef("af", "pf")
        elif name in ("BLSR", "BLSI", "BLSMSK"):
            a = self.read(ins, 1, w)
            r = {"BLSR": (a - 1) & a, "BLSI": (-a) & a, "BLSMSK": (a - 1) ^ a}[name]
            f["cf"] = (a != 0) if name == "BLSI" else (a == 0)
            f["zf"] = z.BoolVal(False) if name == "BLSMSK" else r == 0
            f["sf"], f["of"] = msb(r), z.BoolVal(False)
            self.undef("af", "pf")
        elif name == "BZHI":
            a = self.read(ins, 1, w)
            n = z.Extract(7, 0, self.read(ins, 2, w))
            keep = (bv(1, w) << z.ZeroExt(w - 8, n)) - 1
            r = z.If(z.ULT(n, bv(w, 8)), a & keep, a)
            f["cf"] = z.UGT(n, bv(w - 1, 8))
            f["zf"], f["sf"], f["of"] = r == 0, msb(r), z.BoolVal(False)
            self.undef("af", "pf")
        elif name == "BEXTR":
            a, control = self.read(ins, 1, w), self.read(ins, 2, w)
            start = z.ZeroExt(w - 8, z.Extract(7, 0, control))
            length = z.ZeroExt(w - 8, z.Extract(15, 8, control))
            r = z.LShR(a, start) & z.If(z.ULT(length, bv(w, w)), (bv(1, w) << length) - 1, bv(-1, w))
            f["zf"] = r == 0
            f["cf"] = f["of"] = z.BoolVal(False)
            self.undef("sf", "af", "pf")
        else:
            raise Unmodelled(name)
        self.write(ins, 0, r)

    def counts(self, ins, name):
        w = self.width(ins, 0)
        a = self.read(ins, 1, w)
        f = self.f
        if name == "POPCNT":
            r = bv(0, w)
            for i in range(w):
                r = r + z.ZeroExt(w - 1, z.Extract(i, i, a))
            f["zf"] = a == 0
            f["cf"] = f["of"] = f["sf"] = f["af"] = f["pf"] = z.BoolVal(False)
        else:
            r = bv(w, w)
            order = range(w - 1, -1, -1) if name == "TZCNT" else range(w)
            for i in order:     # the last assignment wins: lowest set bit for TZCNT, highest for LZCNT
                r = z.If(bit(a, i), bv(i if name == "TZCNT" else w - 1 - i, w), r)
            f["cf"], f["zf"] = a == 0, r == 0
            self.undef("of", "sf", "pf", "af")
        self.write(ins, 0, r)

    def imul(self, ins):
        if ins.op_count == 1:
            raise Unmodelled("one-operand multiply")
        w = self.width(ins, 0)
        a = self.read(ins, 1, w) if ins.op_count == 3 else self.read(ins, 0, w)
        b = self.read(ins, 2, w) if ins.op_count == 3 else self.read(ins, 1, w)
        full = z.SignExt(w, a) * z.SignExt(w, b)
        r = z.Extract(w - 1, 0, full)
        self.f["cf"] = self.f["of"] = z.SignExt(w, r) != full
        self.undef("sf", "zf", "af", "pf")
        self.write(ins, 0, r)

    def step(self, ins):
        """Run one decoded instruction. Raises `Unmodelled` rather than guess."""
        if (ins.has_lock_prefix or ins.has_rep_prefix or ins.has_repne_prefix
                or ins.flow_control != ic.FlowControl.NEXT):
            raise Unmodelled("prefix or control flow")
        name = MNEMONIC.get(ins.mnemonic, "?")
        if name in ("ADD", "ADC", "SUB", "SBB", "CMP", "AND", "TEST", "OR", "XOR"):
            self.alu(ins, name)
        elif name in ("INC", "DEC", "NEG", "NOT"):
            self.unary(ins, name)
        elif name in ("SHL", "SAL", "SHR", "SAR", "ROL", "ROR"):
            self.shift(ins, name)
        elif name in ("SHLX", "SHRX", "SARX", "RORX", "ANDN", "BLSR", "BLSI", "BLSMSK", "BZHI", "BEXTR"):
            self.bmi(ins, name)
        elif name in ("TZCNT", "LZCNT", "POPCNT"):
            self.counts(ins, name)
        elif name == "IMUL":
            self.imul(ins)
        elif name == "MOV":
            stores = ins.op_kind(0) == ic.OpKind.MEMORY and self.memory is not None
            if not stores and (ins.op_kind(0) != ic.OpKind.REGISTER or ins.op_register(0) not in REG):
                raise Unmodelled("move destination")
            w = self.width(ins, 0)
            self.write(ins, 0, self.read(ins, 1, w))
        elif name in ("MOVZX", "MOVSX", "MOVSXD"):
            w, s = self.width(ins, 0), self.width(ins, 1)
            value = self.read(ins, 1, s)
            self.write(ins, 0, z.ZeroExt(w - s, value) if name == "MOVZX" else z.SignExt(w - s, value))
        elif name == "LEA":
            w = self.width(ins, 0)
            address = self.address(ins)
            self.write(ins, 0, address if w == 64 else z.Extract(w - 1, 0, address))
        elif name.startswith("SET") and ins.condition_code != CC.NONE:
            self.write(ins, 0, as_bv(self.cond(ins.condition_code), 8))
        elif name.startswith("CMOV") and ins.condition_code != CC.NONE:
            w = self.width(ins, 0)
            source = self.read(ins, 1, w)       # read, and so loaded, whatever the condition
            self.write(ins, 0, z.If(self.cond(ins.condition_code), source, self.read(ins, 0, w)))
        elif name == "BSWAP":
            w = self.width(ins, 0)
            if w not in (32, 64):
                raise Unmodelled("16-bit byte swap")
            a = self.read(ins, 0, w)
            self.write(ins, 0, z.Concat(*[z.Extract(i + 7, i, a) for i in range(0, w, 8)]))
        elif name == "BT":
            if ins.op_kind(0) != ic.OpKind.REGISTER:
                raise Unmodelled("bit test in memory")
            w = self.width(ins, 0)
            a = self.read(ins, 0, w)
            index = self.read(ins, 1, w) if ins.op_kind(1) == ic.OpKind.REGISTER else bv(ins.immediate(1), w)
            self.f["cf"] = bit(z.LShR(a, index & bv(w - 1, w)), 0)
            self.undef("of", "sf", "af", "pf")
        elif name in ("CBW", "CWDE", "CDQE"):
            s = {"CBW": 8, "CWDE": 16, "CDQE": 32}[name]
            wide = z.SignExt(s, z.Extract(s - 1, 0, self.r["rax"]))
            self.set_reg({8: ic.Register.AX, 16: ic.Register.EAX, 32: ic.Register.RAX}[s], wide)
        elif name in ("CWD", "CDQ", "CQO"):
            s = {"CWD": 16, "CDQ": 32, "CQO": 64}[name]
            sign = z.Extract(s - 1, s - 1, self.r["rax"])
            self.set_reg({16: ic.Register.DX, 32: ic.Register.EDX, 64: ic.Register.RDX}[s],
                         z.SignExt(s - 1, sign))
        elif name == "XCHG":
            if ins.op_kind(0) != ic.OpKind.REGISTER or ins.op_kind(1) != ic.OpKind.REGISTER:
                raise Unmodelled("exchange with memory")
            w = self.width(ins, 0)
            a, b = self.read(ins, 0, w), self.read(ins, 1, w)
            self.write(ins, 0, b)
            self.write(ins, 1, a)
        elif name == "NOP":
            pass
        else:
            raise Unmodelled(name)


def run(start, instructions, tag, memory=None):
    machine = Machine(start, tag, memory)
    for at, ins in enumerate(instructions):
        machine.at = at
        machine.step(ins)
    return machine


_START = None


def shared_start():
    """One start state for questions about a single instruction. A machine copies it."""
    global _START
    if _START is None:
        _START = initial()
    return _START


def modelled(ins, memory=False):
    try:
        run(shared_start(), [ins], "probe", Memory() if memory else None)
        return True
    except Unmodelled:
        return False


def overwritten(ins, among=None):
    """Registers and flags whose value after the instruction cannot depend on their value
    before it. A decoder's "written" is not that: `shl %cl, %rax` writes the flags unless the
    count is zero, and then they keep what a compare before it left there.

    `among` limits the question to those locations. Raises `Unmodelled` like `run`."""
    start = shared_start()
    machine = run(start, [ins], "kill")
    out = set()
    for before, after in ((start[0], machine.r), (start[1], machine.f)):
        for name, old in before.items():
            if after[name] is old or (among is not None and name not in among):
                continue        # untouched, or not asked about
            new = z.simplify(after[name])
            other = z.Const("other_" + name, old.sort())
            if not new.eq(old) and z.substitute(new, (old, other)).eq(new):
                out.add(name)
    return out


def same(a, b):
    """Two addresses that are equal whatever the registers hold, as far as rewriting shows."""
    return a.eq(b) or z.is_true(z.simplify(a == b))


def kept_accesses(p, q):
    """The second program's accesses as a subsequence of the first's, or None.

    It may make no access the first does not make: every access of `q` is matched, in order,
    with one of `p` of the same kind and width at an address equal by construction. And an
    access it leaves out must be one that cannot be told from an earlier access it keeps: at
    the same address, no wider, and of the same kind, or a load after a store (a page that
    can be written can be read). Otherwise the two programs could fault differently."""
    kept, m = [], 0
    for kind, width, address, _ in q.accesses:
        while m < len(p.accesses) and not (
                p.accesses[m][:2] == (kind, width) and same(p.accesses[m][2], address)):
            m += 1
        if m == len(p.accesses):
            return None
        kept.append(m)
        m += 1
    for m, (kind, width, address, _) in enumerate(p.accesses):
        if m in kept:
            continue
        if not any(k < m and p.accesses[k][1] >= width and same(p.accesses[k][2], address)
                   and (p.accesses[k][0] == kind or (p.accesses[k][0], kind) == ("w", "r"))
                   for k in kept):
            return None
    return kept


def apart(first, second):
    """The byte ranges of two accesses do not meet, on the ring of 64-bit addresses."""
    (_, w1, a1, _), (_, w2, a2, _) = first, second
    return z.And(z.UGE(a2 - a1, bv(w1 // 8, 64)), z.UGE(a1 - a2, bv(w2 // 8, 64)))


def memory_difference(before, after, live, assume=()):
    """As `difference`, with memory modelled: a load reads what the program stored, the
    programs must leave the same memory behind, and `kept_accesses` must hold.

    `assume` lists pairs of instruction indices of `before` whose accesses are taken not to
    overlap. Those are premises from outside (a private stack frame), not conclusions."""
    start, memory = initial(), Memory()
    p, q = run(start, before, "p", memory), run(start, after, "q", memory)
    if kept_accesses(p, q) is None:
        return None
    probe = z.BitVec("probe_address", 64)
    parts = [p.byte(probe) != q.byte(probe)]
    for location in sorted(live):
        if location in p.r:
            parts.append(p.r[location] != q.r[location])
        elif location in p.f:
            parts.append(z.Xor(p.f[location], q.f[location]))
    parts = [part for part in parts if not z.is_false(z.simplify(part))]
    if not parts:
        return z.BoolVal(False)
    premises = memory.consistent()
    for i, j in assume:
        premises += [apart(x, y) for x in p.accesses if x[3] == i for y in p.accesses if x[3] != y[3] and y[3] == j]
    return z.And(*premises, z.Or(*parts))


def difference(before, after, live):
    """A formula that is satisfiable iff the two programs can be told apart on `live`.

    Returns None when they differ by construction (different loads).
    """
    start = initial()
    p, q = run(start, before, "p"), run(start, after, "q")
    if [w for w, _ in p.loads] != [w for w, _ in q.loads]:
        return None
    parts = [a != b for (_, a), (_, b) in zip(p.loads, q.loads)]
    for location in sorted(live):
        if location in p.r:
            parts.append(p.r[location] != q.r[location])
        elif location in p.f:
            parts.append(z.Xor(p.f[location], q.f[location]))
    # Syntactically equal sides need no solver. The disjunction keeps every live location.
    parts = [part for part in parts if not z.is_false(z.simplify(part))]
    return z.Or(*parts) if parts else z.BoolVal(False)


def evaluate(instructions, registers, flags):
    """Run on concrete values. An undefined flag comes back as None."""
    start = ({g: bv(registers.get(g, 0), 64) for g in GPRS},
             {f: z.BoolVal(bool(flags.get(f, False))) for f in FLAGS})
    machine = run(start, instructions, "eval")
    if machine.loads:
        raise Unmodelled("load in concrete evaluation")
    out_r = {g: z.simplify(v).as_long() for g, v in machine.r.items()}
    out_f = {}
    for name, value in machine.f.items():
        value = z.simplify(value)
        out_f[name] = True if z.is_true(value) else False if z.is_false(value) else None
    return out_r, out_f

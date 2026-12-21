"""A64 AdvSIMD, little-endian AArch64 user mode with AdvSIMD enabled.

Restricted transcription of Sail-ARMv8 / ASL operations. Byte tuples put
element 0 in the least significant bits. Only X0..X30 bases are supported.
See https://github.com/rems-project/sail-arm (Armv8.5-A model).
"""

import z3 as z

from .base import (
    ABI,
    ASCII,
    COUNT,
    DELIM,
    FIND,
    LUTS,
    SCAN,
    SRC,
    TABLE,
    WORD,
    ArchSpec,
    Codec,
    Field,
    Machine,
    VectorBackend,
    choose,
    field,
    lookup,
    low,
    shr,
    wide,
)

D, N, M = field(0), field(5), field(16)
BR = field(5, 19, signed=True)
IMM12 = field(10, 12)
# Byte shift encodes immh:immb = 16 - shift, with immh fixed to 0001.
SHIFT = field(16, 3, invert=8)
CODEC = Codec(
    {
        "ld1": (0x4C407000, D, N),
        "ldr.q": (0x3DC00000, D, N, field(10, 12, scale=16)),
        "str.q": (0x3D800000, D, N, field(10, 12, scale=16)),
        "ldrb": (0x39400000, D, N),
        "strb": (0x39000000, D, N),
        "dup": (0x4E010C00, D, N),
        "movi": (0x4F00E400, D, Field(((5, 5), (16, 3)))),
        "and": (0x4E201C00, D, N, M),
        "orr": (0x4EA01C00, D, N, M),
        "eor": (0x6E201C00, D, N, M),
        "ushr": (0x6F080400, D, N, SHIFT),
        "tbl": (0x4E000000, D, N, M),
        "cmeq": (0x6E208C00, D, N, M),
        "cmhi": (0x6E203400, D, N, M),
        "cmgt": (0x4E203400, D, N, M),
        "cmge": (0x4E203C00, D, N, M),
        "cmtst": (0x4E208C00, D, N, M),
        "umaxv": (0x6E30A800, D, N),
        "addv": (0x4E31B800, D, N),
        "shrn": (0x0F088400, D, N, SHIFT),
        "umov.d": (0x4E083C00, D, N),
        "umov.b": (0x0E013C00, D, N, field(17, 4)),
        "rbit": (0xDAC00000, D, N),
        "clz": (0xDAC01000, D, N),
        "cnt": (0x4E205800, D, N),
        "ext": (0x6E000000, D, N, M, field(11, 4)),
        "add.16b": (0x4E208400, D, N, M),
        "sub.16b": (0x6E208400, D, N, M),
        "add": (0x8B000000, D, N, M),
        "sub": (0xCB000000, D, N, M),
        "addi": (0x91000000, D, N, IMM12),
        "subi": (0xD1000000, D, N, IMM12),
        "cmp": (0xF100001F, N, IMM12),
        "lsr": (0xD340FC00, D, N, field(16, 6)),
        "cbz": (0xB4000000, D, BR),
        "cbnz": (0xB5000000, D, BR),
        "b.cc": (0x54000000, field(0, 4), BR),
        "b": (0x14000000, field(0, 26, signed=True)),
        "ret": (0xD65F03C0,),
    }
)


def _unsigned_gt(a, b):
    return a > b if isinstance(a, int) and isinstance(b, int) else z.UGT(a, b)


def _signed(b):
    return b - 256 if isinstance(b, int) and b >= 128 else b


def _lane(op, a, b):
    if op == "and":
        return a & b
    if op == "orr":
        return a | b
    if op == "eor":
        return a ^ b
    if op == "add.16b":
        return low(a + b)
    if op == "sub.16b":
        return low(a - b)
    if op == "cmeq":
        cond = a == b
    elif op == "cmhi":
        cond = _unsigned_gt(a, b)
    elif op == "cmgt":
        cond = _signed(a) > _signed(b)
    elif op == "cmge":
        cond = _signed(a) >= _signed(b)
    elif op == "cmtst":
        cond = (a & b) != 0
    else:
        raise ValueError(f"unmodeled A64 instruction {op}")
    return choose(cond, 255, 0, 8)


def _clz(x):
    if isinstance(x, int):
        return 64 - x.bit_length()
    n = 64
    for i in range(64):
        n = choose(z.Extract(i, i, x) == 1, 63 - i, n)
    return n


class Neon(Machine):
    result_reg = 0
    init = ("sub", 3, 1, 1)
    entry_regs = (0, 1, 2, 31)

    def __init__(self, code, key, data, arg, lanes):
        if lanes != 16:
            raise ValueError("AdvSIMD requires 16 byte lanes")
        super().__init__(code, key, data, arg, lanes)
        self.x[:3] = [SRC, len(data), TABLE if key in LUTS else wide(arg) if key == DELIM else 0]
        self.compare = None

    def condition(self, cc):
        def invert(flag):
            return not flag if isinstance(flag, bool) else z.Not(flag)

        if self.compare is None:
            raise ValueError("uninitialized NZCV")
        a, b = self.compare
        # CMP immediate subtracts a nonnegative imm12.
        neg = low(shr((a - b) & WORD, 63), 1) == 1
        zero = a == b
        carry = a >= b if isinstance(a, int) else z.UGE(a, b)
        overflow = (low(shr(a, 63), 1) == 1) & invert(neg)
        positive = neg == overflow
        flag = (zero, carry, neg, overflow, carry & invert(zero), positive, positive & invert(zero), True)[
            cc >> 1
        ]
        return invert(flag) if cc & 1 and cc != 15 else flag

    def step(self, op, d, n=0, m=0, imm=0):
        x, v = self.x, self.v
        if op in ("ld1", "ldr.q", "str.q", "ldrb", "strb", "addi", "subi") and n == 31:
            raise ValueError("SP is outside the modeled ABI")
        if op in ("addi", "subi", "cmp") and d == 31:
            raise ValueError("SP is outside the modeled ABI")
        if op == "b":
            return True, d
        if op == "b.cc":
            return self.condition(d), n
        if op in ("cbz", "cbnz"):
            return (x[d] == 0 if op == "cbz" else x[d] != 0), n
        if op == "cmp":
            self.compare = (x[d], n)
        elif op in ("ld1", "ldr.q"):
            v[d] = self.load(x[n] + m, 16)
        elif op == "str.q":
            self.store(x[n] + m, v[d])
        elif op == "ldrb":
            x[d] = wide(self.load(x[n], 1)[0])
        elif op == "strb":
            self.store(x[n], (low(x[d]),))
        elif op == "dup":
            v[d] = (low(x[n]),) * 16
        elif op == "movi":
            v[d] = (n,) * 16
        elif op == "ushr":
            v[d] = tuple(shr(b, m) for b in v[n])
        elif op == "tbl":
            v[d] = tuple(lookup(v[n], i) for i in v[m])
        elif op in ("umaxv", "addv"):
            value = 0
            for b in v[n]:
                value = low(value + b) if op == "addv" else choose(_unsigned_gt(b, value), b, value, 8)
            v[d] = (value,) + (0,) * 15
        elif op == "shrn":
            # Pair adjacent bytes as little-endian halfwords, truncate after shift.
            v[d] = (
                tuple(low(shr(wide(a, 16) | (wide(b, 16) << 8), m)) for a, b in zip(v[n][::2], v[n][1::2]))
                + (0,) * 8
            )
        elif op == "umov.d":
            x[d] = sum(wide(b) << (8 * i) for i, b in enumerate(v[n][:8]))
        elif op == "umov.b":
            x[d] = wide(v[n][m])
        elif op == "rbit":
            a = x[n]
            x[d] = (
                int(f"{a:064b}"[::-1], 2)
                if isinstance(a, int)
                else z.Concat(*(z.Extract(i, i, a) for i in range(64)))
            )
        elif op == "clz":
            x[d] = _clz(x[n])
        elif op == "cnt":
            v[d] = tuple(sum(shr(b, i) & 1 for i in range(8)) for b in v[n])
        elif op == "ext":
            v[d] = (v[n] + v[m])[imm : imm + 16]
        elif op == "lsr":
            x[d] = shr(x[n], m)
        elif op in ("add", "sub", "addi", "subi"):
            b = m if op.endswith("i") else x[m]
            x[d] = (x[n] + b if op.startswith("add") else x[n] - b) & WORD
        else:
            v[d] = tuple(_lane(op, a, b) for a, b in zip(v[n], v[m]))
        x[31] = 0


class Arm64Sail(VectorBackend):
    spec = ArchSpec("aarch64-unknown-linux-gnu", "sail_arm_qf_bv", 183, "AdvSIMD", (128,))
    keys = tuple(ABI)
    machine = Neon
    codec = CODEC
    objdump = "aarch64-linux-gnu-objdump"
    qemu = "qemu-aarch64"

    def chunk_lengths(self, width):
        return (16, 1)

    def program(self, key):
        self._require(key, 128)
        # X0 cursor, X1 remaining, X2 argument, X3 offset/count/carry. Only
        # caller-saved registers. Tail loads exactly one byte, never pads a read.
        ops = [("sub", 3, 1, 1)]
        if key == DELIM:
            ops += [("dup", 1, 2)]
            pred = [("cmeq", 0, 0, 1)]
        elif key == ASCII:
            ops += [("movi", 1, 255)]
            pred = [("cmge", 0, 1, 0)]  # signed -1 >= b
        elif key in LUTS:
            ops += [("ldr.q", 1, 2, 0), ("ldr.q", 2, 2, 16), ("movi", 3, 15)]
            pred = [
                ("and", 4, 0, 3),
                ("ushr", 5, 0, 4),
                ("tbl", 4, 1, 4),
                ("tbl", 5, 2, 5),
                ("and", 4, 4, 5),
                ("cmtst", 0, 4, 4),
            ]
        else:
            pred = []
        if key in (SCAN, COUNT):
            ops += [("movi", 6, 0)]
        ops += ["loop", ("cmp", 1, 16), ("b.cc", 3, "tail"), ("ld1", 0, 0), *pred]
        if key == SCAN:
            for distance in (1, 2, 4, 8):
                ops += [("ext", 1, 6, 0, 16 - distance), ("add.16b", 0, 0, 1)]
            ops += [("dup", 1, 3), ("add.16b", 0, 0, 1), ("str.q", 0, 0, 0), ("umov.b", 3, 0, 15)]
        elif key == COUNT:
            ops += [("sub.16b", 0, 6, 0), ("addv", 0, 0), ("umov.b", 4, 0, 0), ("add", 3, 3, 4)]
        else:
            ops += [
                ("shrn", 0, 0, 4),
                ("umov.d", 4, 0),
                ("rbit", 4, 4),
                ("clz", 4, 4),
                ("lsr", 4, 4, 2),
                ("cmp", 4, 16),
                ("b.cc", 3, "hit"),
                ("addi", 3, 3, 16),
            ]
        ops += [
            ("addi", 0, 0, 16),
            ("subi", 1, 1, 16),
            ("b", "loop"),
            "tail",
            ("cbz", 1, "done"),
            ("ldrb", 4, 0),
        ]
        if key == SCAN:
            ops += [("add", 3, 3, 4), ("strb", 3, 0)]
        else:
            ops += [("dup", 0, 4), *pred, ("umov.b", 4, 0, 0)]
            if key == COUNT:
                ops += [("lsr", 4, 4, 7), ("add", 3, 3, 4)]
            else:
                ops += [("cbnz", 4, "done"), ("addi", 3, 3, 1)]
        ops += [("addi", 0, 0, 1), ("subi", 1, 1, 1), ("b", "tail")]
        if key not in (SCAN, COUNT):
            ops += ["hit", ("add", 3, 3, 4)]
        ops += ["done", ("add", 0, 3, 31), ("ret",)]
        return ops


# Mutate encoded operands or opcodes. Each replacement is a legal instruction.
MUTATIONS = (
    (DELIM, ("cmeq", 0, 0, 1), ("cmhi", 0, 0, 1)),
    (ASCII, ("cmge", 0, 1, 0), ("cmgt", 0, 1, 0)),
    (DELIM, ("shrn", 0, 0, 4), ("shrn", 0, 0, 5)),
    (ASCII, ("lsr", 4, 4, 2), ("lsr", 4, 4, 1)),
    (FIND, ("ushr", 5, 0, 4), ("orr", 5, 0, 0)),
    (FIND, ("tbl", 5, 2, 5), ("tbl", 5, 2, 4)),
    (FIND, ("movi", 3, 15), ("movi", 3, 14)),
    (FIND, ("cmtst", 0, 4, 4), ("cmeq", 0, 4, 4)),
    (COUNT, ("sub.16b", 0, 6, 0), ("add.16b", 0, 6, 0)),
    (COUNT, ("addv", 0, 0), ("umaxv", 0, 0)),
    (SCAN, ("ext", 1, 6, 0, 12), ("ext", 1, 6, 0, 13)),
    (SCAN, ("umov.b", 3, 0, 15), ("umov.b", 3, 0, 14)),
)

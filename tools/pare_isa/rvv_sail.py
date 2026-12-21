"""RV64 V 1.0, SEW=8, LMUL=1, unmasked, vstart=0, little endian.

Sail-RISC-V subset (https://github.com/riscv/sail-riscv). The interpreter
chooses the permitted maximum VL for each AVL. Chunk proofs enumerate
every active VL, including those of implementations that balance the tail.
The GC triple alone does not imply +v. Callers must enable the V extension.
"""

import z3 as z

from .base import (
    ASCII,
    COUNT,
    DELIM,
    FIND,
    LUTS,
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

RD, RS1, RS2 = field(7), field(15), field(20)
# B-type breaks its displacement across four fields. This subset has no
# compressed instructions, so bits 0 and 1 of the displacement are zero.
BR = Field(((9, 3), (25, 6), (7, 1), (31, 1)), signed=True)
CODEC = Codec(
    {
        "vsetvli": (0x00007057, RD, RS1),  # e8,m1,tu,mu
        "vle8.v": (0x02000007, RD, RS1),
        "vmseq.vx": (0x62004057, RD, RS2, RS1),
        "vmsgtu.vx": (0x7A004057, RD, RS2, RS1),
        "vand.vx": (0x26004057, RD, RS2, RS1),
        "vsrl.vi": (0xA2003057, RD, RS2, RS1),
        "vrgather.vv": (0x32000057, RD, RS2, RS1),
        "vand.vv": (0x26000057, RD, RS2, RS1),
        "vmsne.vi": (0x66003057, RD, RS2, field(15, signed=True)),
        "vfirst.m": (0x4208A057, RD, RS2),
        "vcpop.m": (0x42082057, RD, RS2),
        "vslideup.vi": (0x3A003057, RD, RS2, RS1),
        "vadd.vv": (0x02000057, RD, RS2, RS1),
        "addi": (0x00000013, RD, RS1, field(20, 12, signed=True)),
        "add": (0x00000033, RD, RS1, RS2),
        "sub": (0x40000033, RD, RS1, RS2),
        "bgez": (0x00005063, RS1, BR),
        "bltz": (0x00004063, RS1, BR),
        "bnez": (0x00001063, RS1, BR),
        "ret": (0x00008067,),
    }
)


class RVV(Machine):
    result_reg = 10
    init = ("addi", 13, 0, 0)
    entry_regs = (0, 10, 11, 12)

    def __init__(self, code, key, data, arg, lanes):
        if lanes not in (16, 32):
            raise ValueError("expected VLEN 128 or 256")
        super().__init__(code, key, data, arg, lanes)
        self.vlmax, self.vl = lanes, None
        self.x[10:13] = [SRC, len(data), TABLE if key in LUTS else wide(arg) if key == DELIM else 0]

    def step(self, op, d, n, m=0):
        x, v = self.x, self.v
        vl = self.vl
        if op == "bnez":
            return x[d] != 0, n
        if op in ("bgez", "bltz"):
            return low(shr(x[d], 63), 1) == int(op == "bltz"), n
        if op == "vsetvli":
            if n:
                self.vl = min(x[n], self.vlmax)
            elif d:
                self.vl = self.vlmax
            elif vl is None:
                raise ValueError("unknown prior vector state")
            x[d] = self.vl
        elif op in ("add", "sub", "addi"):
            rhs = m if op == "addi" else x[m]
            x[d] = (x[n] - rhs if op == "sub" else x[n] + rhs) & WORD
        elif vl is None:
            raise ValueError("vector instruction before vsetvli")
        elif op == "vle8.v":
            v[d] = self.load(x[n], vl) + v[d][vl:]
        elif op in ("vmseq.vx", "vmsgtu.vx", "vmsne.vi"):
            # Mask elements occupy one bit each. Retain old agnostic tail
            # bits, a permitted choice. Reductions never inspect those bits.
            mask = list(v[d])
            for i, b in enumerate(v[n][:vl]):
                if op == "vmsne.vi":
                    cond = b != (m & 255)
                elif op == "vmseq.vx":
                    cond = b == low(x[m])
                else:
                    limit = low(x[m])
                    cond = b > limit if isinstance(b, int) and isinstance(limit, int) else z.UGT(b, limit)
                bit = 1 << (i % 8)
                mask[i // 8] = (mask[i // 8] & ~bit) | choose(cond, bit, 0, 8)
            v[d] = tuple(mask)
        elif op in ("vfirst.m", "vcpop.m"):
            first = op == "vfirst.m"
            value = WORD if first else 0
            for i in (reversed(range(vl)) if first else range(vl)):
                hit = (v[n][i // 8] & (1 << (i % 8))) != 0
                value = choose(hit, i, value) if first else value + choose(hit, 1, 0)
            x[d] = value
        else:
            if (op == "vrgather.vv" and d in (n, m)) or (op == "vslideup.vi" and d == n):
                raise ValueError("reserved RVV register overlap")
            row = list(v[d])
            for i in range(vl):
                b = v[n][i]
                if op == "vand.vx":
                    row[i] = b & low(x[m])
                elif op == "vsrl.vi":
                    row[i] = shr(b, m & 7)
                elif op == "vrgather.vv":
                    # Reads use VLMAX, even when the active VL is one byte.
                    row[i] = lookup(v[n], v[m][i])
                elif op == "vand.vv":
                    row[i] = b & v[m][i]
                elif op == "vslideup.vi":
                    if i >= m:
                        row[i] = v[n][i - m]
                elif op == "vadd.vv":
                    row[i] = low(b + v[m][i])
                else:
                    raise ValueError(f"unmodeled RVV instruction {op}")
            v[d] = tuple(row)
        x[0] = 0


class RVVSail(VectorBackend):
    spec = ArchSpec("riscv64gc-unknown-linux-gnu", "sail_riscv_qf_bv", 243, "+v 1.0", (128, 256))
    keys = (DELIM, ASCII, FIND, COUNT)
    machine = RVV
    codec = CODEC
    objdump = "riscv64-linux-gnu-objdump"
    qemu = "qemu-riscv64"

    def chunk_lengths(self, width):
        return range(1, width // 8 + 1)

    def program(self, key):
        self._require(key, 128)
        # a0 cursor, a1 remaining, a2 argument, a3 offset/count, a4 VL,
        # a5 reduction, a6 byte constant. v1 and v2 hold exactly 16 LUT bytes.
        ops = [("addi", 13, 0, 0)]
        if key == ASCII:
            ops += [("addi", 16, 0, 127)]
        if key in LUTS:
            ops += [
                ("addi", 16, 0, 16),
                ("vsetvli", 14, 16),
                ("vle8.v", 1, 12),
                ("addi", 15, 12, 16),
                ("vle8.v", 2, 15),
                ("addi", 16, 0, 15),
            ]
        ops += ["loop", ("vsetvli", 14, 11), ("vle8.v", 3, 10)]
        if key == DELIM:
            ops += [("vmseq.vx", 0, 3, 12)]
        elif key == ASCII:
            ops += [("vmsgtu.vx", 0, 3, 16)]
        else:
            ops += [
                ("vand.vx", 4, 3, 16),
                ("vsrl.vi", 5, 3, 4),
                ("vrgather.vv", 6, 1, 4),
                ("vrgather.vv", 7, 2, 5),
                ("vand.vv", 6, 6, 7),
                ("vmsne.vi", 0, 6, 0),
            ]
        if key == COUNT:
            ops += [("vcpop.m", 15, 0), ("add", 13, 13, 15)]
        else:
            ops += [("vfirst.m", 15, 0), ("bgez", 15, "hit"), ("add", 13, 13, 14)]
        ops += [("add", 10, 10, 14), ("sub", 11, 11, 14), ("bnez", 11, "loop"), ("add", 10, 13, 0), ("ret",)]
        if key != COUNT:
            ops += ["hit", ("add", 10, 13, 15), ("ret",)]
        return ops


MUTATIONS = (
    (DELIM, ("vmseq.vx", 0, 3, 12), ("vmsgtu.vx", 0, 3, 12)),
    (DELIM, ("vfirst.m", 15, 0), ("vcpop.m", 15, 0)),
    (ASCII, ("addi", 16, 0, 127), ("addi", 16, 0, 128)),
    (ASCII, ("bgez", 15, 7), ("bltz", 15, 7)),
    (FIND, ("vand.vx", 4, 3, 16), ("vand.vx", 4, 3, 0)),
    (FIND, ("vsrl.vi", 5, 3, 4), ("vsrl.vi", 5, 3, 3)),
    (FIND, ("vrgather.vv", 7, 2, 5), ("vrgather.vv", 7, 1, 5)),
    (FIND, ("vmsne.vi", 0, 6, 0), ("vmsne.vi", 0, 6, 1)),
    (COUNT, ("vand.vv", 6, 6, 7), ("vadd.vv", 6, 6, 7)),
    (COUNT, ("vcpop.m", 15, 0), ("vfirst.m", 15, 0)),
)

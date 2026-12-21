"""Finite byte predicates. Synthesis proposes a witness, never a verdict."""
import z3 as z

from .bv import bv
from .llvm import require

NIBBLE = "bytes:find_first_nibble_lut"
CLASS = "bytes:find_first_byte_class"
BYTE_CLASSES = (NIBBLE, CLASS)


def select(data, index):
    """Balanced BV mux. Caller proves bounds on every path issuing a load."""
    require(data, "empty_table")
    values = [bv(x, 8) for x in data]
    bit = 0
    while len(values) > 1:
        high = z.Extract(bit, bit, index) == 1
        if len(values) % 2:
            values.append(values[-1])
        values = [a if a.eq(b) else z.If(high, b, a)
                  for a, b in zip(values[::2], values[1::2])]
        bit += 1
    return values[0]


def members(predicate, byte):
    # Check before simplification so that no arbitrary runtime input is
    # specialized using a model, even on a rarely taken branch.
    seen, pending = set(), [predicate]
    while pending:
        node = pending.pop()
        if node.get_id() in seen:
            continue
        seen.add(node.get_id())
        if z.is_const(node) and node.decl().kind() == z.Z3_OP_UNINTERPRETED:
            require(node.eq(byte), "runtime_byte_class")
        pending.extend(node.children())
    predicate = z.simplify(predicate)
    result = []
    for i in range(256):
        value = z.simplify(z.substitute(predicate, (byte, bv(i, 8))))
        require(z.is_true(value) or z.is_false(value), "nonconstant_byte_class")
        if z.is_true(value):
            result.append(i)
    require(0 < len(result) < 256, "trivial_byte_class")
    # Reject negated tiny-set skip loops (<= 16 continuing bytes, e.g.
    # skip-spaces/skip-zeros/skip-digits): runs exit near index 0 and
    # paying out-of-line AVX2 call + vzeroupper + register spills regresses.
    require(len(result) <= 239, "high_hit_density")
    return result


def synthesize(values):
    rows = [0] * 16
    for b in values:
        rows[b >> 4] |= 1 << (b & 15)
    planes = {}
    data = bytearray(64)
    for hi, row in enumerate(rows):
        if not row:
            continue
        plane = planes.setdefault(row, len(planes))
        base, mask = 32 * (plane // 8), 1 << (plane % 8)
        data[base + 16 + hi] = mask
        for lo in range(16):
            if row & (1 << lo):
                data[base + lo] |= mask
    return bytes(data[:32] if len(planes) <= 8 else data)


def matches(data, byte):
    require(len(data) in (32, 64), "lut_length")
    lo, hi = z.Extract(3, 0, byte), z.Extract(7, 4, byte)
    result = bv(0, 8)
    for i in range(0, len(data), 32):
        result |= select(data[i:i+16], lo) & select(data[i+16:i+32], hi)
    return result != 0

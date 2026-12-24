"""Everything about a region contract that can be read off without a solver, computed once and shared by all engines.

    from evis_contract import blackboard
    bb = blackboard.build_blackboard(contract)               a dict that schema.validate accepts
    bb.intervals[i], bb.known_bits[i]                        bounds of node i

Five passes over the nodes, each in linear time:

  A  which nodes are never undef or poison (noundef_gate's rules and stricter ones), and what the gate has against the contract
  B  bounds and known bits of every node. Carried values start from their first value and are widened after three rounds
  C  streams, tables and blocks of memory, and whether an address comes out of memory itself
  D  the shape of the region, what each carried value depends on, and reductions
  E  floating point: which lemmas of fp_lemmas.py apply, and whether somebody looks at the bits of a NaN

What the bounds mean. They hold for the value that the contract gives a node in every turn of a region that is entered, as long as the
source is not undefined there and what the contract says about itself is true (verify.check_self proves that, nothing here does). Nodes that
only the part of the function behind the loop uses are bounded under the same condition. The bounds of a node that may be poison say nothing
about a freeze of it, and a freeze gets none unless pass A knows its operand.

What may be used: `range` and `nonnull` only with noundef, a flag (nuw, nsw, nneg) only if the node is listed in no_poison_facts under a
condition that is always 1. `or disjoint` and the index of an insertelement are never used, since they are what pass B is asked to show.

A contract is taken for well-formed. No solver is imported, and a test looks. Not a script: `types.py` beside it would hide the one of Python.
"""
import dataclasses
import functools
import hashlib
import json
import time

from pare_alive2 import noundef_gate
from pare_contract import schema

from . import fp_lemmas, types
from .types import (BlockFact, CFGStructure, FloatLemmaFacts, Interval, KnownBits, NoundefFact, PhiFact, ReductionCandidate, StreamFact, StreamGroup,
                    TableFact)

ROUNDS = 3  # of joins before the bounds of a carried value are widened
MOST_NODES = 2000  # beyond that nothing is known about carried values that are no counters
TABLE = 4096  # entries of a table that are looked at for their bounds
LOOKUP = 1 << 20  # bytes: a larger index is no lookup in a table
DEEP = 48  # additions followed to find the root of an address

UNDEF, POISON = 1, 2
DIVIDE = {"udiv", "sdiv", "urem", "srem"}
REDUCE = {"add", "mul", "and", "or", "xor", "umin", "umax", "smin", "smax", "uadd_sat"}
CLAMPS = {"smax", "smin", "umin", "umax", "uadd_sat", "usub_sat", "sadd_sat", "ssub_sat", "ashr", "sdiv"}
COMPARE = {"eq", "ne", "ult", "ule", "ugt", "uge", "slt", "sle", "sgt", "sge"}
OPPOSITE = {"eq": "ne", "ne": "eq", "ult": "uge", "uge": "ult", "ule": "ugt", "ugt": "ule", "slt": "sge", "sge": "slt", "sle": "sgt", "sgt": "sle"}
SWAPPED = {"eq": "eq", "ne": "ne", "ult": "ugt", "ugt": "ult", "ule": "uge", "uge": "ule", "slt": "sgt", "sgt": "slt", "sle": "sge", "sge": "sle"}
OUTSIDE = {"load", "mem_result", "call_out", "call_exit"}  # leaves that come out of memory or a call
GROWS = ("grow", "reserve", "realloc", "alloc")
SHORT_STEP = 255  # bytes that a cursor over text moves on in one turn at most. A letter or an escape has up to four, but where a table of bytes says how many,
# nobody knows more than that it is a byte
BY_ONE_BIT = {"and": 0x80, "lshr": 7, "ashr": 7, "shl": None}  # ways to ask for the highest bit of a byte, besides comparing it with 127, 128 or 0


@dataclasses.dataclass(frozen=True, slots=True)
class FactBlackboard(types.FactBlackboard):
    """With four facts that the engines of Wave G start from. All are guesses about a shape, and a guess may only be too generous. (types.py is where
    they belong: whoever may edit it moves the four lines there and drops this class.)"""
    has_monotonic_byte_cursor: bool = False  # a byte is loaded at a cursor that moves on by 0 to SHORT_STEP bytes, as the data decides
    has_monotonic_write_cursor: bool = False  # something is stored at a place that a carried value decides about which is no counter
    has_varint_shape: bool = False  # bytes of which the highest bit is asked for and the others are put together, here or in a loop inside
    has_pure_summarized_callee: bool = False  # every function that is called here has a summary, comes back, and writes only through its arguments


# -- bounds: (umin, umax, smin, smax, known zeros, known ones) -----------------------------------------------------------

@functools.lru_cache(None)
def top(w):
    return 0, (1 << w) - 1, -(1 << w - 1), (1 << w - 1) - 1, 0, 0


def constant(w, v):
    m = (1 << w) - 1
    v &= m
    s = v - m - 1 if v >> w - 1 else v
    return v, v, s, s, m ^ v, v


def meet(w, lo, hi, sl, sh, z, o):
    """The bounds, each tightened by the others. If they contradict each other no run gets here, and anything is true: nothing is said."""
    t = top(w)
    m, h = t[1], 1 << w - 1
    for _ in range(3):
        if o > lo:
            lo = o
        if m ^ z < hi:
            hi = m ^ z
        if lo > hi or sl > sh or z & o:
            return t
        if hi < h or lo >= h:
            by = m + 1 if lo >= h else 0
            sl, sh = max(sl, lo - by), min(sh, hi - by)
        elif sl >= 0:
            lo, hi = max(lo, sl), min(hi, sh)
        elif sh < 0:
            lo, hi = max(lo, sl + m + 1), min(hi, sh + m + 1)
        if lo > hi or sl > sh:
            return t
        n = (lo ^ hi).bit_length()
        same = m >> n << n
        z2, o2 = z | same & ~lo, o | same & lo
        if z2 == z and o2 == o:
            break
        z, o = z2, o2
    if z & o:
        return t
    out = lo, hi, sl, sh, z, o
    return t if out == t else out


def join(s, t):
    return s if s is t else (min(s[0], t[0]), max(s[1], t[1]), min(s[2], t[2]), max(s[3], t[3]), s[4] & t[4], s[5] & t[5])


def low_zeros(z):
    return (~z & z + 1).bit_length() - 1


def _sum(m, za, oa, zb, ob, carry):
    """Known bits of a + b + carry: a carry is known where the largest and the smallest operands agree about it."""
    most, least = (m ^ za) + (m ^ zb) + carry, oa + ob + carry
    known = (za | oa) & (zb | ob) & (~(most ^ za ^ zb) | least ^ oa ^ ob) & m
    return ~most & known, least & known


def _wrapped(lo, hi, low, high, clamp):
    """The range lo..hi of whole numbers as numbers from low to high, which has a power of two of them."""
    if lo < low or hi > high:
        size = high - low + 1
        if lo > high and hi - size <= high:
            return lo - size, hi - size
        if hi < low and lo + size >= low:
            return lo + size, hi + size
        return (max(lo, low), min(hi, high)) if clamp else (low, high)
    return lo, hi


def _add(w, a, b, nuw=False, nsw=False):
    m, h = (1 << w) - 1, 1 << w - 1
    return meet(w, *_wrapped(a[0] + b[0], a[1] + b[1], 0, m, nuw), *_wrapped(a[2] + b[2], a[3] + b[3], -h, h - 1, nsw), *_sum(m, a[4], a[5], b[4], b[5], 0))


def _sub(w, a, b, nuw=False, nsw=False):
    m, h = (1 << w) - 1, 1 << w - 1
    return meet(w, *_wrapped(a[0] - b[1], a[1] - b[0], 0, m, nuw), *_wrapped(a[2] - b[3], a[3] - b[2], -h, h - 1, nsw), *_sum(m, a[4], a[5], b[5], b[4], 1))


def _mul(w, a, b, nuw=False, nsw=False):
    m, h = (1 << w) - 1, 1 << w - 1
    corners = a[2] * b[2], a[2] * b[3], a[3] * b[2], a[3] * b[3]
    lo, hi, sl, sh = a[0] * b[0], a[1] * b[1], min(corners), max(corners)
    if hi > m:
        lo, hi = (lo, m) if nuw else (0, m)
    if sl < -h or sh >= h:
        sl, sh = (max(sl, -h), min(sh, h - 1)) if nsw else (-h, h - 1)
    return meet(w, lo, hi, sl, sh, (1 << min(w, low_zeros(a[4]) + low_zeros(b[4]))) - 1, 0)


def _shl(w, a, b, nuw=False, nsw=False):
    m, h = (1 << w) - 1, 1 << w - 1
    k = b[0]
    if b[1] >= w:
        return top(w)
    if k != b[1]:  # by an unknown amount
        lo, hi = (a[0] << k, a[1] << b[1]) if a[1] << b[1] <= m else (0, m)
        return meet(w, lo, hi, -h, h - 1, (1 << min(w, low_zeros(a[4]) + k)) - 1, 0)
    lo, hi, sl, sh = a[0] << k, a[1] << k, a[2] << k, a[3] << k
    if hi > m:
        lo, hi = (lo, m) if nuw else (0, m)
    if sl < -h or sh >= h:
        sl, sh = (max(sl, -h), min(sh, h - 1)) if nsw else (-h, h - 1)
    return meet(w, lo, hi, sl, sh, (a[4] << k | (1 << k) - 1) & m, a[5] << k & m)


def _lshr(w, a, b):
    m, h = (1 << w) - 1, 1 << w - 1
    k, most = min(b[0], w), min(b[1], w)
    z = o = 0
    if k == most:
        z, o = a[4] >> k | m ^ m >> k, a[5] >> k
    return meet(w, a[0] >> most, a[1] >> k, -h, h - 1, z, o)


def _ashr(w, a, b):
    m = (1 << w) - 1
    k, most = min(b[0], w - 1), min(b[1], w - 1)
    z = o = 0
    if k == most:
        high = m ^ m >> k
        z, o = a[4] >> k | (high if a[4] >> w - 1 else 0), a[5] >> k | (high if a[5] >> w - 1 else 0)
        if not (a[4] | a[5]) >> w - 1:
            z, o = z & ~high, o & ~high
    return meet(w, 0, m, min(a[2] >> k, a[2] >> most), max(a[3] >> k, a[3] >> most), z, o)


def _and(w, a, b):
    t = top(w)
    return meet(w, 0, min(a[1], b[1]), t[2], t[3], a[4] | b[4], a[5] & b[5])


def _or(w, a, b):
    t = top(w)
    return meet(w, max(a[0], b[0]), min(t[1], a[1] + b[1]), t[2], t[3], a[4] & b[4], a[5] | b[5])


def _xor(w, a, b):
    t = top(w)
    return meet(w, 0, min(t[1], a[1] + b[1]), t[2], t[3], a[4] & b[4] | a[5] & b[5], a[4] & b[5] | a[5] & b[4])


def _udiv(w, a, b):
    t = top(w)
    return t if not b[0] else meet(w, a[0] // b[1], a[1] // b[0], t[2], t[3], 0, 0)


def _urem(w, a, b):
    t = top(w)
    if a[1] < b[0]:
        return a
    z = o = 0
    if b[0] == b[1] and b[0] & b[0] - 1 == 0 and b[0]:
        z, o = a[4] | t[1] ^ b[0] - 1, a[5] & b[0] - 1
    return meet(w, 0, min(a[1], b[1] - 1) if b[0] else a[1], t[2], t[3], z, o)


def _sdiv(w, a, b):
    t = top(w)
    if b[2] != b[3] or b[2] <= 0:
        return t
    cut = lambda x: -(-x // b[2]) if x < 0 else x // b[2]  # noqa: E731
    return meet(w, 0, t[1], cut(a[2]), cut(a[3]), 0, 0)


def _srem(w, a, b):
    t = top(w)
    if b[2] != b[3] or not b[2]:
        return t
    most = abs(b[2]) - 1
    return meet(w, 0, t[1], max(-most, a[2]) if a[2] < 0 else 0, min(most, a[3]) if a[3] > 0 else 0, 0, 0)


def _choice(w, a, b, unsigned, pick):
    """The smaller or larger of two."""
    lo, hi, sl, sh, z, o = join(a, b)
    if unsigned:
        lo, hi = pick(a[0], b[0]), pick(a[1], b[1])
    else:
        sl, sh = pick(a[2], b[2]), pick(a[3], b[3])
    return meet(w, lo, hi, sl, sh, z, o)


def _saturated(w, lo, hi, signed):
    m, h = (1 << w) - 1, 1 << w - 1
    low, high = (-h, h - 1) if signed else (0, m)
    lo, hi = (min(high, max(low, x)) for x in (lo, hi))
    return meet(w, 0, m, lo, hi, 0, 0) if signed else meet(w, lo, hi, -h, h - 1, 0, 0)


def _abs(w, a):
    t = top(w)
    lo = 0 if a[2] <= 0 <= a[3] else min(abs(a[2]), abs(a[3]))
    return meet(w, lo, max(abs(a[2]), abs(a[3])), t[2], t[3], 0, 0)


def _bit(yes, no):
    return constant(1, 1) if yes else constant(1, 0) if no else top(1)


def _compared(op, n, a, b):
    m, h = (1 << n) - 1, 1 << n - 1
    if op in ("eq", "ne"):
        apart = a[1] < b[0] or b[1] < a[0] or a[3] < b[2] or b[3] < a[2] or a[4] & b[5] or a[5] & b[4]
        same = a[0] == a[1] == b[0] == b[1]
        return _bit(same, apart) if op == "eq" else _bit(apart, same)
    if op in ("ugt", "uge", "sgt", "sge"):
        return _compared(SWAPPED[op], n, b, a)
    if op in ("ult", "ule", "slt", "sle"):
        at = 0 if op[0] == "u" else 2
        return _bit(a[at + 1] < b[at], a[at] >= b[at + 1]) if op[2] == "t" else _bit(a[at + 1] <= b[at], a[at] > b[at + 1])
    signed = op[0] == "s"  # does it overflow?
    x, y = (a[2:4], b[2:4]) if signed else (a[:2], b[:2])
    if op[1:4] == "add":
        lo, hi = x[0] + y[0], x[1] + y[1]
    elif op[1:4] == "sub":
        lo, hi = x[0] - y[1], x[1] - y[0]
    else:
        corners = x[0] * y[0], x[0] * y[1], x[1] * y[0], x[1] * y[1]
        lo, hi = min(corners), max(corners)
    low, high = (-h, h - 1) if signed else (0, m)
    return _bit(lo > high or hi < low, low <= lo and hi <= high)


def _widened(op, w, n, a):
    m = (1 << w) - 1
    if op == "zext":
        return meet(w, a[0], a[1], a[0], a[1], a[4] | m ^ (1 << n) - 1, a[5])
    high = m ^ (1 << n) - 1
    return meet(w, 0, m, a[2], a[3], a[4] | (high if a[4] >> n - 1 else 0), a[5] | (high if a[5] >> n - 1 else 0))


def _cut(w, a, nuw=False, nsw=False):
    m, h = (1 << w) - 1, 1 << w - 1
    lo, hi, sl, sh = 0, m, -h, h - 1
    if nuw:
        lo, hi = a[0], min(a[1], m)
    elif a[0] >> w == a[1] >> w:
        lo, hi = a[0] & m, a[1] & m
    if nsw or -h <= a[2] and a[3] < h:
        sl, sh = max(a[2], -h), min(a[3], h - 1)
    return meet(w, lo, hi, sl, sh, a[4] & m, a[5] & m)


def _turned(op, w, x):
    if op == "bswap":
        return int.from_bytes(x.to_bytes(w // 8, "little"), "big")
    return int(f"{x:0{w}b}"[::-1], 2)


def _funnel(op, w, a, b, by):
    if by[0] != by[1]:
        return top(w)
    k, m = by[0] % w, (1 << w) - 1
    k = k if op == "fshl" else w - k
    t = top(w)
    return meet(w, *t[:4], *((x << k | y >> w - k) & m for x, y in ((a[4], b[4]), (a[5], b[5]))))


def transfer(op, w, a, widths, flags=()):
    """Bounds of op(a) of w bits. `flags` are those that hold for certain."""
    if op in ("add", "gep"):
        return _add(w, *a, "nuw" in flags, "nsw" in flags and op == "add")  # nsw of a gep is about a signed offset, not about the sum
    if op == "ite":
        return a[1] if a[0][0] else a[2] if not a[0][1] else join(a[1], a[2])
    if op == "zext":
        x = a[0]
        if "nneg" in flags:
            x = meet(widths[0], x[0], x[1], max(0, x[2]), x[3], x[4], x[5])
        return _widened(op, w, widths[0], x)
    if op == "trunc":
        return _cut(w, a[0], "nuw" in flags, "nsw" in flags)
    if op == "and":
        return _and(w, *a)
    if op == "or":
        return _or(w, *a)
    if op == "xor":
        return _xor(w, *a)
    if op == "not":
        x, m = a[0], (1 << w) - 1
        return m - x[1], m - x[0], -1 - x[3], -1 - x[2], x[5], x[4]
    if op == "lshr":
        return _lshr(w, *a)
    if op == "shl":
        return _shl(w, *a, "nuw" in flags, "nsw" in flags)
    if op == "mul":
        return _mul(w, *a, "nuw" in flags, "nsw" in flags)
    if op == "sub":
        return _sub(w, *a, "nuw" in flags, "nsw" in flags)
    if op in COMPARE or op[-3:] == "_ov":
        return _compared(op, widths[0], *a)
    if op == "sext":
        return _widened(op, w, widths[0], a[0])
    if op == "ashr":
        return _ashr(w, *a)
    if op in ("umin", "umax", "smin", "smax"):
        return _choice(w, *a, op[0] == "u", min if op[1:] == "min" else max)
    if op == "udiv":
        return _udiv(w, *a)
    if op == "urem":
        return _urem(w, *a)
    if op == "sdiv":
        return _sdiv(w, *a)
    if op == "srem":
        return _srem(w, *a)
    x = a[0]
    if op in ("uadd_sat", "usub_sat", "sadd_sat", "ssub_sat"):
        y, at = a[1], 0 if op[0] == "u" else 2
        ends = (x[at] + y[at], x[at + 1] + y[at + 1]) if op[1:4] == "add" else (x[at] - y[at + 1], x[at + 1] - y[at])
        return _saturated(w, *ends, op[0] == "s")
    if op == "ctpop":
        return meet(w, x[5].bit_count(), (top(w)[1] ^ x[4]).bit_count(), *top(w)[2:])
    if op == "ctlz":
        return meet(w, w - x[1].bit_length(), w - x[0].bit_length(), *top(w)[2:])
    if op == "cttz":
        return meet(w, low_zeros(x[4]), (x[5] & -x[5]).bit_length() - 1 if x[5] else w, *top(w)[2:])
    if op == "abs":
        return _abs(w, x)
    if op in ("bswap", "bitreverse"):
        return meet(w, *top(w)[:4], _turned(op, w, x[4]), _turned(op, w, x[5]))
    if op in ("fshl", "fshr"):
        return _funnel(op, w, *a)
    sign = 1 << w - 1
    if op == "fabs":  # these copy bits, NaN or not
        return meet(w, *top(w)[:4], x[4] | sign, x[5] & ~sign)
    if op == "fneg":
        return meet(w, *top(w)[:4], x[4] & ~sign | x[5] & sign, x[5] & ~sign | x[4] & sign)
    return top(w)  # floating point, crc32c, ushl_sat, sshl_sat


@functools.lru_cache(512)
def _entries(data, size, step):
    """Bounds of the numbers of `size` bytes that lie in these bytes, one every `step` bytes."""
    data = bytes.fromhex(data)
    v = [int.from_bytes(data[i:i + size], "little") for i in range(0, len(data) - size + 1, step)]
    w, every, none = 8 * size, (1 << 8 * size) - 1, 0
    for x in v:
        every &= x
        none |= x
    t = top(w)
    return meet(w, min(v), max(v), t[2], t[3], t[1] ^ none, every)


def _range(w, said):
    """[lo, hi) as LLVM writes it, which may go around. (1, 0) is "not 0"."""
    t = top(w)
    lo, hi = int(said[0]) & t[1], int(said[1]) - 1 & t[1]
    if lo == int(said[1]) & t[1]:
        return t
    out = (lo, hi) if lo <= hi else t[:2]
    a, b = (x - t[1] - 1 if x > t[3] else x for x in (lo, hi))
    return meet(w, *out, *((a, b) if a <= b else t[2:4]), 0, 0)


# -- the contract ----------------------------------------------------------------------------------------------------------

class _Region:
    """One contract while its facts are collected."""

    def __init__(self, c, children, post_opt):
        self.c, self.children, self.post_opt = c, children, post_opt
        body = c["body"]
        self.nodes, self.phis, self.effects, self.ranges = body["nodes"], body.get("phis", []), c["effects"], c["footprint"]["ranges"]
        self.exits, self.live = c["exits"], c.get("live_ins", [])
        self.loop = c["kind"] == "loop"
        self.kept = {i for i, g in body["no_poison_facts"] if self.always(g)}
        self.lut = {e["value"]: k for k, (e, r) in enumerate(zip(self.effects, self.ranges)) if r["kind"] == "lut"}
        self.given = {n: e for e in self.effects for n in e.get("returns", ())}  # node -> the call that returns it
        self.args = c.get("args") or (c.get("function") or {}).get("args") or []
        self.order = self._order()
        self.reach = self._reach()

    def always(self, g):
        n = self.nodes[g]
        return n["op"] == "const" and n["v"] == "1"

    def number(self, i):
        """The value of a constant node, else None."""
        n = self.nodes[i]
        return int(n["v"]) if n["op"] == "const" else None

    def signed(self, i):
        v, w = self.number(i), self.nodes[i]["w"]
        return None if v is None else v - (1 << w) if v >> w - 1 else v

    # -- the order of the nodes

    def _order(self):
        """All nodes, each after what its bounds are read from. Operands come first in the table, but the start of a carried value, what a
        live-in stands for and the place in a table need not."""
        more = {}
        for v in self.live:
            if v.get("def") is not None:
                more[v["node"]] = [v["def"]]
        for p in self.phis:
            more[p["node"]] = [p["init"], *((p["affine"]["start"], p["affine"]["step"]) if p["affine"] else ())]
        for n, k in self.lut.items():
            if self.effects[k]["object_offset"] is not None:
                more[n] = [self.effects[k]["object_offset"]]
        for i, n in enumerate(self.nodes):  # several nodes can stand for one live-in or one carried value
            if n["op"] in ("livein", "phi") and i not in more:
                at = self.live[n["x"]] if n["op"] == "livein" else self.phis[n["x"]]
                if at["node"] != i and at["node"] in more:
                    more[i] = more[at["node"]]
        self.more = more
        if all(k < i for i, ks in more.items() for k in ks):
            return range(len(self.nodes))
        out, state, nodes = [], bytearray(len(self.nodes)), self.nodes
        for root in range(len(nodes)):
            stack = [root]
            while stack:
                i = stack[-1]
                if state[i] == 2:
                    stack.pop()
                    continue
                todo = [k for k in (*nodes[i].get("a", ()), *more.get(i, ())) if not state[k]] if not state[i] else ()
                state[i] = 1
                if todo:
                    stack += todo
                    continue
                state[i] = 2
                out.append(i)
                stack.pop()
        return out

    def _reach(self):
        """For each node the set of nodes below it, itself included, as the bits of a number. Goes on from an entry of a constant table to
        its place in the table, and ends at what is read from memory or carried."""
        reach = [0] * len(self.nodes)
        for i in self.order:
            r = 1 << i
            for k in self.nodes[i].get("a", ()):
                r |= reach[k]
            if i in self.lut:
                for k in self.more.get(i, ()):
                    r |= reach[k]
            reach[i] = r
        return reach

    def bits_of(self, nodes):
        r = 0
        for i in nodes:
            r |= 1 << i
        return r


# -- A: undef and poison ---------------------------------------------------------------------------------------------------

def _leaf_doubt(r, i, n, safe, before):
    """UNDEF | POISON, or 0 for a leaf that has a value of its own for certain."""
    op = n["op"]
    if op in ("const", "iter", "global", "exit", "call_exit"):
        return 0
    if op == "phi":
        return 0 if n["x"] in safe else UNDEF | POISON
    if op in ("undef", "opaque", "loopout"):
        return UNDEF | POISON
    if op == "livein":
        v = r.live[n["x"]]
        if v.get("noundef"):
            return 0
        if before is None or v.get("def") is None:
            return UNDEF | POISON
        return before[v["def"]] | (0 if noundef_gate._promised_leaf(r.c, i) else POISON)  # never less doubt than the gate has
    if i in r.lut and r.c["globals"][r.effects[r.lut[i]]["global"]]["bytes"] is not None:
        return 0
    if op == "arg":
        said = r.args[n["x"]] if n["x"] < len(r.args) else {}
    elif op == "oload":
        said = r.c["function"]["effects"][n["x"]]
    elif op == "call_out":
        said = r.given.get(i) or {}
        if r.passed.get(i, (False,))[0]:
            return 0
    else:
        said = r.effects[n["x"]]
    return 0 if said.get("noundef") else UNDEF | POISON


def _doubts(r, safe, kept, before):
    """What each node may be, from its operands and its own operator. `noundef_gate` has fewer reasons for doubt: it does not look at nnan and
    ninf, at the promises of ctlz, cttz and abs (the plugin does not write them down), nor at shifts that saturate."""
    nodes, out = r.nodes, [UNDEF | POISON] * len(r.nodes)
    for i in r.order:
        n = nodes[i]
        a = n.get("a")
        if a is None:
            d = _leaf_doubt(r, i, n, safe, before if before is not None else out)
        else:
            op = n["op"]
            if op == "freeze":
                out[i] = 0
                continue
            d = 0
            for k in a:
                d |= out[k]
            flags = n.get("f")
            if flags or n.get("fmf"):
                if "maybe_undef" in (flags or ()):
                    d |= UNDEF
                if flags or "nnan" in n["fmf"] or "ninf" in n["fmf"]:
                    d |= POISON
            if op in schema.SHIFTS:
                by = r.number(a[1])
                if by is None or by >= n["w"]:
                    d |= POISON
            elif op in DIVIDE:
                by = r.signed(a[1])
                if not by or by == -1 and op[0] == "s":
                    d |= POISON
            elif op in ("abs", "ctlz", "cttz", "fptosi", "fptoui"):
                d |= POISON
        if i in kept:
            d &= ~POISON
        out[i] = d
    return out


def _audit(r):
    """(carried values that are safe, doubts about each node, the gate's complaints)."""
    c = r.c
    try:
        safe = set(noundef_gate._safe_phis(c))
        refused = (*noundef_gate.unmarked_freezes(c), *noundef_gate.broken_promises(c))
    except RecursionError:  # it follows operands by calling itself
        safe = {i for i, p in enumerate(r.phis) if p.get("noundef")}
        refused = ("too deep for noundef_gate", *noundef_gate.broken_promises(c))
    unsure = [i for i in safe if not r.phis[i].get("noundef")]
    before = None
    if unsure or any(not v.get("noundef") and v.get("def") is not None for v in r.live):
        before = _doubts(r, (), (), None)  # what holds in a turn says nothing about the time before it
    while True:
        doubts = _doubts(r, safe, r.kept, before)
        wrong = [i for i in unsure if i in safe and (before[r.phis[i]["init"]] or doubts[r.phis[i]["next"]])]
        if not wrong:
            return safe, doubts, refused
        safe.difference_update(wrong)


# -- B: bounds -------------------------------------------------------------------------------------------------------------

def _conditions(r):
    """node -> bounds that hold since a condition on entry, or one that is assumed in every turn, says so."""
    out, nodes = {}, r.nodes
    stack = [(i, True) for i in r.c["body"]["entry_conditions"]] + [(i, True) for i, g in r.c["body"]["assumes"] if r.always(g)]
    while stack:
        i, holds = stack.pop()
        n = nodes[i]
        op, a = n["op"], n.get("a", ())
        if op == "not":
            stack.append((a[0], not holds))
        elif op == ("and" if holds else "or") and n["w"] == 1:
            stack += [(k, holds) for k in a]
        elif op in COMPARE:
            op = op if holds else OPPOSITE[op]
            x, v = a[0], r.number(a[1])
            if v is None:
                x, v, op = a[1], r.number(a[0]), SWAPPED[op]
            if v is None or nodes[x]["op"] == "const":
                continue
            w = nodes[x]["w"]
            t, k = top(w), constant(w, v)
            s = k[2]
            lo, hi, sl, sh, z, o = t
            if op == "eq":
                b = k
                y = nodes[x]
                if y["op"] == "and" and r.number(y["a"][1]) is not None:  # some bits of another value
                    bits = r.number(y["a"][1])
                    out.setdefault(y["a"][0], []).append((*t[:4], bits & ~v, bits & v))
            else:
                if op == "ne":
                    lo, hi = lo + (v == lo), hi - (v == hi)
                    sl, sh = sl + (s == sl), sh - (s == sh)
                elif op[0] == "u":
                    lo, hi = (lo, v - (op == "ult")) if op[1] == "l" else (v + (op == "ugt"), hi)
                else:
                    sl, sh = (sl, s - (op == "slt")) if op[1] == "l" else (s + (op == "sgt"), sh)
                b = lo, hi, sl, sh, z, o
            out.setdefault(x, []).append(b)
    return out


def _first_and_more(r, S, p):
    """Bounds of a counter: start + step * turn. The turn is at most trip.constant_max."""
    w = r.nodes[p["node"]]["w"]
    t, first, by = top(w), S[p["affine"]["start"]], S[p["affine"]["step"]]
    low = (1 << low_zeros(by[4])) - 1  # bits that no step changes
    lo, hi, sl, sh = t[:4]
    most = r.c["trip"]["constant_max"]
    if most is not None and by[2] == by[3]:
        way = by[2] * int(most)
        a, b = first[0] + min(0, way), first[1] + max(0, way)
        if a >= 0 and b <= t[1]:
            lo, hi = a, b
        a, b = first[2] + min(0, way), first[3] + max(0, way)
        if a >= t[2] and b <= t[3]:
            sl, sh = a, b
    return meet(w, lo, hi, sl, sh, first[4] & low, first[5] & low)


def _widen(w, old, new):
    """Bounds that moved go to the end, and of known bits those below the first one that changed stay."""
    t = top(w)
    moved = old[4] ^ new[4] | old[5] ^ new[5]
    low = (moved & -moved) - 1 if moved else t[1]
    return meet(w, old[0] if new[0] == old[0] else t[0], old[1] if new[1] == old[1] else t[1], old[2] if new[2] == old[2] else t[2],
                old[3] if new[3] == old[3] else t[3], new[4] & low, new[5] & low)


def _bounds(r, doubts):
    nodes, c = r.nodes, r.c
    S = [top(n["w"]) for n in nodes]
    extra = _conditions(r)
    # Of an index into a vector `nuw` is what shall be shown, see noundef_gate.indexes. It is an add with a constant just below 2^w.
    kept = {i for i in r.kept if "f" in nodes[i] and not (nodes[i]["op"] == "add" and (r.number(nodes[i]["a"][1]) or 0) >= (1 << nodes[i]["w"]) - noundef_gate.LARGEST_VECTOR)}
    counters, free = {}, []
    for j, p in enumerate(r.phis):
        if p["affine"]:
            counters[j] = p
        else:
            free.append(j)
    state = {}
    most = c["trip"]["constant_max"] if r.loop else None

    def leaf(i, n):
        op, w = n["op"], n["w"]
        if op == "const":
            return constant(w, int(n["v"]))
        if op == "phi":
            j = n["x"]
            return _first_and_more(r, S, counters[j]) if j in counters else state[j] if j in state else S[r.phis[j]["init"]]
        if op == "iter":
            return meet(w, 0, int(most), *top(w)[2:]) if most is not None and int(most) >> w == 0 else top(w)
        if op == "livein":
            v = r.live[n["x"]]
            s = S[v["def"]] if v.get("def") is not None else top(w)
            return _said(w, s, v)
        if op == "arg":
            return _said(w, top(w), r.args[n["x"]] if n["x"] < len(r.args) else {})
        if op == "load":
            e = r.effects[n["x"]]
            if i in r.lut:
                return _looked_up(w, e)
            return _said(w, top(w), e) if r.always(e["guard"]) else top(w)
        if op == "call_out" and i in r.passed:
            b = r.passed[i][1]
            return meet(w, b.umin, b.umax, b.smin, b.smax, 0, 0) if b.w == w else top(w)
        return top(w)

    def _said(w, s, v):
        if not v.get("noundef"):
            return s
        if v.get("range"):
            t = _range(w, v["range"])
            s = meet(w, max(s[0], t[0]), min(s[1], t[1]), max(s[2], t[2]), min(s[3], t[3]), s[4] | t[4], s[5] | t[5])
        if v.get("nonnull"):
            s = meet(w, max(s[0], 1), *s[1:])
        return s

    def _looked_up(w, e):
        g, at = c["globals"][e["global"]], S[e["object_offset"]] if e["object_offset"] is not None else top(64)
        size, there = e["bytes"], g["bytes"]
        step = min(size, 1 << min(low_zeros(at[4]), 6)) if size & size - 1 == 0 else 1
        if there is None or w != 8 * size or g["size"] < size or g["size"] // step > TABLE or not (r.always(e["guard"]) or at[1] + size <= g["size"]):
            return top(w)
        return _entries(there, size, step)

    def run(some):
        for i in some:
            n = nodes[i]
            a = n.get("a")
            if a is None:
                s = leaf(i, n)
            elif n["op"] == "freeze":
                s = S[a[0]] if not doubts[a[0]] else top(n["w"])
            else:
                x = [S[k] for k in a]
                s = transfer(n["op"], n["w"], x, [nodes[k]["w"] for k in a], n["f"] if i in kept else ())
            for t in extra.get(i, ()):
                s = meet(n["w"], max(s[0], t[0]), min(s[1], t[1]), max(s[2], t[2]), min(s[3], t[3]), s[4] | t[4], s[5] | t[5])
            S[i] = s

    if len(nodes) > MOST_NODES:
        state = {j: top(nodes[r.phis[j]["node"]]["w"]) for j in free}
    run(r.order)
    if free and not state:
        mine = r.bits_of(i for i, n in enumerate(nodes) if n["op"] == "phi" and n["x"] not in counters)
        some = [i for i in r.order if r.reach[i] & mine]
        state.update({j: S[r.phis[j]["init"]] for j in free})
        for k in range(ROUNDS + 1):
            moved = False
            for j in free:
                w, old = nodes[r.phis[j]["node"]]["w"], state[j]
                new = join(old, S[r.phis[j]["next"]])
                if new != old:
                    moved, state[j] = True, _widen(w, old, new) if k == ROUNDS - 1 else top(w) if k == ROUNDS else new
            if not moved:
                break
            if k == ROUNDS:  # nothing about any of them, which needs no proof
                state.update({j: top(nodes[r.phis[j]["node"]]["w"]) for j in free})
            run(some)
    return S


def _discharged(r, S):
    """(`or disjoint` nodes whose sides have no common bit, additions that noundef_gate.indexes lists and whose index is inside)."""
    nodes, apart, inside, asked = r.nodes, set(), set(), None
    for i, n in enumerate(nodes):
        flags = n.get("f")
        if not flags:
            continue
        a = n["a"]
        if n["op"] == "or" and "disjoint" in flags:
            if S[a[0]][4] | S[a[1]][4] == (1 << n["w"]) - 1:
                apart.add(i)
        elif n["op"] == "add" and flags == ["nuw"] and r.number(a[1]) is not None:
            up = r.number(a[1])
            lanes = (1 << n["w"]) - up
            if not 1 < lanes <= noundef_gate.LARGEST_VECTOR:
                continue
            if asked is None:
                asked = {}
                for m in nodes:
                    if m["op"] == "eq":
                        asked.setdefault(m["a"][0], []).append(r.number(m["a"][1]))
            seen = asked.get(i)
            if seen and all(v is not None and v >= up for v in seen) and S[a[0]][1] < lanes:
                inside.add(i)
    return frozenset(apart), frozenset(inside)


# -- C: memory -------------------------------------------------------------------------------------------------------------

class _Addresses:
    """Addresses as sums: {name of a leaf: factor} and a number of bytes."""

    def __init__(self, r):
        self.r, self.memo = r, {}

    def leaf(self, i, n):
        op = n["op"]
        name = f"global:{self.r.c['globals'][n['x']]['name'] or n['x']}" if op == "global" else f"{op}{n['x']}" if op in ("arg", "livein", "opaque") else f"n{i}"
        return {name: 1}, 0

    def of(self, i, deep=0):
        if i not in self.memo:
            self.memo[i] = self._of(i, deep)
        return self.memo[i]

    def _of(self, i, deep):
        r = self.r
        n = r.nodes[i]
        op = n["op"]
        if op == "const":
            return {}, r.signed(i)
        if deep > DEEP or n["w"] != 64:
            return self.leaf(i, n)
        if op == "livein" and r.live[n["x"]].get("def") is not None:
            return self.of(r.live[n["x"]]["def"], deep + 1)
        if op in ("add", "gep", "sub"):
            (x, p), (y, q) = (self.of(k, deep + 1) for k in n["a"])
            return self.plus(x, p, y, q, -1 if op == "sub" else 1)
        if op in ("mul", "shl") and r.number(n["a"][1]) is not None:
            by = r.signed(n["a"][1])
            if op == "mul" or by < 64:
                x, p = self.of(n["a"][0], deep + 1)
                by = by if op == "mul" else 1 << by
                return self.plus({}, 0, x, p, by)
        return self.leaf(i, n)

    @staticmethod
    def plus(x, p, y, q, by):
        out = dict(x)
        for k, v in y.items():
            out[k] = out.get(k, 0) + by * v
            if not out[k]:
                del out[k]
        return out, p + by * q

    def moves(self, i, moving):
        """(name of what stays, bytes from there at turn 0, bytes per turn) of an address that is a sum of counters and of things that stay the
        same, or None. A counter is a carried value of 64 bits that the contract calls affine with a constant step. `moving`: the leaves that
        change, as bits."""
        r, step, stays = self.r, 0, {}
        x, start = self.of(i)
        for name, by in x.items():
            j = int(name[1:]) if name[0] == "n" and name[1:].isdigit() else None
            if j is None or not r.reach[j] & moving:
                stays, start = self.plus(stays, start, {name: 1}, 0, by)
            elif r.nodes[j]["op"] == "iter":
                step += by
            elif r.nodes[j]["op"] == "phi" and r.phis[r.nodes[j]["x"]]["affine"] and r.signed(r.phis[r.nodes[j]["x"]]["affine"]["step"]) is not None:
                counts = r.phis[r.nodes[j]["x"]]["affine"]
                step += by * r.signed(counts["step"])
                stays, start = self.plus(stays, start, *self.of(counts["start"]), by)
            else:
                return None
        return self.text(stays, start) + (self.whole(step),)

    @staticmethod
    def whole(p):
        """A number of bytes modulo 2^64, as the smaller of the two."""
        p &= (1 << 64) - 1
        return p - (1 << 64) if p >> 63 else p

    def text(self, x, p):
        return "+".join(k if v == 1 else f"{v}*{k}" for k, v in sorted(x.items())) or "0", self.whole(p)

    def named(self, *roots):
        """(name of the sum without its constant, the constant)."""
        x, p = {}, 0
        for i in roots:
            if i is not None:
                x, p = self.plus(x, p, *self.of(i), 1)
        return self.text(x, p)


def _split(r, i, moving):
    """An address as (what does not change, what does), as nodes, or None."""
    nodes = r.nodes
    for _ in range(DEEP):
        n = nodes[i]
        if n["op"] not in ("add", "gep"):
            return None
        a, b = n["a"]
        x, y = r.reach[a] & moving, r.reach[b] & moving
        if x and not y and nodes[b]["op"] == "const":
            i = a
        elif bool(x) == bool(y):
            return None
        else:
            return (b, a) if x else (a, b)
    return None


def _memory(r, S, sets):
    streams, tables, blocks, chasing = [], [], [], False
    at = _Addresses(r)
    moving = sets["phis"] | sets["data"] | sets["iter"]
    for k, (e, x) in enumerate(zip(r.effects, r.ranges)):
        kind, how, guarded = e["kind"], x["kind"], not r.always(e["guard"])
        if kind in schema.CALLS:
            continue
        if kind not in ("load", "store"):
            two = kind in schema.COPIES
            first = at.named(e.get("dst", e.get("lhs", e.get("ptr"))))[0]
            other = at.named(e["src"] if two else e["rhs"])[0] if two or kind == "mem_compare" else None
            blocks.append(BlockFact(k, kind, first if kind in schema.BULK else None, other if two else first if kind not in schema.BULK else None,
                                    r.number(e["len"]), kind == "bulk_copy_overlap"))
            continue
        size, reads = e["bytes"], kind == "load"
        if how == "lut":
            g = r.c["globals"][e["global"]]
            tables.append(TableFact(k, e["global"], None, e["object_offset"], size, g["size"], g["bytes"] is not None))
            continue
        root, name, start, stride = x.get("base"), None, None, None
        if how in ("affine", "invariant"):
            name, start = at.named(x["base"], x["start"])
            stride = 0 if how == "invariant" else x.get("stride_bytes")
            if how == "invariant" and r.loop:
                blocks.append(BlockFact(k, "fixed_cell", None if reads else name, name if reads else None, size, False))
        elif reads:
            parts = _split(r, e["addr"], moving)
            if parts is not None and S[parts[1]][1] + size <= LOOKUP:
                tables.append(TableFact(k, -1, *parts, size, S[parts[1]][1] + size, False))
                continue
        if r.loop and not reads and stride is None:
            # LLVM names no stride, or nobody could prove the one it named: base + 5 * i moves all the same if i does.
            name, start, stride = at.moves(e["addr"], moving) or (name, start, None)
        below = r.reach[e["addr"]] & (sets["data"] | sets["states"])
        if r.loop and reads and below:
            cursor = 1 << r.phis[x["cursor_phi"]]["node"] if how == "monotonic_cursor" else 0
            chasing |= bool(below & ~cursor)
        streams.append(StreamFact(k, "r" if reads else "w", root, name, start, stride, size, e["object"], guarded, x["extent_proved"]))
    return tuple(streams), tuple(tables), tuple(blocks), chasing


def _cursors(r, sets):
    """(is a byte read at a cursor that moves in short steps, is anything stored at a cursor). A range says `monotonic_cursor` only where nothing better is known: with
    a bounds check in front the same store has a range with bounds, `bounded_symbolic` or `in_object`. So a write is judged by what moves its address."""
    if not r.loop:
        return False, False
    reads = any(x["kind"] == "monotonic_cursor" and e["kind"] == "load" and e["bytes"] == 1 and x["max_advance"] * x["scale"] <= SHORT_STEP for e, x in zip(r.effects, r.ranges))
    writes = any(r.reach[e[k]] & sets["states"] for e in r.effects for k in ("addr", "dst", "ptr") if e["kind"] not in schema.CALLS and schema.writes(e) and e.get(k) is not None)
    return reads, writes


def _varint(r):
    """Does this look like numbers of 7 bits per byte? There is a byte from memory whose highest bit is asked for, and its low bits, or those of several bytes,
    are shifted and put together. The mask can be missing: where the highest bit is known to be 0, LLVM takes it away, and then a sum may be an `or`."""
    if not r.loop:
        return False
    nodes, load = r.nodes, r.bits_of(n for n in (e["value"] for e in r.effects if e["kind"] == "load" and e["bytes"] == 1))
    if not load:
        return False
    top_bit = lower = joined = False
    for i, n in enumerate(nodes):
        a = n.get("a", ())
        if not a or not r.reach[i] & load:
            continue
        op, by = n["op"], [r.number(k) for k in a]
        if op in COMPARE and nodes[a[0]]["w"] > 1:  # x < 128, x > 127, (signed) x < 0, x >= 0, x > -1
            m = (1 << nodes[a[0]]["w"]) - 1
            top_bit |= any(v is not None and v in (127, 128, 0, m) for v in by)
        elif op in BY_ONE_BIT:
            top_bit |= any(v is not None and v == BY_ONE_BIT[op] for v in by)
            lower |= op == "and" and any(v is not None and v & 0xff == 0x7f for v in by)
        elif op == "trunc" and n["w"] == 1:
            top_bit = True
        if op in ("shl", "mul", "fshl", "fshr"):
            lower = True
        joined |= op in ("or", "add", "xor", "fshl", "fshr")
    return top_bit and lower and joined


def _all_summarized(r):
    """Does every function that is called have a summary that says it comes back, does not panic, and writes only through its arguments? A function that can come
    back to itself has none, so it is never among them."""
    called = [r.children.get(e["callee"]) for e in r.effects if e["kind"] == "fn_call"]
    return bool(called) and all(s is not None and s.bounded and not s.can_panic and -1 not in s.writes_args for s in called)


def _groups(streams):
    by = {}
    for s in streams:
        if s.stride_bytes and s.base_sym is not None and s.start_offset is not None:
            by.setdefault((s.base_sym, s.stride_bytes), []).append(s)
    out = []
    for (name, stride), mine in by.items():
        first = min(s.start_offset for s in mine)
        fields = tuple(sorted((s.start_offset - first, s.elem_bytes, s.rw, s.effect_idx) for s in mine))
        end = 0
        for off, size, _, _ in fields:
            if off > end:
                break
            end = max(end, off + size)
        out.append(StreamGroup(name, stride, fields, end >= abs(stride), abs(stride) > max(f[1] for f in fields) or len({f[0] for f in fields}) > 1))
    return tuple(out)


# -- D: shape --------------------------------------------------------------------------------------------------------------

def _watched(r):
    """Nodes that a turn looks at: conditions, addresses, and what it writes or passes on."""
    out = [x["cond"] for x in r.exits]
    for e in r.effects:
        out += [e[k] for k in ("guard", "addr", "val", "len", "dst", "src", "ptr", "lhs", "rhs") if e.get(k) is not None]
        out += [*([e["value"]] if e["kind"] == "store" else ()), *e.get("args", ()), *e.get("exits", ())]
    return out


def _is_float(r, i):
    n = r.nodes[i]
    while n["op"] in ("ite", "freeze"):
        n = r.nodes[n["a"][-1]]
    return n["op"] in schema.IEEE and n["op"] != "fcmp" and not n["op"].startswith("fpto")


def _phis(r, sets):
    of_op = {}
    for i, n in enumerate(r.nodes):
        if "a" in n:
            of_op[n["op"]] = of_op.get(n["op"], 0) | 1 << i
    numbers = {k for n in r.nodes if n["op"] in schema.IEEE and n["op"] not in ("sitofp", "uitofp") for k in n["a"]}
    mine = [0] * len(r.phis)  # the nodes that stand for each of them
    for i, n in enumerate(r.nodes):
        if n["op"] == "phi":
            mine[n["x"]] |= 1 << i
    out = []
    for j, p in enumerate(r.phis):
        below = r.reach[p["next"]]
        out.append(PhiFact(j, p["node"], r.nodes[p["node"]]["w"], bool(p["affine"]), r.signed(p["affine"]["step"]) if p["affine"] else None,
                           frozenset(k for k, b in enumerate(mine) if below & b), bool(below & sets["data"]),
                           tuple(sorted((op, (below & b).bit_count()) for op, b in of_op.items() if below & b)),
                           p["node"] in numbers or _is_float(r, p["next"])))
    return tuple(out), mine


def _reductions(r, phis, mine):
    out, seen = [], 0
    for i in _watched(r):
        seen |= r.reach[i]
    for f in phis:
        n = r.nodes[r.phis[f.phi_idx]["next"]]
        if f.is_affine or n["op"] not in REDUCE or f.is_float or seen & mine[f.phi_idx]:
            continue
        if any(f.phi_idx in g.depends_on_phis for g in phis if g is not f):
            continue
        a, b = n["a"]
        a, b = (a, b) if r.nodes[a]["op"] == "phi" and r.nodes[a]["x"] == f.phi_idx else (b, a)
        if r.nodes[a]["op"] != "phi" or r.nodes[a]["x"] != f.phi_idx or r.reach[b] & mine[f.phi_idx]:
            continue
        w, m = f.width, (1 << f.width) - 1
        out.append(ReductionCandidate(f.phi_idx, n["op"], w, {"mul": 1 & m, "and": m, "umin": m, "smin": m >> 1, "smax": 1 << w - 1}.get(n["op"], 0), b))
    return tuple(out)


def _compares(r, i):
    """Does a comparison of two numbers decide this condition, alone or together with others?"""
    stack, seen = [i], set()
    while stack:
        i = stack.pop()
        n = r.nodes[i]
        if i in seen or n["w"] != 1:
            continue
        seen.add(i)
        if n["op"] in COMPARE and r.nodes[n["a"][0]]["w"] > 1:
            return True
        if n["op"] in ("and", "or", "xor", "not", "ite", "freeze"):
            stack += n["a"]
    return False


def _clamps(r):
    """A clamp, a signed value rounded down, or a sum or product cut to its high bits, as in (77 * r + 150 * g + 29 * b) >> 8."""
    for n in r.nodes:
        if n["op"] in CLAMPS or n["op"] in ("lshr", "udiv") and r.nodes[n["a"][0]]["op"] in ("add", "sub", "mul") and r.number(n["a"][1]) is not None:
            return True
        if n["op"] == "ite" and r.nodes[n["a"][0]]["op"] in COMPARE and any(r.nodes[k]["op"] == "const" for k in n["a"][1:]) and \
                set(r.nodes[n["a"][0]]["a"]) & set(n["a"][1:]):
            return True  # x < c ? x : c
    return False


LIMITS = {"and", "or", "mul", "shl", "lshr", "udiv", "urem", "umin", "umax", "smin", "smax", "ctpop", "ctlz", "cttz"}


def _informed_select(r, S):
    """Is there a select about which something is known? Its condition is about a result with bounds, or it stays the same in all turns and
    is about a value that was tested on entry. Such a condition can always come out the same."""
    nodes = r.nodes
    asked = 0
    for n in nodes:
        if n["op"] == "ite":
            asked |= r.reach[n["a"][0]]
    if not asked:
        return False
    if any(asked >> i & 1 and n["op"] in LIMITS and n["w"] > 1 and S[i] != top(n["w"]) for i, n in enumerate(nodes)):
        return True
    tested = 0
    for i in r.c["body"]["entry_conditions"]:
        tested |= r.reach[i]
    tested &= r.bits_of(i for i, n in enumerate(nodes) if n["w"] > 1 and n["op"] not in ("const", "global"))
    moving = r.bits_of(i for i, n in enumerate(nodes) if n["op"] in ("phi", "iter") or n["op"] in OUTSIDE)
    return any(n["op"] == "ite" and r.reach[n["a"][0]] & tested and not r.reach[n["a"][0]] & moving for n in nodes)


def _vectorized(post_opt):
    """What LLVM made of the loops of the function: True or False if it is the same for all, else None."""
    if post_opt is None:
        return None
    kinds = {x["kind"] for x in post_opt["loops"]}
    return post_opt["is_vectorized"] if not {"vector", "scalar"} <= kinds else None


def _structure(r, S, phis, chasing, sets):
    c, m, roles = r.c, r.c["metadata"], {x[1] for x in r.c["accounting"]["roles"]}
    data = {f.phi_idx for f in phis if f.depends_on_data and not f.is_affine}
    while True:
        more = {f.phi_idx for f in phis if not f.is_affine and f.phi_idx not in data and f.depends_on_phis & data}
        if not more:
            break
        data |= more
    decides = sets["data"] | r.bits_of(i for i, n in enumerate(r.nodes) if n["op"] == "phi" and n["x"] in data)
    inner = tuple(e["child"] for e in r.effects if e["kind"] == "loop_call")
    callees = tuple(e["callee"] for e in r.effects if e["kind"] == "fn_call")
    guards = any(not r.always(e["guard"]) for e in r.effects)
    branches = "merge" in roles or "branch" in roles and guards
    shape = "guarded_fast_path" if schema.guarded(c) else "nested_inner_loop" if inner else "helper_calls" if callees else \
        "acyclic_diamond" if branches else "straight_line"
    panics = tuple(i for i, x in enumerate(r.exits) if x["target_kind"] == "noreturn_panic")
    grows = any(x["target_kind"] == "fallback" and _compares(r, x["cond"]) for x in r.exits) or \
        any(e["kind"] == "fn_call" and _compares(r, e["guard"]) for e in r.effects)
    most = c["trip"]["constant_max"] if r.loop else None
    facts = bool(c["body"]["entry_conditions"] or r.kept or any(r.always(g) for _, g in c["body"]["assumes"]) or
                 any(v.get("noundef") and (v.get("range") or v.get("nonnull")) for v in (*r.args, *r.live)))
    if not facts and (panics or branches):  # or a condition is about a value that pass B knows something about
        below = 0
        for i in (*(x["cond"] for x in r.exits), *(e["guard"] for e in r.effects)):
            below |= r.reach[i]
        facts = any(below >> i & 1 and n["w"] > 1 and n["op"] != "const" and S[i] != top(n["w"]) for i, n in enumerate(r.nodes))
    select = _informed_select(r, S)
    return CFGStructure(
        kind=c["kind"], shape=shape, node_count=len(r.nodes), inst_count=m["instructions"], optsize=bool(m.get("optsize")),
        llvm_vectorized=_vectorized(r.post_opt), trip_bounded=bool(r.loop and c["trip"]["trip_bounded"]), constant_trip_max=None if most is None else int(most) + 1,
        has_data_dependent_exit=any(r.reach[x["cond"]] & decides for x in r.exits), has_panic_exit=bool(panics), panic_exits=panics,
        inner_loop_ids=inner, callee_ids=callees, has_grow_call_pattern=grows, has_pointer_chasing=chasing, has_float=schema.has_float(c),
        has_stores=any(schema.writes(e) for e in r.effects), has_clamp_or_floor=_clamps(r), has_internal_branches=branches, has_value_facts=facts or select, has_informed_select=select)


# -- E: floating point -----------------------------------------------------------------------------------------------------

def _nan_bits_seen(r, S):
    """Can the sign or the payload of a NaN that arithmetic made decide anything here? Followed through signs, selects, lanes that are packed,
    carried values, and memory that may be the same. Storing or returning such a NaN is no look at it, but to take a part of it is: its sign
    says something of its own, as in x.to_bits() >> 31. In doubt the answer is yes.

    `has`: how wide the numbers in a value are, 0 if there is none. All of them begin at a multiple of that, and there is one width per value: what
    puts numbers of two widths into one place, or takes a number of one width for a number of another, looks at bits. zext(x: f32) is an f64 whose
    lower bits are the payload of x.

    Not seen: numbers of one width at two places that overlap by some bytes, but where the offsets of both in one object are known. `align 1` alone
    is no sign of that: all that is read with read_unaligned has it."""
    def one(*widths):
        """The width that all of them have that have one. 0 if none has, and None if they are not the same."""
        got = {w for w in widths if w != 0}
        return 0 if not got else got.pop() if len(got) == 1 else None
    nodes, arithmetic = r.nodes, fp_lemmas.ARITHMETIC
    if not any(n["op"] in arithmetic for n in nodes):
        return False
    phis, loads = {}, {}  # as `has`
    pairs = [(d["stores"], d["others"]) for d in r.c["footprint"].get("dependences", ()) if d["relation"] != "no_alias"]
    while True:
        has = [0] * len(nodes)
        for i in r.order:
            n = nodes[i]
            op, a = n["op"], n.get("a")
            if a is None:
                has[i] = phis.get(n["x"], 0) if op == "phi" else loads.get(i, 0)
                if has[i] and n["w"] % has[i]:
                    return True  # half of a number is read again
                continue
            mine = [k for k in a if has[k]]
            if (op in arithmetic or op == "fcmp" or op.startswith("fpto") or op in ("fneg", "fabs", "copysign")) and any(has[k] != nodes[k]["w"] for k in mine):
                return True  # it takes a number with zeros in front, or two of them, for one of its own
            if op in arithmetic:
                has[i] = n["w"]
                continue
            if not mine or op == "fcmp" or op.startswith("fpto"):  # a comparison sees a NaN and not which one
                continue
            wide = one(*(has[k] for k in mine))
            if wide is None:
                return True
            if op in ("fneg", "fabs", "freeze", "zext"):
                pass
            elif op == "copysign":
                if has[a[1]]:
                    return True  # its sign goes to a number
            elif op == "ite" and not has[a[0]]:
                pass
            elif op == "or" and S[a[0]][4] | S[a[1]][4] == (1 << n["w"]) - 1:
                pass
            elif op == "trunc" and n["w"] % wide == 0:
                pass
            elif op in ("shl", "lshr") and not has[a[1]] and r.number(a[1]) is not None and 0 <= r.number(a[1]) < n["w"] and r.number(a[1]) % wide == 0:
                pass
            else:
                return True
            has[i] = wide
        written = {k: has[e["value"]] for k, e in enumerate(r.effects) if e["kind"] == "store" and has[e["value"]]}
        for k, e in enumerate(r.effects):
            if e["kind"] in schema.CALLS and (any(has[i] for i in (*e["args"], *e["exits"])) or written and e["reads"]):
                return True
            if any(e.get(x) is not None and has[e[x]] for x in ("guard", "addr", "len", "val", "dst", "src", "lhs", "rhs", "ptr")):
                return True
        if any(has[x["cond"]] for x in r.exits):
            return True
        again = {}
        for stores, others in pairs:
            places = (*stores, *others)  # these may be about the same bytes
            wide = one(*(written.get(k, 0) for k in places))
            offsets = {}
            for k in places if wide != 0 else ():
                e = r.effects[k]
                if wide is None or e["kind"] not in ("load", "store") or nodes[e["value"]]["w"] % wide:
                    return True  # a part of a number is read or replaced
                at = r.number(e["object_offset"]) if e["object"] >= 0 and e["object_offset"] is not None else None
                if at is not None and 8 * (at - offsets.setdefault(e["object"], at)) % wide:
                    return True
                if e["kind"] == "load":
                    again[e["value"]] = one(wide, again.get(e["value"], 0), loads.get(e["value"], 0))
        now = {j: one(has[p["next"]], has[p["init"]], phis.get(j, 0)) for j, p in enumerate(r.phis) if has[p["next"]] or has[p["init"]]}
        if None in (*again.values(), *now.values()):
            return True
        if now.items() <= phis.items() and again.items() <= loads.items():
            return False
        phis.update(now)
        loads.update(again)


def _floating(r, S):
    nodes = r.nodes
    ops = frozenset(n["op"] for n in nodes if n["op"] in schema.IEEE)
    if not ops:
        return FloatLemmaFacts(False, ops, False, (), ())
    seen, both, alone = _nan_bits_seen(r, S), set(), set()

    def term(i, w):
        n = nodes[i]
        return ("const", w, int(n["v"])) if n["op"] == "const" else ("fneg", w, term(n["a"][0], w)) if n["op"] == "fneg" else ("node", i)
    for n in nodes:
        if n["op"] in ops and n["op"] != "fcmp" and n["w"] in fp_lemmas.FORMAT:
            args = [term(k, nodes[k]["w"]) for k in n["a"]]
            both.update(fp_lemmas.normalize_fp_op(n["op"], n["w"], args, allow_arith_nan=not seen)[2])
            alone.update(fp_lemmas.applicable(n["op"], n["w"], args)[1])
    return FloatLemmaFacts(True, ops, seen, tuple(x for x in (*fp_lemmas.BITS, *fp_lemmas.DUAL) if x in both), tuple(x for x in fp_lemmas.ALONE if x in alone))


# -- all of it -------------------------------------------------------------------------------------------------------------

def digest_of(c):
    """What RegionContract.digest is: of everything but the metadata."""
    return hashlib.sha256(json.dumps({k: v for k, v in c.items() if k != "metadata"}, sort_keys=True).encode()).hexdigest()


def attach_blackboard(region, child_summaries=None):
    """The blackboard of a pare_contract.region.RegionContract. It stays with the region until the contract, or what is said about the regions that
    it runs, is another one. `child_summaries`: as `children` of `build_blackboard`."""
    children = child_summaries or ()
    said = children.values() if isinstance(children, dict) else children
    key = region.digest, hashlib.sha256(repr(sorted((s.region_id, s.digest, repr(s)) for s in said)).encode()).hexdigest()
    kept = getattr(region, "_blackboard", None)
    if kept is None or kept[0] != key:
        kept = region._blackboard = key, build_blackboard(region.contract, children, region.post_opt)
    return kept[1]


def nested(bb, inside):
    """`bb` with what the blackboards of its inner loops add: one that puts numbers together makes the loop around it one over such numbers. A summary does not say
    that much about a loop, so whoever has the blackboards calls this."""
    if bb.has_varint_shape or not any(getattr(x, "has_varint_shape", False) for x in inside):
        return bb
    return dataclasses.replace(bb, has_varint_shape=True)


def attached(region):
    """The blackboard that somebody has attached to this region, if it is about the contract as it is now. Else None."""
    kept = getattr(region, "_blackboard", None)
    return kept[1] if kept is not None and kept[0][0] == region.digest else None


def _passed(r):
    """node -> (is it initialized, its bounds) for results of loops and functions with a summary, where the call always happens."""
    out = {}
    for e in r.effects:
        if e["kind"] not in schema.CALLS or not r.always(e["guard"]):
            continue
        s = r.children.get(e["child" if e["kind"] == "loop_call" else "callee"])
        if s is None:
            continue
        if e["kind"] == "fn_call":
            pairs = zip(e["returns"], range(len(s.output_intervals))) if len(e["returns"]) == len(s.output_intervals) else ()
        else:
            where = {n: j for j, n in enumerate(s.output_nodes)}
            pairs = [(here, where[there]) for here, there in e["outs"] if there in where]
        out.update({n: (s.noundef_outputs[j], s.output_intervals[j]) for n, j in pairs})
    return out


NOTHING = NoundefFact(frozenset(), frozenset(), frozenset(), frozenset(), (), frozenset(), frozenset())


def _unusable(c, children, start):
    """An incomplete contract has no nodes. What stopped the extractor says at least if it was a call that makes room."""
    m, why = c["metadata"], " ".join(f"{u['reason']} {u.get('detail', '')}" for u in c["unaccounted"]).lower()
    cfg = CFGStructure(c["kind"], "helper_calls" if "call" in why else "straight_line", 0, m.get("instructions", 0), bool(m.get("optsize")), None, False, None, False, False,
                       (), (), (), "call" in why and any(x in why for x in GROWS), False, False, False, False)
    return FactBlackboard(m["region_id"], digest_of(c), (), (), (), (), (), (), (), NOTHING, (), cfg, FloatLemmaFacts(False, frozenset(), False, (), ()), (), (),
                          children, (time.perf_counter() - start) * 1000, False)


def build_blackboard(contract, children=(), post_opt=None):
    """`children`: RegionSummary of regions that this one runs, in any order or by id. `post_opt`: what the plugin wrote about the finished function."""
    start = time.perf_counter()
    children = dict(children) if isinstance(children, dict) else {s.region_id: s for s in children}
    if not contract["contract_complete"]:
        return _unusable(contract, children, start)
    r = _Region(contract, children, post_opt)
    nodes = r.nodes
    r.passed = _passed(r)
    safe, doubts, refused = _audit(r)
    S = _bounds(r, doubts)
    apart, inside = _discharged(r, S)
    every = range(len(nodes))
    affine = {j for j, p in enumerate(r.phis) if p["affine"]}
    sets = {"phis": r.bits_of(i for i in every if nodes[i]["op"] == "phi"), "iter": r.bits_of(i for i in every if nodes[i]["op"] == "iter"),
            "states": r.bits_of(i for i in every if nodes[i]["op"] == "phi" and nodes[i]["x"] not in affine),
            "data": r.bits_of(i for i in every if nodes[i]["op"] in OUTSIDE and i not in r.lut)}
    streams, tables, blocks, chasing = _memory(r, S, sets)
    groups = _groups(streams)
    pairs = tuple((i, j) for i, s in enumerate(streams) if s.rw == "w" for j, t in enumerate(streams) if t.rw == "r" and
                  (s.object_id == t.object_id >= 0 or s.base_sym is not None and s.base_sym == t.base_sym))
    phis, mine = _phis(r, sets)
    facts = NoundefFact(frozenset(safe), frozenset(i for i in every if not doubts[i]), frozenset(i for i in every if doubts[i] & UNDEF),
                        frozenset(i for i in every if doubts[i] & POISON), refused, apart, inside)
    cfg = _structure(r, S, phis, chasing, sets)
    fp = _floating(r, S)
    widths = [n["w"] for n in nodes]
    return FactBlackboard(
        contract["metadata"]["region_id"], digest_of(contract), tuple([Interval(w, *s[:4]) for w, s in zip(widths, S)]),
        tuple([KnownBits(w, s[4], s[5]) for w, s in zip(widths, S)]), streams, groups, pairs, tables, blocks, facts, phis, cfg, fp,
        _reductions(r, phis, mine), tuple(g for g in groups if g.is_strided_aos), children, (time.perf_counter() - start) * 1000, True, *_cursors(r, sets), _varint(r),
        _all_summarized(r))

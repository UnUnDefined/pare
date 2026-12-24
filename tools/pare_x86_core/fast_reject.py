"""Tries the queries of a proof on 16 concrete inputs before a solver sees them. It can only say no.

A query is a formula that must have no model.  If one of the 16 inputs makes it true, that input is a
model, and no solver can say `unsat`.  `solver.decide` then reports ("sat", "sat") for it and asks
nobody.  Such an answer is not written to `evis_cache`: no solver gave it.  Everything else goes to
both solvers as before, so a proof never rests on this file.

Eight inputs have every symbol at an edge (0, 1, -1, INT_MIN, INT_MAX, 0x55.., 0xAA.., 0xFFF), eight
are arbitrary numbers that depend on the name of the symbol and nothing else.  An array is a rule for
its first contents and the elements stored since.  What has no meaning here (functions, floating
point, whether two arrays are equal) has the value None, and so has all that needs it.  A query
that is None shows nothing.

EVIS_NO_FAST_FILTER=1 turns it off.
"""

from __future__ import annotations

import os
import random
from typing import Dict, Iterable, List, Optional, Tuple

import z3 as z

VECTORS = 16
MOST_STORES = 4096                               # elements stored into one array, per input
STATS = {"asked": 0, "refuted": 0}


def enabled() -> bool:
    return os.environ.get("EVIS_NO_FAST_FILTER") != "1"


def symbol(name: str, bits: int) -> List[int]:
    """What a symbol is in each of the inputs."""
    ones = (1 << bits) - 1
    fives = int("55" * (bits // 8 + 1), 16) & ones
    rng = random.Random(f"{name}:{bits}")
    return ([0, 1 & ones, ones, 1 << (bits - 1), ones >> 1, fives, fives ^ ones, 0xFFF & ones]
            + [rng.getrandbits(bits) if i % 2 else rng.randrange(64) & ones for i in range(VECTORS - 8)])


class Array:
    """Contents of an array in one input: what was stored, and a rule for the rest."""

    __slots__ = ("name", "row", "bits", "same", "stored")

    def __init__(self, name: str, row: int, bits: int, same: Optional[int] = None, stored: Optional[dict] = None):
        self.name, self.row, self.bits, self.same, self.stored = name, row, bits, same, stored or {}

    def read(self, at: int) -> int:
        if at in self.stored:
            return self.stored[at]
        if self.same is not None:
            return self.same
        ones = (1 << self.bits) - 1
        if self.row < 8:
            return symbol("", self.bits)[self.row]
        return random.Random(f"{self.name}:{self.row}:{at}").getrandbits(self.bits) & ones

    def write(self, at: int, value: int) -> Optional["Array"]:
        if len(self.stored) >= MOST_STORES:
            return None
        return Array(self.name, self.row, self.bits, self.same, {**self.stored, at: value})


def _s(value: int, bits: int) -> int:
    return value - (1 << bits) if value >> (bits - 1) else value


def _joined(values, widths) -> int:
    out = 0
    for value, width in zip(values, widths):
        out = out << width | value
    return out


def _all(values, n):
    """`and` of truth values of which some may be None."""
    return [0 if 0 in x else None if None in x else 1 for x in zip(*values)] if values else [1] * n


def _any(values, n):
    return [1 if 1 in x else None if None in x else 0 for x in zip(*values)] if values else [0] * n


def _chain(op):
    def run(x, bits, widths, params):
        out = x[0]
        for y in x[1:]:
            out = op(out, y)
        return out & ((1 << bits) - 1)
    return run


# (values of the arguments, bits of the result, bits of the arguments, parameters of the operator) -> value.
# Written without a look at `solver._OPS`; the tests compare the two, and both with the solvers.
OPS = {
    z.Z3_OP_BADD: _chain(lambda x, y: x + y),
    z.Z3_OP_BSUB: _chain(lambda x, y: x - y),
    z.Z3_OP_BMUL: _chain(lambda x, y: x * y),
    z.Z3_OP_BAND: _chain(lambda x, y: x & y),
    z.Z3_OP_BOR: _chain(lambda x, y: x | y),
    z.Z3_OP_BXOR: _chain(lambda x, y: x ^ y),
    z.Z3_OP_BNEG: lambda x, n, w, p: -x[0] & ((1 << n) - 1),
    z.Z3_OP_BNOT: lambda x, n, w, p: x[0] ^ ((1 << n) - 1),
    z.Z3_OP_BSHL: lambda x, n, w, p: x[0] << x[1] & ((1 << n) - 1) if x[1] < n else 0,
    z.Z3_OP_BLSHR: lambda x, n, w, p: x[0] >> x[1] if x[1] < n else 0,
    z.Z3_OP_BASHR: lambda x, n, w, p: _s(x[0], n) >> min(x[1], n - 1) & ((1 << n) - 1),
    z.Z3_OP_BUDIV: lambda x, n, w, p: x[0] // x[1] if x[1] else (1 << n) - 1,
    z.Z3_OP_BUREM: lambda x, n, w, p: x[0] % x[1] if x[1] else x[0],
    z.Z3_OP_CONCAT: lambda x, n, w, p: _joined(x, w),
    z.Z3_OP_EXTRACT: lambda x, n, w, p: x[0] >> p[1] & ((1 << n) - 1),
    z.Z3_OP_ZERO_EXT: lambda x, n, w, p: x[0],
    z.Z3_OP_SIGN_EXT: lambda x, n, w, p: _s(x[0], w[0]) & ((1 << n) - 1),
    z.Z3_OP_ULT: lambda x, n, w, p: int(x[0] < x[1]),
    z.Z3_OP_ULEQ: lambda x, n, w, p: int(x[0] <= x[1]),
    z.Z3_OP_UGT: lambda x, n, w, p: int(x[0] > x[1]),
    z.Z3_OP_UGEQ: lambda x, n, w, p: int(x[0] >= x[1]),
    z.Z3_OP_SLT: lambda x, n, w, p: int(_s(x[0], w[0]) < _s(x[1], w[1])),
    z.Z3_OP_SLEQ: lambda x, n, w, p: int(_s(x[0], w[0]) <= _s(x[1], w[1])),
    z.Z3_OP_SGT: lambda x, n, w, p: int(_s(x[0], w[0]) > _s(x[1], w[1])),
    z.Z3_OP_SGEQ: lambda x, n, w, p: int(_s(x[0], w[0]) >= _s(x[1], w[1])),
    z.Z3_OP_XOR: lambda x, n, w, p: x[0] ^ x[1],
}


class FastEvaluator:
    """The values of terms in all inputs, each subterm once however many queries have it."""

    def __init__(self) -> None:
        # AST id -> (the term, so that its id stays taken; its values; its bits, 1 for a truth value, None for an array)
        self.known: Dict[int, Tuple[z.ExprRef, list, Optional[int]]] = {}

    def values(self, term: z.ExprRef) -> list:
        known, stack = self.known, [(term, None)]
        while stack:
            node, children = stack.pop()
            key = node.get_id()
            if key in known:
                continue
            if children is None:
                children = node.children()
                if children:
                    stack.append((node, children))
                    stack.extend((c, None) for c in children)
                    continue
            bits = node.size() if z.is_bv(node) else 1 if z.is_bool(node) else None
            known[key] = node, self._values(node, bits, [known[c.get_id()] for c in children]), bits
        return known[term.get_id()][1]

    @staticmethod
    def _values(node: z.ExprRef, bits: Optional[int], args: list) -> list:
        n, nothing = VECTORS, [None] * VECTORS
        kind = node.decl().kind()
        if not args:
            if kind == z.Z3_OP_BNUM:
                return [node.as_long()] * n
            if kind in (z.Z3_OP_TRUE, z.Z3_OP_FALSE):
                return [int(kind == z.Z3_OP_TRUE)] * n
            if kind != z.Z3_OP_UNINTERPRETED:
                return nothing
            name = node.decl().name()
            if bits is not None:
                return symbol(name, bits)
            if z.is_array(node) and z.is_bv_sort(node.sort().domain()) and z.is_bv_sort(node.sort().range()):
                return [Array(name, row, node.sort().range().size()) for row in range(n)]
            return nothing
        columns = [a[1] for a in args]
        if kind == z.Z3_OP_AND:
            return _all(columns, n)
        if kind == z.Z3_OP_OR:
            return _any(columns, n)
        if kind == z.Z3_OP_NOT:
            return [None if x is None else 1 - x for x in columns[0]]
        if kind == z.Z3_OP_IMPLIES:
            return _any([[None if x is None else 1 - x for x in columns[0]], columns[1]], n)
        if kind == z.Z3_OP_ITE:
            return [None if c is None else x if c else y for c, x, y in zip(*columns)]
        if kind == z.Z3_OP_SELECT and len(columns) == 2:
            return [None if a is None or i is None else a.read(i) for a, i in zip(*columns)]
        if kind == z.Z3_OP_STORE and len(columns) == 3:
            return [None if None in x else x[0].write(x[1], x[2]) for x in zip(*columns)]
        if kind == z.Z3_OP_CONST_ARRAY and z.is_bv_sort(node.sort().range()):
            return [None if v is None else Array("", row, args[0][2], v) for row, v in enumerate(columns[0])]
        if any(a[2] is None for a in args):       # two arrays, or something that is not known here
            return nothing
        if kind in (z.Z3_OP_EQ, z.Z3_OP_IFF):
            return [None if x is None or y is None else int(x == y) for x, y in zip(*columns)]
        if kind == z.Z3_OP_DISTINCT:
            return [None if None in x else int(len(set(x)) == len(x)) for x in zip(*columns)]
        op = OPS.get(kind)
        if op is None or bits is None:
            return nothing
        params = node.decl().params() if kind == z.Z3_OP_EXTRACT else ()
        widths = [a[2] for a in args]
        return [None if None in x else op(x, bits, widths, params) for x in zip(*columns)]

    def refuted(self, bad: z.BoolRef) -> Optional[int]:
        """The number of an input that is a model of `bad`, or None if none is seen."""
        values = self.values(bad)
        return values.index(1) if 1 in values else None


def refute_batch(queries: Iterable[Tuple[str, object]], first: bool = False) -> Dict[str, int]:
    """{name of a query: an input that is a model of it}.  Queries that come as text are left out.  `first`: stop at the first one."""
    found: Dict[str, int] = {}
    if not enabled():
        return found
    reader = FastEvaluator()
    for name, bad in queries:
        if isinstance(bad, str):
            continue
        STATS["asked"] += 1
        row = reader.refuted(bad)
        if row is not None:
            STATS["refuted"] += 1
            found[name] = row
            if first:
                break
    return found

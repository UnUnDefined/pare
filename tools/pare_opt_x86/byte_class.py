"""Sets of bytes as classes with tables: the one catalog for all planners of Engine B. `classSkips` and `classFits` in evis_seq_byterun.cpp are the other side of it.

A class is a text that finds the first byte of a block of 32 which is not in the set (llvm-plugin/evis/evis_seq_kernels.inc). Its tables are rows of 16 bytes:

    eq1 eq2 eq3   one to three bytes that stop, a row for each
    sign          bytes from 0x80 on stop. No row
    range         one run of idle bytes, which may pass 255: its first byte, and its length less one
    nib           stops below 0x80 with different low halves: the stop for each low half, or a byte that is never compared with this place
    low high full a bit for each byte. low: all from 0x80 on are idle, high: all of them stop, full: anything

Several classes can say the same set. Which one is taken is a preference, and the three planners never had the same: `ORDERS` has all of them as they were.
No byte is special here, and nothing asks what a loop is for.
"""

from collections.abc import Iterable

ORDERS = {
    "x86": ("eq1", "eq2", "eq3", "sign", "range", "low", "high", "full"),              # seq_scan. Its text has no proof with `nib`
    "parsers": ("eq1", "nib", "eq2", "eq3", "sign", "range", "low", "high", "full"),   # seq_parser_run: one row for as many stops as it takes
    "subset": ("sign", "eq1", "eq2", "eq3", "range", "nib", "high", "low", "full"),    # seq_subset_scan
}


TABLES = {"eq1": 1, "eq2": 2, "eq3": 3, "sign": 0, "range": 2, "nib": 1, "low": 4, "high": 4, "full": 6}  # how many rows: `classFits` of the plugin asks for just as many


def _same(x):
    return bytes([x]) * 16


def _fits(name, tables):
    """`classFits` of the plugin once more: which tables are ones of this class at all"""
    if len(tables) != TABLES[name] or any(len(r) != 16 for r in tables):
        return False
    if name in ("low", "high", "full"):
        return all(tables[i] == _same(x) for i, x in ((2, 15), (3, 0), (5, 128))[:3 if name == "full" else 2])
    return name == "nib" or all(r == _same(r[0]) for r in tables)


def _known(name):
    if not isinstance(name, str) or name not in TABLES:
        raise ValueError(f"no such class of bytes: {name}")


def _checked(some):
    """Validate before deduplicating. False and 0, for example, compare equal."""
    if not isinstance(some, Iterable):
        raise ValueError("something else than bytes")
    for x in some:
        if type(x) is not int or not 0 <= x < 256:
            raise ValueError("something else than bytes")
        yield x


def rows(name, idle):
    """The tables, 16 bytes each, with which this class skips `idle` and nothing else. None if it cannot: no class can say no byte, or every byte."""
    _known(name)
    idle = frozenset(_checked(idle))
    stops = sorted(set(range(256)) - idle)
    if not idle or not stops:
        return None
    out = None
    if name == "sign":
        out = []
    elif name in ("eq1", "eq2", "eq3"):
        out = [_same(x) for x in stops] if len(stops) == int(name[2]) else None
    elif name == "range":
        first = [x for x in idle if (x - 1) % 256 not in idle]
        out = [_same(first[0]), _same(len(idle) - 1)] if len(first) == 1 else None
    elif name == "nib":
        if stops[-1] < 128 and len({x & 15 for x in stops}) == len(stops):
            row = [(n + 1) & 15 for n in range(16)]  # a byte with another low half: never equal to one that looks here
            for x in stops:
                row[x & 15] = x
            out = [bytes(row)]
    else:  # low, high, full
        above = {x in idle for x in range(128, 256)}
        if name == "full" or above == {name == "low"}:
            want = idle if name == "high" else frozenset(stops)  # what a set bit means
            row = lambda half: bytes(sum(1 << h for h in range(8) if 16 * (h + 8 * half) + lo in want) for lo in range(16))  # noqa: E731
            out = [row(0), bytes(1 << (h & 7) for h in range(16)), _same(15), _same(0)] + ([row(1), _same(128)] if name == "full" else [])
    return out if out is not None and skipped(name, out) == idle else None


def choose(kind, idle):
    """(class, tables) for a set of bytes: the first in ORDERS[kind] that can say it. There is always one, for `full` can say everything but no byte and every byte."""
    if not isinstance(kind, str) or kind not in ORDERS:
        raise ValueError(f"no such order of classes: {kind}")
    idle = frozenset(_checked(idle))
    for name in ORDERS[kind]:
        if (out := rows(name, idle)) is not None:
            return name, out
    raise ValueError("nothing to look for: no byte, or every byte")


def skipped(name, rows):
    """The set of bytes that a class with these tables skips: `classSkips` of the plugin once more. Tables that the plugin would not take are an error."""
    _known(name)
    # Validate and interpret the same snapshot, even when given iterators. bytes(n) would allocate n zeros.
    if not isinstance(rows, Iterable):
        raise ValueError(f"tables that do not fit the class {name}")
    rows = [r if isinstance(r, bytes) else bytes(_checked(r)) for r in rows]
    if not _fits(name, rows):
        raise ValueError(f"tables that do not fit the class {name}")

    def skip(b):
        if name == "nib":
            return (rows[0][b & 15] if b < 128 else 0) != b
        if name in ("low", "high", "full"):
            row = rows[0][b & 15] if b < 128 else rows[4][b & 15] if name == "full" else 0
            return bool(row & rows[1][b >> 4]) == (name == "high")
        if name == "range":
            return (b - rows[0][0]) % 256 <= rows[1][0]
        return b < 128 if name == "sign" else all(r[0] != b for r in rows)
    return frozenset(b for b in range(256) if skip(b))

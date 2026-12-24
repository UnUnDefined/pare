"""Contract of a loop -> the function f that it applies to every byte, and the set D of bytes it accepts.

    map      dst[i] = f(src[i]), no byte ends the loop
    checked  the same, but a byte outside D ends the loop (an exit of any kind, a panic too) before anything is stored for it

`look` guesses, on integers, and says for every other loop with a byte in it why it is neither. `prove` hands the guess to Bitwuzla
and Z3 on top of `verify.check_self`, for all states of the loop. Only what `prove` returns may be used.

Entries of f outside D are never looked at by anybody: they are set to 0, so that equal functions have equal tables.
"""
import dataclasses
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

from pare_contract import recognize, schema, verify  # noqa: E402

ALL = (1 << 256) - 1


@dataclasses.dataclass(frozen=True)
class Shape:
    kind: str  # map, checked, or a reason to say no
    table: bytes = b""  # 256 entries, 0 outside `legal`
    legal: int = 0  # bit x: byte x is accepted
    lanes: int = 1  # bytes per turn: a loop that somebody unrolled does more than one
    stride: int = 0
    note: str = ""

    @property
    def found(self):
        return self.kind in ("map", "checked")


class No(Exception):
    """(class of the loop, detail)"""


def _data_exits(v):
    return [i for i in range(len(v.c["exits"])) if v.uses(v.leave[i])]


def view(c):
    """The view of a loop that may be of interest at all."""
    if c["kind"] != "loop" or not c["contract_complete"]:
        raise No("no contract", "")
    if schema.has_float(c) or c["metadata"].get("undef_decides") or schema.unsure(c):
        raise No("floating point or undefined values", "")
    kinds = {e["kind"] for e in c["effects"]}
    if not kinds & {"load", "store"}:
        raise No("no memory", "")
    if "store" not in kinds and not kinds & schema.BULK:
        raise No("writes nothing", "")
    if kinds - {"load", "store"}:
        raise No("a turn does more than read and write", " ".join(sorted(kinds - {"load", "store"})))
    return recognize.View(c).with_panics()


def pairs(v):
    """[(load, store)] when every store of a turn depends on one byte that was loaded, and the two walk in step."""
    b, ranges = v.b, v.c["footprint"]["ranges"]
    loads = [a for a in v.loads if ranges[a.effect]["kind"] == "affine" and a.stride]
    walking = [s for s in v.stores if ranges[s.effect]["kind"] == "affine" and s.stride]
    if walking and all(any(s.value is a.value and a.stride == -s.stride for a in loads) for s in walking):
        raise No("reversal or swap", "")
    others = [a for a in v.loads if a not in loads and v.b.symbols(a.value) & v.data]
    by_id = {a.value.id: a for a in loads}
    if not loads:
        raise No("no load that walks", "")
    if not v.stores:
        raise No("writes nothing", "")
    if any(ranges[s.effect]["kind"] != "affine" or not s.stride for s in v.stores):
        raise No("a store that does not walk", "")
    out, wide = [], set()
    for s in v.stores:
        used = v.uses(s.value) | v.uses(s.guard)
        unknown = [a for a in others if a.value.id in used]
        if unknown:
            raise No("the table is only known at run time" if len(loads) == len(v.stores) else "mixes bytes, table only known at run time", f"{len(unknown)} entries")
        states = used - by_id.keys()
        mine = [by_id[i] for i in used if i in by_id]
        if states:
            raise No("carried state in the value", "")
        if not mine:
            continue  # a store of constants
        if len(mine) > 1:
            raise No("mixes bytes: a store of several loads", f"{len(mine)} loads of {mine[0].bytes} bytes, store of {s.bytes}")
        if mine[0].bytes != 1 or s.bytes != 1:
            wide.add((mine[0].bytes, s.bytes))
        out.append((mine[0], s))
    if not out:
        raise No("stores no function of the data", "")
    if wide:
        raise No("other widths", " ".join(f"{8 * a}->{8 * z}" for a, z in sorted(wide)))
    if len({id(a) for a, _ in out}) != len(out):
        raise No("mixes bytes: one load in several stores", f"{len(loads)} loads, {len(out)} stores")
    if v.state:
        raise No("carried state", f"{len(v.state)}")
    if any(a.stride != s.stride for a, s in out):
        raise No("load and store move at different speeds", " ".join(sorted({f"{a.stride}:{s.stride}" for a, s in out})))
    if abs(out[0][0].stride) != len(out) or recognize.consecutive(b, [a for a, _ in out]) is None or recognize.consecutive(b, [s for _, s in out]) is None:
        raise No("a field of larger records", f"stride {out[0][0].stride}")
    if len(out) != len(v.stores) or len({id(a) for a, _ in out}) != len(loads):
        raise No("other accesses", f"{len(loads)} loads, {len(v.stores)} stores")
    return out


def tables(v, out):
    """(f, D) of every pair, by evaluation"""
    b, found, exits = v.b, [], _data_exits(v)
    for a, s in out:
        x, legal, table = a.value, 0, bytearray(256)
        bad = []
        for i in exits:
            uses = v.uses(v.leave[i])
            if uses == {x.id}:
                t = recognize.tabulate(v, v.leave[i], x)
                if t is None:
                    raise No("an exit depends on the byte and on something else", "")
                bad.append((v.c["exits"][i]["ord"], t))
            elif x.id in uses:
                raise No("an exit looks at several bytes at once", "")
        value, stays = s.value, [not any(t[k] for _, t in bad) for k in range(256)]
        if v.uses(s.guard):
            # A store behind an exit has a condition: that the exit was not taken. Then it happens for every byte that stays.
            happens = recognize.tabulate(v, s.guard, x)
            if happens is None or not all(happens[k] for k in range(256) if stays[k]):
                # "if upper case then write" is the same as writing the old byte, when it goes back to where it came from
                if a.start is not s.start:
                    raise No("stores only for some bytes", "")
                value = b.ite(s.guard, s.value, x)
        got = recognize.tabulate(v, value, x)
        if got is None:
            raise No("the value depends on something that does not change in the loop", "")
        if any(t[k] and not any(u[k] for o, u in bad if o < s.order) for _, t in bad for k in range(256)):
            raise No("the byte that ends the loop is stored as well", "")
        for k in range(256):
            if stays[k]:
                legal |= 1 << k
                table[k] = got[k]
        found.append((bytes(table), legal))
    known = {a.value.id for a, _ in out}
    if any(v.uses(v.leave[i]) - known for i in exits):
        raise No("an exit depends on other data", "")
    if len(set(found)) != 1:
        raise No("different functions side by side", f"{len(set(found))}")
    return found[0]


def look(c):
    """What kind of loop this is. A guess: no solver has seen it."""
    try:
        v = view(c)
        out = pairs(v)
        table, legal = tables(v, out)
        if legal == 0:
            raise No("no byte is accepted", "")
        ones = [x for x in range(256) if legal >> x & 1]
        if all(table[x] == x for x in ones):
            return Shape("copy" if legal == ALL else "checked", table, legal, len(out), out[0][0].stride, "copy" if legal != ALL else "")
        if len({table[x] for x in ones}) == 1:
            return Shape("fill", table, legal, len(out), out[0][0].stride)
        return Shape("map" if legal == ALL else "checked", table, legal, len(out), out[0][0].stride)
    except No as e:
        return Shape(e.args[0], note=e.args[1])


def prove(c):
    """The shape, proved for every state of the loop, or None and the reason. A turn on a byte of D stores f of it and leaves by a
    counter at most. A turn on any other byte leaves, and has not stored it."""
    shape = look(c)
    if not shape.found:
        return None, shape.kind
    checked = verify.check_self(c)
    if checked.lost and all(claim[0] in ("early", "trip") for claim in checked.lost):
        checked = verify.settle(c)[1]
    if not checked.ok:
        return None, "the contract does not hold"
    v = view(c)
    v.sure = True
    out, b = pairs(v), v.b
    counts, turn = v.loop.counts(), b.sym("K", 64)
    for a, s in out:
        x = a.value
        member = b.eq(recognize.table_term(b, [shape.legal >> k & 1 for k in range(256)], 8, x), b.const(8, 1))
        want = recognize.table_term(b, list(shape.table), 8, x)
        value = s.value
        if v.uses(s.guard) and not v.holds(s.guard, [member]):
            if a.start is not s.start:
                return None, "a legal byte is not stored"
            value = b.ite(s.guard, s.value, x)  # not writing is writing the old byte: the two walk over the same places
        if not v.holds(b.eq(value, want), [member]):
            return None, "a stored value is not f(x)"
        for i in _data_exits(v):
            if v.uses(v.leave[i]) != {x.id}:
                continue
            stays = b.inv(v.step.exits[i])
            if i in counts:  # one test for the byte and for the counter: on its last turn the loop may end
                stays = b.any([stays, b.eq(turn, counts[i])])
            if not v.holds(stays, [member]):
                return None, "a legal byte leaves the loop"
        if shape.kind == "checked":
            # Some exit in front of the store takes every byte outside D. The store happens only on turns that none of them ended.
            before = [i for i in _data_exits(v) if v.uses(v.leave[i]) == {x.id} and c["exits"][i]["ord"] < s.order]
            earlier = [b.inv(v.step.exits[i]) for i in before]
            if not before or not v.holds(member, earlier):
                return None, "a byte outside D is stored"
    return shape, ""

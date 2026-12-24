"""Name what a loop computes, from its RegionContract JSON alone, and prove the name fits.

    python3 -B tools/pare_contract/recognize.py <file or directory of contracts> ...

Four families:
  crc         state' = CRC(state, next N message bytes), any polynomial, both bit orders, width 8 to 64
  limbs       r[i] = low word and carry' = high word of x + y + c, x - y - c, x*m + y + c, ...
  scan/count/map   first byte in a set, number of bytes in a set, dst[i] = f(src[i])
  copy        dst[i] = src[i] in order, for buffers that may overlap (the LZ77 match copy)

How: every loaded value becomes a fresh symbol, so nothing is assumed about memory or aliasing. The
parameters (polynomial, byte set, table) are read off by evaluating the loop body on integers. That
is only a guess, and one that fails on a sample input is dropped before any solver runs. What is left
is a specification, and it is proved for all states and all loaded values, on top of `check_self`,
which proves the addresses, strides and trip counts by induction.

A match describes the turns the loop makes: whatever surrounds it (setup, final inversion) is not part
of the claim. What the claim rests on is listed in `requires`: a turn that ends in a panic is never
described, and a loop whose number of turns is not known is not claimed to end.
"""
import copy
import random
import sys
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evis_contract import blackboard  # noqa: E402
from pare_contract import schema, verify  # noqa: E402
from pare_contract.verify import Loop, Memory, Stats  # noqa: E402


@dataclass
class Match:
    family: str
    detail: dict
    requires: list = field(default_factory=list)  # what the claim takes for granted, in words
    panics: list = field(default_factory=list)  # exits assumed not taken: {"exit", "callee", "cond" (node)}
    queries: int = 0  # goals closed by Bitwuzla and Z3, both unsat
    rewritten: int = 0  # goals the term rewriter closed on its own


class Symbols(Memory):
    """Memory in which every load returns an unknown value."""

    def __init__(self, b, loads):
        super().__init__(b, "M")
        self.loads = loads

    def read(self, guard, addr, n):
        self.loads.append(self.b.sym(f"load{len(self.loads)}", 8 * n))
        return self.loads[-1]

    def write(self, guard, addr, value):
        return self


class View:
    """One symbolic iteration of a loop, with its memory accesses in program order.

    It takes the contract's strides and trip counts as given. `recognize` returns a match only after
    `check_self` has proved every one of them, so nothing rests on an unproved claim."""

    def __init__(self, c):
        self.c, self.stats = c, Stats()
        self.sure = False  # False: a claim passes if no sample input contradicts it. True: it is proved.
        self.plans = {}
        b = self.b = verify.builder()
        self.loop = Loop(c, b)
        self.symbols = []
        k = b.sym("K", 64)
        claims = self.loop.claims(k)
        self.phis = [claims.get(i, t) for i, t in enumerate(self.loop.symbols())]
        self.step = self.loop.step(self.phis, k, Symbols(b, self.symbols))
        self.hyps = self.loop.entry_hypotheses() + [b.ule(k, n) for n in self.loop.counts().values()] + self.step.facts
        self.panics = {i for i, x in enumerate(c["exits"]) if x["target_kind"] == "noreturn_panic"}
        self.calm = [b.inv(self.step.exits[i]) for i in sorted(self.panics)]
        ranges = c["footprint"]["ranges"]
        self.loads = [Access(self, i, guard, s) for (guard, _, _, i), s in zip(self.step.reads, self.symbols)]
        self.stores = []
        for i, e in enumerate(c["effects"]):
            if e["kind"] == "store":
                guard, value = (self.loop.value(e[k], self.step.memo, self.loop.frame) for k in ("guard", "value"))
                self.stores.append(Access(self, i, guard, value))
        self.affine = all(ranges[a.effect]["kind"] in ("affine", "invariant") for a in self.loads + self.stores)
        self.state = [i for i in range(len(self.loop.phis)) if i not in claims]
        self.data = {s.id for s in self.symbols} | {self.phis[i].id for i in self.state}
        # Exits in program order, each simplified by the fact that the earlier ones were not taken.
        self.leave, self.stayed, stayed = {}, {}, []
        for i in sorted(range(len(c["exits"])), key=lambda i: c["exits"][i]["ord"]):
            self.stayed[i] = list(stayed)
            self.leave[i] = b.rebuild(self.step.exits[i], verify._literals(b, stayed)[1], {})
            stayed.append(b.inv(self.step.exits[i]))

    def uses(self, t):
        """Which loaded values and carried states a term depends on."""
        return self.b.symbols(t) & self.data

    def with_panics(self):
        """The same view, except that leaving by a panic is described like any other exit."""
        v = copy.copy(self)
        v.panics, v.calm = set(), []
        return v

    def split_exits(self):
        """(exits decided by counters and invariants, exits decided by data), panics left out"""
        out = [], []
        for i, t in self.leave.items():
            if i not in self.panics:
                out[bool(self.uses(t))].append(i)
        return out

    def whole_stores(self):
        """At every exit either all stores of the iteration happened or none did."""
        mine = {a.effect for a in self.stores}
        return all(mine & set(x["effects_before"]) in (set(), mine) for i, x in enumerate(self.c["exits"]) if i not in self.panics)

    def at(self, t, values):
        """The integer t is when the given symbols have the given values, or None if the other symbols
        matter. Whether they do is judged by a few random values: this only ever serves to guess."""
        fixed = {s.id: v for s, v in values}
        if t.id not in self.plans:  # children come before parents in the order of their ids
            self.plans[t.id] = sorted(verify._closure([t]), key=lambda x: x.id)
        seen = {self._run(t, fixed, j) for j in range(1 if self.b.symbols(t) <= fixed.keys() else 4)}
        return seen.pop() if len(seen) == 1 else None

    def _run(self, t, fixed, j):
        got = {}
        for x in self.plans[t.id]:
            if x.op == "const":
                got[x.id] = x.val
            elif x.op == "sym":
                got[x.id] = fixed[x.id] if x.id in fixed else random.Random(f"{j}:{x.val}").getrandbits(x.w)
            elif x.op == "select":
                got[x.id] = random.Random(f"{j}:{got[x.args[0].id]}").getrandbits(8)
            else:
                got[x.id] = verify.evaluate(x.op, x.w, x.val, x.args, [got[a.id] for a in x.args])
        return got[t.id]

    def entails(self, hyps, goal):
        return verify.prove(self.b, hyps, goal, self.stats) if self.sure else not verify.falsified(self.b, hyps, goal)

    def holds(self, goal, extra=()):
        return self.entails(self.hyps + self.calm + list(extra), goal)

    def narrowed(self, t):
        """t with the index of every constant table written as one zero-extended value. LLVM widens first and combines then,
        zext(a) ^ zext(b), where the solvers only spell out a table for zext(a ^ b). Each new index is proved to be the old one."""
        b, found = self.b, {}
        for table in verify._closure([t]):
            for x in b._parts(table.args[0])[1] if table.op == "lut" else ():
                if x.op == "xor" and x.id not in found and all(y.op == "zext" for y in x.args):
                    n = max(y.args[0].w for y in x.args)
                    if n <= 12 and not x.val >> n:
                        y = b.zext(b.xor(*(b.zext(y.args[0], n) for y in x.args), b.const(n, x.val)), x.w)
                        if self.entails([], b.eq(x, y)):
                            found[x.id] = y
        return b.rebuild(t, found, {}) if found else t

    def assumed(self):
        """What every match of this loop takes for granted, in words and as nodes."""
        words, panics = [], []
        for i in sorted(self.panics):
            x = self.c["exits"][i]
            on = tabulate(self, self.step.exits[i], self.loads[0].value) if len(self.loads) == 1 and self.loads[0].bytes == 1 else None
            words.append(f"exit {i} is not taken, it panics" + (f" (on bytes {show_set(on)})" if on else ""))
            panics.append({"exit": i, "callee": x["noreturn_callee"], "cond": x["cond"]})
        if not self.c["trip"]["trip_bounded"]:
            words.append("the loop ends: the contract has no bound on the number of turns")
        return words, panics

    def live_outs(self):
        """(exit, term) for each value the code after the loop reads."""
        for i, x in enumerate(self.c["exits"]):
            for nodes in x["live_outs"] if i not in self.panics else ():
                for n in nodes:
                    yield i, self.loop.value(n, self.step.memo, self.loop.frame)

    def leaves_with(self, allowed, extra=()):
        """Every value read after the loop is a counter, an invariant, or one of `allowed`."""
        for i, t in self.live_outs():
            t = self.narrowed(t)
            if self.uses(t) and not any(t.w == a.w and (t is a or self.holds(self.b.eq(t, a), [*extra, self.step.exits[i]])) for a in allowed):
                return False
        return True


class Access:
    def __init__(self, view, effect, guard, value):
        r, loop = view.c["footprint"]["ranges"][effect], view.loop
        self.effect, self.guard, self.value, self.range = effect, guard, value, r
        self.bytes = view.c["effects"][effect]["bytes"]
        self.order = view.c["effects"][effect]["ord"]
        self.stride = r.get("stride_bytes")
        if r["kind"] in ("affine", "invariant"):
            self.base = loop.value(r["base"], {})
            self.start = view.b.add(self.base, loop.value(r["start"], {}))


def consecutive(b, accesses):
    """Accesses sorted by address if they tile one block without gaps, else None."""
    first = accesses[0]
    offsets = []
    for a in accesses:
        d = b.sub(a.start, first.start)
        if d.op != "const" or a.stride != first.stride:
            return None
        offsets.append((verify.signed(d.val, 64), a))
    offsets.sort(key=lambda x: x[0])
    at = offsets[0][0]
    for d, a in offsets:
        if d != at:
            return None
        at += a.bytes
    return [a for _, a in offsets]


# -- CRC -----------------------------------------------------------------------------------------

def crc_byte(state, byte, poly, w, reflected):
    """The definition: one message byte, bit by bit."""
    if reflected:
        state ^= byte
        for _ in range(8):
            state = state >> 1 ^ (poly if state & 1 else 0)
        return state
    state ^= byte << w - 8
    for _ in range(8):
        state = (state << 1 ^ (poly if state >> w - 1 else 0)) & (1 << w) - 1
    return state


def crc_term(b, state, message, poly, reflected):
    """CRC of `message` (byte terms) as a term. CRC is linear over GF(2), so it is the xor of what
    each input byte contributes alone; the 256 contributions come from the definition above."""
    w, n = state.w, len(message)

    def run(s, m):
        for x in m:
            s = crc_byte(s, x, poly, w, reflected)
        return s
    parts = []
    for i in range(w // 8):
        table = b"".join(run(v << 8 * i, [0] * n).to_bytes(w // 8, "little") for v in range(256))
        parts.append((table, b.ext(state, 8 * i, 8)))
    for i, x in enumerate(message):
        table = b"".join(run(0, [0] * i + [v] + [0] * (n - 1 - i)).to_bytes(w // 8, "little") for v in range(256))
        parts.append((table, x))
    merged = {}  # state byte i and message byte i often contribute the same way
    for table, x in parts:
        merged[table] = b.xor(merged[table], x) if table in merged else x
    zero = b.const(w, 0)
    for table, x in merged.items():
        zero = b.xor(zero, b.lut(table, w // 8, b.scale(b.zext(x, 64), w // 8)))
    return zero


def find_crc(v):
    if v.stores or not v.loads or not v.affine or len(v.state) != 1 or v.split_exits()[1]:
        return None
    b, s = v.b, v.state[0]
    state, after = v.phis[s], v.narrowed(v.step.next[s])
    block = consecutive(b, v.loads)
    if state.w not in (8, 16, 32, 64) or block is None or sum(a.bytes for a in block) != block[0].stride:
        return None
    message = [b.ext(a.value, 8 * i, 8) for a in block for i in range(a.bytes)]
    zeros = [(a.value, 0) for a in block]
    last = block[-1]

    def with_last(byte):
        return v.at(after, [(state, 0), *zeros[:-1], (last.value, byte << 8 * (last.bytes - 1))])
    if with_last(0) != 0:
        return None
    for reflected, byte in ((True, 0x80), (False, 0x01)):
        poly = with_last(byte)
        if not poly or poly == byte or (reflected and not poly >> state.w - 1) or (not reflected and not poly & 1):
            continue
        if any(with_last(x) != crc_byte(0, x, poly, state.w, reflected) for x in (1, 2, 3, 0x55, 0xFE, 0xFF)):
            continue
        spec = crc_term(b, state, message, poly, reflected)
        if v.holds(b.eq(after, spec), [v.step.back]) and v.leaves_with([state, spec]):
            return Match("crc", {"width": state.w, "polynomial": hex(poly), "bit_order": "lsb_first" if reflected else "msb_first",
                                 "bytes_per_iteration": len(message), "tables": sum(r["kind"] == "lut" for r in v.c["footprint"]["ranges"])})
    return None


# -- multi-limb arithmetic -----------------------------------------------------------------------

def limb_forms(b, x, y, m, c, w):
    """name -> value of the exact wide sum, as a two-word term."""
    big = 2 * w
    z = lambda t: b.zext(t, big) if t.w < big else t  # noqa: E731
    if y is not None:
        yield "x + y + carry", b.add(b.add(z(x), z(y)), z(c))
        yield "x - y - borrow", b.sub(b.sub(z(x), z(y)), z(c))
        yield "y - x - borrow", b.sub(b.sub(z(y), z(x)), z(c))
        if m is not None:
            yield "x + y * m + carry", b.add(b.add(z(x), b.mul(z(y), z(m))), z(c))
            yield "y + x * m + carry", b.add(b.add(z(y), b.mul(z(x), z(m))), z(c))
            yield "x - y * m - borrow", b.sub(b.sub(z(x), b.mul(z(y), z(m))), z(c))
    yield "x + carry", b.add(z(x), z(c))
    yield "x - borrow", b.sub(z(x), z(c))
    if m is not None:
        yield "x * m + carry", b.add(b.mul(z(x), z(m)), z(c))


def find_limbs(v):
    if len(v.stores) != 1 or not 1 <= len(v.loads) <= 2 or not v.affine or len(v.state) != 1 or not v.whole_stores():
        return None
    b, s, store = v.b, v.state[0], v.stores[0]
    w = 8 * store.bytes
    carry, after = v.phis[s], v.step.next[s]
    if w < 16 or any(8 * a.bytes != w or a.stride != store.stride or a.order > store.order for a in v.loads) or abs(store.stride or 0) != w // 8:
        return None
    if carry.w > w or v.uses(store.value) != v.data or not v.uses(after):
        return None
    loads = [a.value for a in v.loads]
    constants = {t.id: t for t in verify._closure([store.value, after])
                 if t.op == "sym" and t.id not in v.data and t.w == w and not t.val.startswith(("K", "global:", "undef", "new_"))}
    multipliers = list(constants.values())[:3] + [None]
    counted, early = v.split_exits()
    small = b.ule(carry, b.const(carry.w, 1))
    x, y = loads[0], loads[1] if len(loads) == 2 else None
    for m in multipliers:
        for name, total in limb_forms(b, x, y, m, carry, w):
            if ("m" in name) != (m is not None):
                continue
            wide = m is not None  # the carry is a whole word, otherwise it is 0 or 1
            low, high = b.ext(total, 0, w), b.ext(total, w, w)
            if "-" in name:
                high = b.sub(b.const(w, 0), high)
            sample = [(x, 3), (carry, 1), *([(y, (1 << w) - 2)] if y is not None else []), *([(m, 5)] if m is not None else [])]
            got = v.at(store.value, sample)
            if got is None or got != v.at(low, sample):
                continue
            known = [] if wide else [small]
            next_carry = b.ext(high, 0, carry.w) if carry.w < w else high
            if not v.holds(b.implies(store.guard, b.eq(store.value, low)), known):
                continue
            if not v.holds(b.eq(after, next_carry), known + [v.step.back]) or not (wide or v.holds(b.ule(after, b.const(carry.w, 1)), known + [v.step.back])):
                continue
            stop = []
            for i in early:  # leaving early is fine when there is nothing left to propagate
                if v.holds(b.implies(v.step.exits[i], b.eq(next_carry, b.const(carry.w, 0))), known + v.stayed[i]):
                    stop.append(i)
            if len(stop) != len(early) or not v.leaves_with([carry, next_carry, store.value, high], known):
                continue
            first = v.loop.value(v.loop.phis[s]["init"], {})
            start = first.op == "const" and first.val <= 1 or wide or v.entails(v.loop.entry_hypotheses(), b.ule(first, b.const(first.w, 1)))
            return Match("limbs", {"operation": name, "limb_bits": w, "direction": "up" if store.stride > 0 else "down", "stops_when_carry_is_zero": bool(early)},
                         [] if start else ["incoming carry is 0 or 1"])
    return None


# -- bytes: scan, count, map, copy ---------------------------------------------------------------

def tabulate(v, t, byte, others=()):
    """The 256 values of t as a function of one loaded byte, or None if it depends on anything else."""
    out = []
    for x in range(256):
        r = v.at(t, [(byte, x), *others])
        if r is None:
            return None
        out.append(r)
    return out


def table_term(b, values, w, byte):
    n = (w + 7) // 8
    t = b.lut(b"".join(x.to_bytes(n, "little") for x in values), n, b.scale(b.zext(byte, 64), n))
    return b.ext(t, 0, w)


def show_set(values):
    members, out = [i for i, x in enumerate(values) if x], []
    for i in members:
        if out and out[-1][1] == i - 1:
            out[-1][1] = i
        else:
            out.append([i, i])
    return " ".join(f"{a:02x}" if a == z else f"{a:02x}-{z:02x}" for a, z in out) or "empty"


def predicate(v, t, byte):
    """t as a test on one byte: (description, equivalent term), or None."""
    b = v.b
    values = tabulate(v, t, byte)
    if values is not None:
        return show_set(values), table_term(b, values, 1, byte)
    fixed = sorted((x for x in verify._closure([t]) if x.op == "sym" and x.id not in v.data and x.w >= 8), key=lambda x: x.id)
    for x in fixed:
        needle = b.eq(byte, b.ext(x, 0, 8))
        for name, spec in (("equal to a loop-invariant byte", needle), ("different from a loop-invariant byte", b.inv(needle))):
            if v.at(t, [(byte, 7), (x, 7)]) == v.at(spec, [(byte, 7), (x, 7)]) and v.holds(b.eq(t, spec)):
                return name, spec
    return None


def one_byte(v):
    return v.loads[0].value if len(v.loads) == 1 and v.loads[0].bytes == 1 and v.affine and v.loads[0].stride in (1, -1) else None


def find_scan(v):
    v = v.with_panics()
    byte, (counted, early) = one_byte(v), v.split_exits()
    if byte is None or v.stores or v.state or not early:
        return None
    found = []
    for i in early:
        p = predicate(v, v.leave[i], byte)
        if p is None or not v.holds(v.b.eq(v.step.exits[i], p[1]), v.stayed[i]):
            return None
        found.append(p[0])
    if not v.leaves_with([byte]):
        return None
    panics = [f for f, i in zip(found, early) if v.c["exits"][i]["target_kind"] == "noreturn_panic"]
    return Match("scan", {"stops_at": found, "direction": "forward" if v.loads[0].stride > 0 else "backward", **({"panics_at": panics} if panics else {})},
                 [] if counted else ["such a byte comes before the end of the memory: nothing else stops the loop"])


def find_count(v):
    byte = one_byte(v)
    if byte is None or v.stores or len(v.state) != 1 or v.split_exits()[1]:
        return None
    b, s = v.b, v.state[0]
    total, after = v.phis[s], v.step.next[s]
    if total.w < 8:
        return None
    values = tabulate(v, b.sub(after, total), byte)
    if values is not None:
        spec = b.add(total, table_term(b, values, total.w, byte))
        what = {"counts": show_set(values)} if set(values) <= {0, 1} else {"adds": "f(byte), a table of 256 values"}
    else:
        p = predicate(v, b.ext(b.sub(after, total), 0, 1), byte)
        if p is None:
            return None
        what, spec = {"counts": p[0]}, b.add(total, b.zext(p[1], total.w))
    if len(set(values or (0, 1))) < 2 or not v.holds(b.eq(after, spec), [v.step.back]) or not v.leaves_with([total, spec]):
        return None
    return Match("count", what)


def find_map(v):
    byte = one_byte(v)
    if byte is None or len(v.stores) != 1 or v.state or v.split_exits()[1] or not v.whole_stores():
        return None
    b, store = v.b, v.stores[0]
    if store.stride is None or abs(store.stride) != store.bytes or store.value is byte:
        return None
    values = tabulate(v, store.value, byte)
    if values is None or not v.holds(b.implies(store.guard, b.eq(store.value, table_term(b, values, store.value.w, byte)))) or not v.leaves_with([]):
        return None
    changed = [i for i, x in enumerate(values) if x != i]
    return Match("map", {"element_bytes": store.bytes, "bytes_changed": len(changed), "table_sha256": sha256(repr(values).encode()).hexdigest()[:16],
                         "f(00) f(41) f(61) f(ff)": [hex(values[i]) for i in (0, 0x41, 0x61, 0xFF)]})


def find_copy(v):
    n = len(v.stores)
    if not n or len(v.loads) != n or v.state or not v.affine or v.split_exits()[1] or not v.whole_stores():
        return None
    b = v.b
    stores = consecutive(b, v.stores)
    loads = consecutive(b, v.loads)
    if stores is None or loads is None or any(s.value is not a.value or s.order < a.order for s, a in zip(stores, loads)):
        return None
    size = sum(a.bytes for a in stores)
    if stores[0].stride != size or loads[0].stride != size or not v.leaves_with([]):
        return None
    if [s.order for s in stores] != sorted(s.order for s in stores):
        return None
    relation = {d["relation"] for d in v.c["footprint"]["dependences"] if set(d["others"]) & {a.effect for a in loads} and set(d["stores"]) & {a.effect for a in stores}}
    distance = b.sub(stores[0].start, loads[0].start)
    same = not {x.id for x in verify._closure([distance])} & {x.id for x in verify._closure([stores[0].base]) if x.op == "sym"}
    if relation == {"no_alias"}:
        return Match("copy", {"unit_bytes": size, "overlap": "impossible, LLVM shows the buffers are different"})
    return Match("copy", {"unit_bytes": size, "overlap": "same buffer" if same else "possible",
                          "distance": verify.signed(distance.val, 64) if distance.op == "const" else "computed before the loop",
                          "rule": f"in order, {stores[0].bytes} byte(s) at a time"})


FINDERS = (find_crc, find_limbs, find_scan, find_count, find_map, find_copy)


def plausible(c):
    """Cheap test on the shape alone, so that loops of no family never reach a solver."""
    if c["kind"] != "loop" or not schema.full(c) or schema.has_float(c) or c["metadata"].get("undef_decides") or schema.unsure(c):  # neither is data nor fixed
        return False
    if any(e["kind"] not in ("load", "store") for e in c["effects"]):
        return False
    ranges = [r for r in c["footprint"]["ranges"] if r["kind"] != "lut"]
    if not all(r["kind"] == "affine" and r.get("stride_bytes") for r in ranges):
        return False
    loads = [e["bytes"] for e, r in zip(c["effects"], c["footprint"]["ranges"]) if e["kind"] == "load" and r["kind"] != "lut"]
    stores = sum(e["kind"] == "store" for e in c["effects"])
    state = sum(p["affine"] is None for p in c["body"]["phis"])
    if not loads or state > 1:
        return False
    return (not stores and (state == 1 or loads == [1])) or (stores == 1 and len(loads) <= 2) or (state == 0 and stores == len(loads))


def possible(bb):
    """The finders that do not give up at once, for a contract that is `plausible`. Read off the blackboard, with the very conditions that they
    begin with: how much is read and written in a turn, and how many values are carried that are no counters."""
    reads, writes = ([s for s in bb.streams if s.rw == rw] for rw in "rw")
    r, w, states = len(reads), len(writes), len(bb.state_phis)
    byte = r == 1 and reads[0].elem_bytes == 1 and reads[0].stride_bytes in (1, -1)
    can = {find_crc: r and not w and states == 1, find_limbs: w == 1 and 1 <= r <= 2 and states == 1, find_scan: byte and not w and not states,
           find_count: byte and not w and states == 1, find_map: byte and w == 1 and not states, find_copy: w and r == w and not states}
    return tuple(f for f in FINDERS if can.get(f, True))


def guess(contract, bb=None):
    """(view, finder, match) for each family the loop seems to belong to. No solver runs, nothing is
    proved. Whatever can be proved is among the guesses: a sample input never contradicts a true claim.

    `bb`: the blackboard of this contract, if somebody has it. Then families that its shape rules out cost nothing, and a loop that all of them
    are ruled out for is not even looked at. The answer is the same. A blackboard of another contract is not used."""
    if plausible(contract):
        some = FINDERS if bb is None or bb.digest != blackboard.digest_of(contract) else possible(bb)
        v = View(contract) if some else None
        for find in some:
            v.sure = False
            m = find(v)
            if m is not None:
                yield v, find, m


def recognize(contract, bb=None):
    """Match for a complete loop contract, or None. Nothing is returned that was not proved. `bb` as in `guess`."""
    for v, find, _ in guess(contract, bb):
        v.sure = True
        m = find(v)
        if m is not None:
            checked = verify.check_self(contract)
            if checked.lost and all(claim[0] in ("early", "trip") for claim in checked.lost):
                checked = verify.settle(contract)[1]  # a match uses counts as bounds, not that they are exact
            if not checked.ok:
                return None
            words, m.panics = v.assumed() if find is not find_scan else v.with_panics().assumed()
            m.requires += words
            m.queries, m.rewritten = v.stats.queries + checked.stats.queries, v.stats.rewritten + checked.stats.rewritten
            return m
    return None


def main(paths):
    for path in paths:
        for c in schema.load(path)[0]:
            m = recognize(c)
            if m:
                print(c["metadata"]["demangled"], c["metadata"].get("source", c["metadata"]["header"]), m.family, m.detail, m.requires, f"solver goals {m.queries}, rewritten {m.rewritten}")


if __name__ == "__main__":
    main(sys.argv[1:])

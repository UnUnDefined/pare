#!/usr/bin/env python3
"""Which loops may run faster, and the proof for each: contracts of layer 1 -> x86_plan.json.

A contract comes from the compiler run that also wrote the fingerprint of its function (PARE_X86_SURVEY), so what is
proved here is about the very instructions that the plugin meets again later. Nothing in a contract is believed: the
region must pass `check`, claims go through `hacks.gate`, and what is asked beyond that goes to both solvers.
"""
import argparse
import collections
import contextlib
import hashlib
import json
import re
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

from pare_alive2 import noundef_gate  # noqa: E402
from pare_contract import census, hacks, recognize, region as regions, schema, verify  # noqa: E402
from pare_opt_x86 import kernels, limbs_unrolled, proofs  # noqa: E402
from pare_x86_core import solver  # noqa: E402

# Turns that a search makes as before, in copies in front of the loop, before a vector is touched. Chosen on Train alone, by
# `bench_x86.py --sweep`: of 8 and 16 the one with fewer instructions, and no workload there gets slower. The kernel is asked
# after that many turns if at least LEFT more are certain.
# A loop that reads every byte and does nothing else with it but fold it into a value never leaves early, so there is nothing
# to find out in front of it, and LLVM has vectors of its own for it. The kernel is asked once there, and the rest is LLVM's.
PEEL, LEFT = 8, 32
LONG = 64  # instructions of LLVM in a turn that is still copied so often. The longest on Train and Val-1 has 24


class No(Exception):
    """This loop is not lowered, and why."""


def settled(region):
    """The region without the claims that LLVM made and nobody could prove. What is left is proved."""
    region = region.settled()
    if not region.check().ok:
        raise No("the contract does not hold: " + "; ".join(region.check().problems[:2]))
    return region


def show(values):
    return recognize.show_set([x in values for x in range(256)])


def spot(contract, effect):
    """"block:n": the access is the n-th load of this block of the function."""
    e = contract["effects"][effect]
    return f'{e["block"]}:' + str(len({x["inst"] for x in contract["effects"] if x["kind"] == "load" and x["block"] == e["block"] and x["inst"] < e["inst"]}))


# -- scan: turns that only move on ------------------------------------------------------------------------------------

def crate(symbol):
    """The crate that a v0 name starts with, as it is written there: Cs<hash>_<length><name>."""
    m = re.search(r"Cs[0-9a-zA-Z]+_(\d+)", symbol)
    return symbol[m.start():m.end() + int(m[1])] if m else symbol


class Idle:
    """The bytes for which a turn of this loop seems to do nothing but move on. A guess: no solver has seen it."""

    def __init__(self, c, tables):
        if schema.has_float(c) or schema.guarded(c):
            raise No("floating point or only a fast path")
        self.v = v = recognize.View(c)
        ranges = c["footprint"]["ranges"]
        loads = [a for a in v.loads if a.bytes == 1 and ranges[a.effect]["kind"] == "affine" and a.stride == 1]
        if len(loads) != 1:
            raise No("not one byte per turn")
        self.load, self.byte = loads[0], loads[0].value
        # guards of everything else a turn may do: other reads, writes, calls, loops inside
        rest = [a for a in v.loads if a is not loads[0] and ranges[a.effect]["kind"] != "lut"]
        self.entry, self.rows, hints = None, None, []
        if len(rest) == 1 and rest[0].bytes == 1:
            # An entry of a table that this module does not know. A survey may, and the program checks what it says. When
            # the table is an argument, the tables of the crate are candidates.
            e = c["effects"][rest[0].effect]
            where = v.loop.value(e["addr"], v.step.memo, v.loop.frame)
            if not v.uses(v.b.sub(where, v.b.zext(self.byte, 64))):
                mine = [c["globals"][e["global"]]["name"]] if e["global"] >= 0 else [k for k in sorted(tables) if crate(k) in c["metadata"]["function"]]
                hints = [tables[k] for k in mine if k in tables]
                if hints:
                    self.entry, rest = rest[0], []
        self.others = [a.guard for a in rest + v.stores]
        self.others += [v.loop.value(e["guard"], v.step.memo, v.loop.frame) for e in c["effects"] if e["kind"] not in ("load", "store")]
        self.data = [i for i in range(len(c["exits"])) if v.uses(v.step.exits[i])]
        # Of several tables the one that skips the fewest bytes: it is likely to fit the others as well.
        self.set = min((x for x in map(self.idle, hints or [None]) if x), key=len, default=frozenset())
        if self.entry and self.set:
            self.rows = next(x for x in hints if self.idle(x) == self.set)
            self.expected = self.rows[min(self.set)]
        if not self.set:
            raise No("no byte lets a turn pass without doing something")
        if len(self.set) == 256:
            raise No("no byte matters: this loop only counts")
        self.folds = not self.data and not self.others and len(v.loads) == 1
        if self.folds and len(self.set) < 128:
            raise No("LLVM has vectors for this loop, and few bytes are idle")
        # A turn that is not idle and still does not leave: then the kernel is asked again after it.
        self.goes_on = any(x not in self.set and all(v.at(v.step.exits[i], self.given(x)) != 1 for i in self.data) for x in range(256))

    def idle(self, rows):
        """The bytes with an idle turn when the table is `rows`. The kernel expects one entry for all of them."""
        self.rows = rows
        out = [x for x in range(256) if self.quiet(x)]
        if rows is not None and out:
            most = collections.Counter(rows[x] for x in out).most_common(1)[0][0]
            out = [x for x in out if rows[x] == most]
        return frozenset(out)

    def given(self, x):
        return [(self.byte, x)] + ([(self.entry.value, self.rows[x])] if self.entry else [])

    def quiet(self, x):
        v, fix = self.v, self.given(x)
        return (all(v.at(v.step.exits[i], fix) == 0 for i in self.data) and all(v.at(g, fix) == 0 for g in self.others)
                and all(v.at(v.b.sub(v.step.next[i], v.phis[i]), fix) == 0 for i in v.state))

    def goals(self):
        """For every byte of the set, whatever the counters and the carried values are: nothing is written, nothing else is
        read, a value that is not a counter stays what it is, and whether the turn leaves is up to the counters alone."""
        v, b = self.v, self.v.b
        known = {t.id: b.const(8, x) for t, x in self.given(min(self.set))}
        for i in self.data:
            left = b.rebuild(v.step.exits[i], known, {})  # the exit, for one byte of the set
            if known.keys() & b.symbols(left):
                raise No("an exit still depends on the byte")
            yield b.eq(v.step.exits[i], left)
        yield from (b.inv(g) for g in self.others)
        yield from (b.eq(v.step.next[i], v.phis[i]) for i in v.state)


def scan(region, tables):
    """The loop reads one byte per turn, and for some bytes the turn does nothing but go to the next one."""
    Idle(region.contract, tables)  # free, and enough to say no to most loops
    meta = region.contract["metadata"]
    if meta["instructions"] > LONG or meta["optsize"]:
        raise No("a turn is too long to be copied, or the function is meant to be small")
    region = settled(region)
    c = region.contract
    idle = Idle(c, tables)
    b, stats, goals = idle.v.b, verify.Stats(), list(idle.goals())
    member = b.eq(recognize.table_term(b, [int(x in idle.set) for x in range(256)], 8, idle.byte), b.const(8, 1))
    given, more = [member], {}
    if idle.entry:
        given.append(b.eq(idle.entry.value, b.const(8, idle.expected)))
        more = {"the_program_checks": f"the table has {idle.expected} for each of these bytes, before the fast path"}
    for g in goals:
        if not verify.prove(b, idle.v.hyps + given, g, stats):
            raise No("an idle turn is not proved to be idle")
    name, rows = kernels.tables(idle.set)
    if kernels.skipped(name, rows) != idle.set:
        raise No("the tables do not describe the set")
    entry = {"kind": "scan", "class": name, "tables": ",".join(r.hex() for r in rows), "loads": ",".join(spot(c, a.effect) for a in (idle.load, idle.entry) if a),
             "every_turn": int(idle.goes_on and not idle.folds), "peel": 0 if idle.folds else PEEL, "min": LEFT, **({"entry": idle.expected} if idle.entry else {})}
    return entry, {"claim": "a turn on one of these bytes only moves the counters", "idle": show(idle.set), "goals": len(goals),
                   "solver_queries": stats.queries, "rewritten": stats.rewritten, **more}


# -- limbs ------------------------------------------------------------------------------------------------------------

def limbs(region):
    """y += x * m + carry over 64-bit limbs. When `recognize` knows the loop its claim goes through the gate. It only looks
    for a multiplier that is a plain value; when it is computed in front of the loop, the same equations are proved here."""
    m = next((x for _, _, x in recognize.guess(region.contract) if x.family == "limbs"), None)
    if m is not None:
        if m.detail["operation"] not in ("y + x * m + carry", "x + y * m + carry") or m.detail["limb_bits"] != 64 or m.detail["direction"] != "up":
            raise No(f"no kernel for {m.detail}")
        region = settled(region)
        p = hacks.gate(region, hacks.Candidate("limbs", hacks.Named(m.family, m.detail)))
        if not p.proved or p.requires:
            raise No(f"{p.reason} {p.requires or ''}")
        return {"kind": "limbs", "min": 4}, {"claim": hacks.in_words(p.candidate.claim), "solver_queries": p.queries, "rewritten": p.rewritten}

    def wide(c):
        v = recognize.View(c)
        b = v.b
        if len(v.state) != 1 or len(v.stores) != 1 or len(v.loads) != 2 or v.phis[v.state[0]].w != 64 or v.split_exits()[1]:
            raise No("no limbs")
        after, store, carry = v.step.next[v.state[0]], v.stores[0], v.phis[v.state[0]]
        # The factors of the products that do not come from the loop: 64 bits made wider, or 128 bits whose upper half must
        # then be 0.
        many = {a.id: a for t in verify._closure([store.value, after]) if t.op == "mul" and t.w == 128 for a in t.args if not v.uses(a)}
        if len(many) != 1:
            raise No("no limbs")
        factor = next(iter(many.values()))
        x, y = (a for a in sorted(v.loads, key=lambda a: a.start is store.start))
        if y.start is not store.start or x.start is store.start:
            raise No("the loop does not update a number in place")
        total = b.add(b.add(b.zext(y.value, 128), b.mul(b.zext(x.value, 128), factor)), b.zext(carry, 128))
        small = b.ult(factor, b.const(128, 1 << 64))
        goals = [b.implies(store.guard, b.eq(store.value, b.ext(total, 0, 64))), b.eq(after, b.ext(total, 64, 64))]
        return v, small, goals
    v, small, goals = wide(region.contract)
    if not all(v.holds(g, [small]) for g in goals):
        raise No("no limbs")
    v, small, goals = wide(settled(region).contract)
    v.sure = True
    if not all(v.holds(g, [small]) for g in goals):
        raise No("the limb equations are not proved")
    return {"kind": "limbs", "min": 4}, {"claim": "y[i] = low(t), carry = high(t) for t = y[i] + x[i] * m + carry", "solver_queries": v.stats.queries,
                                         "rewritten": v.stats.rewritten, "plugin_checks": "m has 64 bits or is a zero extension from 64 bits"}


# -- kernels for one kind of loop ---------------------------------------------------------------------------------------

def one_turn(region, loads, stores, state=0):
    """The view of a proved contract whose turns make exactly these accesses, [(bytes, stride)], in the order of the program."""
    c = settled(region).contract
    if schema.has_float(c) or schema.guarded(c):
        raise No("floating point or only a fast path")
    v, ranges = recognize.View(c), c["footprint"]["ranges"]
    if any(e["kind"] not in ("load", "store") for e in c["effects"]):
        raise No("a turn does more than read and write")
    order = lambda xs: [a for a in sorted(xs, key=lambda a: a.order) if ranges[a.effect]["kind"] == "affine"]  # noqa: E731
    reads, writes = order(v.loads), order(v.stores)
    if [(a.bytes, a.stride) for a in reads] != loads or [(a.bytes, a.stride) for a in writes] != stores or len(v.state) != state:
        raise No("other accesses")
    v.sure = True
    return v, reads, writes


def follows(v, first, second, distance):
    d = v.b.sub(second.start, first.start)
    return d.op == "const" and d.val == distance


def table(b, values, byte, w):
    return recognize.table_term(b, values, w, byte)


def digits():
    return [int(chr(x), 16) if chr(x) in "0123456789abcdefABCDEF" else 0xFF for x in range(256)]


def proved(v, goals, extra=()):
    for g in goals:
        if not v.holds(g, extra):
            raise No("a turn does not compute what the kernel computes")
    return {"solver_queries": v.stats.queries, "rewritten": v.stats.rewritten}


def entries(v, first, halves):
    """The two loads of a table, in the order of the values that select them: address = one base + the value. Raises if the
    base depends on data or there are other loads."""
    b = v.b
    rows = [a for a in v.loads if not any(a is x for x in first)]
    if len(rows) != 2 or any(a.bytes != 1 for a in rows):
        raise No("not two table lookups")
    base = lambda a, t: b.sub(v.loop.value(v.c["effects"][a.effect]["addr"], v.step.memo, v.loop.frame), b.zext(t, 64))  # noqa: E731
    for one, two in (rows, rows[::-1]):
        x, y = base(one, halves[0]), base(two, halves[1])
        if not v.uses(x) and v.holds(b.eq(x, y)):
            return one, two
    raise No("the data does not select two entries of one table")


def hex_decode(region):
    v, (x, y), (out,) = one_turn(region, [(1, 2), (1, 2)], [(1, 1)])
    b = v.b
    if follows(v, y, x, 1):
        x, y = y, x
    if not follows(v, x, y, 1):
        raise No("the two digits are not neighbours")
    high, low = table(b, digits(), x.value, 8), table(b, digits(), y.value, 8)
    given = [b.inv(b.eq(t, b.const(8, 0xFF))) for t in (high, low)]
    loads, more = [x, y], {}
    if len(v.loads) > 2:  # the table lives in another module
        t1, t2 = entries(v, [x, y], [x.value, y.value])
        given += [b.eq(t1.value, high), b.eq(t2.value, low)]
        loads, more = [x, y, t1, t2], {"the_program_checks": "the 256 bytes of the table, before the fast path"}
    counted, data = v.split_exits()
    # Exits by counters are the plugin's business: it only skips turns that none of them stops.
    given += [b.inv(v.step.exits[i]) for i in counted]
    facts = proved(v, [b.inv(v.step.exits[i]) for i in {*data, *v.panics}] + [b.eq(out.value, b.add(b.scale(high, 16), low)), out.guard], given)
    return ({"kind": "hex_decode", "loads": ",".join(spot(v.c, a.effect) for a in loads), "min": 16},
            {"claim": "with two hex digits x, y a turn writes digit(x) << 4 | digit(y) and does not leave by them", **facts, **more})


def hex_encode(region):
    v, (x,), (one, two) = one_turn(region, [(1, 1)], [(1, 2), (1, 2)])
    b = v.b
    if follows(v, two, one, 1):
        one, two = two, one
    if not follows(v, one, two, 1):
        raise No("the two digits are not neighbours")
    row1, row2 = entries(v, [x], [b.ext(x.value, 4, 4), b.ext(x.value, 0, 4)])
    facts = proved(v, [b.eq(one.value, row1.value), b.eq(two.value, row2.value)])
    return ({"kind": "hex_encode", "loads": spot(v.c, x.effect), "min": 16},
            {"claim": "a turn on byte x writes table[x >> 4] and table[x & 15]", **facts, "plugin_checks": "16 bytes of the table are readable"})


def adler4(region):
    v, reads, _ = one_turn(region, [(1, 4)] * 4, [], state=8)
    b, lanes = v.b, recognize.consecutive(v.b, reads)
    if lanes is None or v.split_exits()[1]:
        raise No("not four lanes")
    goals, left = [], set(v.state)
    for x in lanes:
        plus = [i for i in left if v.at(b.sub(v.step.next[i], v.phis[i]), [(x.value, 77)]) == 77]
        if len(plus) != 1:
            raise No("no sum of a lane")
        first = v.step.next[plus[0]]
        goals.append(b.eq(first, b.add(v.phis[plus[0]], b.zext(x.value, 32))))
        second = [i for i in left - set(plus) if not verify.falsified(b, v.hyps, b.eq(v.step.next[i], b.add(v.phis[i], first)))]
        if len(second) != 1:
            raise No("no sum of sums of a lane")
        goals.append(b.eq(v.step.next[second[0]], b.add(v.phis[second[0]], first)))
        left -= {plus[0], second[0]}
    if any(v.phis[i].w != 32 for i in v.state):
        raise No("sums of another width")
    return ({"kind": "adler4", "loads": ",".join(spot(v.c, x.effect) for x in lanes), "min": 16},
            {"claim": "a[j] += x[4 t + j], then b[j] += a[j], for four lanes, modulo 2^32", **proved(v, goals)})


class Indexed(recognize.View):
    """A view that also understands how LLVM looks up a byte it has widened twice: zext(zext(a) ^ zext(b)). The solvers only spell out
    a table for one zero-extended narrow value, so an index that is proved to be below 256 is written as its low 8 bits."""

    def narrowed(self, t):
        t = super().narrowed(t)
        b, found = self.b, {}
        for table in verify._closure([t]):
            for x in b._parts(table.args[0])[1] if table.op == "lut" else ():
                if x.id not in found and x.w > 12 and not (x.op == "zext" and x.args[0].w <= 12):
                    y = b.zext(b.ext(x, 0, 8), x.w)
                    if y is not x and self.entails([], b.eq(x, y)):
                        found[x.id] = y
        return b.rebuild(t, found, {}) if found else t


@contextlib.contextmanager
def indexed():
    """`recognize` and the gate look at loops this way for a while. It lets them prove more, not believe more: every index is proved to be
    the old one, and all that they ask of a claim stays as it is. (Its place would be `recognize.View.narrowed`.)"""
    real, recognize.View = recognize.View, Indexed
    try:
        yield
    finally:
        recognize.View = real


def crc_claim(region):
    """The CRC that this loop seems to be, or None."""
    with indexed():
        return next((x for _, _, x in recognize.guess(region.contract) if x.family == "crc"), None)


def crc_proof(region, m, frozen=False):
    """What the gate says about it. `frozen`: the kernel freezes what it loads. Then a loaded word that may be undef, and that the loop looks
    at more than once, needs no promise: the kernel takes one number for it, and the loop may take the same one each time."""
    claim = hacks.Named(m.family, m.detail)
    with indexed():
        p = hacks.gate(region, hacks.Candidate("crc", claim))
    nodes = region.contract["body"]["nodes"]
    met = {n.text for n in noundef_gate.judge(region.contract, claim).requires if n.kind == "initialized" and all(nodes[i]["op"] == "load" for i in n.nodes)} if frozen else set()
    if not p.proved or not met.issuperset(p.requires):
        raise No(f"{p.reason} {p.requires or ''}")
    return p


def crc32c(region):
    """One byte per turn of a CRC that the processor has an instruction for. `recognize` finds the polynomial, the gate proves it."""
    m = crc_claim(region)
    if m is None or m.detail.get("polynomial") not in ("0x82f63b78", 0x82F63B78):
        raise No(f"no CRC-32C{'' if m is None else ': ' + str(m.detail)}")
    region = settled(region)
    p = crc_proof(region, m)
    v, (x,), _ = one_turn(region, [(1, 1)], [], state=1)
    return {"kind": "crc32c", "loads": spot(v.c, x.effect), "min": 8}, {"claim": hacks.in_words(p.candidate.claim), "solver_queries": p.queries, "rewritten": p.rewritten}


def crc_fold(region):
    """Any CRC of whole bytes, by table, by several tables or bit by bit: `recognize` reads the polynomial off the loop and the
    gate proves that a turn is that many bytes of this CRC. Then the kernel for this polynomial is proved."""
    m = crc_claim(region)
    if m is None:
        raise No("no CRC")
    width, order, poly = spec = m.detail["width"], {"lsb_first": "lsb", "msb_first": "msb"}[m.detail["bit_order"]], int(m.detail["polynomial"], 16)
    if poly == (1 << width - 1 if order == "lsb" else 1):
        raise No("modulo x^n + 1 a CRC is an exclusive or of words, and LLVM has vectors for that")
    if 64 % m.detail["bytes_per_iteration"]:
        raise No(f"{m.detail['bytes_per_iteration']} bytes per turn do not add up to 64")
    region = settled(region)
    p = crc_proof(region, m, frozen=True)
    v = recognize.View(region.contract)
    if any(e["kind"] != "load" for e in v.c["effects"]) or len(v.state) != 1:
        raise No("a turn does more than read")
    message = recognize.consecutive(v.b, v.loads)
    if message is None or message[0].stride != m.detail["bytes_per_iteration"]:
        raise No("the message is not read from front to back")
    try:
        kernel = proofs.ensure_fold(spec)
    except solver.Reject as e:
        raise No(str(e)) from e
    return ({"kind": "crc_fold", "loads": ",".join(spot(v.c, a.effect) for a in message), "width": width, "order": order, "poly": f"{poly:x}", "min": 64 // message[0].stride},
            {"claim": hacks.in_words(p.candidate.claim), "solver_queries": p.queries, "rewritten": p.rewritten, "frozen": list(p.requires), "kernel": {k: kernel[k] for k in ("fold", "queries", "code")}})


# What each kernel takes for granted, and who answers for it. The words are those of `pare_x86_audit/precondition_audit.py`:
# proved, form (read off the proved contract), guard (one test when the program runs, else the scalar loop goes on alone).
# Nothing may be missing. For nearly every search in the corpus nobody can say that the bytes behind the one it finds are readable.
# The scan does not need it: its loads never leave a page that the loop reads.
COMMON = [("the kernel computes what its text says", "proved", "proofs.py, both solvers, all inputs"),
          ("no counter stops one of the turns", "guard", "the plugin emits the exact number of turns that are left"),
          ("the processor has the instructions", "form", "target-cpu and target-features of the function, read by the plugin with the table of LLVM")]
NEEDS = {
    "scan": [("a skipped turn does nothing but count", "proved", "`Idle.goals` here, and all 256 bytes once more in the plugin"),
             ("every load is readable", "proved", "it stays in a page that holds a byte which the loop reads"), ("nothing is written", "proved", "the kernel has no store")],
    "limbs": [("each turn is one step y + x * m + carry", "proved", "both solvers"), ("no data ends the loop", "form", "the loop itself touches every limb that the kernel touches"),
              ("x and y are the same or apart", "guard", "compared before the kernel")],
    "limbs_unrolled": [("each unrolled row of 3 to 8 limbs computes what MULX+ADCX+ADOX or SUB+SBB do", "proved", "limbs_unrolled_proofs.py, both solvers, all 64-bit inputs"),
                       ("WD-01 noundef/poison gate holds on contract", "proved", "noundef_gate.judge"),
                       ("a limb that may be undef or poison is one number", "form", "the plugin freezes it, or the row reads it from memory once"),
                       ("x and y are the same or apart for memory-backed rows", "guard", "AA static noalias or runtime apart guard")],
    "hex_decode": [("each turn decodes two digits", "proved", "both solvers"), ("the kernel stops in front of a byte that is no digit", "proved", "the mask of the block"),
                   ("every load is readable", "guard", "a block that would cross into the next page is only read after the rest of this page was all digits"),
                   ("the output does not overwrite digits that are still needed", "guard", "dst <= src or apart")],
    "hex_encode": [("each turn writes two entries of a table", "proved", "both solvers"), ("no data ends the loop", "form", "the loop reads and writes the same bytes"),
                   ("input, table and output are apart", "guard", "compared before the kernel"), ("16 entries are readable", "form", "size of the table, checked by the plugin")],
    "adler4": [("each turn adds four bytes to four sums and these to four more", "proved", "both solvers"), ("no data ends the loop", "form", "the loop reads the same bytes")],
    "crc32c": [("each turn is one byte of CRC-32C", "proved", "both solvers"), ("no data ends the loop", "form", "the loop reads the same bytes")],
    "crc_fold": [("each turn is so many bytes of a CRC with this polynomial", "proved", "both solvers"), ("the constants belong to this polynomial", "proved", "proofs.py, the kernel for it, both solvers"),
                 ("no data ends the loop", "form", "the loop reads the same bytes"),
                 ("a word that was never written is one number", "form", "the kernel freezes what it reads, and the loop may take the same number at each look")],
}
KINDS = {"scan": scan, "limbs": limbs, "limbs_unrolled": limbs_unrolled.plan_unrolled_region, "hex_decode": hex_decode, "hex_encode": hex_encode, "adler4": adler4, "crc32c": crc32c, "crc_fold": crc_fold}


def shapes(c):
    """The kinds worth asking, by a look at the memory accesses alone. Most loops are none of ours."""
    ranges = c["footprint"]["ranges"]
    data = [(e, r) for e, r in zip(c["effects"], ranges) if e["kind"] in ("load", "store") and r["kind"] != "lut"]
    steps = [(e["kind"], e["bytes"], r.get("stride_bytes")) for e, r in data if r["kind"] == "affine" and r.get("stride_bytes") is not None]
    out = []
    if steps.count(("load", 1, 1)) == 1:
        out.append("scan")
    if len(data) == 3 and sorted(steps) == [("load", 8, 8), ("load", 8, 8), ("store", 8, 8)]:
        out.append("limbs")
    elif limbs_unrolled.has_unrolled_shape(c):
        out.append("limbs_unrolled")
    known = {"hex_decode": [("load", 1, 2), ("load", 1, 2), ("store", 1, 1)], "hex_encode": [("load", 1, 1), ("store", 1, 2), ("store", 1, 2)],
             "adler4": [("load", 1, 4)] * 4, "crc32c": [("load", 1, 1)]}
    out += [k for k, want in known.items() if sorted(steps) == want]
    if steps and len(steps) == len(data) and all(k == "load" and by == sum(n for _, n, _ in steps) for k, _, by in steps):
        out.append("crc_fold")
    return out


def filled(region, known):
    """(the region with the contents of its tables, what was proved for that). A contract says nothing about a constant that has padding or
    an address in it, for example a table in a struct beside its parameters. The survey of the same module has the other bytes. Every read
    is proved to miss the ones without a value; here they count as 0, and no turn can see that."""
    at = lambda g: known.get(g["name"]) if g["bytes"] is None and g["immutable"] and g["definitive_initializer"] else None  # noqa: E731
    c = region.contract
    if not any(at(g) for g in c["globals"]) or any(e["kind"] not in ("load", "store") for e in c["effects"]):
        return region, None
    region = settled(region)
    c = region.contract
    v = recognize.View(c)
    b, facts, seen = v.b, {}, lambda node: v.loop.value(node, v.step.memo, v.loop.frame)
    for i, g in enumerate(c["globals"]):
        x = at(g)
        if x is None or len(x["bytes"]) != 2 * g["size"]:
            continue
        for e, r in zip(c["effects"], c["footprint"]["ranges"]):
            if e["global"] != i:
                continue
            if e["kind"] != "load" or r["kind"] != "lut":
                raise No("a table with padding is used for more than looking up")
            off = seen(e["object_offset"])
            for lo, hi in x["without"]:
                before = b.ule(off, b.const(64, lo - e["bytes"])) if lo >= e["bytes"] else b.const(1, 0)
                if not verify.prove(b, [*v.hyps, seen(e["guard"])], b.or_(before, b.ule(b.const(64, hi), off)), v.stats):
                    raise No("a lookup may read padding")
        facts[g["name"]] = {"sha256": hashlib.sha256(bytes.fromhex(x["bytes"])).hexdigest(), "without_a_value": x["without"], "claim": "no lookup reads one of these bytes"}
    if not facts:
        return region, None
    tables = [{**g, "bytes": known[g["name"]]["bytes"]} if g["name"] in facts else g for g in c["globals"]]
    return region.weaker({**c, "globals": tables}), {"tables": facts, "solver_queries": v.stats.queries}


SECONDS = {"crc_fold": 600}  # for one kernel and one loop, else 30. A new polynomial is proved on the way, once


STRAIGHT = ("acyclic_function", "function", "straight_block")  # contracts of code that stands in no loop, in the order in which they are asked


def plan_region(job):
    """(entry, evidence) or (None, {kind: why not}) for one loop, or for the rows of one block that stands in no loop. Runs in a process of its own.
    The job of rows has two things more: the rows, and the block (the header of their loop, or their own)."""
    contract, tables, print_, kinds, known, rows, block = (*job, None, None)[:7]
    r = regions.RegionContract(contract)
    meta, why = contract["metadata"], {}
    straight = contract["kind"] in STRAIGHT and kinds == ["limbs_unrolled"] and rows
    if not r.usable or not (contract["kind"] == "loop" or straight) or meta.get("header_block") is None:
        return None, {"": "not a loop with a complete contract"}
    block = meta["header_block"] if block is None else block
    whole = None

    def turn(kind):
        nonlocal whole
        whole = whole or filled(r, known)
        full, facts = whole
        entry, evidence = KINDS[kind](full, tables) if kind == "scan" else KINDS[kind](full, rows) if kind == "limbs_unrolled" else KINDS[kind](full)
        if facts:
            evidence["lookups"] = facts
        return entry, evidence

    for kind in kinds:
        seconds = SECONDS.get(kind, 30)
        try:  # `limited` and no alarm of our own: one that rings only once is lost if whoever runs then takes a TimeoutError for a file that cannot be read
            found, late = census.limited(lambda kind=kind: turn(kind), seconds)
        except No as e:
            why[kind] = str(e)
            continue
        except (verify.Unsupported, solver.Reject) as e:
            why[kind] = f"error {e!r}"
            continue
        except (KeyError, ValueError, IndexError) as e:  # the loop stays as it is, and that is safe, but it is a mistake in here and somebody should hear of it
            why[kind] = f"error {e!r}"
            at = traceback.extract_tb(e.__traceback__)[-1]
            print(f"pare_opt_x86: {kind} failed on {meta.get('function')} with {e!r} at {Path(at.filename).name}:{at.lineno}, the loop stays as it is", file=sys.stderr, flush=True)
            continue
        if late:
            why[kind] = f"not decided in {seconds} s"
            continue
        entry, evidence = found
        evidence["preconditions"] = [{"need": n, "status": s, "by": by} for n, s, by in COMMON + NEEDS[kind]]
        evidence.update(region=r.id, contract=r.digest, function=meta["function"], demangled=meta.get("demangled", ""), source=meta.get("source", ""))
        proof = hashlib.sha256(json.dumps(evidence, sort_keys=True).encode()).hexdigest()
        return {"function": meta["function"], "hook": meta["hook"], "ir": print_, "region": r.id, "header": block, **entry, "proof": proof}, evidence
    return None, why


def _numbered(job):
    return job[0], *plan_region(job[1])


def surveys(folder):
    """({(place in the pipeline, function name): set of fingerprints}, table name -> its 256 bytes), over all modules.

    When a program is linked with fat LTO, a function of its last crate is seen twice, before the link and in it, and it is not
    the same code. A contract says where it was made, so a proof only ever meets the fingerprint from that place."""
    out, tables = collections.defaultdict(set), {}
    for f in sorted(Path(folder).glob("*.json")):
        d = json.loads(f.read_text())
        if not kernels.accepts_digest(d["kernels"]):
            raise SystemExit("the survey was made with another plugin")
        for name, print_ in d["functions"].items():
            out[d["hook"], name].add(print_)
        tables.update((k, bytes.fromhex(x)) for k, x in d["tables"].items())
    return out, tables


def holes(folder):
    """(place in the pipeline, function name) -> {constant: its bytes and which of them have no value}, from the module of the function. The
    fingerprint of a function covers what its constants hold, so what is proved with these bytes is about them as well."""
    out = {}
    for f in sorted(Path(folder).glob("*.json")):
        d = json.loads(f.read_text())
        if d.get("holes"):
            out.update(((d["hook"], name), d["holes"]) for name in d["functions"])
    return out


def unrolled_rows(folder):
    """(place in the pipeline, function name) -> the rows of big numbers without a loop of their own that the plugin found. None instead of rows: no survey
    of this function says anything about them."""
    out = {}
    for f in sorted(Path(folder).glob("*.json")):
        d = json.loads(f.read_text())
        rows = d.get("unrolled_limbs")
        for name in d["functions"]:
            if rows is not None or (d["hook"], name) not in out:
                out[d["hook"], name] = None if rows is None else rows.get(name, [])
    return out


def _why_not_complete(c):
    lost = c.get("unaccounted") or [""]
    return f"the contract is not complete: {json.dumps(lost[0]) if not isinstance(lost[0], str) else lost[0]}"[:200]


def _row_jobs(contracts, prints, rows, only, refuse):
    """One job for every block without a loop around it in which the plugin has found rows. The contract of the whole function covers it, or that of the block."""
    of = collections.defaultdict(list)
    for c in contracts:
        if c["kind"] in STRAIGHT:
            of[c["metadata"].get("hook"), c["metadata"].get("function")].append(c)
    for name, found in rows.items():
        blocks = collections.defaultdict(list)
        for x in found or ():
            if x["header"] < 0:
                blocks[x["block"]].append(x)
        for block, mine in sorted(blocks.items()):
            at = {"metadata": {"hook": name[0], "function": name[1], "header_block": block}}
            if only and not only(at):
                continue
            some = sorted((c for c in of[name] if c["kind"] != "straight_block" or c["metadata"].get("header_block") == block), key=lambda c: (not c["contract_complete"], STRAIGHT.index(c["kind"])))
            if len(prints.get(name, ())) != 1:
                refuse(at, block, "the function has no single fingerprint", mine)
            elif not some:
                refuse(at, block, "no contract covers this block", mine)
            elif not some[0]["contract_complete"]:
                refuse(some[0], block, _why_not_complete(some[0]), mine)
            else:
                yield some[0], {}, next(iter(prints[name])), ["limbs_unrolled"], {}, mine, block


def make(contracts, survey, workers=2, only=None, log=None, rows_only=False):
    """(entries, evidence by proof id, refusals) for all loops in a folder of contracts, and for the unrolled rows of big numbers, wherever they stand.
    `log`: a list that gets a line for every loop and every row of big numbers that stays as it is, and why. `rows_only`: nothing but unrolled rows."""
    if not rows_only:
        proofs.ensure()  # no kernel is planned unless all of them are proved
    (prints, tables), open_, rows, jobs, refused = surveys(survey), holes(survey), unrolled_rows(survey), [], collections.Counter()

    def refuse(c, header, why, mine=None, family="limbs_unrolled"):
        refused[f"{family}: {why}"[:110]] += 1
        if log is not None:
            m, widths = c["metadata"], {x["limbs"] for x in mine or ()}
            line = {"family": family, "hook": m.get("hook"), "module": m.get("module", ""), "function": m.get("function"), "header": header, "source": m.get("source") or "",
                     "width": widths.pop() if len(widths) == 1 else None, "why": why}
            if line not in log:  # two modules may have the same function
                log.append(line)

    found, planned = schema.load(contracts, check=False).contracts, set()
    for c in found:
        name = c["metadata"].get("hook"), c["metadata"].get("function")
        if c["kind"] != "loop" or (only and not only(c)):
            continue
        header = c["metadata"].get("header_block")
        mine = [x for x in rows.get(name) or () if x["header"] == header]
        planned |= {(name, header)} if mine else set()
        if not c["contract_complete"]:
            if mine:
                refuse(c, header, _why_not_complete(c), mine)
            continue
        kinds = shapes(c)
        if rows.get(name) is not None and "limbs_unrolled" in kinds and not mine:  # the plugin would find nothing there either
            kinds.remove("limbs_unrolled")
            refuse(c, header, "the plugin: products of 128 bits, but no row of 3 to 8 limbs")
        elif mine and "limbs_unrolled" not in kinds:
            kinds.append("limbs_unrolled")
        if rows_only:
            kinds = [k for k in kinds if k == "limbs_unrolled"]
        if len(prints.get(name, ())) != 1:
            refused["the function has no single fingerprint"] += 1
            if mine:
                refuse(c, header, "the function has no single fingerprint", mine)
            continue
        if kinds:
            empty = {g["name"] for g in c["globals"] if g["bytes"] is None}
            jobs.append((c, tables, next(iter(prints[name])), kinds, {k: x for k, x in open_.get(name, {}).items() if k in empty}, mine or None, header))
        else:
            refused["no kernel for this shape"] += 1
    for name, some in rows.items():  # rows in a loop that nobody described
        for header in sorted({x["header"] for x in some or () if x["header"] >= 0 and (name, x["header"]) not in planned}):
            at = {"metadata": {"hook": name[0], "function": name[1], "header_block": header}}
            if not only or only(at):
                refuse(at, header, "no contract covers this loop", [x for x in some if x["header"] == header])
    jobs += _row_jobs(found, prints, rows, only, refuse)
    entries, evidence = [], {}
    seconds, late = census.LOST["pare_opt_x86", "planner", "plan_region"]
    for n, entry, more in census.in_processes(_numbered, list(enumerate(jobs)), workers, timeout_s=lambda job: seconds(plan_region, job[1]), lost=lambda job, s: (job[0], *late(job[1], s))):
        if entry is None:
            c, _, _, _, _, mine, block = jobs[n]
            for k, x in more.items():
                if k in ("limbs", "limbs_unrolled"):
                    refuse(c, block, x, mine, k)
                else:
                    refused[f"{k}: {x}"[:110]] += 1
        else:
            entries.append(entry)
            evidence[entry["proof"]] = more
    entries.sort(key=lambda e: (e["function"], e["hook"], e["header"]))
    return entries, evidence, refused


def make_unrolled(contracts, survey=None, workers=2, only=None, require_survey=False):
    """Plan fixed-width unrolled N-limb rows in BOTH loop and straight-line (acyclic) contracts.

    With a survey this is the part of `make` that is about rows, and nothing else. Without one the rows are looked for in the contracts
    (multiply-accumulate in 128 bits), which is enough to ask whether they can be proved.

    Returns `(entries, evidence, refused)` where each entry has `kind="limbs"` and `unrolled=1`
    (plus `limbs` in 3..8, or 0 for rows of several widths, and `mode` in {"memory", "ssa"}, or "" for both).
    """
    if survey is not None:
        return make(contracts, survey, workers, only, rows_only=True)
    entries, evidence, refused = [], {}, collections.Counter()
    for c in schema.load(contracts, check=False).contracts:
        if c.get("kind") not in ("loop", "acyclic_function", "function") or not c.get("contract_complete"):
            continue
        if (only and not only(c)) or not limbs_unrolled.has_unrolled_shape(c):
            continue
        r, meta = regions.RegionContract(c), c["metadata"]
        fp = meta.get("ir_sha256", "") or (r.digest if not require_survey and c["kind"] != "loop" else "")
        if not fp:
            refused["the function has no single fingerprint"] += 1
            continue
        try:
            entry, ev = limbs_unrolled.plan_unrolled_region(r)
        except No as e:
            refused[f"limbs_unrolled: {e}"[:110]] += 1
            continue
        ev["preconditions"] = [{"need": n, "status": s, "by": by} for n, s, by in COMMON + NEEDS["limbs_unrolled"]]
        ev.update(region=r.id, contract=r.digest, function=meta["function"], demangled=meta.get("demangled", ""), source=meta.get("source", ""))
        proof = hashlib.sha256(json.dumps(ev, sort_keys=True).encode()).hexdigest()
        entries.append({"function": meta["function"], "hook": meta["hook"], "ir": fp, "region": r.id, "header": meta.get("header_block") or 0, **entry, "proof": proof})
        evidence[proof] = ev
    entries.sort(key=lambda e: (e["function"], e["hook"], e["header"]))
    return entries, evidence, refused


def main(argv):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("contracts")
    p.add_argument("survey")
    p.add_argument("plan", type=Path)
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args(argv)
    for what, folder in (("contracts", a.contracts), ("survey", a.survey)):  # a folder that is not there has no loops, and an empty plan looks like an answer
        if not Path(folder).is_dir():
            p.error(f"{what}: {folder} is not a folder")
    if not a.plan.parent.is_dir():
        p.error(f"plan: there is no folder {a.plan.parent}")
    if a.plan.is_dir() or a.plan.with_suffix(".proofs.json").is_dir():
        p.error("plan and proof outputs must be files")
    if a.workers < 1:
        p.error(f"--workers {a.workers}: at least 1")
    entries, evidence, refused = make(a.contracts, a.survey, a.workers)
    kernels.write_plan(a.plan, entries)
    a.plan.with_suffix(".proofs.json").write_text(json.dumps(evidence, indent=1))
    print(f"{len(entries)} loops planned: {dict(collections.Counter(e['kind'] for e in entries))}")
    for k, n in refused.most_common(20):
        print(f"{n:6} {k}")


if __name__ == "__main__":
    main(sys.argv[1:])

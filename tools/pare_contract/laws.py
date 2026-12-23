"""What the general claims about a region mean, and how each is proved.

Part of the checker, like verify.py: `hacks.gate` calls `check`, plug-ins only write claims. A claim is plain
data (names of laws, constants, formulas) and nothing in it is believed. What a person is told about a
proved claim is computed here from the proved terms, never copied from the claim.

  Law        everything one turn of a loop does. Every carried value has a law that says how it moves:
               lag       s' does not depend on s
               reduce    s' = s op e, op associative with a unit
               affine    s' = a*s + b modulo 2^w, or several values at once with a constant matrix
               bitwise   s' = (s & m) ^ c
               gf2       s' = A*s ^ c over GF(2), A constant (CRC, LFSR, shift hash)
               fsm       s stays in a finite set, and a table says where it goes from there on each input,
                         if the loop goes on, where only one input has a say
               rounds    s' = s after a list of steps each of which can be undone (add, xor, rotate)
               carry     s' is the high word and a stored value the low word of one wide sum
               iterate   s' = f(s) with an f that no data enters
             e, a, b, c, m are computed here and never contain s. They may contain carried values whose law was
             given before, and so laws build on each other. Stores, exits and the values read after the loop
             need no law: they are formulas over the data of the turn. For a function without loops there
             are no carried values and this is all there is: what it stores, returns and decides.
  Cover      a piece of an expression graph equals one x86-64 instruction, whatever its inputs are
  DeadGuard  an exit is never taken, an access never happens, a condition always has the same value

Every load is an unknown here, so a law holds for any memory contents. It describes one turn: what an
earlier turn stored may be what this one loads, and the description says when that is possible.

A loop is described in full ("identified") if each formula consists of at most LIMIT kinds of operations
and all of them together of at most TOTAL. Otherwise only its "shape" is known: how the carried values
move, while some of what goes in is left as the expression the compiler had.
"""
import contextlib
import functools
import json
import sys
import time
from dataclasses import dataclass, field

from . import isa, schema
from .verify import Region, Stats, Unknowns, _closure, _literals, builder, falsified, induct, mask, prove, run_terms, satisfiable, signed

LIMIT = 4
TOTAL = 16
STATES = 32  # of a finite state machine
GUESS_MS = 250  # for one way to say something shorter
SECONDS = 20  # for one claim. Not proved by then counts as not proved.
FIXED = ("arg", "livein", "opaque", "oload", "global:", "undef")  # names of values that do not change during the loop
FRESH = ("unknown", "same:", "less:", "nonzero:", "found:", "at:", "call_exit", "call_out", "table")  # new in every turn
UNITS = {"add": 0, "xor": 0, "or": 0, "umax": 0, "uadd_sat": 0, "usub_sat": 0, "mul": 1, "and": -1, "umin": -1}  # op -> its unit


@dataclass(frozen=True)
class Law:
    states: tuple = ()  # one dict per law, each may build on the ones before
    forms: tuple = ()  # (name of an output, formula it equals), to say it shorter
    bounds: tuple = ()  # (carried value, largest value it ever has)


@dataclass(frozen=True)
class Cover:
    root: int  # node
    leaves: tuple  # nodes
    op: str  # of isa.SPECS
    params: dict = field(default_factory=dict)


@dataclass(frozen=True)
class DeadGuard:
    what: str  # "exit", "effect" or "node"
    index: int
    value: int = 0  # what the condition always is


@dataclass
class Proof:
    ok: bool
    reason: str
    summary: dict = field(default_factory=dict)
    requires: tuple = ()
    stats: Stats = field(default_factory=Stats)


class Refused(Exception):
    pass


def need(ok, why):
    if not ok:
        raise Refused(why)


@contextlib.contextmanager
def deep():
    """Expression graphs can be deeper than Python's usual limit."""
    old = sys.getrecursionlimit()
    sys.setrecursionlimit(max(old, 20000))
    try:
        yield
    finally:
        sys.setrecursionlimit(old)


def unit(op, w):
    if op in ("smin", "smax"):
        return mask(w) >> 1 if op == "smin" else 1 << w - 1
    return UNITS[op] & mask(w)


def linear(b, columns, x, w):
    """The xor of columns[j] over the set bits j of x."""
    n, merged = (w + 7) // 8, {}
    for lo in range(0, x.w, 8):
        size, table = min(8, x.w - lo), [0]
        for c in columns[lo:lo + size]:
            table += [v ^ c for v in table]
        data, part = b"".join(v.to_bytes(n, "little") for v in table), b.ext(x, lo, size)
        merged[data] = b.xor(merged[data], part) if data in merged else part
    out = b.const(w, 0)
    for data, part in merged.items():
        out = b.xor(out, b.ext(b.lut(data, n, b.scale(b.zext(part, 64), n)), 0, w))
    return out


def lookup(b, values, x, w):
    """values[x] as a term."""
    n = (w + 7) // 8
    return b.ext(b.lut(b"".join(v.to_bytes(n, "little") for v in values), n, b.scale(b.zext(x, 64), n)), 0, w)


class Model:
    """A region with every load unknown, and formulas over it."""

    def __init__(self, contract, sure=True):
        b = self.b = builder()
        key = type(self)._build, json.dumps(contract, sort_keys=True)
        if key not in b.models:  # it is the same for every claim about these words
            self._build(contract)
            b.models[key] = dict(self.__dict__)
        self.__dict__.update(b.models[key])
        self.sure, self.stats, self.start = sure, Stats(), time.monotonic()

    def _build(self, contract):
        b, self.c = self.b, contract
        self.region = Region(contract, b)
        self.is_loop = contract["kind"] == "loop"
        self.k = b.sym("K", 64)
        claims = self.region.claims(self.k) if self.is_loop else {}
        self.phis = [claims.get(i, t) for i, t in enumerate(self.region.symbols())]
        self.step = self.region.step(self.phis, self.k if self.is_loop else None, Unknowns(b))
        self.entry = self.region.entry_hypotheses()
        self.hyps = self.entry + ([b.ule(self.k, n) for n in self.region.counts().values()] if self.is_loop else []) + self.step.facts
        self.states = {i: t for i, t in enumerate(self.phis) if i not in claims}
        self.nodes = contract["body"]["nodes"]

    def value(self, n):
        return self.region.value(n, self.step.memo, self.region.frame)

    def holds(self, goal, extra=(), guess=None):
        """Proved for every input. A model that is not `sure` only looks for a sample that says otherwise. A `guess` that
        takes more milliseconds than that is given up."""
        need(time.monotonic() - self.start < SECONDS, "takes too long to prove")
        hyps = self.hyps + [h for h in extra if h.op != "const" or not h.val]
        return prove(self.b, hyps, goal, self.stats, guess=guess) if self.sure else not falsified(self.b, hyps, goal)

    def put(self, t, values):
        """t with symbols replaced by numbers."""
        return self.b.rebuild(t, {s.id: self.b.const(s.w, v) for s, v in values.items()}, {})

    def given(self, t, facts):
        """t, simplified by conditions that hold wherever it is used."""
        return self.b.rebuild(t, _literals(self.b, facts)[1], {})

    def formula(self, x):
        """The term a formula stands for: nested lists over nodes of the contract. The operators are those of
        the schema, with the same width rules, and `table`, `matrix`, `bits` and `concat`."""
        b, op = self.b, x[0]
        if op == "node":
            need(type(x[1]) is int and 0 <= x[1] < len(self.nodes), "formula: no such node")
            return self.value(x[1])
        if op == "turn":
            return self.k
        w = x[1]
        need(type(w) is int and 0 < w <= 256, "formula: width")
        if op == "const":
            return b.const(w, x[2])
        if op == "table":
            y = self.formula(x[3])
            need(y.w <= 12 and len(x[2]) == 1 << y.w and all(0 <= v <= mask(w) for v in x[2]), "formula: table")
            return lookup(b, x[2], y, w)
        if op == "matrix":
            y = self.formula(x[3])
            need(len(x[2]) == y.w and all(0 <= v <= mask(w) for v in x[2]), "formula: matrix")
            return linear(b, x[2], y, w)
        if op == "bits":
            y = self.formula(x[3])
            need(0 <= x[2] and x[2] + w <= y.w, "formula: bits")
            return b.ext(y, x[2], w)
        args = [self.formula(y) for y in x[2:]]
        if op == "concat":
            need(args and sum(a.w for a in args) == w, "formula: concat")
            return b.concat(*args)
        need(op in schema.OPS and len(args) == len(schema.OPS[op]), f"formula: operator {op}")
        try:
            schema.check_operator(op, w, [a.w for a in args], "formula")
        except schema.SchemaError as e:
            raise Refused(str(e))
        return b.apply(op, w, args)


# -- saying what a term is -----------------------------------------------------------------------

NAMES = {"eq": "==", "ult": "<", "slt": "<s", "mul": "*", "and": "&", "or": "|", "xor": "^", "shl": "<<", "lshr": ">>", "ashr": ">>s", "udiv": "/", "urem": "%",
         "sdiv": "/s", "srem": "%s", "concat": "::"}
WRITTEN_OUT = {"cttz", "ctlz", "ctpop", "umin", "umax", "smin", "smax", "abs", "bswap", "bitreverse", "fshl", "fshr", "crc32c"}
WRITTEN_OUT |= {op for op in schema.OPS if op.endswith(("_ov", "_sat"))}  # one operator here, many terms in the checker


class Reader(Model):
    """Finds out how long a term is for a reader, and writes it down."""

    def __init__(self, contract, sure=True):
        super().__init__(contract, sure)
        self.before = {}  # id of a term computed from fixed values -> name
        self.closed = {}  # state ids -> the tuples of values they can have, once an fsm law is proved

    def _build(self, contract):
        super()._build(contract)
        b = self.b
        self.whole = {}  # term id -> (operator, operands) for operators the checker writes out
        for i, n in enumerate(self.nodes):
            if n["op"] in WRITTEN_OUT and i in self.step.memo:
                t, a = self.step.memo[i], tuple(self.value(a) for a in n["a"])
                if t.args and all(x.id < t.id for x in a):  # else it was simplified to a part of an operand
                    self.whole.setdefault(t.id, (n["op"], a))
        self.origin, self.loads = {}, {}  # symbol id -> terms its value depends on, -> (effect, name)
        self.results = {}  # id of the result of a memory comparison or search -> name
        ranges = contract["footprint"]["ranges"]
        for i, (e, r) in enumerate(zip(contract["effects"], ranges)):
            if e["kind"] in schema.CALLS:
                out, needs = schema.results(e), e["args"]
            elif e["kind"] in ("load", "mem_compare", "mem_find"):
                out, needs = [e["value"]], [s.addr for s in schema.streams(e, r)] + [e[k] for k in ("len", "val") if k in e]
            else:
                continue
            needs = [self.value(n) for n in needs]
            nested = e["kind"] in schema.CALLS
            for j, n in enumerate(out):
                name = f"in{i}.{j}" if nested else f"x{i}"
                if e["kind"].startswith("mem_"):
                    self.results[self.value(n).id] = f"{e['kind']}{i}"
                for t in _closure([self.value(n)]):
                    if t.op == "sym" and t.val.startswith(FRESH) and t.id not in self.origin:
                        self.origin[t.id], self.loads[t.id] = needs, (i, name)
        self.kinds = {self.k.id: "turn", **{t.id: "state" for t in self.states.values()}, **dict.fromkeys(self.origin, "fresh")}
        if not self.is_loop:  # there is no "before": an argument is data like everything else
            for i, n in enumerate(self.nodes):
                if n["op"] == "arg":
                    self.kinds[self.value(i).id] = "fresh"
        self.names = {self.k.id: "K", **{t.id: f"s{i}" for i, t in self.states.items()}, **{k: v[1] for k, v in self.loads.items()}}

    def kind(self, t):
        """'state', 'turn', 'fresh' (new in every turn) or 'fixed' (the same in every turn)."""
        return self.kinds.get(t.id) or ("fixed" if t.val.startswith(FIXED) else "fresh")

    def about(self, t):
        """The kinds of symbols t is computed from."""
        return {self.kind(x) for x in _closure([t]) if x.op == "sym"}

    def reach(self, ts):
        """Ids of all symbols the terms depend on, also through the addresses of what they load."""
        seen, stack = set(), list(ts)
        while stack:
            for i in self.b.symbols(stack.pop()):
                if i not in seen:
                    seen.add(i)
                    stack += self.origin.get(i, ())
        return seen

    def operands(self, t):
        """(operator, operands) as a reader sees them. No operator: a value only cut, widened or negated. What is
        computed from fixed values alone is a number to the reader, known before the loop starts."""
        op, a = t.op, t.args
        if t.id in self.results or a and not self.b.symbols(t) & self.kinds.keys():
            return None, ()
        if t.id in self.whole:
            return self.whole[t.id]
        if op in ("sym", "const"):
            return None, ()
        if op in ("and", "or"):
            out, stack = [], list(reversed(a))
            while stack:
                x = stack.pop()
                if x.op == op and x.id not in self.whole:
                    stack.extend(reversed(x.args))
                else:
                    out.append(x)
            return op, tuple(out)
        if op in ("zext", "sext", "ext") or op == "xor" and t.w == 1 and len(a) == 1:
            return None, a
        if op == "eq0":
            return "eq", a[0].args if a[0].op in ("lin", "xor") else a
        if op == "lut":
            return "lut", a[0].args if a[0].op == "lin" else a
        if op == "ite" and a[0].op == "ext" and a[2].op == "ite" and a[2].args[0].op == "ext" and a[0].args[0] is a[2].args[0].args[0]:
            found = self._zeros(t)
            if found:
                return found
        if op == "ite" and a[0].op in ("ult", "slt") and {a[1].id, a[2].id} == {x.id for x in a[0].args}:
            return ("u" if a[0].op == "ult" else "s") + ("min" if a[1] is a[0].args[0] else "max"), a[0].args
        return op, a

    def _zeros(self, t):
        """A count of leading or trailing zeros that was cut to another width: the choice per bit it stands for
        is built again and has to be the very same term."""
        b, bits, end = self.b, [], t
        while end.op == "ite" and end.args[0].op == "ext" and end.args[0].args[0] is t.args[0].args[0]:
            bits.append(end.args[0].val)
            end = end.args[2]
        x = b.ext(t.args[0].args[0], min(bits), len(bits)) if len(set(bits)) == len(bits) == max(bits) - min(bits) + 1 else None
        op = "cttz" if x is not None and bits == sorted(bits) else "ctlz"
        return (op, (x,)) if x is not None and x.w >= 8 and b.apply(op, t.w, [x]) is t else None

    def size(self, ts):
        """The kinds of operations in the terms. Operations that differ only in constants, or in which load they
        use, are of one kind: a sum of sixteen loaded bytes is one, and so is its unrolled twin."""
        shapes, found = {}, set()

        def shape(t):
            if t.id not in shapes:
                op, a = self.operands(t)
                if t.id in self.results:
                    shapes[t.id] = "fresh"
                elif t.op == "sym":
                    kind = self.kind(t)
                    shapes[t.id] = self.names[t.id] if kind == "state" else kind
                elif not a:
                    shapes[t.id] = "fixed"
                else:
                    below = sorted({shape(x) for x in a})
                    shapes[t.id] = below[0] if op is None else f"{op}({' '.join(below)})"
                    if op is not None:
                        found.add(shapes[t.id])
            return shapes[t.id]
        for t in ts:
            if len(_closure([t])) > 3000:
                return {f"huge{i}" for i in range(99)}
            shape(t)
        return found

    def text(self, t, depth=0):
        op, a = self.operands(t)
        if t.id in self.results:
            return self.results[t.id]
        if t.args and not a:
            if t.id not in self.before:
                self.before[t.id] = f"n{len(self.before)}"
            return self.before[t.id]
        if t.op == "sym":
            name = self.names.get(t.id, t.val.replace("global:", "&"))
            return name if len(name) < 24 else name[:20] + "~"
        if t.op == "const":
            v = signed(t.val, t.w) if t.w > 8 else t.val
            return str(v) if abs(v) < 4096 else hex(t.val)
        if depth > 7:
            return "..."
        inner = [self.text(x, depth + 1) for x in a[:5]]
        if op is None:
            return "!" + inner[0] if t.op == "xor" else f"{inner[0]}[{t.val}:{t.val + t.w}]" if t.op == "ext" and t.val else ("sext " if t.op == "sext" else "") + inner[0]
        more = f" and {len(a) - 5} more" if len(a) > 5 else ""
        if op == "lin" or op == "eq" and t.args[0].op == "lin":
            lin = t if op == "lin" else t.args[0]
            ks = [signed(k, lin.w) if lin.w > 1 else k for k in lin.val[1]]
            c = signed(lin.val[0], lin.w) if lin.w > 1 else lin.val[0]
            out = " + ".join(x if k == 1 else f"{k if abs(k) < 1 << 20 else hex(k)}*{x}" for x, k in zip(inner, ks)) + (f" + {c if abs(c) < 1 << 20 else hex(c)}" if c else "") + more
            return f"({out})" if op == "lin" else f"({out} == 0)"
        if op == "lut":
            return f"T{t.val[0][:6]}[{', '.join(inner)}]"
        if op == "ite":
            return f"({inner[0]} ? {inner[1]} : {inner[2]})"
        if op in NAMES:
            tail = f" {NAMES[op]} {self.text(self.b.const(t.w, t.val))}" if op == "xor" and t.val else ""
            return "(" + (f" {NAMES[op]} ".join(inner) if len(inner) > 1 else f"{inner[0]} == 0" if op == "eq" else inner[0]) + tail + more + ")"
        return f"{op}({', '.join(inner)}{more})"

    # -- shorter equivalents -------------------------------------------------------------------

    def _pieces(self, t):
        """What t is computed from: whole symbols, or only the pieces of them it looks at."""
        out, stack, seen = [], [t], set()
        while stack:
            x = stack.pop()
            if x.id in seen:
                continue
            seen.add(x.id)
            if x.op == "sym" or x.op == "ext" and x.args[0].op == "sym":
                out.append(x)
            stack += () if x.op == "ext" and x.args[0].op == "sym" else x.args
        return sorted(out, key=lambda x: x.id)

    def tabulated(self, t, extra):
        """t as a table lookup if it looks at no more than 10 bits, proved like everything else."""
        pieces = self._pieces(t)
        bits = sum(p.w for p in pieces)
        if not pieces or bits > 10 or t.w > 64 or any(p.op == "sym" and any(q.op == "ext" and q.args[0] is p for q in pieces) for p in pieces):
            return None
        b, values = self.b, []
        names = {p.id: b.sym(f"piece{i}", p.w) for i, p in enumerate(pieces)}
        alone = b.rebuild(t, names, {})
        for v in range(1 << bits):
            at, fixed = 0, {}
            for p in pieces:
                fixed[names[p.id].id] = v >> at & mask(p.w)
                at += p.w
            values.append(run_terms([alone], lambda s, fixed=fixed: fixed[s.id], None)[0])
        table = lookup(b, values, b.concat(*reversed(pieces)), t.w)
        return table if self.holds(b.eq(t, table), extra) else None

    def trimmed(self, t, extra):
        """A condition without the parts that follow from the others and from what is known where it is asked:
        the second exit of a loop need not repeat that the first was not taken."""
        b, turned = self.b, t.op == "or"
        parts = list((b.inv(t) if turned else t).args) if t.op in ("and", "or") else []
        flat = []
        while parts:
            x = parts.pop()
            parts += x.args if x.op == "and" else ()
            flat += [x] if x.op != "and" else []
        if not 1 < len(flat) <= 12:
            return t
        kept, dropped = list(flat), []
        for x in sorted(flat, key=lambda x: -x.id):  # first by samples alone, which cost nothing
            rest = [y for y in kept if y is not x]
            if rest and not falsified(b, self.hyps + list(extra) + rest, x):
                kept = rest
                dropped.append(x)
        whole = lambda some: b.inv(b.all(sorted(some, key=lambda x: x.id))) if turned else b.all(sorted(some, key=lambda x: x.id))  # noqa: E731
        while dropped and self.sure:
            if not self.brief and len(self.size([whole(kept)])) > LIMIT:
                return t  # still too long, so there is nothing to gain by a proof
            x = next((x for x in dropped if not self.holds(x, [*extra, *kept], GUESS_MS)), None)
            if x is None:
                break
            kept.append(x)
            dropped.remove(x)
        return whole(kept)

    def shorter(self, t, form, extra=()):
        """The shortest proved equivalent: the term itself, a table, or the formula the claim gives."""
        size = self.size([t])
        if len(size) > (2 if self.brief else LIMIT) and extra:
            u = self.trimmed(t, extra)
            if len(self.size([u])) < len(size):
                t, size = u, self.size([u])
        if len(size) <= LIMIT:
            return t, size
        for make in (lambda: self.tabulated(t, extra), lambda: self.formula(form) if form is not None else None):
            u = make()
            if u is not None and u.w == t.w and len(self.size([u])) < len(size) and self.holds(self.b.eq(t, u), extra, 4 * GUESS_MS):
                t, size = u, self.size([u])
        return t, size


def show_set(values):
    out = []
    for i in (i for i, x in enumerate(values) if x):
        if out and out[-1][1] == i - 1:
            out[-1][1] = i
        else:
            out.append([i, i])
    return " ".join(f"{a:02x}" if a == z else f"{a:02x}-{z:02x}" for a, z in out) or "empty"


# -- laws of loops -------------------------------------------------------------------------------

class Turn(Reader):
    """Checks a Law. Anything that is not proved raises Refused."""

    def __init__(self, contract, claim, sure=True, brief=False):
        super().__init__(contract, sure)
        self.claim, self.forms, self.brief = claim, dict(claim.forms), brief
        self.done, self.requires, self.outputs, self.laws, self.shapes = set(), [], {}, [], set()

    def _build(self, contract):
        super()._build(contract)
        b = self.b
        self.leave, stayed = {}, []
        for i in sorted(range(len(contract["exits"])), key=lambda i: contract["exits"][i]["ord"]):
            self.leave[i] = (self.given(self.step.exits[i], stayed), list(stayed))
            stayed.append(b.inv(self.leave[i][0]))  # the same fact, as none before was taken either
        self.back = b.all([self.step.back, *stayed])  # there is exactly one way out of a turn, says check_self
        self.next = {i: self.given(self.step.next[i], [self.back]) for i in self.states}

    # -- bookkeeping -----------------------------------------------------------------------------
    def init(self, i):
        return self.region.value(self.region.phis[i]["init"], {})

    def at_entry(self, goal):
        return prove(self.b, self.entry, goal, self.stats) if self.sure else not falsified(self.b, self.entry, goal)

    def visible(self, t, extra=()):
        """t without carried values that have no law yet. Refused if t really depends on one."""
        for i, s in self.states.items():
            if i not in self.done and s.id in self.b.symbols(t):
                without = self.put(t, {s: 0})
                need(self.holds(self.b.eq(t, without), extra), f"depends on carried value {i}, which has no law yet")
                t = without
        return t

    def say(self, name, t, extra=()):
        """Record one output of the turn."""
        t = self.visible(self.given(t, extra), extra)
        u, size = self.shorter(t, self.forms.get(name), extra)
        text = None
        if len(size) > LIMIT:
            for ids, rows in self.closed.items():  # one formula per state of a finite state machine
                if {self.states[i].id for i in ids} & self.b.symbols(t):
                    fix = [{self.states[i]: v for i, v in zip(ids, row)} for row in rows]
                    each = [self.shorter(self.put(t, f), None, [self.put(x, f) for x in extra]) for f in fix]
                    if max(len(s) for _, s in each) <= LIMIT:
                        size = max((s for _, s in each), key=len)
                        text = "by state: " + "; ".join(self.text(v) for v, _ in each[:6]) + ("; ..." if len(each) > 6 else "")
        self.shapes |= size
        out = self.outputs[name] = {"cost": len(size), "text": (text or self.text(u))[:300], "shape": max(size, key=len, default="")[:200]}
        pieces = self._pieces(u)
        if u.w == 1 and u.op != "const" and len(pieces) == 1 and pieces[0].w == 8 and self.about(u) == {"fresh"}:  # a set of bytes
            x = self.b.sym("piece0", 8)
            alone = self.b.rebuild(u, {pieces[0].id: x}, {})
            out["bytes"] = show_set([run_terms([alone], lambda s, v=v: v, None)[0] for v in range(256)])
        return u

    # -- one law each ----------------------------------------------------------------------------
    def lag(self, p, i):
        n, s = self.next[i], self.states[i]
        if s.id in self.b.symbols(n):
            without = self.put(n, {s: 0})
            need(self.holds(self.b.eq(n, without), [self.back]), "the next value depends on the last")
            n = without
        v = self.say(f"state {i}", n, [self.back])
        about = self.about(v)
        kind = "chase" if s.id in self.reach([v]) else "previous value" if "fresh" in about else "delayed state" if "state" in about else "counter" if "turn" in about else "set once"
        return kind, {}

    def reduce(self, p, i):
        b, s, n, op = self.b, self.states[i], self.next[i], p["op"]
        need(op in UNITS or op in ("smin", "smax"), "no such reduction")
        one = unit(op, s.w) if op != "usub_sat" else mask(s.w)
        e = self.put(n, {s: one})
        if op == "usub_sat":  # from the top, what is missing was subtracted
            e = b.sub(b.const(s.w, one), e)
        need(self.holds(b.eq(n, b.apply(op, s.w, [s, e])), [self.back]), f"not a reduction by {op}")
        e = self.say(f"state {i}", e, [self.back])
        kind = {"add": "sum", "xor": "xor", "or": "any" if s.w == 1 else "or", "and": "all" if s.w == 1 else "and", "mul": "product", "umin": "min", "smin": "min", "umax": "max",
                "smax": "max", "uadd_sat": "saturating sum", "usub_sat": "saturating countdown"}[op]
        about, reach = self.about(e), self.reach([e])
        if s.id in reach:
            kind = "cursor" if op == "add" else kind + " through memory"
        elif not about & {"fresh", "state"}:
            kind = "counter" if op == "add" else kind + " of the turn number"
        elif op == "add":
            core = e
            while core.op in ("zext", "sext"):
                core = core.args[0]
            sums = {self.states[j].id for law in self.laws if law["kind"] in ("sum", "count", "dot product", "sum of sums") for j in law["states"]}
            if core.w == 1:
                kind = "count"
            elif core.op == "mul" and all("fresh" in self.about(x) for x in core.args):
                kind = "dot product"
            elif sums & self.b.symbols(e):
                kind = "sum of sums"
        return kind, {"op": op}

    def affine(self, p, *ids):
        """One value with constant, fixed or data-dependent factor, per case if the claim names cases. Or several
        with a constant matrix."""
        b = self.b
        if "matrix" in p:
            rows, w = p["matrix"], self.states[ids[0]].w
            need(len(rows) == len(ids) and all(len(r) == len(ids) for r in rows) and all(self.states[i].w == w for i in ids), "matrix")
            zero = {self.states[i]: 0 for i in ids}
            rest = [self.put(self.next[i], zero) for i in ids]
            for i, row, c in zip(ids, rows, rest):
                total = c
                for j, k in zip(ids, row):
                    total = b.combine(total, 1, self.states[j], k)
                need(self.holds(b.eq(self.next[i], total), [self.back]), "not that matrix")
            for i, c in zip(ids, rest):
                self.say(f"state {i}", c, [self.back])
            return "linear system", {"matrix": [[signed(k & mask(w), w) if w > 1 else k & 1 for k in r] for r in rows]}
        i, = ids
        s, n = self.states[i], self.next[i]
        path, factors, moved = [self.back], [], []
        need(1 <= len(p["cases"]) <= 6 and p["cases"][-1][0] is None, "cases")
        for j, (when, factor) in enumerate(p["cases"]):
            here = list(path)
            if when is not None:
                c = self.formula(when)
                need(c.w == 1, "a condition has one bit")
                c = self.say(f"state {i} case {j}", c, path)
                here.append(c)
                path.append(b.inv(c))
            m = self.given(n, here)
            rest = self.put(m, {s: 0})
            if factor is None:
                a = b.sub(self.put(m, {s: 1}), rest)
            else:
                a = b.const(s.w, factor) if type(factor) is int else self.formula(factor)
            need(a.w == s.w and self.holds(b.eq(m, b.add(b.mul(a, s), rest)), here), "not that factor")
            if a.op != "const":
                a = self.say(f"state {i} factor {j}", a, here)
            zero = rest.op == "const" and not rest.val or self.holds(b.eq(rest, b.const(s.w, 0)), here)
            rest = b.const(s.w, 0) if zero else self.say(f"state {i} added {j}", rest, here)
            factors.append(a)
            moved.append(rest)
        fixed = [a.val if a.op == "const" else None for a in factors]
        still = [a == 1 and r.op == "const" and not r.val for a, r in zip(fixed, moved)]
        again = s.id in self.reach(moved + [f for f in factors if f.op != "const"])
        detail = {"factors": [signed(a.val, s.w) if a.op == "const" and s.w > 1 else self.text(a)[:80] for a in factors]}
        if set(fixed) <= {0, 1} and len(fixed) > 1:
            drivers = {law["kind"] for law in self.laws if law["kind"] in ("min", "max") and {self.states[j].id for j in law["states"]} & self.b.symbols(b.concat(*[
                self.formula(when) for when, _ in p["cases"] if when is not None]))}
            if all(a == 0 or st for a, st in zip(fixed, still)):
                return "cursor" if again else f"arg{drivers.pop()}" if drivers else "latch", detail
            return "cursor" if again else "sum with reset" if 0 in fixed else "sum by cases", detail
        if any(a == 0 for a in fixed) and len(fixed) > 1:
            return "polynomial by cases", detail
        if any(a.op != "const" and self.about(a) & {"fresh", "state"} for a in factors):
            return "product and sum", detail
        return "polynomial" if self.about(b.concat(*moved)) & {"fresh", "state"} else "geometric", detail

    def bitwise(self, p, i):
        b, s, n = self.b, self.states[i], self.next[i]
        c = self.put(n, {s: 0})
        m = b.xor(self.put(n, {s: mask(s.w)}), c)
        need(self.holds(b.eq(n, b.xor(b.and_(s, m), c)), [self.back]), "bits of the state mix")
        m = self.say(f"state {i} keep", m, [self.back])
        self.say(f"state {i} set", c, [self.back])
        return "flag" if s.w == 1 else "bit latch", {}

    def gf2(self, p, *ids):
        b, columns = self.b, p["columns"]
        total = b.concat(*[self.states[i] for i in reversed(ids)])
        need(len(columns) == total.w and all(0 <= c <= mask(total.w) for c in columns), "one column per state bit")
        at, zero = 0, {self.states[i]: 0 for i in ids}
        for i in ids:
            s, n = self.states[i], self.next[i]
            c = self.put(n, zero)
            need(self.holds(b.eq(n, b.xor(linear(b, [x >> at & mask(s.w) for x in columns], total, s.w), c)), [self.back]), "not that matrix over GF(2)")
            at += s.w
            self.say(f"state {i}", c, [self.back])
        return "gf2", {"state_bits": total.w, **lfsr(columns, total.w)}

    def fsm(self, p, *ids):
        b, rows = self.b, [tuple(r) for r in p["set"]]
        need(1 <= len(rows) <= STATES and len(set(rows)) == len(rows), f"1 to {STATES} different states")
        need(all(len(r) == len(ids) and all(0 <= v <= mask(self.states[i].w) for i, v in zip(ids, r)) for r in rows), "one number per carried value")
        among = lambda ts: b.any(b.all(b.eq(t, b.const(t.w, v)) for t, v in zip(ts, r)) for r in rows)  # noqa: E731

        def everywhere(goal, why):
            """goal(number of the state, next values), proved for each state on its own."""
            for k, r in enumerate(rows):
                fix = {self.states[i]: v for i, v in zip(ids, r)}
                hyps, g = [self.put(h, fix) for h in [*self.hyps, self.back]], goal(k, [self.put(self.next[i], fix) for i in ids])
                need(prove(b, hyps, g, self.stats) if self.sure else not falsified(b, hyps, g), f"from {r} {why}")
        everywhere(lambda k, ts: among(ts), "it can leave the set")
        x, to = self.formula(p["input"]) if "input" in p else None, p.get("next")
        if x is not None:  # the whole machine: next[state][input], -1 where the loop never goes on
            need(x.w <= 8 and self.about(x) == {"fresh"}, "the input of the machine")
            need(len(to) == len(rows) and all(len(t) == 1 << x.w and all(type(v) is int and -1 <= v < len(rows) for v in t) for t in to), "one next state per state and input")
            entry = lambda k, j, w: lookup(b, [rows[v][j] if v >= 0 else 0 for v in to[k]], x, w)  # noqa: E731
            everywhere(lambda k, ts: b.all([lookup(b, [int(v >= 0) for v in to[k]], x, 1), *(b.eq(t, entry(k, j, t.w)) for j, t in enumerate(ts))]), "it goes somewhere else")
        if not self.at_entry(among([self.init(i) for i in ids])):
            self.requires.append(f"carried values {list(ids)} start in one of the {len(rows)} states")
        self.hyps = self.hyps + [among([self.states[i] for i in ids])]
        self.done |= set(ids)
        self.closed[ids] = rows
        if x is None or len(rows) == 1:
            for i, v in zip(ids, rows[0]):
                self.say(f"state {i}", self.next[i] if len(rows) > 1 else b.const(self.states[i].w, v), [self.back])
            return "few values" if len(rows) > 1 else "constant", {"states": len(rows)}
        size = self.size([x]) | {"next(state fresh)"}
        self.shapes |= size
        for i in ids:
            self.outputs[f"state {i}"] = {"cost": len(size), "text": f"next[state, {self.text(x)}]", "shape": "next(state fresh)"}
        moves = [{str(rows[v] if len(ids) > 1 else rows[v][0]) if v >= 0 else "leaves": show_set([u == v for u in t]) for v in sorted(set(t))} for t in to]
        return "state machine", {"states": len(rows), "input_bits": x.w, "input_classes": len(set(zip(*to))), "moves": [[list(r), m] for r, m in zip(rows, moves)]}

    def rounds(self, p, *ids):
        b, regs = self.b, [self.states[i] for i in ids]
        w = regs[0].w
        need(len(ids) > 1 and all(r.w == w for r in regs), "registers of one width")
        plain, inputs = [], 0
        for op, d, x in p["steps"]:
            need(0 <= d < len(regs), "no such register")
            if op in ("add", "sub", "xor"):
                need(type(x) is int and 0 <= x < len(regs) and x != d, "a register cannot be combined with itself")
                regs[d] = b.apply(op, w, [regs[d], regs[x]])
                plain.append((op, d, x))
            elif op == "rot":
                need(type(x) is int and 0 < x < w, "rotation")
                regs[d] = b.apply("fshl", w, [regs[d], regs[d], b.const(w, x)])
                plain.append((op, d, x))
            elif op in ("add in", "xor in"):
                t = self.formula(x)
                need(t.w == w, "input width")
                t = self.say(f"input {inputs}", t, [self.back])
                need(not {self.states[i].id for i in ids} & self.reach([t]), "the input depends on the state")
                regs[d] = b.apply(op[:3], w, [regs[d], t])
                inputs += 1
            else:
                raise Refused(f"no such step {op}")
        need(sorted(p["out"]) == list(range(len(regs))), "the result is not a rearrangement of the registers")
        for i, r in zip(ids, p["out"]):
            need(self.holds(b.eq(self.next[i], regs[r]), [self.back]), "the steps give something else")
        need({"rot"} < {op for op, *_ in plain}, "nothing is mixed")
        count = repeats(plain, len(regs))
        return "arx", {"words": len(regs), "bits": w, "steps_per_round": len(plain) // count, "rounds": count, "rotations": sorted(x for op, _, x in plain if op == "rot")[::count],
                       "inputs": inputs}

    def carry(self, p, i):
        """The wide sum total = g + c, or g - c. Its low word is stored, its high word goes to the next turn."""
        b, s = self.b, self.states[i]
        e = self.c["effects"][p["store"]]
        need(e["kind"] == "store", "no store")
        value, guard, w = self.value(e["value"]), self.value(e["guard"]), 8 * e["bytes"]
        total, minus = self.formula(p["total"]), bool(p.get("minus"))
        need(total.w == 2 * w and s.w <= w, "the sum has two words")
        g, c = self.put(total, {s: 0}), b.zext(s, 2 * w)
        need(total is (b.sub if minus else b.add)(g, c) or self.holds(b.eq(total, (b.sub if minus else b.add)(g, c))), "the carry is not added")
        need(largest(b, total if not minus else b.combine(total, 1, c, 2)) <= mask(2 * w) if not minus else largest(b, self._minuend(total)) <= mask(w), "the sum may not fit two words")
        high = b.ext(total, w, w)
        high = b.ext(b.scale(high, -1) if minus else high, 0, s.w)
        need(self.holds(b.eq(value, b.ext(total, 0, w)), [guard]), "the stored value is not the low word")
        need(self.holds(b.eq(self.next[i], high), [self.back]), "the next carry is not the high word")
        g = self.say(f"state {i}", g)
        need({"fresh"} <= self.about(g), "no data enters")
        return "carry chain", {"word_bits": w, "operation": self.text(g) + (" - carry" if minus else " + carry")}

    def _minuend(self, total):
        """What stands with a plus sign in x - y - ... . At most one word, so the difference fits two."""
        b = self.b
        c, atoms = b._parts(total)
        need(not c, "a constant in a difference")
        return b._lin(total.w, 0, {t: k for t, k in atoms.items() if signed(k, total.w) > 0})

    def iterate(self, p, i):
        n = self.next[i]
        need(not self.about(n) & {"fresh"}, "data enters")
        others = {self.states[j].id for j in self.states if j != i} & self.b.symbols(n)
        need(not others, "other carried values enter")
        self.done.add(i)
        n = self.say(f"state {i}", n, [self.back])
        return "free-running", {}

    LAWS = ("lag", "reduce", "affine", "bitwise", "gf2", "fsm", "rounds", "carry", "iterate")

    # -- the whole turn --------------------------------------------------------------------------
    def check(self):
        b = self.b
        for i, most in self.claim.bounds:
            need(i in self.states and 0 <= most <= mask(self.states[i].w), "bound")
            self.hyps = self.hyps + [b.ule(self.states[i], b.const(self.states[i].w, most))]
        for i, most in self.claim.bounds:
            top = b.const(self.states[i].w, most)
            need(self.holds(b.ule(self.next[i], top), [self.back]), f"carried value {i} can exceed its bound")
            if not self.at_entry(b.ule(self.init(i), top)):
                self.requires.append(f"carried value {i} starts at {most} or less")
        covered = set()
        for p in self.claim.states:
            ids = tuple(p["states"])
            need(p["law"] in self.LAWS and ids and len(set(ids)) == len(ids), "no such law")
            need(all(i in self.states for i in ids) and not covered & set(ids), "every carried value has one law")
            try:
                kind, detail = getattr(self, p["law"])(p, *ids)
            except TypeError as e:
                raise Refused(f"malformed law {p['law']}: {e}")
            covered |= set(ids)
            self.done |= set(ids)
            self.laws.append({"law": p["law"], "kind": kind, "states": list(ids), **detail})
        need(covered == set(self.states), f"carried values {sorted(set(self.states) - covered)} have no law")
        if self.is_loop:  # else every law above would hold for no reason
            need(falsified(b, self.hyps, b.inv(self.back)) or not self.sure or satisfiable(b, [*self.hyps, self.back]), "with these carried values the loop never goes on")
        kinds = [law["kind"] for law in self.laws]
        kinds += self._effects() + self._exits()
        self._after()
        return self._summary(kinds)

    def _effects(self):
        kinds, c = [], self.c
        self.nested = False
        for i, (e, r) in enumerate(zip(c["effects"], c["footprint"]["ranges"])):
            kind = e["kind"]
            stayed = [self.b.inv(self.leave[j][0]) for j in self.leave if c["exits"][j]["ord"] < e["ord"]]
            guard = self.given(self.value(e["guard"]), stayed)
            here = [guard, *stayed]
            if kind in schema.CALLS:
                self.nested = True
                continue
            if r["kind"] == "lut":
                continue
            for j, s in enumerate(schema.streams(e, r)):
                if s.range["kind"] not in ("affine", "invariant"):
                    self.say(f"address {i}" + ("b" if j else ""), self.value(s.addr), here)
            if "len" in e:
                self.say(f"length {i}", self.value(e["len"]), here)
            if not schema.writes(e):
                continue
            conditional = guard.op != "const"
            if conditional:
                guard = self.say(f"guard {i}", guard, stayed)
            if kind != "store":
                if kind == "bulk_fill":
                    self.say(f"value {i}", self.value(e["val"]), here)
                kinds.append("block fill" if kind == "bulk_fill" else "block copy")
                continue
            kinds.append(self._store(i, e, r, here, conditional and bool(self.about(guard) & {"fresh", "state"})))
        return kinds

    def _store(self, i, e, r, here, chosen):
        b, value, addr = self.b, self.value(e["value"]), self.value(e["addr"])
        cell = None
        for t in self.origin:  # an earlier load of the same cell in this turn, with no other store in between
            j = self.loads[t][0]
            x = self.c["effects"][j]
            if x["kind"] == "load" and x["ord"] < e["ord"] and x["bytes"] == e["bytes"] and self.value(x["addr"]) is addr and self.c["footprint"]["ranges"][j]["kind"] != "lut":
                if not any(schema.writes(y) and x["ord"] < y["ord"] < e["ord"] for y in self.c["effects"]):
                    cell = self.value(x["value"])
        affine = r["kind"] == "affine"
        if cell is not None and value is not cell:
            for op in ("add", "xor", "or", "and", "umin", "umax", "smin", "smax"):
                rest = self.put(value, {cell: unit(op, cell.w)})
                goal = b.eq(value, b.apply(op, cell.w, [cell, rest]))
                if self.holds(goal, here, GUESS_MS):
                    self.say(f"value {i}", rest, here)
                    return "map" if affine else "sum in memory" if r["kind"] == "invariant" else "update by index"
        value = self.say(f"value {i}", value, here)
        about = self.about(value)
        reach = {self.kinds.get(x) for x in b.symbols(addr)}
        if "state" in reach:
            return "filter" if chosen else "append"
        if "fresh" in reach:
            return "scatter"
        if "state" in about:
            return "running value"
        if chosen:
            return "masked store"
        if "fresh" in about:
            while value.op in ("ext", "concat") and len(value.args) == 1:
                value = value.args[0]
            return "copy" if value.op == "sym" else "map"
        return "fill" if "turn" not in about else "index fill"

    def _exits(self):
        kinds = []
        for i, (t, stayed) in self.leave.items():
            panic = self.c["exits"][i]["target_kind"] == "noreturn_panic"
            t = self.say(f"exit {i}", t, stayed)
            about = self.about(t)
            two = t.op in ("eq0", "xor") and len({self.loads[s][0] for s in self.b.symbols(t) if s in self.loads}) > 1
            if about & {"fresh", "state"}:
                kinds.append("panic on data" if panic else "compare" if two else "search" if "fresh" in about else "stop by state")
        return kinds

    def _after(self):
        """Values the code after the loop reads."""
        known = {t.id for t in (*self.states.values(), *self.next.values(), *self.step.next)} | {s for s in self.origin}
        known |= {self.value(e["value"]).id for e in self.c["effects"] if e["kind"] in ("store", "load")}
        for i, x in enumerate(self.c["exits"]):
            for j, n in enumerate(x.get("values", ())):
                self.say(f"result {i}.{j}", self.value(n), [self.leave[i][0], *self.leave[i][1]])
            for j, n in enumerate(n for nodes in x.get("live_outs", ()) for n in nodes):
                t = self.value(n)
                if t.id not in known and self.about(t) & {"fresh", "state"}:
                    self.say(f"after {i}.{j}", t, [self.leave[i][0], *self.leave[i][1]])

    def _feedback(self):
        """Can a turn load what an earlier turn stored? 'no', 'yes' or 'possible', from the proved strides. In a
        function without loops: can a load see an earlier store?"""
        out, ranges, effects = "no", self.c["footprint"]["ranges"], self.c["effects"]
        for d in self.c["footprint"]["dependences"]:
            for i in d["stores"]:
                for j in d["others"]:
                    if i == j or effects[j]["kind"] == "store" or ranges[j]["kind"] == "lut" or d["relation"] == "no_alias" or not self.is_loop and j < i:
                        continue
                    a, z = ranges[i], ranges[j]
                    if not (effects[i]["kind"] == "store" and effects[j]["kind"] == "load" and a["kind"] == z["kind"] == "affine" and a.get("stride_bytes") and a["stride_bytes"] == z.get("stride_bytes")):
                        out = "possible" if out == "no" else out
                        continue
                    apart = self.b.sub(self.b.add(self.value(z["base"]), self.value(z["start"])), self.b.add(self.value(a["base"]), self.value(a["start"])))
                    if apart.op != "const":
                        out = "possible" if out == "no" else out
                        continue
                    apart, stride = signed(apart.val, 64), a["stride_bytes"]
                    lo, hi = -effects[j]["bytes"] - apart + 1, effects[i]["bytes"] - apart - 1  # turns * stride has to lie here
                    if stride < 0:
                        lo, hi, stride = -hi, -lo, -stride
                    if max(1, -(-lo // stride)) <= hi // stride:
                        out = "yes"
        return out

    ORDER = ("arx", "gf2", "state machine", "carry chain", "polynomial by cases", "polynomial", "product and sum", "linear system", "sum of sums", "dot product", "argmin", "argmax", "min", "max",
             "chase", "cursor", "filter", "few values", "update by index", "scatter", "sum with reset", "sum by cases", "count", "sum", "product", "xor", "or", "and", "any", "all", "saturating sum",
             "saturating countdown", "latch", "flag", "bit latch", "append", "running value", "sum in memory", "compare", "search", "map", "masked store", "copy", "block copy",
             "block fill", "fill", "index fill", "previous value", "delayed state", "geometric", "constant", "free-running")

    def _summary(self, kinds):
        costs = [o["cost"] for o in self.outputs.values()]
        full = not self.nested and all(c <= LIMIT for c in costs) and len(self.shapes) <= TOTAL
        head = next((k for k in self.ORDER if k in kinds), next((k for k in kinds if "through memory" in k or "turn number" in k), None))
        feedback = self._feedback()
        if feedback == "yes" and head in ("map", "copy", "running value"):
            head = "recurrence through memory" if head != "copy" else "copy"
        if not self.is_loop:
            alike = [o["shape"] for name, o in self.outputs.items() if name.startswith(("value", "result")) and o["cost"]]
            head = "unrolled map" if len(alike) >= 4 and len(set(alike)) <= 2 else "formula" if max(costs, default=0) > 1 else "trivial"
            if feedback != "no":
                self.requires.append("each load is described as it finds memory: it may see an earlier store")
        elif head is None:
            head = "counting only"
        if self.is_loop and not self.c["trip"]["trip_bounded"]:
            self.requires.append("the loop ends: the contract has no bound on the number of turns")
        if self.is_loop and feedback != "no":
            self.requires.append("each turn is described as it finds memory: it can load what an earlier turn stored" if feedback == "yes" else
                                 "each turn is described as it finds memory: whether it can load what an earlier turn stored is not decided")
        for o in self.outputs.values():
            del o["shape"]
        return {"tier": "identified" if full else "shape", "property": head, "kinds": sorted(set(kinds)), "laws": self.laws, "outputs": self.outputs, "operations": len(self.shapes),
                "largest_formula": max(costs, default=0), "nested": self.nested, "loads_own_stores": feedback}


def repeats(steps, n):
    """The largest k such that the steps are k times the same steps, up to the order of steps that touch different
    registers: two orders do the same if every register sees the same steps in the same order."""
    def seen(some):
        return [[s for s in some if s[1] == r or s[0] != "rot" and s[2] == r] for r in range(n)]
    all_, marks = seen(steps), []
    count = [0] * n
    for s in steps:  # the position of a step in the sequence of each register it touches
        mine = {s[1]} | ({s[2]} if s[0] != "rot" else set())
        marks.append([(r, count[r]) for r in mine])
        for r in mine:
            count[r] += 1
    for k in range(len(steps), 1, -1):
        if len(steps) % k == 0 and all(len(x) % k == 0 for x in all_):
            first = [s for s, at in zip(steps, marks) if all(j < len(all_[r]) // k for r, j in at)]
            if len(first) == len(steps) // k and [x * k for x in seen(first)] == all_:
                return k
    return 1


def largest(b, t):
    """An upper bound on t as a plain integer, without any wrapping. Larger than the width allows: it may wrap."""
    if t.op == "const":
        return t.val
    if t.op == "zext":
        return largest(b, t.args[0])
    if t.op == "lin":
        return t.val[0] + sum(k * largest(b, x) for k, x in zip(t.val[1], t.args))
    if t.op == "mul":
        return largest(b, t.args[0]) * largest(b, t.args[1])
    return mask(t.w)


def lfsr(columns, w):
    """If the matrix is k steps of a shift register with feedback, its polynomial. Exact: constants only."""
    def power(step, k):
        cols = [1 << j for j in range(w)]
        for _ in range(k):
            cols = [step(c) for c in cols]
        return cols
    for k in (1, 2, 4, 8, 16, 32, 64, 128):
        if k <= w:
            for name, poly, step in (("lsb_first", columns[k - 1], lambda s, p: s >> 1 ^ (p if s & 1 else 0)), ("msb_first", columns[w - k], lambda s, p: s << 1 & mask(w) ^ (p if s >> w - 1 else 0))):
                if poly and columns == power(lambda s, p=poly, step=step: step(s, p), k):
                    return {"polynomial": hex(poly), "bit_order": name, "bits_per_turn": k}
    return {}


# -- the other claims ----------------------------------------------------------------------------

def check_law(contract, claim, sure=True):
    stats = Stats()
    for brief in (False, True):  # shortening every formula takes long, and is only needed if there are too many kinds
        t = Turn(contract, claim, sure, brief)
        try:
            summary = t.check()
        except Refused as e:
            return Proof(False, str(e), stats=t.stats)
        stats.add(t.stats)
        if summary["operations"] <= TOTAL or summary["largest_formula"] > LIMIT:
            break
    return Proof(True, "proved", summary, tuple(t.requires), stats)


def constant_table(contract, i):
    """The effect that node i loads from a table whose contents are known, or None."""
    n = contract["body"]["nodes"][i]
    if n["op"] != "load" or contract["footprint"]["ranges"][n["x"]]["kind"] != "lut":
        return None
    e = contract["effects"][n["x"]]
    return e if contract["globals"][e["global"]]["bytes"] is not None else None


def below(contract, i):
    """The nodes that node i is computed from, none for a constant. None if it comes from outside."""
    n = contract["body"]["nodes"][i]
    if "a" in n:
        return n["a"]
    e = constant_table(contract, i)
    return [e["object_offset"]] if e else [] if n["op"] == "const" else None


def cone(contract, root, leaves):
    """Nodes between the leaves and the root, or None if something else enters. Constants may."""
    out, stack = set(), [root]
    while stack:
        i = stack.pop()
        if i in out or i in leaves or contract["body"]["nodes"][i]["op"] == "const":
            continue
        more = below(contract, i)
        if more is None:
            return None
        out.add(i)
        stack += more
    return out


def check_cover(contract, claim, sure=True):
    b, stats, nodes = builder(), Stats(), contract["body"]["nodes"]
    no = lambda why: Proof(False, why, stats=stats)  # noqa: E731
    leaves = tuple(claim.leaves)
    if claim.op not in isa.SPECS or not all(type(i) is int and 0 <= i < len(nodes) for i in (claim.root, *leaves)) or len(set(leaves)) != len(leaves):
        return no("no such instruction or node")
    inside = cone(contract, claim.root, set(leaves))
    if not inside:
        return no("something else enters the expression")
    region, args = Region(contract, b), [b.sym(f"leaf{j}", nodes[i]["w"]) for j, i in enumerate(leaves)]
    memo = dict(zip(leaves, args))

    def table(x, w):  # as in Region.step
        e = contract["effects"][x]
        return b.lut(bytes.fromhex(contract["globals"][e["global"]]["bytes"]), e["bytes"], region.value(e["object_offset"], memo, frame))
    frame = {"load": table}
    value = region.value(claim.root, memo, frame)
    try:
        spec = isa.SPECS[claim.op](b, value.w, args, **claim.params)
    except (isa.Misfit, TypeError, ValueError, IndexError) as e:
        return no(f"the instruction does not take that: {e}")
    if spec.w != value.w or not (prove(b, [], b.eq(value, spec), stats) if sure else not falsified(b, [], b.eq(value, spec))):
        return no("the instruction computes something else")
    work = [i for i in inside if nodes[i]["op"] not in ("zext", "sext", "trunc", "freeze")]
    kind = "one IR operation" if claim.op in isa.NATIVE else "scalar" if claim.op in isa.SCALAR else "cross-domain"
    wide = any(nodes[i]["w"] >= 128 for i in (*leaves, *inside))  # the source used vector registers itself
    return Proof(True, "proved", {"instruction": claim.op, "kind": kind, "operations": len(work), "table_loads": sum(nodes[i]["op"] == "load" for i in inside), "nodes": sorted(inside), "inputs": len(leaves), "bits": value.w,
                                  "vector_code_already": wide}, (), stats)


def _any_turn(contract):
    """(region, its turn, what holds in every turn, work done)."""
    b, stats, key = builder(), Stats(), ("any turn", json.dumps(contract, sort_keys=True))
    if key not in b.models:
        region = Region(contract, b)
        if contract["kind"] == "loop":
            inv = induct(region, stats, memory=Unknowns(b))
            b.models[key] = region, inv.step, inv.hyps, stats
        else:
            step = region.step([], None, Unknowns(b))
            b.models[key] = region, step, region.entry_hypotheses() + step.facts, stats
    return b.models[key]


def check_dead(contract, claim, sure=True):
    """Uses what the contract states about its start and what induction proves about later turns, nothing else."""
    stats = Stats()
    no = lambda why: Proof(False, why, stats=stats)  # noqa: E731
    region, step, hyps, before = _any_turn(contract)
    b = region.b
    size = {"exit": len(contract["exits"]), "effect": len(contract["effects"]), "node": len(region.nodes)}.get(claim.what, 0)
    if not (type(claim.index) is int and 0 <= claim.index < size and claim.value in (0, 1)):
        return no("no such condition")
    n = {"exit": lambda i: contract["exits"][i]["cond"], "effect": lambda i: contract["effects"][i]["guard"], "node": lambda i: i}[claim.what](claim.index)
    if region.nodes[n]["w"] != 1 or region.nodes[n]["op"] == "const":
        return no("not a condition that could go either way")
    stats.queries, stats.rewritten = before.queries, before.rewritten
    t = region.value(n, step.memo, region.frame)
    goal = t if claim.value else b.inv(t)
    if not (prove(b, hyps, goal, stats, guess=2 * GUESS_MS) if sure else not falsified(b, hyps, goal)):
        return no("the condition can go the other way")
    out = {"condition": claim.what, "index": claim.index, "always": bool(claim.value)}
    if claim.what == "exit":
        out["panic"] = contract["exits"][claim.index]["target_kind"] == "noreturn_panic"
    return Proof(True, "proved", out, (), stats)


CHECKS = {Law: check_law, Cover: check_cover, DeadGuard: check_dead}


def check(contract, claim, sure=True):
    """Proof object for one claim. The contract itself has to be valid and proved, which is up to the gate."""
    try:
        with deep():
            return CHECKS[type(claim)](contract, claim, sure)
    except TimeoutError:  # the caller's clock, not an answer
        raise
    except Exception as e:  # whatever goes wrong here, nothing was proved
        return Proof(False, f"malformed claim: {e!r}")

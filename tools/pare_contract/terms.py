"""Bit-vector terms: hash-consed, rewritten as they are built, and evaluated on plain integers.

Part of the checker. A goal that the rewriter turns into the constant 1 never reaches a solver, so every rule in
here is trusted. Two things keep that honest. `Watched` is a Builder that writes down each step it takes as
an equation (what was asked for = what was built), and `verify.STRICT_SMT` has both solvers prove those equations.
And tools/test_pare_contract.py asks both solvers about every rule in the usual widths.
"""
import functools
import hashlib
import math
import os
import random

LARGE = 3000  # terms, more than anybody would call a formula
SAMPLES = 12  # inputs on which a claim is tried before any solver sees it
BOUNDARY = 8  # and so many in which every symbol is at some edge, see `boundary`
NEST = 40  # rewrites inside each other, before they go on with a stack of their own and not with Python's
PAIRS = 1024  # sums of two values that are written out below the choices they share. Values that are mixed again and again have 2^n of them
THROUGH = frozenset(("ite", "xor", "and", "or", "lin", "concat"))  # `Builder.ext` goes down into these, and others share them


def mask(w):
    return (1 << w) - 1


def signed(v, w):
    return v - (1 << w) if v >> (w - 1) else v


BIT = {op: 1 << i for i, op in enumerate("const sym lin xor ite eq0 zext sext ext concat lut select and or mul ult slt shl lshr ashr udiv urem sdiv srem".split())}


class Term:
    """`has` tells which operators occur in the term, as a sum of BIT[op]."""
    __slots__ = ("op", "w", "args", "val", "id", "has")

    def __init__(self, op, w, args, val, id_):
        self.op, self.w, self.args, self.val, self.id = op, w, args, val, id_
        self.has = BIT[op]
        for a in args:
            self.has |= a.has

    def uses(self, *ops):
        return any(self.has & BIT[op] for op in ops)

    def __repr__(self):
        return f"{self.op}{self.id}:{self.w}" + (f"[{self.val}]" if self.val is not None else "")


def closure(ts):
    """Every term the given ones are made of, themselves included."""
    seen, stack = {}, list(ts)
    while stack:
        t = stack.pop()
        if t.id not in seen:
            seen[t.id] = t
            stack.extend(t.args)
    return seen.values()


def more_than(n, ts):
    """Are the given terms made of more than n terms?"""
    seen, stack = set(), list(ts)
    while stack and len(seen) <= n:
        t = stack.pop()
        if t.id not in seen:
            seen.add(t.id)
            stack.extend(t.args)
    return len(seen) > n


def power_of_two(v):
    return v > 0 and not v & (v - 1)


def shifted(t):
    """Is this one value moved to the left and nothing else?"""
    return t.op == "lin" and len(t.args) == 1 and not t.val[0] and power_of_two(t.val[1][0])


def table_value(data, n, offset):
    return int.from_bytes(data[offset:offset + n], "little") if offset + n <= len(data) else 0


def evaluate(op, w, val, args, vals):
    """Value of a core operator on Python integers. Used for folding and for concrete runs."""
    if op == "lin":
        return (val[0] + sum(c * v for c, v in zip(val[1], vals))) & mask(w)
    if op == "xor":
        r = val
        for v in vals:
            r ^= v
        return r
    if op == "ite":
        return vals[1] if vals[0] else vals[2]
    if op == "eq0":
        return int(vals[0] == 0)
    if op == "zext":
        return vals[0]
    if op == "sext":
        return signed(vals[0], args[0].w) & mask(w)
    if op == "ext":
        return vals[0] >> val & mask(w)
    if op == "concat":
        r = 0
        for a, v in zip(args, vals):
            r = r << a.w | v
        return r
    if op == "lut":
        return table_value(val[1], w // 8, vals[0])
    a, b = vals
    if op == "and":
        return a & b
    if op == "or":
        return a | b
    if op == "mul":
        return a * b & mask(w)
    if op == "ult":
        return int(a < b)
    if op == "slt":
        return int(signed(a, args[0].w) < signed(b, args[1].w))
    if op == "shl":
        return a << b & mask(w) if b < w else 0
    if op == "lshr":
        return a >> b if b < w else 0
    if op == "ashr":
        return signed(a, w) >> min(b, w - 1) & mask(w)
    if op == "udiv":
        return a // b if b else mask(w)
    if op == "urem":
        return a % b if b else a
    if op in ("sdiv", "srem"):
        x, y = signed(a, w), signed(b, w)
        if not y:
            return (mask(w) if x >= 0 else 1) if op == "sdiv" else a
        q = abs(x) // abs(y) * (1 if (x < 0) == (y < 0) else -1)
        return (q if op == "sdiv" else x - q * y) & mask(w)
    raise ValueError(op)


def evaluate_all(op, w, val, args, columns):
    """`evaluate` on many inputs: a list of values for each argument, and one for the result."""
    m = mask(w)
    if len(columns) == 2:
        a, b = columns
        if op == "and":
            return [x & y for x, y in zip(a, b)]
        if op == "or":
            return [x | y for x, y in zip(a, b)]
        if op == "xor":
            return [x ^ y ^ val for x, y in zip(a, b)]
        if op == "ult":
            return [int(x < y) for x, y in zip(a, b)]
        if op == "mul":
            return [x * y & m for x, y in zip(a, b)]
        if op == "lin":
            k, (c, d) = val
            return [k + c * x + d * y & m for x, y in zip(a, b)]
        if op == "concat":
            n = args[1].w
            return [x << n | y for x, y in zip(a, b)]
    elif len(columns) == 1:
        a, = columns
        if op == "eq0":
            return [int(not x) for x in a]
        if op == "zext":
            return list(a)
        if op == "ext":
            return [x >> val & m for x in a]
        if op == "xor":
            return [x ^ val for x in a]
        if op == "lin":
            k, (c,) = val
            return [k + c * x & m for x in a]
    elif op == "ite":
        return [x if c else y for c, x, y in zip(*columns)]
    return [evaluate(op, w, val, args, vals) for vals in zip(*columns)]


@functools.lru_cache(None)
def crc32c_table():
    out = []
    for c in range(256):
        for _ in range(8):
            c = c >> 1 ^ (0x82F63B78 if c & 1 else 0)
        out.append(c.to_bytes(4, "little"))
    return b"".join(out)


def run_terms(ts, sym, select, memo=None):
    """Values of terms on plain integers. No terms are built. `sym(term)` gives the value of a symbol,
    `select(memory name, address)` a byte; `memo` (term id -> value) can be kept between calls."""
    memo = {} if memo is None else memo
    stack = [t for t in ts if t.id not in memo]
    while stack:
        t = stack[-1]
        if t.id in memo:
            stack.pop()
            continue
        op = t.op
        if op == "const":
            memo[t.id] = t.val
        elif op == "sym":
            memo[t.id] = sym(t) & mask(t.w)
        else:
            todo = [a for a in t.args if a.id not in memo]
            if todo:
                stack.extend(todo)
                continue
            vals = [memo[a.id] for a in t.args]
            memo[t.id] = select(t.val, vals[0]) if op == "select" else evaluate(op, t.w, t.val, t.args, vals)
        stack.pop()
    return [memo[t.id] for t in ts]


def boundary(k, w):
    """Number k of the eight edges in w bits: 0, 1, -1, INT_MIN, INT_MAX, 0x55.., 0xAA.., UINT_MAX - 1."""
    ones = (1 << w) - 1
    return (0, 1, ones, 1 << w - 1, ones >> 1, ones // 3 if w % 2 == 0 else ones // 2 // 3 * 2 + 1 if w > 1 else 1, ones // 3 * 2 if w % 2 == 0 else ones // 2 // 3 if w > 1 else 0, ones - 1 & ones)[k]


def first_rows():
    """What a new Builder tries every claim on. The edges come last, so whoever starts at row 0 meets the inputs that look like real ones first."""
    edges = 0 if os.environ.get("EVIS_NO_FAST_FILTER") == "1" else BOUNDARY
    return [{"*": j} for j in range(SAMPLES)] + [{"*": SAMPLES + k, "boundary": k} for k in range(edges)]


class Inputs:
    """Sample inputs, and what terms are worth on each of them. A row says what some symbols are. The others, and memory, follow from
    its number "*" and their names, or for globals, which the program named, the order in which they come up: small numbers, things that look like pointers and the occasional extreme, so that hypotheses about
    lengths and address ranges have a fair chance of being met. Rows can be added at the end at any time."""

    def __init__(self, rows):
        self.globals = {}  # name -> how many came before
        self.rows, self.columns, self.truths = rows, {}, {}  # term id -> its value in each row, and one number with a bit for each row where it is not 0

    def symbol(self, row, t):
        if t.val in row:
            return row[t.val] & mask(t.w)
        k = row.get("boundary")
        if k is not None:
            if k == BOUNDARY - 1 and (t.val == "K" or t.w == 64):  # one row in which addresses and the number of turns look like some
                return 1 if t.val == "K" else 0x10000000
            return boundary(k, t.w)
        name = f"global {self.globals.setdefault(t.val, len(self.globals))}" if t.val.startswith("global:") else t.val
        r = random.Random(f"{row['*']}:{name}")
        if t.w == 1:
            return r.getrandbits(1)
        kind = r.random()
        if t.val == "K" or kind < 0.45:
            return r.choice((0, 1, 2, 3, r.randrange(24))) & mask(t.w)
        if kind < 0.9 and t.w == 64:
            return r.randrange(1, 1 << 30) << 16
        return r.choice((r.getrandbits(t.w), 1 << (t.w - 1), mask(t.w)))

    @staticmethod
    def byte(row, memory, addr):
        r = random.Random(f"{row['*']}:{memory}:{addr}")
        return r.randrange(4) if row["*"] % 3 == 0 else r.getrandbits(8)

    def column(self, t):
        """The values of a term in all rows. Worked out once, and further when there are more rows."""
        n, columns, stack = len(self.rows), self.columns, [t]
        while stack:
            x = stack[-1]
            old = columns.get(x.id, ())
            have = len(old)
            if have == n:
                stack.pop()
                continue
            if x.op == "const":
                new = [x.val] * (n - have)
            elif x.op == "sym":
                new = [self.symbol(row, x) for row in self.rows[have:]]
            else:
                todo = [a for a in x.args if len(columns.get(a.id, ())) < n]
                if todo:
                    stack.extend(todo)
                    continue
                below = [columns[a.id][have:] if have else columns[a.id] for a in x.args]
                new = [self.byte(row, x.val, at) for row, at in zip(self.rows[have:], below[0])] if x.op == "select" else evaluate_all(x.op, x.w, x.val, x.args, below)
            columns[x.id] = [*old, *new] if have else new
            stack.pop()
        return columns[t.id]

    def truth(self, t):
        """The rows in which a term is not 0, as the bits of one number."""
        have, bits = self.truths.get(t.id, (0, 0))
        if have != len(self.rows):
            for j, v in enumerate(self.column(t)[have:], have):
                if v:
                    bits |= 1 << j
            self.truths[t.id] = len(self.rows), bits
        return bits

    def where(self, ts):
        """The rows in which all of these hold, as the bits of one number."""
        bits = (1 << len(self.rows)) - 1
        for t in ts:
            bits &= self.truth(t)
            if not bits:
                break
        return bits


class Builder:
    """Terms are unique per builder, so equality of terms is identity."""

    def __init__(self):
        self.table = {}
        self.count = 0
        self.samples = Inputs(first_rows())  # and later, with `seed`, some that are known to meet the hypotheses
        self.answers = {}  # (hypotheses, goal) -> what verify.prove found out
        self.models = {}  # what laws.Model knows about a contract, whatever is claimed about it
        self.cut = {}  # (term id, first bit, bits) -> those bits of it
        self.same = {}  # (term id, number) -> whether it is that number, see `_is`
        self.nested, self.sums, self.room = 0, 0, 0  # how deep in `ext` or `eq` it is just now, and in `_both`, and how many of PAIRS are left there
        self.wasted = 0  # ms that verify.prove spent on goals that stayed open
        self.free = {}  # term id -> ids of the symbols and arrays below it
        self.big = {}  # term id -> is it made of more than LARGE terms?
        self.kinds = {}  # what laws.Reader.size counts: (operator, kinds of its operands) -> number
        self.session = None  # solvers.Session, from the first question on

    def large(self, t):
        if t.id not in self.big:
            self.big[t.id] = any(self.big.get(a.id) for a in t.args) or more_than(LARGE, [t])
        return self.big[t.id]

    def symbols(self, t):
        stack = [t]
        while stack:
            x = stack[-1]
            if x.id not in self.free:
                todo = [a for a in x.args if a.id not in self.free]
                if todo:
                    stack.extend(todo)
                    continue
                mine = {x.id} if x.op == "sym" else {x.val} if x.op == "select" else set()
                self.free[x.id] = frozenset(mine.union(*(self.free[a.id] for a in x.args)))
            stack.pop()
        return self.free[t.id]

    many = property(lambda self: len(self.samples.rows))

    def column(self, t):
        return self.samples.column(t)

    def truth(self, t):
        return self.samples.truth(t)

    def where(self, ts):
        return self.samples.where(ts)

    def sample(self, j, ts):
        return [self.samples.column(t)[j] for t in ts]

    def seed(self, rows):
        """Rows of symbol name -> value to try from now on, on top of the usual samples."""
        self.samples.rows += [{"*": self.many + i, **row} for i, row in enumerate(rows)]

    def breed(self, ts, want, change):
        """More samples on which all of these hold, up to `want`: those that there are, with a few values changed. `change(row)`
        makes the change. Costs a fraction of a question to a solver."""
        some = self.where(ts)
        bases = [j for j in range(self.many) if some >> j & 1]
        if not bases or len(bases) >= want:
            return
        rows = [change(dict(self.samples.rows[bases[i % len(bases)]])) for i in range(4 * want)]
        good = Inputs(rows).where(ts)
        self.samples.rows += [row for i, row in enumerate(rows) if good >> i & 1][:want - len(bases)]

    def _raw(self, op, w, args=(), val=None):
        key = (op, w, tuple(a.id for a in args), val)
        t = self.table.get(key)
        if t is None:
            t = self.table[key] = Term(op, w, tuple(args), val, self.count)
            self.count += 1
        return t

    def _mk(self, op, w, args, val=None):
        if all(a.op == "const" for a in args):
            return self.const(w, evaluate(op, w, val, args, [a.val for a in args]))
        return self._raw(op, w, args, val)

    @staticmethod
    def _from_below(done, first, below, make):
        """done[ids of first], and before it all that it needs, from the leaves up and each only once. Python's stack stays as it is. An item is a
        tuple of terms and numbers, `below` gives those that an item needs, the first one first, and `make` its result once they are done."""
        key = lambda item: tuple(x.id if isinstance(x, Term) else x for x in item)  # noqa: E731
        stack = [first]
        while stack:
            item = stack[-1]
            if key(item) in done:
                stack.pop()
                continue
            todo = [x for x in below(*item) if key(x) not in done]
            if todo:
                stack += reversed(todo)
                continue
            done[key(item)] = make(*item)
            stack.pop()
        return done[key(first)]

    def _down(self, done, item, below, make):
        """The same for a rewrite that calls itself: as it is written down there, until that gets too deep."""
        if self.nested >= NEST:
            return self._from_below(done, item, below, make)
        self.nested += 1
        try:
            return make(*item)
        finally:
            self.nested -= 1

    def const(self, w, v):
        return self._raw("const", w, (), v & mask(w))

    def sym(self, name, w):
        return self._raw("sym", w, (), name)

    # arithmetic: sums are kept as constant + sum of coefficient * atom, modulo 2^w
    def _parts(self, t):
        if t.op == "const":
            return t.val, {}
        if t.op == "lin":
            return t.val[0], dict(zip(t.args, t.val[1]))
        return 0, {t: 1}

    def _lin(self, w, c, atoms):
        items = sorted(((a, k & mask(w)) for a, k in atoms.items() if k & mask(w)), key=lambda x: x[0].id)
        c &= mask(w)
        if not items:
            return self.const(w, c)
        if len(items) == 1 and items[0][1] == 1 and not c:
            return items[0][0]
        if len(items) > 1 and not c and all(a.op == "zext" and not k & (k - 1) for a, k in items):
            parts = sorted((k.bit_length() - 1, a.args[0]) for a, k in items) if len({k for _, k in items}) == len(items) else []
            ends = [lo + x.w for lo, x in parts]
            if parts and all(e <= lo for e, (lo, _) in zip(ends, parts[1:])) and ends[-1] <= w:  # bytes put side by side
                out, at = [], 0
                for lo, x in parts:
                    out += ([self.const(lo - at, 0)] if lo > at else []) + [x]
                    at = lo + x.w
                return self.zext(self.concat(*reversed(out)), w)
        first = {}
        for x, k in items if len(items) > 1 else ():
            if x.op == "ite" and first.setdefault(x.args[0], (x, k))[0] is not x:  # two choices made by the same condition
                y, m = first[x.args[0]]
                both = self._both(y, m, x, k)
                if both is not None:
                    return self.add(both, self._lin(w, c, {a: n for a, n in items if a is not x and a is not y}))
            q = x.args[0] if x.op == "zext" else x
            if q.op == "udiv" and q.args[1].op == "const" and q.args[1].val and k == -q.args[1].val & mask(w):  # x - c * (x / c)
                if self._lin(w, c, {a: m for a, m in items if a is not x}) is self.zext(q.args[0], w):
                    return self.zext(self._mk("urem", q.w, q.args), w)
            if x.op == "ite":  # a choice between values that differ by constants from the rest of the sum
                leaves, rest = self._leaves(x), {a: -m & mask(w) for a, m in items if a is not x}
                if leaves and all({a: m * k & mask(w) for a, m in self._parts(y)[1].items()} == rest for y in leaves):
                    return self._each(x, lambda y: self.const(w, c + k * self._parts(y)[0]))
        return self._raw("lin", w, [a for a, _ in items], (c, tuple(k for _, k in items)))

    @staticmethod
    def _leaves(t, most=8):
        """What a tree of choices can come to, or None if that is more than a few values."""
        out, stack = [], [t]
        while stack:
            x = stack.pop()
            if x.op == "ite":
                stack += x.args[1:]
            else:
                out.append(x)
            if len(out) + len(stack) > most:
                return None
        return out

    def _both(self, a, ka, b, kb):
        """ka * a + kb * b, with the choices they share made once. Two values that change places again and again come back in the same pairs. None if it
        would take more than PAIRS of them, all those inside each other counted: then the sum stays as it is."""
        done = {}
        shared = lambda x, y: x.op == y.op == "ite" and x.args[0] is y.args[0]  # noqa: E731
        self.room = self.room if self.sums else PAIRS
        seen, stack = {(a.id, b.id)}, [(a, b)]
        while stack:
            x, y = stack.pop()
            for p, q in zip(x.args[1:], y.args[1:]) if shared(x, y) else ():
                if (p.id, q.id) not in seen:
                    seen.add((p.id, q.id))
                    stack.append((p, q))
            if len(seen) > self.room:
                return None
        self.room -= len(seen)

        def make(x, y):
            return self.ite(x.args[0], *(done[p.id, q.id] for p, q in zip(x.args[1:], y.args[1:]))) if shared(x, y) else self.combine(x, ka, y, kb)
        self.sums += 1
        try:
            return self._from_below(done, (a, b), lambda x, y: list(zip(x.args[1:], y.args[1:])) if shared(x, y) else (), make)
        finally:
            self.sums -= 1

    def _each(self, t, f):
        """The same choices between f(value)."""
        return self.ite(t.args[0], self._each(t.args[1], f), self._each(t.args[2], f)) if t.op == "ite" else f(t)

    def _fixed(self, t):
        """Is it a choice between a few numbers?"""
        leaves = self._leaves(t) if t.op == "ite" else None
        return bool(leaves) and all(x.op == "const" for x in leaves)

    def most(self, t, deep=5):
        """A number that t never exceeds."""
        op, a, top = t.op, t.args, mask(t.w)
        if op == "const":
            return t.val
        if not deep:
            return top
        if op == "zext":
            return self.most(a[0], deep - 1)
        if op == "ext":
            return min(top, self.most(a[0], deep - 1) >> t.val)
        if op == "ite":
            return max(self.most(a[1], deep - 1), self.most(a[2], deep - 1))
        if op == "and":
            return min(self.most(a[0], deep - 1), self.most(a[1], deep - 1))
        if op in ("udiv", "urem") and a[1].op == "const" and a[1].val:
            x = self.most(a[0], deep - 1)
            return x // a[1].val if op == "udiv" else min(x, a[1].val - 1)
        if op == "lin" and len(a) <= 8:
            total = t.val[0] + sum(k * self.most(x, deep - 1) for k, x in zip(t.val[1], a))
            return total if total <= top else top
        return top

    def combine(self, a, ka, b, kb):
        c, atoms = self._parts(a)
        atoms = {t: k * ka for t, k in atoms.items()}
        d, more = self._parts(b)
        for t, k in more.items():
            atoms[t] = atoms.get(t, 0) + k * kb
        return self._lin(a.w, c * ka + d * kb, atoms)

    def add(self, a, b):
        return self.combine(a, 1, b, 1)

    def sub(self, a, b):
        return self.combine(a, 1, b, -1)

    def scale(self, a, k):
        return self.combine(a, k, self.const(a.w, 0), 0)

    def mul(self, a, b):
        if b.op == "const":
            return self.scale(a, b.val)
        if a.op == "const":
            return self.scale(b, a.val)
        for x, y in ((a, b), (b, a)):  # a product of sums is a sum of products
            if x.op == "lin" and len(x.args) * (len(y.args) if y.op == "lin" else 1) <= 16:
                r = self.scale(y, x.val[0])
                for t, k in zip(x.args, x.val[1]):
                    r = self.combine(r, 1, self.mul(t, y), k)
                return r
        factors = sorted((t for x in (a, b) for t in (self._factors(x) if x.op == "mul" else (x,))), key=lambda t: t.id)
        r = factors[0]
        for t in factors[1:]:
            r = self._raw("mul", a.w, (r, t))
        return r

    @staticmethod
    def _factors(t):
        out = []
        while t.op == "mul":  # built from the left, see above
            out.append(t.args[1])
            t = t.args[0]
        return [*out, t]

    # bitwise
    def xor(self, *ts):
        w, c, odd = ts[0].w, 0, {}
        for t in ts:
            if t.op == "const":
                c ^= t.val
                continue
            if t.op == "xor":
                c ^= t.val
            for x in t.args if t.op == "xor" else (t,):
                if odd.pop(x, None) is None:
                    odd[x] = True
        args = sorted(odd, key=lambda t: t.id)
        if not args:
            return self.const(w, c)
        if len(args) == 1 and not c:
            return args[0]
        return self._raw("xor", w, args, c)

    def inv(self, a):
        return self.xor(a, self.const(a.w, mask(a.w)))

    def and_(self, a, b):
        if a is b:
            return a
        for x, y in ((a, b), (b, a)):
            if y.op == "const":
                if not y.val:
                    return y
                if y.val == mask(y.w):
                    return x
                lo = (y.val & -y.val).bit_length() - 1
                if not (y.val >> lo) & (y.val >> lo) + 1:  # a run of ones: some bits of x, in their place
                    return self.scale(self.zext(self.ext(x, lo, y.val.bit_length() - lo), y.w), 1 << lo)
        if a.w == 1:
            if self.inv(a) is b:
                return self.const(1, 0)
            for x, y in ((a, b), (b, a)):
                z = self._under(y, x)
                if z is not y:
                    return self.and_(x, z)
        return self._mk("and", a.w, sorted((a, b), key=lambda t: t.id))

    def or_(self, a, b):
        if a is b:
            return a
        for x, y in ((a, b), (b, a)):
            if y.op == "const" and y.val in (0, mask(y.w)):
                return y if y.val else x
        if a.w == 1:
            if self.inv(a) is b:
                return self.const(1, 1)
            for x, y in ((a, b), (b, a)):
                z = self._under(y, self.inv(x))
                if z is not y:
                    return self.or_(x, z)
        return self._mk("or", a.w, sorted((a, b), key=lambda t: t.id))

    def _under(self, t, fact, deep=2):
        """What is left of a condition where another one holds."""
        if t is fact:
            return self.const(1, 1)
        if self.inv(t) is fact:
            return self.const(1, 0)
        if not deep:
            return t
        if t.op == "xor" and len(t.args) == 1:
            x = self._under(t.args[0], fact, deep)
            return t if x is t.args[0] else self.inv(x)
        if t.op in ("and", "or"):
            x, y = (self._under(a, fact, deep - 1) for a in t.args)
            return t if x is t.args[0] and y is t.args[1] else self.and_(x, y) if t.op == "and" else self.or_(x, y)
        return t

    def all(self, ts):
        r = self.const(1, 1)
        for t in ts:
            r = self.and_(r, t)
        return r

    def any(self, ts):
        r = self.const(1, 0)
        for t in ts:
            r = self.or_(r, t)
        return r

    def implies(self, a, b):
        return self.or_(self.inv(a), b)

    # widths
    def ext(self, a, lo, w):
        if lo == 0 and w == a.w:
            return a
        if a.op in THROUGH:
            key = a.id, lo, w
            if key not in self.cut:
                self.cut[key] = self._down(self.cut, (a, lo, w), self._cuts, self._ext)
            return self.cut[key]
        return self._ext(a, lo, w)

    def _cuts(self, a, lo, w):
        """The parts of what `a` is made of that `_ext` is going to ask for, as far as they are in terms that it goes through."""
        if a.op == "concat":
            some, base = [], 0
            for x in reversed(a.args):
                s, e = max(lo, base), min(lo + w, base + x.w)
                some += [(x, s - base, e - s)] if s < e else []
                base += x.w
        elif a.op == "lin" and lo and shifted(a):
            up = a.val[1][0].bit_length() - 1
            low = min(max(up - lo, 0), w)
            some = [(a.args[0], max(lo - up, 0), w - low)] if low < w else []
        elif a.op == "lin" and lo:
            some = []
        else:
            some = [(x, lo, w) for x in (a.args[1:] if a.op == "ite" else a.args)]
        out = []
        for x, at, n in some:
            while x.op in ("ext", "zext", "sext"):
                if x.op == "ext":
                    at += x.val
                elif at >= x.args[0].w or x.op == "sext" and at + n > x.args[0].w:
                    break
                else:
                    n = min(n, x.args[0].w - at)
                x = x.args[0]
            if x.op in THROUGH and n < x.w:
                out.append((x, at, n))
        return out

    def _ext(self, a, lo, w):
        if a.op == "ext":
            return self.ext(a.args[0], a.val + lo, w)
        if a.op == "zext":
            x = a.args[0]
            if lo >= x.w:
                return self.const(w, 0)
            if lo + w <= x.w:
                return self.ext(x, lo, w)
            return self.zext(self.ext(x, lo, x.w - lo), w)
        if a.op == "sext" and lo + w <= a.args[0].w:
            return self.ext(a.args[0], lo, w)
        if a.op == "concat":
            out, base = [], 0
            for x in reversed(a.args):
                s, e = max(lo, base), min(lo + w, base + x.w)
                if s < e:
                    out.append(self.ext(x, s - base, e - s))
                base += x.w
            return self.concat(*reversed(out))
        if a.op == "xor":
            return self.xor(*(self.ext(x, lo, w) for x in a.args), self.const(w, a.val >> lo))
        if a.op in ("and", "or"):
            return (self.and_ if a.op == "and" else self.or_)(*(self.ext(x, lo, w) for x in a.args))
        if a.op == "ite":
            return self.ite(a.args[0], self.ext(a.args[1], lo, w), self.ext(a.args[2], lo, w))
        if a.op == "lin" and lo == 0:
            atoms = {}
            for x, k in zip(a.args, a.val[1]):
                c, more = self._parts(self.scale(self.ext(x, 0, w), k))
                for y, m in more.items():
                    atoms[y] = atoms.get(y, 0) + m
                atoms[None] = atoms.get(None, 0) + c
            c = atoms.pop(None, 0)
            return self._lin(w, a.val[0] + c, atoms)
        if a.op == "lin" and shifted(a):  # the bits of the value that was moved, zeros below
            up = a.val[1][0].bit_length() - 1
            low = min(max(up - lo, 0), w)
            return self.concat(*([self.ext(a.args[0], max(lo - up, 0), w - low)] if low < w else []), *([self.const(low, 0)] if low else []))
        above = (self._above(a, lo, w) or w == 1 and self._carry(a, lo)) if a.op == "lin" else None
        return above or self._mk("ext", w, [a], lo)

    def _above(self, t, lo, w):
        """Bits of a sum, if what is below them adds up to less than one of them: a sum of the higher parts. A factor
        that is several numbers side by side is taken apart if that helps. None if something may carry over."""
        c, atoms, low = t.val[0], list(zip(t.val[1], t.args)), mask(lo)
        for apart in (False, True):
            if apart:
                atoms = [(k << at & mask(t.w), y) for k, x in atoms for at, y in self._side_by_side(x)]
            if (c & low) + sum((k & low) * self.most(x) for k, x in atoms if k & low) <= low:
                r = self.const(w, c >> lo)
                for k, x in atoms:
                    if k >> lo & mask(w):
                        r = self.combine(r, 1, self.ext(x, 0, w), k >> lo)
                return r
        return None

    def _side_by_side(self, x):
        """Numbers with their places that add up to x and do not overlap."""
        w, y, out, at = x.w, x.args[0] if x.op == "zext" else x, [], 0
        if y.op == "concat":
            for part in reversed(y.args):
                out.append((at, self.zext(part, w)))
                at += part.w
        elif y.op == "and" and "const" in (y.args[0].op, y.args[1].op):
            m, z = (y.args[0].val, y.args[1]) if y.args[0].op == "const" else (y.args[1].val, y.args[0])
            while m >> at:
                at += (m >> at & -(m >> at)).bit_length() - 1
                n = (~(m >> at) & (m >> at) + 1).bit_length() - 1  # so many ones follow each other
                out.append((at, self.zext(self.ext(z, at, n), w)))
                at += n
        return out or [(0, x)]

    def _carry(self, t, n):
        """Bit n of the sum or difference of two n-bit values, which says if it wrapped, or None for another sum."""
        m, c = mask(n + 1), t.val[0] & mask(n + 1)
        ks, xs = [k & m for k in t.val[1]], [x.args[0] for x in t.args if x.op == "zext" and x.args[0].w == n]
        if len(xs) != len(ks):
            return None
        if len(xs) == 2 and not c and 1 in ks and set(ks) <= {1, m}:
            x, y = xs if ks[0] == 1 else xs[::-1]
            return self.ult(x, y) if m in ks else self.ult(self.add(x, y), min(x, y, key=lambda t: t.id))
        if ks == [1] and c:
            return self.ult(self.const(n, (1 << n) - c - 1), xs[0]) if c < 1 << n else self.const(1, 1) if c == 1 << n else self.ult(xs[0], self.const(n, -c))
        return None

    def zext(self, a, w):
        if a.w == w:
            return a
        return self.zext(a.args[0], w) if a.op == "zext" else self._mk("zext", w, [a])

    def sext(self, a, w):
        if a.w == w:
            return a
        if a.op == "zext":
            return self.zext(a.args[0], w)
        return self._mk("sext", w, [a])

    def concat(self, *ts):  # most significant first
        out = []
        for t in ts:
            for x in t.args if t.op == "concat" else (t,):
                p = out[-1] if out else None
                if p is not None and p.op == x.op == "ext" and p.args[0] is x.args[0] and x.val + x.w == p.val:
                    out[-1] = self.ext(x.args[0], x.val, x.w + p.w)
                elif p is not None and p.op == x.op == "const":
                    out[-1] = self.const(p.w + x.w, p.val << x.w | x.val)
                else:
                    out.append(x)
        if len(out) == 1:
            return out[0]
        if len(out) == 2 and out[0].op == "const" and not out[0].val:
            return self.zext(out[1], out[0].w + out[1].w)
        return self._mk("concat", sum(t.w for t in out), out)

    # comparisons and choice
    def eq(self, a, b):
        if a.w == 1:
            return self.inv(self.xor(a, b))
        if "xor" in (a.op, b.op) and not any(t.op == "lin" and not shifted(t) for t in (a, b)):  # keep checksum goals linear over GF(2)
            d = self.xor(a, b)
            return self._raw("eq0", 1, [d]) if d.op != "const" else self.const(1, not d.val)
        d = self.sub(a, b)
        if d.op == "const":
            return self.const(1, not d.val)
        if d.op == "zext":
            return self.eq(d.args[0], self.const(d.args[0].w, 0))
        if d.op == "or":
            return self._is(d, 0)
        # x * 2^s == c where x is zero-extended compares the narrow value
        c, atoms = self._parts(d)
        if len(atoms) == 1:
            (x, k), = atoms.items()
            size, n = min(k, -k & mask(d.w)), x.args[0] if x.op == "zext" else None
            if n is not None and power_of_two(size) and n.w + size.bit_length() - 1 <= d.w:
                v = -c * (1 if k == size else -1) & mask(d.w)
                return self.eq(n, self.const(n.w, v // size)) if not v % size and v // size <= mask(n.w) else self.const(1, 0)
            if k in (1, mask(d.w)) and self._opens(x, 1):
                return self._is(x, -c * (1 if k == 1 else -1) & mask(d.w))
        elif atoms:  # an odd factor has an inverse, so it does not matter
            parts = [signed(k, d.w) for k in (c, *atoms.values())]
            factor = math.gcd(*parts)
            factor //= factor & -factor
            if factor > 1:
                d = self._lin(d.w, parts[0] // factor, {x: k // factor for x, k in zip(atoms, parts[1:])})
        neg = self.scale(d, -1)
        pick = d if self._key(d) <= self._key(neg) else neg
        return self._raw("eq0", 1, [pick])

    @staticmethod
    def _opens(x, v):
        """Is x == v a question about the parts of x? For a choice of which one side is a number, which is decided already, and for x | y if v is 0."""
        return x.w > 1 and (x.op == "or" and not v or x.op == "ite" and "const" in (x.args[1].op, x.args[2].op))

    def _is(self, x, v):
        """x == v for such an x. The parts can be shared, and there can be thousands of them."""
        def below(x, v):
            return [(y, v) for y in (x.args if x.op == "or" else x.args[1:]) if self._opens(y, v)]

        def make(x, v):
            n = self.const(x.w, v)
            if x.op == "or":  # nothing is set in x | y if nothing is set in x and nothing in y
                return self.and_(*(self.eq(y, n) for y in x.args))
            return self.ite(x.args[0], self.eq(x.args[1], n), self.eq(x.args[2], n))
        if (x.id, v) not in self.same:
            self.same[x.id, v] = self._down(self.same, (x, v), below, make)
        return self.same[x.id, v]

    @staticmethod
    def _key(t):
        return (t.val if t.op == "lin" else (0, (1,)), t.id)

    def ult(self, a, b):
        if a is b or (b.op == "const" and not b.val):
            return self.const(1, 0)
        if a.op == "const" and not a.val:
            return self.inv(self.eq(b, a))
        if b.op == "const":
            if self.most(a) < b.val:
                return self.const(1, 1)
            if self._fixed(a):
                return self._each(a, lambda x: self.ult(x, b))
        elif a.op == "const":
            if self.most(b) <= a.val:
                return self.const(1, 0)
            if self._fixed(b):
                return self._each(b, lambda x: self.ult(a, x))
        return self._mk("ult", 1, [a, b])

    def ule(self, a, b):
        return self.inv(self.ult(b, a))

    def slt(self, a, b):
        return self.const(1, 0) if a is b else self._mk("slt", 1, [a, b])

    def ite(self, c, a, b):
        if c.op == "const":
            return a if c.val else b
        if a is b:
            return a
        if c.op == "xor" and c.val:
            return self.ite(self.inv(c), b, a)
        if a.w == 1 and "const" in (a.op, b.op):
            if a.op == b.op:
                return c if a.val else self.inv(c)
            if a.op == "const":
                return self.or_(c, b) if a.val else self.and_(self.inv(c), b)
            return self.or_(self.inv(c), a) if b.val else self.and_(c, a)
        for x, y, holds in ((a, b, c), (b, a, self.inv(c))):  # a choice inside a choice
            if x.op == "ite":
                d, p, q = x.args
                e = self._under(d, holds)
                if e.op == "const":
                    x = p if e.val else q
                elif p is y:  # y unless both hold
                    return self.ite(self.and_(holds, self.inv(e)), q, y)
                elif q is y:
                    return self.ite(self.and_(holds, e), p, y)
                elif e is not d:
                    x = self.ite(e, p, q)
                else:
                    continue
                return self.ite(c, x, y) if holds is c else self.ite(c, y, x)
        if c.op in ("ult", "slt") and a.op != "const" and b.op != "const" and a.id > b.id:
            x, y = c.args  # min(x, y) = min(y, x), and the same for max
            if (a is x and b is y) or (a is y and b is x):
                c = self._mk(c.op, 1, [y, x])
                a, b = b, a
        return self._mk("ite", a.w, [c, a, b])

    def lut(self, data, n, offset):
        """n bytes at `offset` of a constant table. Out of range is undefined in the source."""
        return self._mk("lut", 8 * n, [offset], (hashlib.sha256(data).hexdigest()[:16], data))

    def select(self, memory, addr):
        return self._raw("select", 8, [addr], memory)

    def rebuild(self, t, known, memo):
        """t with every sub-term found in `known` (id -> term) replaced, rewritten again."""
        stack, first = [t], min(known, default=self.count)
        while stack:
            x = stack[-1]
            if x.id in memo:
                stack.pop()
                continue
            if x.id < first:  # older than all of them, so none is inside
                memo[x.id] = x
                continue
            if x.id in known or not x.args:
                memo[x.id] = known.get(x.id, x)
                continue
            todo = [y for y in x.args if y.id not in memo]
            if todo:
                stack.extend(todo)
                continue
            a = [memo[y.id] for y in x.args]
            memo[x.id] = x if all(p is q for p, q in zip(a, x.args)) else self._again(x, a)
        return memo[t.id]

    def _again(self, t, a):
        op, w = t.op, t.w
        if op == "lin":
            c, r = t.val[0], self.const(w, t.val[0])
            for x, k in zip(a, t.val[1]):
                r = self.combine(r, 1, x, k)
            return r
        if op == "xor":
            return self.xor(*a, self.const(w, t.val))
        if op == "eq0":
            return self.eq(a[0], self.const(a[0].w, 0))
        if op == "ext":
            return self.ext(a[0], t.val, w)
        if op in ("zext", "sext"):
            return getattr(self, op)(a[0], w)
        if op == "concat":
            return self.concat(*a)
        if op in ("select", "lut"):
            return self._mk(op, w, a, t.val) if op == "lut" else self._raw(op, w, a, t.val)
        if op in ("ult", "slt", "mul", "ite"):
            return getattr(self, op)(*a)
        if op in ("and", "or"):
            return getattr(self, op + "_")(*a)
        return self.apply(op, w, a)

    # -- operators of the contract schema, lowered to the core above --------------------------
    def apply(self, op, w, a, flags=()):
        x = a[0]
        y = a[1] if len(a) > 1 else None
        n = x.w
        if op in ("add", "gep"):
            return self.add(x, y)
        if op == "sub":
            return self.sub(x, y)
        if op == "mul":
            return self.mul(x, y)
        if op in ("udiv", "urem", "sdiv", "srem"):
            if y.op == "const" and op in ("udiv", "urem") and y.val and not y.val & (y.val - 1):
                k = y.val.bit_length() - 1
                return self.apply("lshr", w, [x, self.const(w, k)]) if op == "udiv" else self.and_(x, self.const(w, y.val - 1))
            return self._mk(op, w, [x, y])
        if op in ("shl", "lshr", "ashr"):
            if y.op == "const":
                k = y.val
                if k >= w:  # poison in the source, any value refines it
                    return self.const(w, 0) if op != "ashr" else self.apply("ashr", w, [x, self.const(w, w - 1)])
                if op == "shl":
                    return self.scale(x, 1 << k)
                if not k:
                    return x
                return (self.zext if op == "lshr" else self.sext)(self.ext(x, k, w - k), w)
            return self._mk(op, w, [x, y])
        if op == "and":
            return self.and_(x, y)
        if op == "or":
            # `disjoint` makes any overlap poison, so the sum is as good a value as the or
            return self.add(x, y) if "disjoint" in flags else self.or_(x, y)
        if op == "xor":
            return self.xor(x, y)
        if op == "not":
            return self.inv(x)
        if op == "freeze":
            raise ValueError("freeze depends on whether its operand has a value: see `no_value` and `frozen`")
        if op == "ite":
            return self.ite(x, y, a[2])
        if op == "zext":
            return self.zext(x, w)
        if op == "sext":
            return self.sext(x, w)
        if op == "trunc":
            return self.ext(x, 0, w)
        if op == "eq":
            return self.eq(x, y)
        if op == "ne":
            return self.inv(self.eq(x, y))
        if op in ("ult", "ugt", "ule", "uge", "slt", "sgt", "sle", "sge"):
            less = self.ult if op[0] == "u" else self.slt
            swap = op[1:] in ("gt", "le")
            r = less(y, x) if swap else less(x, y)
            return self.inv(r) if op[1:] in ("le", "ge") else r
        if op in ("umin", "umax", "smin", "smax"):
            c = (self.ult if op[0] == "u" else self.slt)(x, y)
            return self.ite(c, x, y) if op[1:] == "min" else self.ite(c, y, x)
        if op == "abs":
            return self.ite(self.slt(x, self.const(n, 0)), self.scale(x, -1), x)
        if op == "ctpop":
            r = self.const(w, 0)
            for i in range(n):
                r = self.add(r, self.zext(self.ext(x, i, 1), w) if w > 1 else self.ext(x, i, 1))
            return r
        if op in ("ctlz", "cttz"):
            r = self.const(w, n)
            for i in range(n) if op == "ctlz" else reversed(range(n)):
                r = self.ite(self.ext(x, i, 1), self.const(w, n - 1 - i if op == "ctlz" else i), r)
            return r
        if op == "bswap":
            return self.concat(*(self.ext(x, i, 8) for i in range(0, n, 8)))
        if op == "bitreverse":
            return self.concat(*(self.ext(x, i, 1) for i in range(n)))
        if op in ("fshl", "fshr"):
            s = a[2]
            if s.op == "const":
                k = s.val % w
                k = k if op == "fshl" else w - k
                return x if k == 0 else y if k == w else self.concat(self.ext(x, 0, w - k), self.ext(y, w - k, k))
            wide = self.concat(x, y)
            k = self.zext(self.apply("urem", w, [s, self.const(w, w)]) if w & (w - 1) else self.and_(s, self.const(w, w - 1)), 2 * w)
            r = self._mk("shl" if op == "fshl" else "lshr", 2 * w, [wide, k])
            return self.ext(r, w if op == "fshl" else 0, w)
        if op in ("ushl_sat", "sshl_sat"):
            r = self.apply("shl", w, [x, y])
            fits = self.eq(self.apply("lshr" if op[0] == "u" else "ashr", w, [r, y]), x)
            top = self.const(w, 1 << (w - 1))
            full = self.const(w, mask(w)) if op[0] == "u" else self.ite(self.slt(x, self.const(w, 0)), top, self.inv(top))
            return self.ite(fits, r, full)
        if op == "crc32c":  # the x86 instruction: reflected, no inversion before or after
            for lo in range(0, y.w, 8):
                index = self.xor(self.ext(x, 0, 8), self.ext(y, lo, 8))
                x = self.xor(self.lut(crc32c_table(), 4, self.scale(self.zext(index, 64), 4)), self.zext(self.ext(x, 8, 24), 32))
            return x
        if op in ("uadd_ov", "uadd_sat", "usub_ov", "usub_sat"):
            r = self.add(x, y) if op[1:4] == "add" else self.sub(x, y)
            if op[1:4] == "sub":
                ov = self.ult(x, y)
            elif "const" in (x.op, y.op):
                x, y = (y, x) if x.op == "const" else (x, y)
                ov = self.ult(self.const(n, mask(n) - y.val), x)
            else:
                ov = self.ult(r, min(x, y, key=lambda t: t.id))
            return ov if op.endswith("_ov") else self.ite(ov, self.const(n, mask(n) if op[1:4] == "add" else 0), r)
        if op.endswith("_ov") or op.endswith("_sat"):
            sgn, kind = op[0] == "s", op[1:4]
            big = 2 * n if kind == "mul" else n + 1
            wide = self.sext if sgn else self.zext
            p, q = wide(x, big), wide(y, big)
            r = self.add(p, q) if kind == "add" else self.sub(p, q) if kind == "sub" else self.mul(p, q)
            low = self.ext(r, 0, n)
            ov = self.inv(self.eq(r, wide(low, big)))
            if op.endswith("_ov"):
                return ov
            top = self.const(n, 1 << (n - 1))
            return self.ite(ov, self.ite(self.ext(r, big - 1, 1), top, self.inv(top)), low)
        raise ValueError(f"operator {op}")

    def frozen(self, x, gone, name):
        """`freeze x`: x where the source gives it a value, and any value where it does not. `gone` is what `no_value` says about x. The
        name belongs to this freeze in this turn: whoever looks at it sees the same value, and nothing else is known about it."""
        return x if gone is None else self.ite(gone, self.sym(name, x.w), x)

    def no_value(self, op, w, a, below, flags):
        """When may the source leave the result of a node open, because it is poison? One bit, or None for never. `below` has the same answer
        for each operand. This is the opposite of `no_poison`: there it does no harm to leave a flag out, here it does. So whatever
        cannot be said exactly counts as open, and so do the promises that the contract does not write down (abs, ctlz, cttz)."""
        x, y = a[0], a[1] if len(a) > 1 else None
        if op == "freeze":
            return None
        if op == "ite":  # the side that is not taken does not matter
            sides = [None if t is None else self.and_(c, t) for c, t in zip((self.const(1, 1), x, self.inv(x)), below)]
        else:
            sides = below
        out = [t for t in sides if t is not None]
        if op in ("shl", "lshr", "ashr", "ushl_sat", "sshl_sat"):
            out.append(self.ule(self.const(y.w, w), y) if w <= mask(y.w) else self.const(1, 0))
        elif op == "abs":
            out.append(self.eq(x, self.const(w, 1 << w - 1)))
        elif op in ("ctlz", "cttz"):
            out.append(self.eq(x, self.const(x.w, 0)))
        out += [self._broken(op, w, a, f) for f in flags]
        gone = self.any(out)
        return None if gone.op == "const" and not gone.val else gone

    def _broken(self, op, w, a, flag):
        """When does the promise of this flag not hold? Always, as far as anybody knows, if that is not worked out here."""
        x, y = a[0], a[1] if len(a) > 1 else None
        fixed = y is not None and y.op == "const"
        if op in ("add", "sub") and flag in ("nuw", "nsw") or op == "trunc" and flag in ("nuw", "nsw") or (op, flag) in (("or", "disjoint"), ("zext", "nneg"), ("gep", "nuw")) or \
                flag in ("nuw", "nsw") and (op == "mul" and (fixed or x.op == "const") or op == "shl" and fixed and y.val < w):
            return self.inv(self.no_poison(op, w, a, [flag]))
        if flag == "samesign":
            return self.xor(self.ext(x, x.w - 1, 1), self.ext(y, y.w - 1, 1))
        if flag == "exact" and op in ("lshr", "ashr") and fixed and y.val < w:
            return self.inv(self.eq(self.ext(x, 0, y.val), self.const(y.val, 0))) if y.val else self.const(1, 0)
        return self.const(1, 1)

    def _between(self, x, lo, hi):
        """lo <= x <= hi as signed numbers, for bounds that need not fit the width."""
        lo, hi = max(lo, -(1 << x.w - 1)), min(hi, (1 << x.w - 1) - 1)
        return self.ule(self.sub(x, self.const(x.w, lo)), self.const(x.w, hi - lo)) if lo <= hi else self.const(1, 0)

    def no_poison(self, op, w, a, flags):
        """The condition under which the flags on this node do not produce poison."""
        x, y = a[0], a[1] if len(a) > 1 else None
        out = []
        for f in flags:
            if op == "gep":
                s = self.add(x, y)
                if f == "nuw":
                    out.append(self.ule(x, s))
                else:  # inbounds, nusw: unsigned base plus signed offset does not wrap
                    out.append(self.ite(self.slt(y, self.const(w, 0)), self.ult(s, x), self.ule(x, s)))
            elif op in ("add", "sub") and f == "nuw":
                out.append(self.ule(x, self.add(x, y)) if op == "add" else self.ule(y, x))
            elif op in ("add", "sub") and f == "nsw":
                if y.op == "const":
                    c = signed(y.val, w) if op == "add" else -signed(y.val, w)
                    out.append(self._between(x, -(1 << w - 1) - c, (1 << w - 1) - 1 - c))
                else:
                    out.append(self.inv(self.apply("s" + op + "_ov", 1, a)))
            elif op in ("mul", "shl") and f in ("nuw", "nsw") and "const" in (x.op, y.op) and (op == "mul" or y.op == "const" and y.val < w):
                x, y = (y, x) if op == "mul" and x.op == "const" else (x, y)
                k = y.val if op == "mul" else 1 << y.val
                if f == "nuw":
                    out.append(self.ule(x, self.const(w, mask(w) // k)) if k else self.const(1, 1))
                    continue
                k = signed(k, w) if op == "mul" else k
                lo, hi = -(1 << w - 1), (1 << w - 1) - 1
                if k:
                    out.append(self._between(x, -(-lo // k), hi // k) if k > 0 else self._between(x, -(-hi // k), lo // k))
            elif op == "or" and f == "disjoint":
                out.append(self.eq(self.and_(x, y), self.const(w, 0)))
            elif op == "zext" and f == "nneg":
                out.append(self.inv(self.ext(x, x.w - 1, 1)))
            elif op == "trunc" and f in ("nuw", "nsw"):
                out.append(self.eq((self.zext if f == "nuw" else self.sext)(self.ext(x, 0, w), x.w), x))
        return self.all(out)


# -- formulas as they are written out ------------------------------------------------------------
#
# A term is a graph in which a part that is used twice is there once. Written out as nested lists for a claim, it is a tree, and a dozen additions one after the
# other can make a million lists of it. These two are for the methods that write and read such lists. They change no answer.

def spelled_once(spell):
    """For a method spell(self, t, known): in one call from outside, each term is written out once, and whoever needs it again gets the same list."""
    @functools.wraps(spell)
    def run(self, t, known):
        now = self.__dict__.get("_spelling")
        if now is None or now[0] is not known:
            self.__dict__["_spelling"] = known, {}
            try:
                return spell(self, t, known)
            finally:
                self.__dict__["_spelling"] = now
        key = spell, t.id
        if key not in now[1]:
            now[1][key] = spell(self, t, known)
        return now[1][key]
    return run


def read_once(formula):
    """For a method formula(self, x): in one call from outside, each list is read once, however often it is a part of others."""
    @functools.wraps(formula)
    def run(self, x):
        now = self.__dict__.get("_reading")
        if now is None:
            self.__dict__["_reading"] = {}
            try:
                return formula(self, x)
            finally:
                self.__dict__["_reading"] = None
        key = formula, id(x)
        if key not in now:
            now[key] = formula(self, x), x  # as long as x is kept here, no other list can have its id
        return now[key][0]
    return run

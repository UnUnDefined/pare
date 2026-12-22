"""Check LoopContracts with Bitwuzla and Z3. Input is contract JSON only, never LLVM IR text.

Three layers:
  Builder          hash-consed bit-vector terms with light rewriting, and an SMT-LIB printer
  Loop             one symbolic iteration of a contract: ordered memory, exits, next state
  check_self       proves by induction what LLVM's analyses proposed (strides, trip count, ranges)
  equivalent       proves two contracts from the same signature compute the same function

A claim is proved if both solvers answer unsat on the same SMT-LIB text, or if the term rewriter
reduces it to a constant. The second kind never reaches a solver, rests on the rewriter in this
file, and is counted separately (Stats.rewritten).
"""
import hashlib
from dataclasses import dataclass, field

import bitwuzla
import z3

TIMEOUT_MS = 60000
FIRST_MS = 400  # before lemmas and case splits are tried


def mask(w):
    return (1 << w) - 1


def signed(v, w):
    return v - (1 << w) if v >> (w - 1) else v


class Term:
    __slots__ = ("op", "w", "args", "val", "id")

    def __init__(self, op, w, args, val, id_):
        self.op, self.w, self.args, self.val, self.id = op, w, args, val, id_

    def __repr__(self):
        return f"{self.op}{self.id}:{self.w}" + (f"[{self.val}]" if self.val is not None else "")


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


class Builder:
    """Terms are unique per builder, so equality of terms is identity."""

    def __init__(self):
        self.table = {}
        self.count = 0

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
        return self._raw("lin", w, [a for a, _ in items], (c, tuple(k for _, k in items)))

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
        return self._mk("mul", a.w, sorted((a, b), key=lambda t: t.id))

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
                if not y.val & (y.val + 1):  # low mask
                    return self.zext(self.ext(x, 0, y.val.bit_length()), y.w)
        if a.w == 1 and self.inv(a) is b:
            return self.const(1, 0)
        return self._mk("and", a.w, sorted((a, b), key=lambda t: t.id))

    def or_(self, a, b):
        if a is b:
            return a
        for x, y in ((a, b), (b, a)):
            if y.op == "const" and y.val in (0, mask(y.w)):
                return y if y.val else x
        if a.w == 1 and self.inv(a) is b:
            return self.const(1, 1)
        return self._mk("or", a.w, sorted((a, b), key=lambda t: t.id))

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
        return self._mk("ext", w, [a], lo)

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
        if "xor" in (a.op, b.op) and "lin" not in (a.op, b.op):  # keep checksum goals linear over GF(2)
            d = self.xor(a, b)
            return self._raw("eq0", 1, [d]) if d.op != "const" else self.const(1, not d.val)
        d = self.sub(a, b)
        if d.op == "const":
            return self.const(1, not d.val)
        if d.op == "zext":
            return self.eq(d.args[0], self.const(d.args[0].w, 0))
        if d.op == "and" and d.args[0].op == "const" and not d.args[0].val & (d.args[0].val - 1):  # single-bit test
            return self.inv(self.ext(d.args[1], d.args[0].val.bit_length() - 1, 1))
        if d.op == "and" and d.args[1].op == "const" and not d.args[1].val & (d.args[1].val - 1):
            return self.inv(self.ext(d.args[0], d.args[1].val.bit_length() - 1, 1))
        # x == c where x is zero-extended compares the narrow value
        c, atoms = self._parts(d)
        if len(atoms) == 1:
            (x, k), = atoms.items()
            if x.op == "zext" and k in (1, mask(d.w)):
                v = -c * (1 if k == 1 else -1) & mask(d.w)
                n = x.args[0]
                return self.eq(n, self.const(n.w, v)) if v <= mask(n.w) else self.const(1, 0)
        neg = self.scale(d, -1)
        pick = d if self._key(d) <= self._key(neg) else neg
        return self._raw("eq0", 1, [pick])

    @staticmethod
    def _key(t):
        return (t.val if t.op == "lin" else (0, (1,)), t.id)

    def ult(self, a, b):
        if a is b or (b.op == "const" and not b.val):
            return self.const(1, 0)
        if a.op == "const" and not a.val:
            return self.inv(self.eq(b, a))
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
        if a.w == 1 and a.op == "const" and b.op == "const":
            return c if a.val else self.inv(c)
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
        stack = [t]
        while stack:
            x = stack[-1]
            if x.id in memo:
                stack.pop()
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
            return x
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
            if not sgn:
                return self.ite(ov, self.const(n, mask(n) if kind == "add" else 0), low)
            top = self.const(n, 1 << (n - 1))
            return self.ite(ov, self.ite(self.ext(r, big - 1, 1), top, self.inv(top)), low)
        raise ValueError(f"operator {op}")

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
            elif op in ("add", "sub") and f in ("nuw", "nsw"):
                out.append(self.inv(self.apply(("u" if f == "nuw" else "s") + op + "_ov", 1, a)))
            elif op == "mul" and f in ("nuw", "nsw") and "const" in (x.op, y.op):
                out.append(self.inv(self.apply(("u" if f == "nuw" else "s") + "mul_ov", 1, a)))
            elif op == "shl" and f in ("nuw", "nsw") and y.op == "const" and y.val < w:
                back = "lshr" if f == "nuw" else "ashr"
                out.append(self.eq(self.apply(back, w, [self.apply("shl", w, a), y]), x))
            elif op == "or" and f == "disjoint":
                out.append(self.eq(self.and_(x, y), self.const(w, 0)))
            elif op == "zext" and f == "nneg":
                out.append(self.inv(self.ext(x, x.w - 1, 1)))
            elif op == "trunc" and f in ("nuw", "nsw"):
                out.append(self.eq((self.zext if f == "nuw" else self.sext)(self.ext(x, 0, w), x.w), x))
        return self.all(out)


# -- SMT-LIB -------------------------------------------------------------------------------------

def _bv(v, w):
    return f"(_ bv{v & mask(w)} {w})"


def _mux(lines, name, bits, lo, values, w, cache, fresh):
    """Balanced choice among 2^k table entries on the bits of `name`."""
    if bits == 0 or len(set(values)) == 1:
        return _bv(values[0], w)
    key = (bits, tuple(values))
    if key not in cache:
        half = len(values) // 2
        a = _mux(lines, name, bits - 1, lo, values[:half], w, cache, fresh)
        b = _mux(lines, name, bits - 1, lo, values[half:], w, cache, fresh)
        fresh[0] += 1
        cache[key] = f"m{fresh[0]}"
        lines.append(f"(define-fun {cache[key]} () (_ BitVec {w}) (ite (= ((_ extract {bits - 1} {bits - 1}) {name}) #b1) {b} {a}))")
    return cache[key]


def smtlib(assertions, exact_tables):
    """SMT-LIB text asserting every term equals 1. With exact_tables off, a constant table is an
    uninterpreted function keyed by its contents, which only makes unsat harder to reach."""
    order, seen, stack = [], set(), [(t, False) for t in reversed(assertions)]
    while stack:
        t, done = stack.pop()
        if done:
            order.append(t)
        elif t.id not in seen:
            seen.add(t.id)
            stack.append((t, True))
            stack.extend((a, False) for a in reversed(t.args))
    decl, lines, name, fresh, memories, tables = [], [], {}, [0], set(), set()
    for t in order:
        w, a = t.w, [name[x.id] for x in t.args]
        me = name[t.id] = f"t{t.id}"
        if t.op == "const":
            name[t.id] = _bv(t.val, w)
            continue
        if t.op == "sym":
            decl.append(f"(declare-const {me} (_ BitVec {w})) ; {t.val}")
            continue
        if t.op == "lin":
            c, ks = t.val
            pos, negs = [], []
            for x, k in zip(a, ks):
                neg = k >> (w - 1) and w > 1
                k = (-k & mask(w)) if neg else k
                sh = k.bit_length() - 1
                e = x if k == 1 else f"(bvshl {x} {_bv(sh, w)})" if k == 1 << sh else f"(bvmul {_bv(k, w)} {x})"
                (negs if neg else pos).append(e)
            if c or not pos:
                pos.append(_bv(c, w))
            body = pos[0]
            for e in pos[1:]:
                body = f"(bvadd {body} {e})"
            for e in negs:
                body = f"(bvsub {body} {e})"
        elif t.op == "xor":
            body = a[0]
            for x in a[1:]:
                body = f"(bvxor {body} {x})"
            if t.val:
                body = f"(bvnot {body})" if t.val == mask(w) else f"(bvxor {body} {_bv(t.val, w)})"
        elif t.op == "eq0":
            body = f"(ite (= {a[0]} {_bv(0, t.args[0].w)}) #b1 #b0)"
        elif t.op in ("ult", "slt"):
            body = f"(ite (bv{t.op} {a[0]} {a[1]}) #b1 #b0)"
        elif t.op == "ite":
            body = f"(ite (= {a[0]} #b1) {a[1]} {a[2]})"
        elif t.op in ("zext", "sext"):
            body = f"((_ {'zero' if t.op == 'zext' else 'sign'}_extend {w - t.args[0].w}) {a[0]})"
        elif t.op == "ext":
            body = f"((_ extract {t.val + w - 1} {t.val}) {a[0]})"
        elif t.op == "concat":
            body = a[0]
            for x in a[1:]:
                body = f"(concat {body} {x})"
        elif t.op == "select":
            memories.add(t.val)
            body = f"(select {t.val} {a[0]})"
        elif t.op == "lut":
            body = _table(t, a[0], lines, fresh, tables, exact_tables)
        else:
            body = f"(bv{t.op} {a[0]} {a[1]})"
        lines.append(f"(define-fun {me} () (_ BitVec {w}) {body})")
    head = ["(set-logic QF_AUFBV)"]
    head += [f"(declare-const {m} (Array (_ BitVec 64) (_ BitVec 8)))" for m in sorted(memories)]
    head += [f"(declare-fun {n} ((_ BitVec 64)) (_ BitVec {w}))" for n, w in sorted(tables)]
    return "\n".join(head + decl + lines + [f"(assert (= {name[t.id]} #b1))" for t in assertions] + ["(check-sat)"]) + "\n"


def _entries(t):
    """(index term y, values for every y) if the table is indexed by a scaled narrow value."""
    data, n, o = t.val[1], t.w // 8, t.args[0]
    c, atoms = (o.val[0], list(zip(o.args, o.val[1]))) if o.op == "lin" else (0, [(o, 1)])
    if len(atoms) != 1 or atoms[0][0].op != "zext" or atoms[0][0].args[0].w > 12:
        return None
    (x, k), = atoms
    y = x.args[0]
    return y, [table_value(data, n, c + k * i) for i in range(1 << y.w)]


def _linear_table(t):
    """Column constants if the table is affine over GF(2), as every CRC table is. All entries are
    compared, so this is exact."""
    found = _entries(t)
    if found is None:
        return None
    y, values = found
    columns = [values[1 << i] ^ values[0] for i in range(y.w)]
    return columns if all(v == values[0] ^ _xor_of(columns, i) for i, v in enumerate(values)) else None


def _table(t, offset, lines, fresh, tables, exact):
    if not exact:
        name = f"tab_{t.val[0]}_{t.w // 8}"
        tables.add((name, t.w))
        return f"({name} {offset})"
    found = _entries(t)
    if found is None:
        raise Unsupported("table index is not a narrow zero-extended value")
    y, values = found
    columns = _linear_table(t)
    if columns is None:
        return _mux(lines, f"t{y.id}", y.w, 0, values, t.w, {}, fresh)
    body = _bv(values[0], t.w)
    for i, v in enumerate(columns):
        body = f"(bvxor {body} (ite (= ((_ extract {i} {i}) t{y.id}) #b1) {_bv(v, t.w)} {_bv(0, t.w)}))"
    return body


def _xor_of(columns, i):
    r = 0
    for j, c in enumerate(columns):
        if i >> j & 1:
            r ^= c
    return r


class Unsupported(Exception):
    pass


@dataclass
class Stats:
    queries: int = 0  # sent to both solvers
    rewritten: int = 0  # closed by the term rewriter before any solver call
    failed: int = 0
    digests: list = field(default_factory=list)


def _run_bitwuzla(text, limit):
    opts = bitwuzla.Options()
    opts.set(bitwuzla.Option.TIME_LIMIT_PER, limit)
    p = bitwuzla.Parser(bitwuzla.TermManager(), opts)
    p.parse(text.replace("(check-sat)\n", ""), True, False)
    return {bitwuzla.Result.SAT: "sat", bitwuzla.Result.UNSAT: "unsat"}.get(p.bitwuzla().check_sat(), "unknown")


def _run_z3(text, limit):
    """The plain SMT core settles many array queries at once that the bit-blasting tactic cannot."""
    for make, limit in ((z3.SimpleSolver, min(limit, 1500)), (None, limit)):
        ctx = z3.Context()
        s = make(ctx=ctx) if make else z3.SolverFor("QF_AUFBV", ctx=ctx)
        s.set("timeout", limit)
        s.from_string(text)
        r = str(s.check())
        if r != "unknown":
            break
    return r


def refute(text, limit=None):
    """'unsat' only if both solvers say so. A disagreement is an error, not a result."""
    a = _run_bitwuzla(text, limit or TIMEOUT_MS)
    if a != "unsat":
        return a
    b = _run_z3(text, limit or TIMEOUT_MS)
    if b == "sat":
        raise RuntimeError("Bitwuzla says unsat, Z3 says sat")
    return b


def _literals(b, hyps):
    """Hypotheses split at conjunctions, and the map term id -> truth value they fix."""
    out, known, stack = [], {}, list(reversed(hyps))
    while stack:
        h = stack.pop()
        if h.op == "and":
            stack.extend(reversed(h.args))
        elif h.op == "xor" and b.inv(h).op == "or":  # neither side holds
            stack.extend(b.inv(x) for x in reversed(b.inv(h).args))
        elif h.op == "const" and h.val:
            continue
        elif h.id not in known:
            out.append(h)
            known[h.id] = b.const(1, 1)
            known[b.inv(h).id] = b.const(1, 0)
        elif not known[h.id].val:  # h and not h
            return [b.const(1, 0)], known
    return out, known


def _split_on(ts):
    """The condition of the largest `ite` in the terms: the best candidate for a case split."""
    best = None
    for t in _closure(ts):
        if t.op == "ite" and t.w > 1 and t.args[0].op in ("ult", "slt", "eq0", "and", "or", "xor"):
            if best is None or t.id > best.id:
                best = t
    return best.args[0] if best is not None else None


def _ask(b, hyps, goal, stats, limit):
    """'unsat' if both solvers refute hyps and not goal."""
    asserts = hyps + ([b.inv(goal)] if goal.op != "const" else [])
    if not asserts:
        return "sat"
    has_table = any(t.op == "lut" for t in _closure(asserts))
    r = "unknown"
    for exact in (False, True) if has_table else (False,):
        try:
            text = smtlib(asserts, exact)
        except Unsupported:
            return "unknown"
        r = refute(text, limit)
        if r == "unsat":
            stats.queries += 1
            stats.digests.append(hashlib.sha256(text.encode()).hexdigest())
            return r
    return r


def _drop_base(b, hyps, goal, stats):
    """p + x < p + y is x < y when neither sum wraps. Rewrites every comparison for which the
    hypotheses prove that, so that pointer arithmetic turns into arithmetic on lengths."""
    found, clear, facts = {}, {}, []
    for t in list(_closure(hyps + [goal])):
        if t.op != "ult":
            continue
        x, y = (b._parts(a)[1] for a in t.args)
        for p in x:
            if p.op == "sym" and p.w == 64 and x[p] == 1 == y.get(p) and p not in t.args:
                for e in t.args:
                    if (e.id, p.id) not in clear:
                        clear[e.id, p.id] = _ask(b, hyps, b.inv(b.ult(e, p)), stats, FIRST_MS) == "unsat"
                if all(clear[e.id, p.id] for e in t.args):
                    found[t.id] = b.ult(*(b.sub(e, p) for e in t.args))
                    facts += [b.inv(b.ult(e, p)) for e in t.args]
                    break
    memo = {}
    return ([b.rebuild(h, found, memo) for h in hyps] + facts, b.rebuild(goal, found, memo)) if found else None


def _by_slices(b, goal, stats):
    """goal: x = 0, where x is built from xor, shifts, constant masks and linear tables. Such an x is
    affine over GF(2), so it vanishes everywhere if it does for every input that is zero outside
    one byte. Each of those cases goes to the solvers. Other operators are generalised to inputs."""
    if goal.op != "eq0" or "xor" not in {t.op for t in _closure([goal])}:
        return False
    inputs, memo = {}, {}

    def linear(t):  # t with every non-linear sub-term replaced by a fresh input
        if t.id in memo:
            return memo[t.id]
        a = t.args
        ok = t.op in ("const", "xor", "ext", "zext", "sext", "concat")
        ok |= t.op == "and" and any(x.op == "const" for x in a)
        ok |= t.op == "ite" and b.xor(a[1], a[2]).op == "const"
        ok |= t.op == "lin" and len(a) == 1 and not t.val[0] and not t.val[1][0] & (t.val[1][0] - 1)
        if t.op == "lut" and _linear_table(t) is not None:  # only the narrow index matters
            y = _entries(t)[0]
            memo[t.id] = b._again(t, [b.rebuild(a[0], {y.id: linear(y)}, {})])
        elif not ok:
            memo[t.id] = inputs[t.id] = b.sym(f"input{t.id}", t.w)
        else:
            memo[t.id] = b._again(t, [linear(x) for x in a]) if a else t
        return memo[t.id]

    x = linear(goal.args[0])
    if len(inputs) > 16 or "eq0" in {t.op for t in _closure([x])}:
        return False
    for t in inputs.values():
        for lo in range(0, t.w, 8):
            n = min(8, t.w - lo)
            only = {y.id: b.const(y.w, 0) for y in inputs.values()}
            only[t.id] = b.scale(b.zext(b.sym(f"slice{n}", n), t.w), 1 << lo)
            case = b.rebuild(x, only, {})
            if not (case.op == "const" and not case.val) and _ask(b, [], b.eq(case, b.const(x.w, 0)), stats, TIMEOUT_MS) != "unsat":
                return False
    return True


def _shifted(b, hyps, goal, stats):
    """X + d < Y + d from the hypothesis X < Y, if Y + d does not wrap. Also for >= ."""
    less = goal.op == "ult"
    t = goal if less else b.inv(goal)
    if t.op != "ult":
        return False
    for h in hyps:
        u = h if less else b.inv(h)
        if u.op == "ult" and u.args[0].w == t.args[0].w:
            d = b.sub(t.args[0], u.args[0])
            if b.sub(t.args[1], u.args[1]) is d and _ask(b, hyps, b.inv(b.ult(t.args[1 if less else 0], d)), stats, FIRST_MS) == "unsat":
                return True
    return False


def _by_length(b, hyps, goal, stats, splits):
    """x < y and p + y does not wrap, so p + x < p + y. Also for the negated comparison."""
    t = goal if goal.op == "ult" else b.inv(goal)
    if t.op != "ult":
        return False
    x, y = (b._parts(a)[1] for a in t.args)
    for p in x:
        if p.op == "sym" and p.w == 64 and x[p] == 1 == y.get(p) and p not in t.args:
            larger = t.args[1] if t is goal else t.args[0]
            short = b.ult(*(b.sub(e, p) for e in t.args))
            if (_ask(b, hyps, b.inv(b.ult(larger, p)), stats, FIRST_MS) == "unsat" and
                    prove(b, hyps, short if t is goal else b.inv(short), stats, splits)):
                return True
    return False


def _free_products(b, hyps, goal):
    """Forget what a widened product is and keep only its largest value. Enough for carry chains,
    and it takes multiplication out of the query. Proving more general statements is sound."""
    known, facts = {}, []
    for t in _closure(hyps + [goal]):
        if t.op == "mul" and all(a.op == "zext" for a in t.args):
            top = mask(t.args[0].args[0].w) * mask(t.args[1].args[0].w)
            if top <= mask(t.w):
                known[t.id] = b.sym(f"product{t.id}", t.w)
                facts.append(b.ule(known[t.id], b.const(t.w, top)))
    memo = {}
    return ([b.rebuild(h, known, memo) for h in hyps] + facts, b.rebuild(goal, known, memo)) if known else None


def _generalized(b, hyps, goal):
    """The same statement with every loop-invariant shift, mask, product, quotient or narrow sum
    replaced by a new symbol, the same one everywhere. If it holds for all values of the symbol, it
    holds for the term. This strips the bit arithmetic that produced a length or distance."""
    hard = ("shl", "lshr", "ashr", "mul", "udiv", "urem", "sdiv", "srem", "and", "or", "xor")
    varies, known = set(), {}
    for t in sorted(_closure(hyps + [goal]), key=lambda t: t.id):
        if t.op == "sym" and t.val == "K" or any(a.id in varies for a in t.args):
            varies.add(t.id)
        elif t.w > 1 and (t.op in hard or t.op == "lin" and t.w < 64):
            known[t.id] = b.sym(f"some{t.id}", t.w)
    if not known:
        return None
    memo = {}
    return [b.rebuild(h, known, memo) for h in hyps], b.rebuild(goal, known, memo)


def _untangle(b, hyps, goal):
    """Replace 64-bit unknowns x by z - y or z + y (z fresh) as long as that shortens the sums.
    Each step is a bijection on the unknowns, so the query keeps its answer. Pointer bounds such
    as p + i + 1 < p + n become comparisons of single variables."""
    sums = {}
    for t in _closure(hyps + [goal]):
        for a in t.args if t.op != "lin" else ():
            if a.w == 64 and a.op in ("lin", "sym"):
                sums[a.id] = {x: k if k < 1 << 63 else k - (1 << 64) for x, k in b._parts(a)[1].items()}
    sums = list(sums.values())
    syms = sorted({x for s in sums for x in s if x.op == "sym"}, key=lambda t: t.id)
    steps = []
    for _ in range(6):
        best = None
        for x in syms:
            for y in syms:
                for sign in (1, -1) if x is not y else ():
                    gain = 0
                    for s in sums:
                        if x in s:
                            k = s.get(y, 0) - sign * s[x]
                            gain += (y in s) - (k != 0)
                    if gain > 0 and (best is None or gain > best[0]):
                        best = gain, x, y, sign
        if best is None:
            break
        _, x, y, sign = best
        steps.append({x.id: b.combine(x, 1, y, -sign)})  # the fresh z reuses the name of x
        for s in sums:
            if x in s:
                k = s.get(y, 0) - sign * s[x]
                s.pop(y, None)
                if k:
                    s[y] = k
    if not steps:
        return None
    out = hyps + [goal]
    for fix in steps:
        memo = {}
        out = [b.rebuild(t, fix, memo) for t in out]
    return out[:-1], out[-1]


def prove(b, hyps, goal, stats, splits=6):
    """hyps |- goal. Hypotheses are first used as rewriting facts. If the solvers do not answer in a
    short first round: change variables, split on `ite` conditions, cancel pointer bases, and only
    then spend the full time limit. Every step is itself a rewrite or two solver answers."""
    hyps, known = _literals(b, hyps)
    goal = b.rebuild(goal, known, {})
    if goal.op == "const" and goal.val:
        stats.rewritten += 1
        return True
    if any(h.op == "const" for h in hyps):  # a false hypothesis
        return True
    if goal.op == "and" and splits:
        return all(prove(b, hyps, g, stats, splits) for g in goal.args)
    neg = b.inv(goal)
    if splits and goal.w == 1 and (goal.op == "or" or neg.op == "and"):  # assume one side, show the other
        x, y = goal.args if goal.op == "or" else (b.inv(t) for t in neg.args)
        if y.op == "eq0":
            x, y = y, x
        return prove(b, hyps + [b.inv(x)], y, stats, splits)
    if _shifted(b, hyps, goal, stats):
        return True
    r = _ask(b, hyps, goal, stats, FIRST_MS)
    if r == "unknown" and splits:
        if _by_slices(b, goal, stats):
            return True
        general = _generalized(b, hyps, goal)
        if general and prove(b, *general, stats, min(splits - 1, 3)):
            return True
        free = _free_products(b, hyps, goal)
        if free and prove(b, *free, stats, splits - 1):
            return True
        flat = _untangle(b, hyps, goal)
        if flat and _ask(b, *flat, stats, FIRST_MS) == "unsat":
            return True
        cond = _split_on([goal]) or _split_on(hyps)
        if cond is not None:
            for value in (cond, b.inv(cond)):
                fix, memo = _literals(b, [value])[1], {}
                if not prove(b, [b.rebuild(h, fix, memo) for h in hyps] + [value], b.rebuild(goal, fix, memo), stats, splits - 1):
                    return False
            return True
        if _by_length(b, hyps, goal, stats, splits - 1):
            return True
        lighter = _drop_base(b, hyps, goal, stats) or (flat and _drop_base(b, *flat, stats))
        if lighter:
            return prove(b, *lighter, stats, splits - 1)
    if r == "unknown":
        r = _ask(b, hyps, goal, stats, TIMEOUT_MS)
    stats.failed += r != "unsat"
    return r == "unsat"


def satisfiable(b, hyps):
    """Guards against a vacuous proof: the hypotheses must have a model."""
    hyps = [h for h in hyps if h.op != "const" or not h.val]
    return not hyps or _run_bitwuzla(smtlib(hyps, False), TIMEOUT_MS) == "sat"


def _closure(ts):
    seen, stack = {}, list(ts)
    while stack:
        t = stack.pop()
        if t.id not in seen:
            seen[t.id] = t
            stack.extend(t.args)
    return seen.values()


# -- memory --------------------------------------------------------------------------------------

class Memory:
    """A flat byte array plus an ordered log of guarded writes. No aliasing assumption is made:
    whether two accesses overlap is decided by their addresses."""

    def __init__(self, b, name, log=()):
        self.b, self.name, self.log = b, name, tuple(log)

    def write(self, guard, addr, value):
        if guard.op == "const" and not guard.val:
            return self
        return Memory(self.b, self.name, self.log + ((guard, addr, value),))

    def byte(self, addr):
        b = self.b
        cases = []
        value = None
        for guard, at, v in reversed(self.log):
            n = v.w // 8
            d = b.sub(addr, at)
            if d.op == "const":
                if d.val >= n:
                    continue
                got, hit = b.ext(v, 8 * d.val, 8), guard
            else:
                hit = b.and_(guard, b.ult(d, b.const(64, n)))
                shift = b.scale(b.ext(d, 0, 64), 8)
                got = v if n == 1 else b.ext(b._mk("lshr", 8 * n, [v, b.zext(shift, 8 * n) if n >= 8 else b.ext(shift, 0, 8 * n)]), 0, 8)
            if hit.op == "const" and hit.val:
                value = got
                break
            cases.append((hit, got))
        if value is None:
            value = b.select(self.name, addr)
        for hit, got in reversed(cases):
            value = b.ite(hit, got, value)
        return value

    def read(self, guard, addr, n):
        return self.b.concat(*(self.byte(self.b.add(addr, self.b.const(64, i))) for i in reversed(range(n))))


# -- contracts -----------------------------------------------------------------------------------

@dataclass
class Step:
    memo: dict
    memory: Memory
    reads: list  # (guard, address, bytes, effect index), tables excluded
    writes: list  # (guard, address, value, effect index)
    exits: list  # condition per exit
    back: Term
    next: list
    facts: list


class Loop:
    def __init__(self, contract, b, tag="", args=None):
        self.c, self.b, self.tag = contract, b, tag
        self.nodes = contract["body"]["nodes"]
        self.phis = contract["body"].get("phis", [])
        self.args = args if args is not None else {}
        self.places = {}  # concrete runs only: addresses of globals and stack slots
        self.outer = {}  # concrete runs only: values loaded outside the loop
        self.base = {}  # values that do not change during the loop

    def _leaf(self, i, n, frame):
        b, op, w, x = self.b, n["op"], n["w"], n.get("x")
        if op == "const":
            return b.const(w, int(n["v"]))
        if op == "arg":
            if x not in self.args:
                self.args[x] = b.sym(f"arg{x}", w)
            return self.args[x]
        if op == "global":
            name = self.c["globals"][x]["name"]
            return b.const(w, self.places[name]) if name in self.places else b.sym("global:" + name, w)
        if op == "undef":
            return b.sym(f"undef{w}", w)
        if op == "opaque":
            return b.const(w, self.places[x]) if x in self.places else b.sym(f"{self.tag}opaque{x}", w)
        if op == "oload":
            return self.outer[x] if x in self.outer else b.sym(f"{self.tag}oload{x}", w)
        if op == "livein":
            d = self.c["live_ins"][x]["def"]
            return self.value(d, {}) if d is not None else b.sym(f"{self.tag}livein{x}", w)
        if frame is None or op not in frame:
            raise KeyError(f"{op} outside an iteration")
        return frame[op](x, w)

    def value(self, i, memo, frame=None):
        """Value of node i. Children always precede parents in the table, so index order works."""
        todo, stack = set(), [i]
        while stack:
            j = stack.pop()
            if j not in todo and j not in memo and j not in self.base:
                todo.add(j)
                stack.extend(self.nodes[j].get("a", ()))
        for j in sorted(todo):
            n = self.nodes[j]
            if "a" in n:
                a = [memo[k] if k in memo else self.base[k] for k in n["a"]]
                memo[j] = self.b.apply(n["op"], n["w"], a, n.get("f", ()))
            else:
                v = self._leaf(j, n, frame)
                if n["op"] in ("phi", "load", "iter", "exit", "loopout"):
                    memo[j] = v
                else:
                    self.base[j] = v
        return memo[i] if i in memo else self.base[i]

    def flags_hold(self, i, memo, frame):
        n = self.nodes[i]
        a = [self.value(k, memo, frame) for k in n["a"]]
        return self.b.no_poison(n["op"], n["w"], a, n.get("f", ()))

    def step(self, phis, k, memory):
        """One iteration from phi values `phis` at iteration number `k`."""
        c, b = self.c, self.b
        memo, loads = {}, {}
        frame = {"phi": lambda x, w: phis[x], "iter": lambda x, w: k, "load": lambda x, w: loads[x]}
        reads, writes, exits = [], [], [None] * len(c["exits"])
        events = [(e["ord"], 0, i) for i, e in enumerate(c["effects"])] + [(x["ord"], 1, i) for i, x in enumerate(c["exits"])]
        for _, is_exit, i in sorted(events):
            if is_exit:
                exits[i] = self.value(c["exits"][i]["cond"], memo, frame)
                continue
            e = c["effects"][i]
            guard = self.value(e["guard"], memo, frame)
            if c["footprint"]["ranges"][i]["kind"] == "lut":
                g = c["globals"][e["global"]]
                off = self.value(e["object_offset"], memo, frame)
                loads[i] = (b.lut(bytes.fromhex(g["bytes"]), e["bytes"], off) if g["bytes"] is not None
                            else b.sym(f"{self.tag}table{e['global']}_{off.id}", 8 * e["bytes"]))
                continue
            addr = self.value(e["addr"], memo, frame)
            if e["kind"] == "load":
                loads[i] = memory.read(guard, addr, e["bytes"])
                reads.append((guard, addr, e["bytes"], i))
            else:
                v = self.value(e["value"], memo, frame)
                memory = memory.write(guard, addr, v)
                writes.append((guard, addr, v, i))
        facts = [b.implies(self.value(g, memo, frame), self.flags_hold(n, memo, frame)) for n, g in c["body"]["no_poison_facts"]]
        facts += [b.implies(self.value(g, memo, frame), self.value(n, memo, frame)) for n, g in c["body"]["assumes"]]
        # Where a constant table sits in memory never matters: its loads are not memory reads here.
        facts = [f for f in facts if not any(t.op == "sym" and t.val.startswith("global:") for t in _closure([f]))]
        self.frame = frame
        return Step(memo, memory, reads, writes, exits, self.value(c["body"]["backedge"], memo, frame),
                    [self.value(p["next"], memo, frame) for p in self.phis], facts)

    def entry_hypotheses(self):
        b, out = self.b, [self.value(i, {}) for i in self.c["body"]["entry_conditions"]]
        fn = self.c.get("function", {})
        if fn.get("complete") and fn["enter"] is not None:
            out.append(self.value(fn["enter"], {}))
        for i, a in enumerate(fn.get("args", ())):
            if i in self.args:
                out += self._argument_facts(a, self.args[i])
        for i, v in enumerate(self.c["live_ins"]):
            if "range" in v:
                out.append(self._in_range(self.value(v["node"], {}), v["range"]))
        return [h for h in out if not (h.op == "const" and h.val)]

    def _argument_facts(self, a, t):
        """What the caller guarantees: a violation would already be undefined behaviour."""
        out = [self._in_range(t, a["range"])] if "range" in a else []
        return out + ([self.b.inv(self.b.eq(t, self.b.const(t.w, 0)))] if a["nonnull"] else [])

    def _in_range(self, t, r):
        lo, hi = (self.b.const(t.w, int(x)) for x in r)
        return self.b.ult(self.b.sub(t, lo), self.b.sub(hi, lo))

    def claims(self, k):
        """phi index -> start + k * step, for every phi LLVM (or the plugin) calls affine."""
        b, out = self.b, {}
        for i, p in enumerate(self.phis):
            if p["affine"]:
                start, step = self.value(p["affine"]["start"], {}), self.value(p["affine"]["step"], {})
                kk = b.ext(k, 0, start.w) if start.w <= 64 else b.zext(k, start.w)
                out[i] = b.add(start, b.mul(step, kk))
        return out

    def counts(self):
        out = {}
        for i, x in enumerate(self.c["trip"]["counted_exits"]):
            t = self.value(x["count"], {})
            if t.w <= 64:
                out[i] = self.b.zext(t, 64)
        return out

    def symbols(self, prefix="s"):
        return [self.b.sym(f"{self.tag}{prefix}{i}", self.nodes[p["node"]]["w"]) for i, p in enumerate(self.phis)]


@dataclass
class Invariant:
    affine: set
    counted: set
    phis: list
    hyps: list
    step: Step
    k: Term


def induct(loop, stats, k=None, memory=None):
    """Largest set of LLVM's affine and trip-count claims that is inductive (Houdini style).

    Claims: phi_i = start_i + K*step_i, and K <= count_e for every counted exit e."""
    b = loop.b
    k = k if k is not None else b.sym("K", 64)
    memory = memory or Memory(b, "M")
    zero, one = b.const(64, 0), b.const(64, 1)
    entry = loop.entry_hypotheses()
    at0 = loop.claims(zero)
    affine = {i for i in at0 if prove(b, entry, b.eq(at0[i], loop.value(loop.phis[i]["init"], {})), stats)}
    counts = loop.counts()
    counted = set(counts)
    while True:
        now, then = loop.claims(k), loop.claims(b.add(k, one))
        phis = [now[i] if i in affine else s for i, s in enumerate(loop.symbols())]
        step = loop.step(phis, k, memory)
        hyps = entry + [b.ule(k, counts[i]) for i in sorted(counted)] + step.facts
        bad_a = {i for i in affine if not prove(b, hyps + [step.back], b.eq(step.next[i], then[i]), stats)}
        bad_c = {i for i in counted if not prove(b, hyps + [step.back], b.and_(b.ult(k, counts[i]), b.ule(b.add(k, one), counts[i])), stats)}
        if not bad_a and not bad_c:
            return Invariant(affine, counted, phis, hyps, step, k)
        affine -= bad_a
        counted -= bad_c


@dataclass
class SelfCheck:
    ok: bool
    problems: list
    stats: Stats


def check_self(contract):
    """Prove what the contract says about itself: strides, trip counts and footprints."""
    b, stats, problems = Builder(), Stats(), []
    loop = Loop(contract, b)
    inv = induct(loop, stats)
    if not satisfiable(b, inv.hyps):
        problems.append("hypotheses are contradictory")
    problems += [f"phi {i}: affine claim not inductive" for i, p in enumerate(loop.phis) if p["affine"] and i not in inv.affine]
    counts = loop.counts()
    memo, k = inv.step.memo, inv.k
    for i, x in enumerate(contract["trip"]["counted_exits"]):
        if i not in inv.counted:
            problems.append(f"exit block {x['block']}: count not inductive")
            continue
        edges = [j for j, e in enumerate(contract["exits"]) if e["from_block"] == x["block"]]
        leaves = b.any(inv.step.exits[j] for j in edges)
        early = b.any(inv.step.exits[j] for j, e in enumerate(contract["exits"]) if j not in edges)
        at = b.eq(k, counts[i])
        if not x["exact"]:
            if not prove(b, inv.hyps + [at], b.inv(inv.step.back), stats):
                problems.append(f"exit block {x['block']}: loop may continue past its bound")
            continue
        if not prove(b, inv.hyps + [at], b.or_(leaves, early), stats):
            problems.append(f"exit block {x['block']}: loop may continue past its count")
        if not prove(b, inv.hyps + [b.ult(k, counts[i])], b.inv(leaves), stats):
            problems.append(f"exit block {x['block']}: may exit before its count")
    for i, (e, r) in enumerate(zip(contract["effects"], contract["footprint"]["ranges"])):
        guard = loop.value(e["guard"], memo, loop.frame)
        addr = loop.value(e["addr"], memo, loop.frame)
        hyps = inv.hyps + [guard]
        if r["kind"] in ("affine", "invariant"):
            base, start, stride = (loop.value(r[x], {}) for x in ("base", "start", "stride"))
            goal = b.eq(addr, b.add(b.add(base, start), b.mul(stride, k)))
        elif r["kind"] == "bounded_range":
            d = b.sub(addr, loop.value(r["base"], {}))
            goal = b.and_(b.ule(b.const(64, r["offset_lo"]), d), b.ule(d, b.const(64, r["offset_hi"] - e["bytes"])))
        elif r["kind"] == "lut":
            off = loop.value(e["object_offset"], memo, loop.frame)
            goal = b.ule(off, b.const(64, r["offset_hi"] - e["bytes"]))
        else:
            continue  # bounded_object: outside the object is undefined behaviour in the source
        if not prove(b, hyps, goal, stats):
            problems.append(f"effect {i}: {r['kind']} footprint not proved")
    return SelfCheck(not problems, problems, stats)


# -- equivalence of two functions ----------------------------------------------------------------

@dataclass
class Verdict:
    equivalent: bool
    reason: str
    stats: Stats
    relation: list = field(default_factory=list)


def _outcome(loop, step, entered):
    """(returns?, return values) of the whole function, given how this iteration ends."""
    b, fn = loop.b, loop.c["function"]
    memo = {}
    frame = {"exit": lambda x, w: step.exits[x] if entered else b.const(1, 0),
             "loopout": lambda x, w: loop.value(x, step.memo, loop.frame)} if entered else \
            {"exit": lambda x, w: b.const(1, 0), "loopout": lambda x, w: b.sym(f"undef{w}", w)}
    ends = [(loop.value(e["guard"], memo, frame), e) for e in fn["ends"]]
    rets = [(g, [loop.value(v, memo, frame) for v in e["values"]]) for g, e in ends if e["kind"] == "return"]
    values = list(rets[-1][1]) if rets else []
    for g, vs in reversed(rets[:-1]):
        values = [b.ite(g, x, y) for x, y in zip(vs, values)]
    return b.any(g for g, _ in rets), values


def _touched(b, accesses, x):
    return b.any(b.and_(a[0], b.ult(b.sub(x, a[1]), b.const(64, a[2]))) for a in accesses)


def _small(b, t):
    """Invariant tried for every loop-carried value: it is 0 or 1 (carries, borrows, flags)."""
    return b.ule(t, b.const(t.w, 1))


def _candidates(b, x, y):
    """Relations tried between two loop-carried values. Each is kept only if it is inductive."""
    if x.w == y.w:
        yield "equal", b.eq(x, y)
        yield "complement", b.eq(x, b.inv(y))
        if x.w > 1:
            yield "same truth", b.eq(b.eq(x, b.const(x.w, 0)), b.eq(y, b.const(y.w, 0)))
        if x.w % 8 == 0 and x.w > 8:
            yield "byte-swapped", b.eq(x, b.apply("bswap", x.w, [y]))
        if x.w > 1:
            yield "bit-reversed", b.eq(x, b.apply("bitreverse", x.w, [y]))
    elif x.w < y.w:
        yield "zero-extended", b.eq(b.zext(x, y.w), y)
        yield "low part", b.eq(x, b.ext(y, 0, x.w))
        yield "same truth", b.eq(b.eq(x, b.const(x.w, 0)), b.eq(y, b.const(y.w, 0)))
    else:
        for name, t in _candidates(b, y, x):
            yield name, t


def _leaves_untouched(b, loop, phis, k, memory, hyps, outcome, stats):
    """From this state the loop exits at once, touches no memory and gives `outcome`."""
    s = loop.step(phis, k, memory)
    hyps = hyps + s.facts
    idle = b.all(b.inv(a[0]) for a in s.reads + s.writes)
    return prove(b, hyps, b.and_(b.inv(s.back), idle), stats) and _same_outcome(b, hyps, _outcome(loop, s, True), outcome, stats)


def equivalent(ca, cb):
    """Do two complete one-loop functions agree for every argument, memory and length?

    Lock-step induction. Hypothesis: same memory, both loops at iteration K, their carried values
    related. Shown for one iteration: same exit decision, same return values, same final memory,
    same bytes read, relation kept. A loop that tests at the top may leave one iteration later than
    one that tests at the bottom; that extra partial iteration must touch no memory."""
    b, stats = Builder(), Stats()
    no = lambda why: Verdict(False, why, stats)  # noqa: E731
    for c in (ca, cb):
        fn = c.get("function", {})
        if not c["contract_complete"] or c["kind"] != "loop" or not fn.get("complete"):
            return no("contract or function summary incomplete")
        if any(e["kind"] != "call" or not e["noreturn"] for e in fn["effects"]):
            return no("effects outside the loop")
    sig = [[(a["w"], a["ptr"]) for a in c["function"]["args"]] for c in (ca, cb)]
    if sig[0] != sig[1]:
        return no("signatures differ")
    args = {i: b.sym(f"arg{i}", w) for i, (w, _) in enumerate(sig[0]) if w}
    loops = A, B = Loop(ca, b, "A.", args), Loop(cb, b, "B.", args)
    k, memory, zero = b.sym("K", 64), Memory(b, "M"), b.const(64, 0)

    # before the loop
    ranges = [f for x in loops for i, a in enumerate(x.c["function"]["args"]) if i in args for f in x._argument_facts(a, args[i])]
    enter = [x.value(x.c["function"]["enter"], {}) for x in loops]
    skipped = [_outcome(x, None, False) for x in loops]
    if not _same_outcome(b, ranges + [b.inv(e) for e in enter], *skipped, stats):
        return no("results differ when neither loop is entered")
    for x, mine, other, result in ((A, *enter, skipped[1]), (B, *enter[::-1], skipped[0])):
        case = ranges + [mine, b.inv(other)]
        if prove(b, ranges, b.implies(mine, other), stats):
            continue
        first = [x.value(p["init"], {}) for p in x.phis]
        if not _leaves_untouched(b, x, first, zero, memory, case + x.entry_hypotheses(), result, stats):
            return no("one loop does work when the other is not entered")

    ia, ib = induct(A, stats, k, memory), induct(B, stats, k, memory)
    init = A.entry_hypotheses() + B.entry_hypotheses()
    rel, small = [], []
    for x, inv in ((A, ia), (B, ib)):
        for i, p in enumerate(x.phis):
            if i not in inv.affine and prove(b, init, _small(b, x.value(p["init"], {})), stats):
                small.append((x, i))
    for i, p in enumerate(A.phis):
        for j, q in enumerate(B.phis):
            if not (i in ia.affine and j in ib.affine):
                names = [name for name, at0 in _candidates(b, A.value(p["init"], {}), B.value(q["init"], {})) if prove(b, init, at0, stats)]
                rel += [(i, j, name) for name in names]
    while True:  # Houdini: assume all, drop what one iteration does not preserve
        pa, pb = list(ia.phis), list(ib.phis)
        for i, j, name in rel:  # equalities are substituted, not asserted
            if name not in ("equal", "zero-extended"):
                continue
            if j not in ib.affine and pb[j].op == "sym" and pa[i].w <= pb[j].w:
                pb[j] = b.zext(pa[i], pb[j].w)
            elif i not in ia.affine and pa[i].op == "sym" and pb[j].w <= pa[i].w:
                pa[i] = b.zext(pb[j], pa[i].w)
        ia.phis, ib.phis = pa, pb
        ia.step, ib.step = A.step(pa, k, memory), B.step(pb, k, memory)
        now = {(i, j, name): t for i, j in {r[:2] for r in rel} for name, t in _candidates(b, pa[i], pb[j])}
        then = {(i, j, name): t for i, j in {r[:2] for r in rel} for name, t in _candidates(b, ia.step.next[i], ib.step.next[j])}
        hyps = (init + [b.ule(k, c) for x, inv in ((A, ia), (B, ib)) for i, c in sorted(x.counts().items()) if i in inv.counted]
                + ia.step.facts + ib.step.facts + [now[r] for r in rel] + [_small(b, (pa if x is A else pb)[i]) for x, i in small])
        both = hyps + [ia.step.back, ib.step.back]
        same = {r[:2] for r in rel if r[2] == "equal" and prove(b, both, then[r], stats)}
        keep = [r for r in rel if (r[2] == "equal" if r[:2] in same else r[2] != "equal" and prove(b, both, then[r], stats))]
        fine = [(x, i) for x, i in small if prove(b, both, _small(b, (ia if x is A else ib).step.next[i]), stats)]
        if len(keep) == len(rel) and len(fine) == len(small):
            break
        rel, small = keep, fine
        ia.phis, ib.phis = [[t if i in inv.affine else y for i, (t, y) in enumerate(zip(inv.phis, x.symbols()))] for x, inv in ((A, ia), (B, ib))]
    if not satisfiable(b, hyps):
        return no("hypotheses are contradictory")

    # one iteration
    backs = ia.step.back, ib.step.back
    ends = [_outcome(x, i.step, True) for x, i in ((A, ia), (B, ib))]
    if not _same_outcome(b, hyps + [b.inv(t) for t in backs], *ends, stats):
        return no("results differ at loop exit")
    for x, inv, mine, other, result in ((A, ia, *backs, ends[1]), (B, ib, *backs[::-1], ends[0])):
        if prove(b, hyps, b.implies(mine, other), stats):
            continue
        k1 = b.add(k, b.const(64, 1))
        then = x.claims(k1)
        state = [then[i] if i in inv.affine else t for i, t in enumerate(inv.step.next)]
        if not _leaves_untouched(b, x, state, k1, inv.step.memory, hyps + [mine, b.inv(other)], result, stats):
            return no("loops leave in different iterations")
    x = b.sym("x", 64)
    la, lb = ia.step.memory.log, ib.step.memory.log
    if not (len(la) == len(lb) and all(p[1].w == q[1].w and p[2].w == q[2].w and prove(b, hyps, b.eq(p[0], q[0]), stats) and
                                       prove(b, hyps + [p[0]], b.and_(b.eq(p[1], q[1]), b.eq(p[2], q[2])), stats) for p, q in zip(la, lb))):
        if not prove(b, hyps, b.eq(ia.step.memory.byte(x), ib.step.memory.byte(x)), stats):
            return no("memory differs after an iteration")
    if not prove(b, hyps, b.eq(_touched(b, ia.step.reads, x), _touched(b, ib.step.reads, x)), stats):
        return no("loops read different bytes")
    return Verdict(True, "proved", stats, rel)


def _same_outcome(b, hyps, a, c, stats):
    (ra, va), (rc, vc) = a, c
    if len(va) != len(vc) or any(x.w != y.w for x, y in zip(va, vc)):
        return False
    return prove(b, hyps, b.eq(ra, rc), stats) and all(prove(b, hyps + [ra], b.eq(x, y), stats) for x, y in zip(va, vc))


# -- concrete execution --------------------------------------------------------------------------

class ConcreteMemory:
    def __init__(self, b, data):
        self.b, self.data = b, data

    def read(self, guard, addr, n):
        if not guard.val:  # a load that is not executed must not touch memory
            return self.b.const(8 * n, 0)
        return self.b.const(8 * n, int.from_bytes(bytes(self.data[addr.val + i] for i in range(n)), "little"))

    def write(self, guard, addr, value):
        if guard.val:
            for i in range(value.w // 8):
                self.data[addr.val + i] = value.val >> 8 * i & 255
        return self


def run_concrete(contract, args, data, places=None, limit=100000):
    """Execute the contract itself on integers. `data` maps address -> byte and is updated; a byte
    that is missing raises KeyError, so an over-read cannot go unnoticed. `places` gives addresses
    to globals (by name) and stack slots (by opaque number).
    Returns the list of returned integers, or None if the function panics."""
    fn = contract["function"]

    def fresh():
        b = Builder()
        loop = Loop(contract, b, "", {i: b.const(a["w"], args[i]) for i, a in enumerate(fn["args"])})
        loop.places = places or {}
        return b, loop

    def result(outcome):
        returns, values = outcome
        return [v.val if v.op == "const" else None for v in values] if returns.val else None

    b, loop = fresh()
    if contract["kind"] == "acyclic_function":
        memory = ConcreteMemory(b, data)
        for i, e in enumerate(fn["effects"]):
            if e["kind"] == "call":
                raise Unsupported("call")
            guard, addr = loop.value(e["guard"], {}), loop.value(e["addr"], {})
            if e["kind"] == "load":
                loop.outer[i] = memory.read(guard, addr, e["bytes"])
            else:
                memory.write(guard, addr, loop.value(e["value"], {}))
        return result(_outcome(loop, None, False))
    if any(e["kind"] != "call" or not e["noreturn"] for e in fn["effects"]):
        raise Unsupported("effects outside the loop")
    if not loop.value(fn["enter"], {}).val:
        return result(_outcome(loop, None, False))
    # An undefined start value is never read in a valid contract; a pattern makes a mistake visible.
    init = [loop.value(p["init"], {}) for p in loop.phis]
    phis = [t.val if t.op == "const" else int("a5" * 32, 16) & mask(t.w) for t in init]
    for k in range(limit):
        b, loop = fresh()
        s = loop.step([b.const(loop.nodes[p["node"]]["w"], v) for p, v in zip(loop.phis, phis)], b.const(64, k), ConcreteMemory(b, data))
        if not s.back.val:
            return result(_outcome(loop, s, True))
        if any(t.op != "const" for t in s.next):
            raise Unsupported("a carried value is not determined by the inputs")
        phis = [t.val for t in s.next]
    raise RuntimeError("iteration limit")

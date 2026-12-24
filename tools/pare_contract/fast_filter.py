"""Tries a claim on a few concrete inputs before a solver sees it. It can only say no.

  boundary    in terms.py: eight rows of samples in which every symbol is one of 0, 1, -1, INT_MIN, INT_MAX, 0x55.., 0xAA.., UINT_MAX - 1
  OnVectors   the third reader of a question of float_laws.py, next to OnBitwuzla and OnZ3: the same statements on 24 rows of numbers. IEEE-754 with
              integers of any size, rounding to nearest, ties to even
  refuted     is there a row in which all statements of a question are true? Then no solver can ever say `unsat`

Why a no from here is right. A row says what each input is, and which NaN each operation gives that gives one (the quiet one without a payload, which is one
of those that LLVM may choose). Everything else is computed as SMT-LIB says it. So a row in which all statements hold is a model of the exact question,
and with it of those with unknown functions, which allow more. What is not known here has the value None, and so has all that depends on it. A row
in which a statement is None is no model. That goes for: the remainder of frem, the zero that minnum and maxnum choose, what they do with a signaling NaN,
whether fmuladd rounds once or twice (unless both give the same), a float that does not fit its integer, undef, a freeze of something that may be
poison, and every operation that this file does not know.

There is no yes. Whatever is not refuted goes to both solvers as before. EVIS_NO_FAST_FILTER=1 turns all of it off.
"""
import math
import os
import random

from . import schema
from .solvers import CLOCK
from .terms import BOUNDARY, boundary

FORMAT = {16: (5, 11), 32: (8, 24), 64: (11, 53)}  # bits of the exponent, precision
ROWS = 24
ROW_MS = 0.0004  # what one value costs on solvers.CLOCK
STATS = {"asked": 0, "refuted": 0}


def enabled():
    return os.environ.get("EVIS_NO_FAST_FILTER") != "1"


# -- IEEE-754 on patterns of bits -------------------------------------------------------------------------------

def layout(w):
    """(bits of the fraction, pattern of infinity, the quiet NaN without a payload, sign bit)"""
    e, p = FORMAT[w]
    inf = (1 << e) - 1 << p - 1
    return p - 1, inf, inf | 1 << p - 2, 1 << w - 1


LAYOUT = {w: layout(w) for w in FORMAT}


def is_nan(x, w):
    f, inf, _, top = LAYOUT[w]
    return x & top - 1 > inf


def is_signaling(x, w):
    f, inf, _, top = LAYOUT[w]
    return x & top - 1 > inf and not x >> f - 1 & 1


def opened(x, w):
    """(is it negative, m, e) with |x| = m * 2^e, for a finite x."""
    f, _, _, top = LAYOUT[w]
    e, m = x >> f & (1 << FORMAT[w][0]) - 1, x & (1 << f) - 1
    bias = (1 << FORMAT[w][0] - 1) - 1
    return bool(x & top), m | 1 << f if e else m, max(e, 1) - bias - f


def rounded(w, minus, m, e, more=False):
    """The pattern of the number next to (-1)^minus * m * 2^e, the even one of two. `more`: the exact value is a bit larger than m, less than its last place."""
    f, inf, _, top = LAYOUT[w]
    bias, sign = (1 << FORMAT[w][0] - 1) - 1, top if minus else 0
    if not m:
        return sign  # nobody calls it with `more` and nothing in m
    lowest = 1 - bias - f
    drop = max(m.bit_length() - (f + 1), lowest - e)  # so many bits do not fit
    if drop > 0:
        rest, half = m & (1 << drop) - 1, 1 << drop - 1
        m >>= drop
        e += drop
        if rest > half or rest == half and (more or m & 1):
            m += 1
        if m >> f + 1:
            m >>= 1
            e += 1
    elif drop < 0:  # every number has only one pattern
        m <<= -drop
        e += drop
    if m >> f == 0:  # subnormal: e is the lowest there is
        return sign | m
    exponent = e + bias + f
    return sign | (inf if exponent >= (1 << FORMAT[w][0]) - 1 else exponent << f | m & (1 << f) - 1)


def added(w, x, y, minus=False):
    f, inf, nan, top = LAYOUT[w]
    if minus and not is_nan(y, w):
        y ^= top
    if is_nan(x, w) or is_nan(y, w):
        return nan
    a, b = x & top - 1, y & top - 1
    if a == inf or b == inf:
        return nan if a == b == inf and x != y else x if a == inf else y
    (s, m, e), (t, n, g) = opened(x, w), opened(y, w)
    return summed(w, s, m, e, t, n, g)


def summed(w, s, m, e, t, n, g):
    """(-1)^s m 2^e + (-1)^t n 2^g"""
    low = min(e, g)
    r = (-m if s else m) * (1 << e - low) + (-n if t else n) * (1 << g - low)
    if r == 0:  # x - x is +0, and -0 + -0 is -0
        return LAYOUT[w][3] if m == n == 0 and s and t else 0
    return rounded(w, r < 0, abs(r), low)


def multiplied(w, x, y):
    f, inf, nan, top = LAYOUT[w]
    if is_nan(x, w) or is_nan(y, w):
        return nan
    sign, a, b = (x ^ y) & top, x & top - 1, y & top - 1
    if a == inf or b == inf:
        return nan if a == 0 or b == 0 else sign | inf
    (_, m, e), (_, n, g) = opened(x, w), opened(y, w)
    return rounded(w, bool(sign), m * n, e + g)


def divided(w, x, y):
    f, inf, nan, top = LAYOUT[w]
    if is_nan(x, w) or is_nan(y, w):
        return nan
    sign, a, b = (x ^ y) & top, x & top - 1, y & top - 1
    if a == inf or b == 0:
        return nan if a == b or a == 0 else sign | inf  # inf / inf and 0 / 0
    if b == inf or a == 0:
        return sign
    (_, m, e), (_, n, g) = opened(x, w), opened(y, w)
    up = max(0, f + 3 + n.bit_length() - m.bit_length())
    q, r = divmod(m << up, n)
    return rounded(w, bool(sign), q << 1 | (r != 0), e - g - up - 1)


def root(w, x):
    f, inf, nan, top = LAYOUT[w]
    if is_nan(x, w):
        return nan
    if x & top - 1 == 0 or x == inf:
        return x
    if x & top:
        return nan
    _, m, e = opened(x, w)
    up = 2 * (f + 3)
    up += e - up & 1
    r = math.isqrt(m << up)
    return rounded(w, False, r << 1 | (r * r != m << up), (e - up) // 2 - 1)


def fused(w, x, y, z):
    f, inf, nan, top = LAYOUT[w]
    if any(is_nan(v, w) for v in (x, y, z)):
        return nan
    sign, a, b, c = (x ^ y) & top, x & top - 1, y & top - 1, z & top - 1
    if a == inf or b == inf:
        return nan if a == 0 or b == 0 or c == inf and z & top != sign else sign | inf
    if c == inf:
        return z
    (_, m, e), (_, n, g), (t, k, h) = opened(x, w), opened(y, w), opened(z, w)
    return summed(w, bool(sign), m * n, e + g, t, k, h)


def whole_number(op, w, x):
    """ffloor, fceil, ftrunc, fround (ties away from zero) and froundeven."""
    f, inf, nan, top = LAYOUT[w]
    if is_nan(x, w):
        return nan
    if x & top - 1 == inf or x & top - 1 == 0:
        return x
    s, m, e = opened(x, w)
    if e >= 0:
        return x
    n, rest, one = m >> -e, m & (1 << -e) - 1, 1 << -e
    up = {"ffloor": s and rest, "fceil": not s and rest, "ftrunc": False, "fround": 2 * rest >= one, "froundeven": 2 * rest > one or 2 * rest == one and n & 1}[op]
    return rounded(w, s, n + bool(up), 0)


def converted(got, w, x):
    """fpext and fptrunc."""
    _, inf, _, top = LAYOUT[got]
    if is_nan(x, got):
        return LAYOUT[w][2]
    if x & top - 1 == inf:
        return LAYOUT[w][1] | (LAYOUT[w][3] if x & top else 0)
    return rounded(w, *opened(x, got))


def to_integer(op, got, w, x):
    """None if it does not fit, unless `op` says what comes out then."""
    signed, saturates = "tosi" in op, op.endswith("_sat")
    _, inf, _, top = LAYOUT[got]
    lowest, highest = (-(1 << w - 1), (1 << w - 1) - 1) if signed else (0, (1 << w) - 1)
    if is_nan(x, got):
        return 0 if saturates else None
    if x & top - 1 == inf:
        return (lowest if x & top else highest) & (1 << w) - 1 if saturates else None
    s, m, e = opened(x, got)
    n = m << e if e >= 0 else m >> -e
    n = -n if s else n
    if not lowest <= n <= highest:
        if not saturates:
            return None
        n = lowest if n < lowest else highest
    return n & (1 << w) - 1


def from_integer(op, got, w, x):
    s = op == "sitofp" and x >> got - 1
    return rounded(w, bool(s), (1 << got) - x if s else x, 0)


def less(w, x, y):
    """x < y, for two that are no NaN."""
    top = LAYOUT[w][3]
    p, q = (-(v & top - 1) if v & top else v for v in (x, y))
    return p < q


def same(w, x, y):
    """x == y as numbers: the two zeros are equal."""
    return x == y or (x | y) & LAYOUT[w][3] - 1 == 0


def compared(pred, w, x, y):
    unordered = is_nan(x, w) or is_nan(y, w)
    if pred in ("ord", "uno"):
        return unordered == (pred == "uno")
    if unordered:
        return pred[0] == "u"
    p, q = less(w, x, y), same(w, x, y)
    return {"eq": q, "ne": not q, "lt": p, "le": p or q, "gt": not (p or q), "ge": not p}[pred[1:]]


def chosen(op, w, x, y):
    """The six kinds of minimum and maximum."""
    small, nan = op.startswith("min"), LAYOUT[w][2]
    p, q = is_nan(x, w), is_nan(y, w)
    if p or q:
        if op in ("minimum", "maximum"):
            return nan
        if op in ("minnum", "maxnum") and (is_signaling(x, w) or is_signaling(y, w)):
            return None  # the number or a NaN
        return nan if p and q else y if p else x
    if same(w, x, y):
        if x == y:
            return x
        if op in ("minnum", "maxnum"):
            return None  # either zero
        return LAYOUT[w][3] if small else 0
    return x if less(w, x, y) == small else y


def computed(op, w, got, a):
    """The result of an operation on patterns, or None if there is more than one it may give. A NaN comes out as the quiet one."""
    if op in ("fadd", "fsub"):
        return added(w, *a, op == "fsub")
    if op == "fmul":
        return multiplied(w, *a)
    if op == "fdiv":
        return divided(w, *a)
    if op == "sqrt":
        return root(w, *a)
    if op == "fma":
        return fused(w, *a)
    if op == "fmuladd":
        once, twice = fused(w, *a), added(w, multiplied(w, a[0], a[1]), a[2])
        return once if once == twice else None
    if op in ("ffloor", "fceil", "ftrunc", "fround", "froundeven"):
        return whole_number(op, w, *a)
    if op in ("fpext", "fptrunc"):
        return converted(got, w, *a)
    if op in ("sitofp", "uitofp"):
        return from_integer(op, got, w, *a)
    if op in ("fptosi", "fptoui", "fptosi_sat", "fptoui_sat"):
        return to_integer(op, got, w, *a)
    if op in ("minnum", "maxnum", "minimum", "maximum", "minimumnum", "maximumnum"):
        return chosen(op, w, *a)
    return None


# -- the 24 numbers ---------------------------------------------------------------------------------------------

def vectors(w):
    """Both zeros and infinities, NaNs that are quiet, carry a payload or signal, both ends of the subnormal and the normal numbers, and eight others."""
    f, inf, nan, top = LAYOUT[w]
    one, bias = (1 << FORMAT[w][0] - 1) - 1 << f, (1 << FORMAT[w][0] - 1) - 1
    two = bias + 1 << f
    out = [0, top, one, top | one, two, top | one - (1 << f), inf, top | inf, nan, nan | 0x155, inf | 1, 1, top | 1, (1 << f) - 1, 1 << f, inf - 1]
    rng = random.Random(f"evis {w}")
    while len(out) < ROWS:  # near 1, so that sums and products of them neither vanish nor overflow
        out.append(rng.getrandbits(1) << w - 1 | bias + rng.randrange(-6, 7) << f | rng.getrandbits(f))
    return out


VECTORS = {w: vectors(w) for w in FORMAT}


# -- the third reader of a question -----------------------------------------------------------------------------

class Abstain(Exception):
    """This question says something that is not known here."""


class Value:
    """`bits`: the pattern in each row, None where it is not known. `free`: a mask for each row of the bits that nobody specified, as OnBitwuzla has it, or
    None if there are none. In doubt a bit counts as free: then less is refuted. `tainted`: does it depend on the bits of such a NaN?"""
    __slots__ = ("w", "bits", "free", "tainted")

    def __init__(self, w, bits, free=None, tainted=False):
        self.w, self.bits, self.free, self.tainted = w, bits, free, tainted


def _signed(x, w):
    return x - (1 << w) if x >> w - 1 else x


def _divide(x, y, w, signed, rest):
    """As SMT-LIB has it: x / 0 is all ones (1 for a negative x if signed), and x % 0 is x."""
    if signed:
        p, q = _signed(x, w), _signed(y, w)
        if not q:
            r = p if rest else 1 if p < 0 else -1
        else:
            n = abs(p) // abs(q)
            n = -n if (p < 0) != (q < 0) else n
            r = p - n * q if rest else n
        return r & (1 << w) - 1
    if not y:
        return x if rest else (1 << w) - 1
    return x % y if rest else x // y


def _overflows(op, x, y, w):
    p, q = (_signed(x, w), _signed(y, w)) if op[0] == "s" else (x, y)
    r = p + q if "add" in op else p - q if "sub" in op else p * q
    lowest, highest = (-(1 << w - 1), (1 << w - 1) - 1) if op[0] == "s" else (0, (1 << w) - 1)
    return r, -1 if r < lowest else r > highest, lowest, highest


def _integer(op, w, n, a):
    """One operator of schema.OPS on numbers of n bits. None if it is not known here."""
    x, y, ones = a[0], a[1] if len(a) > 1 else 0, (1 << w) - 1
    if op in ("add", "gep"):
        return x + y & ones
    if op == "sub":
        return x - y & ones
    if op == "mul":
        return x * y & ones
    if op in ("udiv", "urem", "sdiv", "srem"):
        return _divide(x, y, w, op[0] == "s", op.endswith("rem"))
    if op == "and":
        return x & y
    if op == "or":
        return x | y
    if op == "xor":
        return x ^ y
    if op == "not":
        return x ^ ones
    if op == "shl":
        return x << y & ones if y < w else 0
    if op == "lshr":
        return x >> y if y < w else 0
    if op == "ashr":
        return _signed(x, w) >> min(y, w - 1) & ones
    if op in ("trunc", "zext"):
        return x & ones
    if op == "sext":
        return _signed(x, n) & ones
    if op in ("eq", "ne"):
        return int((x == y) == (op == "eq"))
    if op in ("ult", "ule", "ugt", "uge", "slt", "sle", "sgt", "sge"):
        p, q = (_signed(x, n), _signed(y, n)) if op[0] == "s" else (x, y)
        return int({"lt": p < q, "le": p <= q, "gt": p > q, "ge": p >= q}[op[1:]])
    if op in ("umin", "umax", "smin", "smax"):
        first = _signed(x, n) < _signed(y, n) if op[0] == "s" else x < y
        return x if first == (op[1:] == "min") else y
    if op == "abs":
        return -_signed(x, w) & ones if x >> w - 1 else x
    if op in ("uadd_ov", "usub_ov", "umul_ov", "sadd_ov", "ssub_ov", "smul_ov"):
        return int(_overflows(op, x, y, n)[1] != 0)
    if op in ("uadd_sat", "usub_sat", "sadd_sat", "ssub_sat"):
        r, over, lowest, highest = _overflows(op, x, y, n)
        return (lowest if over < 0 else highest if over else r) & ones
    if op == "ctpop":
        return x.bit_count() & ones
    if op == "ctlz":
        return n - x.bit_length() & ones
    if op == "cttz":
        return ((x & -x).bit_length() - 1 if x else n) & ones
    if op == "bswap":
        return int.from_bytes(x.to_bytes(n // 8, "little"), "big")
    if op == "bitreverse":
        return int(f"{x:0{n}b}"[::-1], 2)
    if op in ("fshl", "fshr"):
        by = a[2] % w
        return ((x << w | y) << by >> w if op == "fshl" else (x << w | y) >> by) & ones
    return None


_CHECKED = {"add", "gep", "sub", "mul"}
_ARITHMETIC = set(schema.IEEE) - {"fneg", "fabs", "copysign", "fcmp", "sitofp", "uitofp", "fptosi", "fptoui", "fptosi_sat", "fptoui_sat"}  # a NaN from here is any NaN


class OnVectors:
    """Answers the calls that float_laws.py makes to an encoder. A statement is a list with True, False or None for each row."""
    name = "vectors"

    def __init__(self, contract=None, model=None):
        """`model`: {name of an input: value} from a solver, which found that it meets what was asked. Then the rows are that one and others next to it."""
        self.n, self.model = ROWS, model
        self.c, self.nodes = contract, contract["body"]["nodes"] if contract else []
        self.unsure = schema.unsure(contract) if contract else ()
        self.memo, self.inputs, self.formulas, self.shared = {}, {}, {}, {}
        self.lemmas, self.used, self.agnostic, self.numbers, self.alone, self.exact = 0, set(), False, True, True, True
        self.said, self.numbers_of = (self._promises(), self._numbers()) if contract else ({}, set())
        turn = None if model is None else next((v for k, v in model.items() if k == "turn" or k.startswith("iter")), 0)
        self.turns = [j % 7 if j % 3 else j // 3 for j in range(self.n)] if turn is None else [turn if j % 4 else max(0, turn - j // 4) for j in range(self.n)]
        self.paid = 0

    # inputs
    def _promises(self):
        """What the contract says about single inputs, so that most rows meet it: {node: (kind, more)}. Only a help: `facts` says it again and is what counts."""
        c, out = self.c, {}
        given = c.get("args") or c.get("function", {}).get("args", ())
        for j, n in enumerate(self.nodes):
            if n["op"] == "arg" and n["x"] < len(given):
                a = given[n["x"]]
                if "range" in a or a["nonnull"]:
                    out[j] = a.get("range"), a["nonnull"]
        for v in c.get("live_ins", ()):
            if "range" in v:
                out[v["node"]] = v["range"], False
        return out

    def _numbers(self):
        """The nodes that are read as floating-point numbers somewhere, as far as that shows. Only decides what is tried."""
        out, stack = set(), [a for n in self.nodes if n["op"] in schema.IEEE and n["op"] not in ("sitofp", "uitofp") for a in n["a"]]
        nexts = {p["node"]: (p["init"], p["next"]) for p in self.c["body"].get("phis", ())}
        while stack:
            i = stack.pop()
            if i not in out and self.nodes[i]["w"] in FORMAT:
                out.add(i)
                n = self.nodes[i]
                stack += n["a"][1:] if n["op"] == "ite" else n["a"] if n["op"] == "freeze" else nexts.get(i, ())
                if n["op"] == "livein" and self.c["live_ins"][n["x"]]["def"] is not None:
                    stack.append(self.c["live_ins"][n["x"]]["def"])
        return out

    def symbol(self, w, name, said=None, number=False):
        """The values of an input, by its name. A floating-point number is each of the 24 once, in another order for each name."""
        rng = random.Random(f"{name}:{w}")
        if self.model is not None and name in self.model:
            v = self.model[name]
            return [v if j == 0 or rng.random() < 0.7 else rng.choice(VECTORS[w]) if number and w in FORMAT else v + rng.choice((1, -1, 2)) & (1 << w) - 1 if rng.random() < 0.6 else boundary(rng.randrange(BOUNDARY), w)
                    for j in range(self.n)]
        if w == 1:
            out = [rng.getrandbits(1) for _ in range(self.n)]
        elif number and w in FORMAT:
            step, first = rng.choice((1, 5, 7, 11, 13, 17, 19, 23)), rng.randrange(len(VECTORS[w]))
            out = [VECTORS[w][(first + step * j) % len(VECTORS[w])] for j in range(self.n)]
        else:
            ones = (1 << w) - 1
            out = [boundary(rng.randrange(BOUNDARY), w) if j % 3 == 0 else rng.randrange(64) & ones if j % 3 == 1 or w < 64 else rng.randrange(1, 1 << 30) << 16 for j in range(self.n)]
        range_, nonnull = said or (None, False)
        if range_:
            lo, hi = int(range_[0]), int(range_[1])
            size = hi - lo & (1 << w) - 1
            out = [v if size and (v - lo & (1 << w) - 1) < size else lo + (v % size if size else 0) & (1 << w) - 1 for v in out]
        return [v or 16 & (1 << w) - 1 for v in out] if nonnull else out

    def named(self, w, name, said=None, number=False):
        if name not in self.inputs:
            self.inputs[name] = self.symbol(w, name, said, number)
        return self.inputs[name]

    def turn(self):
        x = next((j for j, n in enumerate(self.nodes) if n["op"] == "iter" and n["w"] == 64), None)
        return self.node(x).bits if x is not None else self.turns

    # values
    def node(self, i):
        stack, waiting = [i], set()
        while stack:
            j = stack[-1]
            if j in self.memo:
                stack.pop()
                continue
            n = self.nodes[j]
            below = list(n.get("a", ()))
            if n["op"] == "livein" and self.c["live_ins"][n["x"]]["def"] is not None:
                below = [self.c["live_ins"][n["x"]]["def"]]
            todo = [k for k in below if k not in self.memo]
            if todo:
                if j in waiting:
                    raise Abstain("nodes that define each other")
                waiting.add(j)
                stack += todo
                continue
            self.memo[j] = self._node(j, n, below)
            self.paid += self.n
            stack.pop()
        return self.memo[i]

    def _node(self, j, n, below):
        op, w = n["op"], n["w"]
        if op == "const":
            return Value(w, [int(n["v"]) & (1 << w) - 1] * self.n)
        if op == "livein" and below:
            return self.memo[below[0]]
        if op == "freeze" and j not in self.unsure:
            return self.memo[below[0]]
        if op in ("undef", "freeze"):
            return Value(w, [None] * self.n)
        if "a" not in n:
            if op == "iter" and w == 64:
                return Value(w, self.turns)
            own = op in ("call_exit", "call_out", "loopout")
            name = f"{op}{j}" if own else f"{op}{n.get('x', '')}"
            if op == "phi":
                p = next((p for p in self.c["body"].get("phis", ()) if p["node"] == j), None)
                if p and p["affine"] and name not in self.inputs:  # start + turn * step, which `facts` asks for
                    start, step = (self.node(p["affine"][k]).bits for k in ("start", "step"))
                    self.inputs[name] = [None if s is None or t is None else s + k * t & (1 << w) - 1 for s, t, k in zip(start, step, self.turns)]
            return Value(w, self.named(w, name, self.said.get(j), j in self.numbers_of))
        return self.compute(op, w, [self.memo[k] for k in below], n.get("pred"))

    def compute(self, op, w, a, pred=None):
        got, tainted = a[0].w, any(v.tainted for v in a)
        if op == "ite":
            return self.choice([None if c is None else bool(c) for c in a[0].bits], a[1], a[2], a[0].tainted)
        columns = [v.bits for v in a]
        if op == "fcmp":
            return Value(1, [None if x is None or y is None else int(compared(pred, got, x, y)) for x, y in zip(*columns)])
        if op in ("fneg", "fabs", "copysign"):
            return self.signs(op, w, a)
        if op in schema.IEEE:
            if got not in FORMAT and op not in ("sitofp", "uitofp") or w not in FORMAT and "to" not in op:
                return Value(w, [None] * self.n, None, tainted)
            out = [None if None in x else computed(op, w, got, x) for x in zip(*columns)]
            if op not in _ARITHMETIC:
                return Value(w, out)
            ones, nan = (1 << w) - 1, [v is not None and is_nan(v, w) for v in out]
            return Value(w, [LAYOUT[w][2] if m else v for v, m in zip(out, nan)], [ones if m else 0 for m in nan], True)
        out = [None if None in x else _integer(op, w, got, x) for x in zip(*columns)]
        return Value(w, out, self.unspecified(op, w, a), tainted)

    def unspecified(self, op, w, a):
        """Which bits of the result nobody specified. As in the two encoders for what works bit by bit and for what moves lanes, else none."""
        if all(v.free is None for v in a):
            return None
        none = [0] * self.n
        p, q = a[0].free or none, a[1].free or none if len(a) > 1 else none
        x, y = a[0].bits, a[1].bits if len(a) > 1 else none
        rows_ = [(p[j], q[j], x[j] or 0, y[j] or 0) for j in range(self.n)]
        ones = (1 << w) - 1
        if op == "not":
            return p
        if op == "xor":
            return [f | g for f, g, _, _ in rows_]  # in doubt free: the encoders say so only where the other side is constant or 0
        if op == "or":
            return [f & ~g & ~t | g & ~f & ~s | f & g for f, g, s, t in rows_]
        if op == "and":
            return [f & ~g & t | g & ~f & s | f & g for f, g, s, t in rows_]
        if op in ("trunc", "zext"):
            return [f & ones for f in p]
        if op == "shl":
            return [f << t & ones if t < w else 0 for f, _, _, t in rows_]
        if op == "lshr":
            return [f >> t if t < w else 0 for f, _, _, t in rows_]
        return None

    def signs(self, op, w, a):
        top, x = 1 << w - 1, a[0]
        none = [0] * self.n
        if op == "fneg":
            return Value(w, [None if v is None else v ^ top for v in x.bits], x.free, x.tainted)
        if op == "fabs":
            return Value(w, [None if v is None else v & top - 1 for v in x.bits], x.free and [f & top - 1 for f in x.free], x.tainted)
        y = a[1]
        free = None if x.free is None and y.free is None else [f & top - 1 | g & top for f, g in zip(x.free or none, y.free or none)]
        return Value(w, [None if s is None or t is None else s & top - 1 | t & top for s, t in zip(x.bits, y.bits)], free, x.tainted or y.tainted)

    def choice(self, test, x, y, tainted=False):
        none = [0] * self.n
        free = None
        if x.free is not None or y.free is not None:
            free = [0 if t is None else f if t else g for t, f, g in zip(test, x.free or none, y.free or none)]
        return Value(x.w, [None if t is None else p if t else q for t, p, q in zip(test, x.bits, y.bits)], free, tainted or x.tainted or y.tainted)

    def slice(self, v, lo, w):
        if w == v.w:
            return v
        ones = (1 << w) - 1
        return Value(w, [None if x is None else x >> lo & ones for x in v.bits], v.free and [f >> lo & ones for f in v.free], v.tainted)

    def formula(self, f, acc=None):
        key = id(f), id(acc)
        if key not in self.formulas:
            self.formulas[key] = self._formula(f, acc), f, acc  # the last two only so that their ids stay taken
            self.paid += self.n
        return self.formulas[key][0]

    def _formula(self, f, acc):
        op = f[0]
        if op == "node":
            return self.node(f[1])
        if op == "acc":
            return acc
        if op == "const":
            return Value(f[1], [f[2]] * self.n)
        if op == "in":
            return Value(f[1], self.named(f[1], f[2], None, True))
        if op == "fold":
            value = self.formula(f[2], acc)
            for step in f[3:]:
                value = self.formula(step, value)
            return value
        inner = [self.formula(x, acc) for x in (f[3:] if op in ("bits", "fcmp") else f[2:])]
        if op == "bits":
            return self.slice(inner[0], f[2], f[1])
        if op == "concat":
            return self.glued(inner)
        if op in ("xmin", "xmax"):
            x, y = inner
            test = [None if p is None or q is None else compared("olt" if op == "xmin" else "ogt", x.w, p, q) for p, q in zip(x.bits, y.bits)]
            return self.choice(test, x, y)
        return self.compute(op, f[1], inner, f[2] if op == "fcmp" else None)

    def glued(self, values):
        """One value from several, the lowest first."""
        out, free, at, none = [0] * self.n, [0] * self.n, 0, [0] * self.n
        for v in values:
            out = [None if x is None or y is None else x | y << at for x, y in zip(out, v.bits)]
            free = [x | y << at for x, y in zip(free, v.free or none)]
            at += v.w
        return Value(at, out, free if any(v.free is not None for v in values) else None, any(v.tainted for v in values))

    # statements
    def differ(self, x, lo, f):
        x = self.slice(x, lo, f.w)
        none = [0] * self.n
        return [None if p is None or q is None else (p ^ q) & ~(g & h) != 0 for p, q, g, h in zip(x.bits, f.bits, x.free or none, f.free or none)]

    def is_bit(self, v, value):
        return [None if x is None else x == value for x in v.bits]

    def invariant(self, v, kind):
        top = LAYOUT[v.w][3]
        if kind == "not nan":
            return [None if x is None else not is_nan(x, v.w) for x in v.bits]
        return [None if x is None else is_nan(x, v.w) or not x & top or x == top for x in v.bits]

    def no(self, t):
        return [None if x is None else not x for x in t]

    def any_of(self, ts):
        return [True if True in x else None if None in x else False for x in zip(*ts)]

    def all_of(self, ts):
        return [False if False in x else None if None in x else True for x in zip(*ts)]

    def implies(self, g, t):
        return self.any_of([self.no(g), t])

    def facts(self, turn=True):
        """Everything the encoders take for given, and nothing left out: a row that breaks one of these shows nothing."""
        c, out = self.c, []
        fn, bit = c.get("function", {}), lambda i: self.is_bit(self.node(i), 1)

        def within(v, r):
            lo, hi, ones = int(r[0]), int(r[1]), (1 << v.w) - 1
            return [None if x is None else (x - lo & ones) < (hi - lo & ones) for x in v.bits]
        out += [bit(i) for i in c["body"]["entry_conditions"]]
        if c["kind"] == "loop" and fn.get("complete") and fn["enter"] is not None:
            out.append(bit(fn["enter"]))
        given = c.get("args") or fn.get("args", ())
        for j, n in enumerate(self.nodes):
            if n["op"] == "arg" and n["x"] < len(given):
                a, v = given[n["x"]], self.node(j)
                out += [within(v, a["range"])] if "range" in a else []
                out += [[None if x is None else x != 0 for x in v.bits]] if a["nonnull"] else []
        out += [within(self.node(v["node"]), v["range"]) for v in c.get("live_ins", ()) if "range" in v]
        if not turn:
            return out
        for i, g in c["body"]["no_poison_facts"]:
            out += [self.implies(bit(g), t) for t in self.kept(self.nodes[i], i)]
        out += [self.implies(bit(g), bit(i)) for i, g in c["body"]["assumes"]]
        if c["kind"] != "loop":
            return out
        k = self.turn()
        for p in c["body"]["phis"]:
            if p["affine"]:
                phi, start, step = (self.node(p[x] if x == "node" else p["affine"][x]) for x in ("node", "start", "step"))
                ones = (1 << phi.w) - 1
                out.append([None if None in (x, s, t, n) else x == (s + n * t & ones) for x, s, t, n in zip(phi.bits, start.bits, step.bits, k)])
        for x in c["trip"]["counted_exits"]:
            if x["requires"] is None and self.nodes[x["count"]]["w"] <= 64:
                out.append([None if n is None or m is None else n <= m for n, m in zip(k, self.node(x["count"]).bits)])
        return out

    def kept(self, n, i):
        """What the flags of a node promise."""
        a, w, out = [self.node(j) for j in n["a"]], n["w"], []
        if n["op"] in schema.IEEE:
            if n["op"] in _ARITHMETIC:
                for v in (*a, self.node(i)):
                    if v.w not in FORMAT:
                        raise Abstain("a flag on something else than a number")
                    inf, top = LAYOUT[v.w][1], LAYOUT[v.w][3]
                    out += [[None if x is None else not is_nan(x, v.w) for x in v.bits]] if "nnan" in n["fmf"] else []
                    out += [[None if x is None else x & top - 1 != inf for x in v.bits]] if "ninf" in n["fmf"] else []
            return out
        pairs = list(zip(a[0].bits, a[1].bits if len(a) > 1 else a[0].bits))
        for flag in n.get("f", ()):
            if flag in ("nuw", "nsw") and n["op"] in _CHECKED - {"gep"} or flag == "nuw" and n["op"] == "gep":
                name = ("s" if flag == "nsw" else "u") + n["op"].replace("gep", "add") + "_ov"
                out.append([None if None in p else not _overflows(name, *p, a[0].w)[1] for p in pairs])
            elif flag == "nneg" and n["op"] == "zext":
                out.append([None if x is None else not x >> a[0].w - 1 for x, _ in pairs])
            elif flag == "disjoint" and n["op"] == "or":
                out.append([None if None in p else p[0] & p[1] == 0 for p in pairs])
        return out

    def ask(self, asserts, limit=None, model=False):
        """'sat' if all of these hold in one of the rows, else 'unknown'. Never 'unsat'."""
        for j, x in enumerate(zip(*asserts)):
            if all(v is True for v in x):
                return "sat", {k: v[j] for k, v in self.inputs.items()} if model else None
        return "unknown", None


GIVES_UP = Abstain, NotImplementedError, KeyError, IndexError, TypeError, ValueError, AttributeError, OverflowError  # a question that is not understood here is not refuted


class Reader:
    """All rows on which the questions about one contract are tried: the 24, and those around each input that a solver came up with. The inputs of a loop
    have to meet a dozen conditions at once, which few of the 24 do."""
    MODELS = 8

    def __init__(self, contract=None):
        self.contract, self.all, self.models = contract, [OnVectors(contract)], []

    def learn(self, model):
        """`model`: what a solver said sat with. It is only another input to try: whether it meets anything is computed here."""
        if model and len(self.models) < self.MODELS and model not in self.models:
            self.models.append(model)
            self.all.append(OnVectors(self.contract, model))


def reader(contract=None):
    """A Reader, or None if the filter is off or cannot read this contract."""
    if not enabled():
        return None
    try:
        return Reader(contract)
    except GIVES_UP:
        return None


def refuted(r, build):
    """Does one of the rows meet all the statements that `build` makes with a reader? Then no solver can refute them."""
    if r is None:
        return False
    found = False
    for e in reversed(r.all):  # the last model is the most like what is asked now
        before = e.paid
        try:
            found = e.ask(build(e))[0] == "sat"
        except GIVES_UP:
            found = False
        CLOCK.spend(ROW_MS * (e.paid - before))
        if found:
            break
    STATS["asked"] += 1
    STATS["refuted"] += found
    return found


# -- terms of a Builder -----------------------------------------------------------------------------------------

def bv_falsified_batch(b, pairs):
    """For each (hypotheses, goal): does a sample meet all hypotheses and not the goal? The same answers as verify.falsified, one after the other."""
    s, all_ = b.samples, (1 << b.many) - 1
    out = []
    for hyps, goal in pairs:
        left = ~s.truth(goal) & all_
        for h in hyps:
            if not left:
                break
            left &= s.truth(h)
        out.append(bool(left))
    return out

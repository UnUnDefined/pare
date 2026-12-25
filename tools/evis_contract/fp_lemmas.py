"""One way to write floating-point operations that are equal bit for bit, so that two programs that spell them differently look alike.

    op, args, used = normalize_fp_op("fmul", 32, (("fneg", 32, x), y))     ("fneg", (("fmul", 32, x, y),), ("(-x) * y is -(x * y)",))

Taken out of pare_contract/float_laws.py (`normal` and `one_spelling`), without its solvers, and the lemmas have the names they have
there. An argument is ("const", w, bits), an operation (op, w, args...), or anything else that can be hashed, which is a value nobody
looks into. The result has the meaning of (op, w, args...), and ("copy", (x,), used) says that it is the value x itself.

x * 1.0 has no operation left: it is x. The two are the same number, or a NaN each, as with every lemma of DUAL. But x may be something that nobody calculated, a number
from memory, and then its NaN has bits that count. So this one has a direction. An operation may be replaced with x where the source has the operation, for LLVM lets it give
any NaN, that of x too. Where the source has x and somebody else calculates x * 1.0, which makes a quiet NaN of a signaling one, the two are not the same. Whoever gets "copy"
has to remember that the result came from arithmetic: `float_laws` marks it as any NaN, `pare_opt_x86_ext.turns` keeps the operation and looks through it.

Which lemmas there are:

  BITS   hold for every bit pattern, a NaN included. Always used.
  DUAL   Bitwuzla and Z3 both prove them for f16, f32 and f64 with real rounding. The bits are equal unless the result is a NaN, and
         then it is a NaN on both sides, whose sign and payload LLVM leaves open. Not used if `allow_arith_nan` is false, which has to
         be said where somebody looks at the bits of such a NaN (FloatLemmaFacts.nan_payload_observed).
  ALONE  Z3 does not confirm them for every format. Only used if `allow_alone` is true, and whoever does that has to say so in the proof.

`canonical_fp_node` is the same for a caller with terms of its own, which it asks what is a constant. It also knows FMA_SIGN, that the
sign of a product may stand at either factor of an fma. Both solvers prove that for f16, f32 and f64 as well, but Z3 needs the product of
the two significands as one unknown number for 64 bits, so test_evis_blackboard_wiring.py asks it and not the tests of float_laws.py.

None of this is fast-math. A sum is never put in another order, x + 0.0 stays (it turns -0.0 into 0.0), and fma stays one operation.
test_evis_blackboard_router.py asks both solvers about everything this file does. No solver is imported here.
"""
FORMAT = {16: (5, 11), 32: (8, 24), 64: (11, 53)}  # bits of the exponent, precision

BITS = ("-(-x) is x", "|-x| is |x|")
DUAL = ("x - y is x + (-y)", "(-x) * y is -(x * y)", "x * (-y) is -(x * y)", "(-x) * (-y) is x * y", "(-x) / y is -(x / y)",
        "x / (-y) is -(x / y)", "x * 2 is x + x", "x / 2^k is x * 2^-k", "x * 1 is x")
ALONE = ("x + y is y + x", "x * y is y * x", "fma(x, y, z) is fma(y, x, z)")
FMA_SIGN = "fma(-x, y, z) is fma(x, -y, z)"  # as DUAL: equal unless the result is a NaN, and then a NaN on both sides
COMMUTES = dict(zip(("fadd", "fmul", "fma"), ALONE))

# The operators of schema.IEEE whose result is some NaN if it is one. The same set as float_laws.ARITHMETIC, which a test compares.
ARITHMETIC = frozenset("fadd fsub fmul fdiv frem sqrt ffloor fceil ftrunc fround froundeven fpext fptrunc fma fmuladd "
                       "minnum maxnum minimum maximum minimumnum maximumnum".split())


def halves(k, w):
    """Is the pattern k a power of two that has a normal reciprocal, and is normal itself?"""
    e, p = FORMAT[w]
    return not k & (1 << p - 1) - 1 and 1 <= k >> p - 1 <= (1 << e) - 3


def two(w):
    """The bits of 2.0."""
    e, p = FORMAT[w]
    return 1 << e - 1 << p - 1


def one(w):
    """The bits of 1.0."""
    e, p = FORMAT[w]
    return (1 << e - 1) - 1 << p - 1


def reciprocal(k, w):
    """The bits of 1 / k for a k that `halves` takes: the exponents add up to twice the bias."""
    e, p = FORMAT[w]
    return ((1 << e) - 2 << p - 1) - k


def is_const(x):
    return type(x) is tuple and len(x) == 3 and x[0] == "const"


def is_neg(x):
    return type(x) is tuple and len(x) == 3 and x[0] == "fneg"


def negated(x, w):
    """-x, without two signs in a row. For a constant that is another constant."""
    return ("const", w, x[2] ^ 1 << w - 1) if is_const(x) else x[2] if is_neg(x) else ("fneg", w, x)


def _peeled(x, w, used):
    """(the operand without its sign, was there one?). A constant with the sign bit is the negative of another one."""
    flip = False
    while is_neg(x):
        x, flip = x[2], not flip
        if is_neg(x):
            used.append(BITS[0])
    if is_const(x) and x[2] >> w - 1:
        x, flip = ("const", w, x[2] ^ 1 << w - 1), not flip
    return x, flip


def normalize_fp_op(op, w, args, allow_arith_nan=True, allow_alone=False):
    """(operator, arguments, names of the lemmas used) of something equal to op(args) of w bits. What no lemma is about comes back as it was."""
    args, used = tuple(args), []
    if w not in FORMAT:
        return op, args, ()
    if op == "fneg":
        x, signs = args[0], 1
        while is_neg(x):
            x, signs = x[2], signs + 1
        if signs % 2:
            return (*_as_operation(negated(x, w), w), (BITS[0],) if signs > 1 else ())
        return (*_as_operation(x, w), (BITS[0],))  # the value inside, which has to be written as an operation again
    if op == "fabs":
        x = args[0]
        while is_neg(x):
            x = x[2]
        return op, (x,), (BITS[1],) if x is not args[0] else ()
    if not allow_arith_nan:
        return op, args, ()
    out = False
    if op == "fsub":
        used.append("x - y is x + (-y)")
        op, args = "fadd", (args[0], negated(args[1], w))
    elif op in ("fmul", "fdiv"):
        (x, minus), (y, other) = (_peeled(a, w, used) for a in args)
        if minus or other:
            sign = "*" if op == "fmul" else "/"
            if minus and other and op == "fmul":
                used.append("(-x) * (-y) is x * y")
            else:
                used += [f"(-x) {sign} y is -(x {sign} y)"] * minus + [f"x {sign} (-y) is -(x {sign} y)"] * other
        out = minus != other
        if op == "fdiv" and is_const(y) and halves(y[2], w):
            used.append("x / 2^k is x * 2^-k")
            op, y = "fmul", ("const", w, reciprocal(y[2], w))
        if op == "fmul":
            same, twice = ("const", w, one(w)), ("const", w, two(w))
            if same in (x, y):  # nothing is left to calculate, and of -1.0 only the sign
                x = x if y == same else y
                return (*_as_operation(negated(x, w) if out else x, w), tuple(dict.fromkeys([*used, "x * 1 is x"])))
            if twice in (x, y):
                used.append("x * 2 is x + x")
                op, x = "fadd", x if y == twice else y
                y = x
        args = x, y
    if allow_alone and op in COMMUTES and repr(args[1]) < repr(args[0]):
        used.append(COMMUTES[op])
        args = (args[1], args[0], *args[2:])
    used = tuple(dict.fromkeys(used))
    return ("fneg", ((op, w, *args),), used) if out else (op, args, used)


def canonical_fp_node(op, w, args, const_lookup=None, *, allow_arith_nan, allow_alone=False, fma_sign=True):
    """(operator, arguments, names of the lemmas used), as `normalize_fp_op`, for arguments that are anything at all, such as terms of a
    solver. A negated one is given as ("fneg", w, x). `const_lookup(x)` gives the bits of an argument that is a constant, else None.

    Of an fma that has one sign in its product the sign goes to the first factor, two of them go away. Whoever puts the factors in an order
    has to do that before he looks at the sign, or -x * y and -y * x stay two things: see `product_sign`. `fma_sign` turns this off."""
    def known(x):
        inside = x[2] if is_neg(x) else x
        k = None if const_lookup is None or is_const(inside) or is_neg(inside) else const_lookup(inside)
        inside = inside if k is None else ("const", w, k)
        return negated(inside, w) if is_neg(x) else inside
    if w not in FORMAT:
        return op, tuple(args), ()
    op, args, used = normalize_fp_op(op, w, map(known, args), allow_arith_nan, allow_alone)
    if op == "fma" and allow_arith_nan and fma_sign:
        x, y, minus = product_sign(args[0], args[1], w)
        new = (negated(x, w) if minus else x, y, args[2])
        if new != args:
            args, used = new, (*used, FMA_SIGN)
    return op, args, used


def product_sign(x, y, w):
    """(x without a sign, y without a sign, is their product negated?)"""
    (x, a), (y, b) = (_peeled(v, w, []) for v in (x, y))
    return x, y, a != b


def _as_operation(x, w):
    """A value as (operator, arguments). Of what is none, "copy" says that it is this value."""
    return (x[0], x[2:]) if type(x) is tuple and len(x) > 2 and isinstance(x[0], str) and x[0] != "const" and x[1] == w else ("copy", (x,))


def normalize(t, allow_arith_nan=True, allow_alone=False):
    """(a term, the lemmas used): the same for everything inside, from the leaves up. Of the operators with a width and nothing else in front
    of their arguments, which are all but fcmp."""
    if type(t) is not tuple or len(t) < 3 or t[0] == "const" or not isinstance(t[0], str) or t[1] not in FORMAT:
        return t, ()
    parts = [normalize(x, allow_arith_nan, allow_alone) for x in t[2:]]
    op, args, used = normalize_fp_op(t[0], t[1], [x for x, _ in parts], allow_arith_nan, allow_alone)
    used = tuple(dict.fromkeys([*(n for _, names in parts for n in names), *used]))
    return (args[0] if op == "copy" else (op, t[1], *args)), used


def applicable(op, w, args):
    """(lemmas of BITS and DUAL that would be used, lemmas of ALONE that could be) for one operation."""
    used = normalize_fp_op(op, w, args)[2]
    return used, (COMMUTES[op],) if op in COMMUTES and args[0] != args[1] else ()

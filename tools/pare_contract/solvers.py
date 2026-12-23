"""Bitwuzla and Z3, asked about terms.

`Session` is the way every proof takes. It builds each term of a Builder once in each solver and keeps it, so a
question that shares most of its terms with the last one costs next to nothing to pose. A question always goes
to fresh solver objects: no answer depends on what was asked before.

`smtlib` writes the same question as text, for people, for audits, and for the tests that compare the two ways.
"""
import bitwuzla
import z3
from z3 import z3core as z

from .terms import closure, mask, table_value

TIMEOUT_MS = 60000
CORE_MS = 500  # for the SMT core of Z3, and for Bitwuzla to say which facts were needed
EASY_MS = 30  # for Z3 on all facts, before it is given fewer


class Unsupported(Exception):
    pass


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
            decl.append(f"(declare-const {me} (_ BitVec {w})) ; {ascii(t.val)}")  # the name comes from the program, a line break must not end the comment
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
    """(index term y, values for every y) if the table is indexed by a scaled narrow value. Offsets wrap around: that of T[i - 1]
    starts at 2^64 - 1. Both solvers get these values, so a mistake here is one that neither of them can see."""
    data, n, o = t.val[1], t.w // 8, t.args[0]
    c, atoms = (o.val[0], list(zip(o.args, o.val[1]))) if o.op == "lin" else (0, [(o, 1)])
    if len(atoms) != 1 or atoms[0][0].op != "zext" or atoms[0][0].args[0].w > 12:
        return None
    (x, k), = atoms
    y = x.args[0]
    return y, [table_value(data, n, c + k * i & mask(o.w)) for i in range(1 << y.w)]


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
    if t.args[0].op == "const":
        return _bv(table_value(t.val[1], t.w // 8, t.args[0].val), t.w)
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


def _run_bitwuzla(text, limit):
    opts = bitwuzla.Options()
    opts.set(bitwuzla.Option.TIME_LIMIT_PER, limit)
    p = bitwuzla.Parser(bitwuzla.TermManager(), opts)
    p.parse(text.replace("(check-sat)\n", ""), True, False)
    return _said(p.bitwuzla().check_sat())


def _run_z3(text, limit):
    for make, limit in ((z3.SimpleSolver, min(limit, CORE_MS)), (None, limit)):
        ctx = z3.Context()
        s = make(ctx=ctx) if make else z3.SolverFor("QF_AUFBV", ctx=ctx)
        s.set("timeout", limit)
        s.from_string(text)
        r = str(s.check())
        if r != "unknown":
            break
    return r


def refute(text, limit=None):
    """The answer of both solvers to SMT-LIB text: 'unsat' only if both say so."""
    a = _run_bitwuzla(text, limit or TIMEOUT_MS)
    return _agree(_run_z3(text, limit or TIMEOUT_MS)) if a == "unsat" else a


def _agree(b):
    """What Z3 says when Bitwuzla has said unsat. A disagreement is an error, not a result."""
    if b == "sat":
        raise RuntimeError("Bitwuzla says unsat, Z3 says sat")
    return b


def _said(r):
    return {bitwuzla.Result.SAT: "sat", bitwuzla.Result.UNSAT: "unsat"}.get(r, "unknown")


# -- the same, without text ----------------------------------------------------------------------

class InBitwuzla:
    """The operators of terms.py as Bitwuzla terms."""
    KIND = {"add": "BV_ADD", "sub": "BV_SUB", "mul": "BV_MUL", "shl": "BV_SHL", "lshr": "BV_SHR", "ashr": "BV_ASHR", "and": "BV_AND", "or": "BV_OR",
            "xor": "BV_XOR", "udiv": "BV_UDIV", "urem": "BV_UREM", "sdiv": "BV_SDIV", "srem": "BV_SREM", "concat": "BV_CONCAT",
            "ult": "BV_ULT", "slt": "BV_SLT", "eq": "EQUAL"}
    KIND = {op: getattr(bitwuzla.Kind, k) for op, k in KIND.items()}

    def __init__(self):
        self.tm = bitwuzla.TermManager()
        self.term, self.known = self.tm.mk_term, {}
        self.sort = self.tm.mk_bv_sort

    def const(self, v, w):
        return self.tm.mk_bv_value(self.sort(w), v & mask(w))

    def sym(self, name, w):
        return self.tm.mk_const(self.sort(w), name)

    def once(self, key, make):
        if key not in self.known:
            self.known[key] = make()
        return self.known[key]

    def select(self, memory, at):
        array = self.once(memory, lambda: self.tm.mk_const(self.tm.mk_array_sort(self.sort(64), self.sort(8)), memory))
        return self.term(bitwuzla.Kind.ARRAY_SELECT, [array, at])

    def call(self, name, w, at):
        f = self.once(name, lambda: self.tm.mk_const(self.tm.mk_fun_sort([self.sort(64)], self.sort(w)), name))
        return self.term(bitwuzla.Kind.APPLY, [f, at])

    def binary(self, op, a, b):
        return self.term(self.KIND[op], [a, b])

    def test(self, op, a, b):
        return self.term(bitwuzla.Kind.ITE, [self.term(self.KIND[op], [a, b]), self.one(), self.zero()])

    def one(self):
        return self.once(1, lambda: self.const(1, 1))

    def zero(self):
        return self.once(0, lambda: self.const(0, 1))

    def choose(self, c, a, b):
        return self.term(bitwuzla.Kind.ITE, [self.holds(c), a, b])

    def holds(self, c):
        return self.term(bitwuzla.Kind.EQUAL, [c, self.one()])

    def extract(self, a, lo, w):
        return self.term(bitwuzla.Kind.BV_EXTRACT, [a], [lo + w - 1, lo])

    def zext(self, a, more):
        return self.term(bitwuzla.Kind.BV_ZERO_EXTEND, [a], [more])

    def sext(self, a, more):
        return self.term(bitwuzla.Kind.BV_SIGN_EXTEND, [a], [more])

    def check(self, facts, limit):
        opts = bitwuzla.Options()
        opts.set(bitwuzla.Option.TIME_LIMIT_PER, limit)
        opts.set(bitwuzla.Option.PRODUCE_MODELS, True)
        self.last = s = bitwuzla.Bitwuzla(self.tm, opts)
        for f in facts:
            s.assert_formula(f)
        return _said(s.check_sat())

    def core(self, facts, limit):
        """The numbers of a few facts that cannot hold together, or None if it takes too long this time."""
        opts = bitwuzla.Options()
        opts.set(bitwuzla.Option.TIME_LIMIT_PER, limit)
        opts.set(bitwuzla.Option.PRODUCE_UNSAT_CORES, True)
        s = bitwuzla.Bitwuzla(self.tm, opts)
        for f in facts:
            s.assert_formula(f)
        if s.check_sat() != bitwuzla.Result.UNSAT:
            return None
        some = set(s.get_unsat_core())
        return [i for i, f in enumerate(facts) if f in some]

    def value(self, x):
        """A number from the last answer, which was sat."""
        return int(self.last.get_value(x).value(10))


class InZ3:
    """The same in Z3, through its C interface. The Python classes would cost several times as much as the solver on
    an easy question."""
    MAKE = {"add": z.Z3_mk_bvadd, "sub": z.Z3_mk_bvsub, "mul": z.Z3_mk_bvmul, "shl": z.Z3_mk_bvshl, "lshr": z.Z3_mk_bvlshr, "ashr": z.Z3_mk_bvashr,
            "and": z.Z3_mk_bvand, "or": z.Z3_mk_bvor, "xor": z.Z3_mk_bvxor, "udiv": z.Z3_mk_bvudiv, "urem": z.Z3_mk_bvurem, "sdiv": z.Z3_mk_bvsdiv,
            "srem": z.Z3_mk_bvsrem, "concat": z.Z3_mk_concat, "ult": z.Z3_mk_bvult, "slt": z.Z3_mk_bvslt, "eq": z.Z3_mk_eq}

    shared = [None, 0]  # a context takes longer to make than most questions, so it serves many Builders one after the other

    def __init__(self):
        if self.shared[1] % 256 == 0:
            self.shared[0] = z3.Context()
        self.shared[1] += 1
        self.owner = self.shared[0]
        self.c = self.owner.ref()
        self.mine = z3.AstVector(None, self.owner)  # keeps the terms alive, and frees them all at once
        self.known = {}

    def keep(self, ast):
        z.Z3_ast_vector_push(self.c, self.mine.vector, ast)
        return ast

    def once(self, key, make):
        if key not in self.known:
            self.known[key] = self.keep(make())
        return self.known[key]

    def sort(self, w):
        return self.once(("sort", w), lambda: z.Z3_mk_bv_sort(self.c, w))

    def const(self, v, w):
        return self.keep(z.Z3_mk_numeral(self.c, str(v & mask(w)), self.sort(w)))

    def _name(self, name):
        return z.Z3_mk_string_symbol(self.c, name)

    def sym(self, name, w):
        return self.keep(z.Z3_mk_const(self.c, self._name(name), self.sort(w)))

    def select(self, memory, at):
        sort = self.once("memory", lambda: z.Z3_mk_array_sort(self.c, self.sort(64), self.sort(8)))
        array = self.once(memory, lambda: z.Z3_mk_const(self.c, self._name(memory), sort))
        return self.keep(z.Z3_mk_select(self.c, array, at))

    def call(self, name, w, at):
        f = self.once(name, lambda: z.Z3_mk_func_decl(self.c, self._name(name), 1, (z3.Sort * 1)(self.sort(64)), self.sort(w)))
        return self.keep(z.Z3_mk_app(self.c, f, 1, (z3.Ast * 1)(at)))

    def binary(self, op, a, b):
        return self.keep(self.MAKE[op](self.c, a, b))

    def test(self, op, a, b):
        return self.keep(z.Z3_mk_ite(self.c, self.binary(op, a, b), self.one(), self.zero()))

    def one(self):
        return self.once(1, lambda: self.const(1, 1))

    def zero(self):
        return self.once(0, lambda: self.const(0, 1))

    def choose(self, c, a, b):
        return self.keep(z.Z3_mk_ite(self.c, self.holds(c), a, b))

    def holds(self, c):
        return self.binary("eq", c, self.one())

    def extract(self, a, lo, w):
        return self.keep(z.Z3_mk_extract(self.c, lo + w - 1, lo, a))

    def zext(self, a, more):
        return self.keep(z.Z3_mk_zero_ext(self.c, more, a))

    def sext(self, a, more):
        return self.keep(z.Z3_mk_sign_ext(self.c, more, a))

    def check(self, facts, limit, blast=False):
        """The plain SMT core is faster on most questions, and settles many about arrays that the bit-blasting tactic
        (`blast`) cannot. That one in turn can take no time where the core never ends."""
        s = z3.Solver(z.Z3_mk_solver_for_logic(self.c, self._name("QF_AUFBV")) if blast else z.Z3_mk_simple_solver(self.c), self.owner)
        s.set("timeout", limit)
        for f in facts:
            z.Z3_solver_assert(self.c, s.solver, f)
        return str(s.check())


def _lower(to, t, a, inner, exact):
    """One operator of terms.py in a solver. `a`: its arguments there, `inner`: the same for deeper terms. Says what
    `smtlib` says, line by line."""
    op, w = t.op, t.w
    if op == "const":
        return to.const(t.val, w)
    if op == "sym":
        return to.sym(f"t{t.id}", w)
    if op == "lin":
        c, ks = t.val
        pos, negs = [], []
        for x, k in zip(a, ks):
            neg = k >> (w - 1) and w > 1
            k = (-k & mask(w)) if neg else k
            sh = k.bit_length() - 1
            (negs if neg else pos).append(x if k == 1 else to.binary("shl", x, to.const(sh, w)) if k == 1 << sh else to.binary("mul", to.const(k, w), x))
        if c or not pos:
            pos.append(to.const(c, w))
        r = pos[0]
        for x in pos[1:]:
            r = to.binary("add", r, x)
        for x in negs:
            r = to.binary("sub", r, x)
        return r
    if op == "xor":
        r = a[0]
        for x in a[1:]:
            r = to.binary("xor", r, x)
        return to.binary("xor", r, to.const(t.val, w)) if t.val else r
    if op == "eq0":
        return to.test("eq", a[0], to.const(0, t.args[0].w))
    if op in ("ult", "slt"):
        return to.test(op, *a)
    if op == "ite":
        return to.choose(*a)
    if op in ("zext", "sext"):
        return getattr(to, op)(a[0], w - t.args[0].w)
    if op == "ext":
        return to.extract(a[0], t.val, w)
    if op == "concat":
        r = a[0]
        for x in a[1:]:
            r = to.binary("concat", r, x)
        return r
    if op == "select":
        return to.select(t.val, a[0])
    if op != "lut":
        return to.binary(op, *a)
    if not exact:
        return to.call(f"tab_{t.val[0]}_{w // 8}", w, a[0])
    if t.args[0].op == "const":
        return to.const(table_value(t.val[1], w // 8, t.args[0].val), w)
    found = _entries(t)
    if found is None:
        raise Unsupported("table index is not a narrow zero-extended value")
    y, values = found
    index, columns = inner(y), _linear_table(t)
    if columns is None:
        return _choices(to, index, y.w, values, w, {})
    r = to.const(values[0], w)
    for i, v in enumerate(columns):
        r = to.binary("xor", r, to.choose(to.extract(index, i, 1), to.const(v, w), to.const(0, w)))
    return r


def _choices(to, index, bits, values, w, cache):
    """Balanced choice among 2^bits table entries."""
    if bits == 0 or len(set(values)) == 1:
        return to.const(values[0], w)
    key = (bits, tuple(values))
    if key not in cache:
        half = len(values) // 2
        a, b = (_choices(to, index, bits - 1, part, w, cache) for part in (values[:half], values[half:]))
        cache[key] = to.choose(to.extract(index, bits - 1, 1), b, a)
    return cache[key]


class Session:
    """Both solvers for the terms of one Builder."""

    def __init__(self):
        self.solvers = {}  # class -> (solver, {(term id, tables spelled out?) -> its term})
        self.asked = {}  # question -> (answer, time limit it was given)
        self.calls = 0  # questions that reached a solver
        self.new = False  # was the last answer given just now?

    def _terms(self, kind, ts, exact):
        if kind not in self.solvers:
            self.solvers[kind] = kind(), {}
        to, done = self.solvers[kind]
        key = lambda t: (t.id, exact and t.uses("lut"))  # noqa: E731
        stack = list(ts)
        while stack:
            t = stack[-1]
            if key(t) not in done:
                todo = [x for x in t.args if key(x) not in done]
                if todo:
                    stack.extend(todo)
                    continue
                done[key(t)] = _lower(to, t, [done[key(x)] for x in t.args], lambda x: done[key(x)], exact)
            stack.pop()
        return to, [to.holds(done[key(t)]) for t in ts]

    def ask(self, kind, ts, exact, limit, *how):
        to, facts = self._terms(kind, ts, exact)
        self.calls += 1
        return to.check(facts, limit, *how)

    def refute(self, ts, exact, limit):
        """Can all of these be 1 at once? 'unsat' only if both solvers say no. Without `exact`, a constant table is an
        unknown function, which only makes unsat harder to reach. Answers are remembered."""
        key = (frozenset(t.id for t in ts), exact and any(t.uses("lut") for t in ts))
        self.new = False
        if key in self.asked:
            r, given = self.asked[key]
            if r != "unknown" or limit <= given:
                return r
        self.new = True
        r = self.ask(InBitwuzla, ts, exact, limit)
        if r == "unsat":
            r = self._second(ts, exact, limit)
        self.asked[key] = r, limit
        return r

    def _second(self, ts, exact, limit):
        """Z3 on what Bitwuzla refuted, in both of its ways. Most facts have no part in it. If the whole is not easy,
        Bitwuzla names a few that are enough, and if Z3 refutes those, it refutes all."""
        r = _agree(self.ask(InZ3, ts, exact, min(limit, EASY_MS)))
        if r == "unknown" and limit > EASY_MS:
            to, facts = self._terms(InBitwuzla, ts, exact)
            core = to.core(facts, min(limit, CORE_MS))
            some = [ts[i] for i in core] if core is not None else ts
            for blast, most in ((False, min(limit, CORE_MS)), (True, limit)):
                r = r if r != "unknown" else _agree(self.ask(InZ3, some, exact, most, blast))
        return r

    def example(self, ts, exact):
        """Symbol name -> value for which all of these are 1, right after `refute` said sat. None if the answer is not only
        about symbols: what memory contains has no name, and an unknown table is not the real one."""
        if any(t.uses("select") or t.uses("lut") and not exact for t in ts) or InBitwuzla not in self.solvers:
            return None
        to, done = self.solvers[InBitwuzla]
        out = {}
        for t in closure(ts):
            if t.op == "sym":
                out[t.val] = to.value(done[t.id, False])
        return out

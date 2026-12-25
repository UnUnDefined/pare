"""Check RegionContracts with Bitwuzla and Z3. Input is contract JSON only, never LLVM IR text.

Layers:
  Builder          hash-consed bit-vector terms with light rewriting, and an SMT-LIB printer
  Region           one symbolic turn of a loop, or a whole function without loops: ordered memory,
                   exits, next state
  check_self       proves what LLVM's analyses proposed (strides, trip count, ranges), once for each contract
  equivalent       proves two contracts from the same signature compute the same function
  replaces         the same for a contract nobody vouches for: what it assumes has to be proved

A claim is proved if both solvers answer unsat on the same SMT-LIB text, or if the term rewriter
reduces it to a constant. The second kind never reaches a solver, rests on the rewriter in this
file, and is counted separately (Stats.rewritten). A claim is refused without asking a solver if it
fails on one of a few sample inputs; samples never prove anything.
"""
import collections
import contextlib
import functools
import hashlib
import itertools
import json
import random
import sys
from dataclasses import dataclass, field, replace

import z3

from pare_alive2 import noundef_gate
from . import fingerprint
from .schema import BULK, CALLS, COPIES, IEEE, full, global_name, guarded, results, straight, streams
from . import terms
from .solvers import CLOCK, EASY_MS, InBitwuzla, InZ3, Session, Unsupported, _entries, _linear_table, refute, smtlib  # noqa: F401
from .terms import SAMPLES, Builder, Term, crc32c_table, evaluate, evaluate_all, mask, more_than, run_terms, signed, table_value  # noqa: F401

TIMEOUT_MS = 60000
TOGETHER_MS = 1500  # for all that two versions of a function return, in one question
CHECK_SHARE = 0.6  # of that, for what a contract says about itself. What it does not get proved is dropped, and hardly ever missed
EARLY_SHARE = 0.7  # of that, to prove that a loop never leaves before its count. No other proof ever needed one that took longer
FIRST_MS = 100  # before lemmas and case splits are tried. Of the questions with a yes, one in twenty takes longer
SPLITS = 6  # case splits and changes of variables in one proof
STRICT_SMT = False  # True: both solvers also prove every step of the rewriter, and every goal as it was stated (strict.py)
STRICT_LOG = collections.Counter()  # what they said
PURSE, LAST_MS = 2, 50  # time limits spent on goals that stay open, and what each of the next ones gets. Of those none that was proved took longer
DEBT_MS, EASIEST_MS = 1500, 5  # when they have cost that much more, only what is next to free is still tried: nothing was ever proved after that
SEEDS = 120  # sample inputs per region that solvers come up with, at most
GRAFTS = 8  # samples that the values of an example are put into
LARGE = 80  # terms in a question from which on its general form is asked first
TEXTS = None  # put a list here to get the SMT-LIB text of every question both solvers closed
LOOK_MS, VISIT_MS, TERM_MS, VALUE_MS = 0.0003, 0.0006, 0.004, 0.00006  # what it costs to list a term, to rebuild it, to make one, and to work out its value for one
# sample, see solvers.CLOCK
FEW_VALUES = 20  # samples that cost as much as it does to begin with a term


@dataclass
class Stats:
    queries: int = 0  # sent to both solvers
    sampled: int = 0  # refused because a sample input contradicts them
    rewritten: int = 0  # closed by the term rewriter, or by an answer both solvers gave before
    failed: int = 0
    until: float = float("inf")  # when nothing more is asked, on solvers.CLOCK
    guess: bool = False  # more likely false than true: no smaller question is tried first
    moved: list = field(default_factory=list)  # symbols replaced on the way, with what stands for them

    def add(self, other):
        for what in ("queries", "sampled", "rewritten", "failed"):
            setattr(self, what, getattr(self, what) + getattr(other, what))


def closure(ts):
    """`terms.closure`, paid for."""
    out = terms.closure(ts)
    CLOCK.spend(LOOK_MS * len(out))
    return out


def _literals(b, hyps):
    """Hypotheses split at conjunctions, and the map term id -> truth value they fix. Of a choice of which one side is known
    to be false, the other side is left."""
    out, known, stack, choices, taken = [], {}, list(reversed(hyps)), [], set()  # `taken`: conjunctions, which can share their parts
    while stack or choices:
        if not stack:
            for h in choices:
                side = [x for x in (h.args if h.op == "or" else [b.inv(x) for x in b.inv(h).args]) if known.get(x.id) is None or known[x.id].val]
                if len(side) < 2:
                    choices.remove(h)
                    out.remove(h)
                    stack = side or [b.const(1, 0)]
                    break
            else:
                break
        h = stack.pop()
        if h.id in taken:
            continue
        if h.op == "and":
            taken.add(h.id)
            stack.extend(reversed(h.args))
        elif h.op == "xor" and b.inv(h).op == "or":  # neither side holds
            taken.add(h.id)
            stack.extend(b.inv(x) for x in reversed(b.inv(h).args))
        elif h.op == "const" and h.val:
            continue
        elif h.id not in known:
            out.append(h)
            if h.op == "or" or h.op == "xor" and b.inv(h).op == "and":
                choices.append(h)
            known[h.id] = b.const(1, 1)
            known[b.inv(h).id] = b.const(1, 0)
        elif not known[h.id].val:  # h and not h
            return [b.const(1, 0)], known
    for h in out:
        if h.op == "ult":  # x < y also settles x == y and y < x
            for t in (b.eq(*h.args), b.ult(*reversed(h.args))):
                if t.op != "const":
                    known.setdefault(t.id, b.const(1, 0))
                    known.setdefault(b.inv(t).id, b.const(1, 1))
    return out, known


_closure = closure


def _split_on(ts):
    """The condition of the largest `ite` in the terms: the best candidate for a case split."""
    best = None
    for t in closure(ts):
        if t.op == "ite" and t.w > 1 and t.args[0].op in ("ult", "slt", "eq0", "and", "or", "xor"):
            if best is None or t.id > best.id:
                best = t
    return best.args[0] if best is not None else None


def _learn(b, hyps, goal, moved=()):
    """A solver has just found values that meet the hypotheses and not the goal. As a sample they refute other goals."""
    asserts = [h for h in hyps if h.op != "const"] + ([b.inv(goal)] if goal.op != "const" else [])
    before = b.many
    if session(b).learned < SEEDS and session(b).new:  # whoever looks for claims can have made many more
        example = session(b).example(asserts, any(t.uses("lut") for t in asserts))
        for name, t in reversed(moved if example else ()):
            example.setdefault(name, run_terms([t], lambda s: example.get(s.val, 0), lambda *_: 0)[0])
        if example:
            b.seed([example])
        elif example is None:
            _graft(b, hyps, goal, session(b).values(asserts))
        session(b).learned += b.many - before


def _graft(b, hyps, goal, values):
    """What memory contains in the solver's example is not what it contains in a sample. But with the values of the example in it, some
    sample may show the same, and that is seen by working it out."""
    some = b.where(hyps)
    near = {t.val: values[t.val] for t in closure([goal]) if t.op == "sym" and t.val in values}
    bases = [row for j, row in enumerate(b.samples.rows) if some >> j & 1][-GRAFTS:]
    rows = [{**row, **new} for new in (near, values) for row in bases]
    good = Inputs(rows).where([*hyps, b.inv(goal)]) if rows else 0
    b.seed([row for j, row in enumerate(rows) if good >> j & 1][:2])


def session(b):
    if b.session is None:
        b.session = Session()
    return b.session


def _ask(b, hyps, goal, stats, limit):
    """'unsat' if both solvers refute hyps and not goal."""
    asserts = [h for h in hyps if h.op != "const" or not h.val] + ([b.inv(goal)] if goal.op != "const" else [])
    if not asserts:
        return "sat"
    r = "unknown"
    for exact in (False, True) if any(t.uses("lut") for t in asserts) else (False,):
        left = min(limit, TIMEOUT_MS, 1000 * stats.until - CLOCK.ms)
        if left < 1:
            return "unknown"
        try:
            r = session(b).refute(asserts, exact, int(left))
        except Unsupported:
            return "unknown"
        if r == "unsat":
            stats.queries += 1
            if TEXTS is not None:
                TEXTS.append(smtlib(asserts, exact))
            return r
    return r


def _checksum(goal):
    """Is it about mixed bits, where a shift is no division and an address is no distance?"""
    return goal.uses("lut") or goal.uses("xor") and any(t.op == "xor" and t.w > 1 for t in closure([goal]))


def _drop_base(b, hyps, goal, stats):
    """p + x < p + y is x < y when neither sum wraps. Rewrites every comparison for which the
    hypotheses prove that, so that pointer arithmetic turns into arithmetic on lengths."""
    found, clear, facts = {}, {}, []
    if _checksum(goal):
        return None
    for t in list(closure(hyps + [goal])):
        if t.op != "ult":
            continue
        x, y = (b._parts(a)[1] for a in t.args)
        for p in x:
            if p.op == "sym" and p.w == 64 and x[p] == 1 == y.get(p) and p not in t.args:
                for e in t.args:
                    if (e.id, p.id) not in clear:
                        above = b.inv(b.ult(e, p))
                        clear[e.id, p.id] = above in hyps or not falsified(b, hyps, above) and _ask(b, hyps, above, stats, FIRST_MS) == "unsat"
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
    if goal.op != "eq0" or not goal.uses("xor"):
        return False
    inputs, memo, plain = {}, {}, {}  # and term id -> (goes on in its operands, is a table, is a top bit, what is needed for it)

    def linear(t):  # t with every non-linear sub-term replaced by a fresh input. A checksum over many bytes is as deep as it is long
        stack = [t]
        while stack:
            t = stack[-1]
            if t.id in memo:
                stack.pop()
                continue
            a = t.args
            if t.id not in plain:
                ok = t.op in ("const", "xor", "ext", "zext", "sext", "concat")
                ok |= t.op == "and" and any(x.op == "const" for x in a)
                ok |= t.op == "ite" and b.xor(a[1], a[2]).op == "const"
                ok |= t.op == "lin" and len(a) == 1 and not t.val[0] and not t.val[1][0] & (t.val[1][0] - 1)
                table = t.op == "lut" and _linear_table(t) is not None  # only the narrow index matters
                top = t.op == "slt" and a[1].op == "const" and not a[1].val  # x < 0 is the top bit of x
                plain[t.id] = ok, table, top, _entries(t)[:1] if table else a[:1] if top else a if ok else ()
            ok, table, top, needs = plain[t.id]
            todo = [x for x in needs if x.id not in memo]
            if todo:
                stack += reversed(todo)
                continue
            if table:
                y = needs[0]
                memo[t.id] = b._again(t, [b.rebuild(a[0], {y.id: memo[y.id]}, {})])
            elif top:
                memo[t.id] = b.ext(memo[a[0].id], a[0].w - 1, 1)
            elif not ok:
                memo[t.id] = inputs[t.id] = b.sym(f"input{t.id}", t.w)
            else:
                memo[t.id] = b._again(t, [memo[x.id] for x in a]) if a else t
            stack.pop()
        return memo[t.id]

    x = linear(goal.args[0])
    if len(inputs) > 16 or "eq0" in {t.op for t in closure([x])}:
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


def _apart(b, hyps, goal, stats):
    """2^k * d is not 0, where a hypothesis x < y has the distance d or -d, if y needs no more than the bits that are
    left. So a pointer does not come back to its start before the count of a loop is reached."""
    if b.inv(goal).op != "eq0":
        return False
    d = b.inv(goal).args[0]
    c, atoms = b._parts(d)
    size = functools.reduce(lambda p, k: min(p, k & -k), [c or 1 << d.w, *atoms.values()], 1 << d.w)
    size = min(size, c & -c) if c else size
    for h in hyps:
        if h.op == "ult" and h.args[0].w == d.w:
            gap = b.sub(h.args[1], h.args[0])
            if d in (b.scale(gap, size), b.scale(gap, -size)):
                if size == 1:
                    return True
                small, about = b.ult(h.args[1], b.const(d.w, (1 << d.w) // size)), b.symbols(h.args[1])
                near = [x for x in hyps if b.symbols(x) <= about]
                if _ask(b, near, small, stats, FIRST_MS) == "unsat" or _ask(b, hyps, small, stats, FIRST_MS) == "unsat":
                    return True
    return False


def _alternatives(b, goal):
    """The statements one of which is enough."""
    out, stack, seen = [], [goal], set()
    while stack:
        t = stack.pop()
        if t.id in seen:  # they can share their parts
            continue
        seen.add(t.id)
        if t.op == "or":
            stack += t.args
        elif t.op == "xor" and b.inv(t).op == "and":
            stack += [b.inv(x) for x in b.inv(t).args]
        else:
            out.append(t)
    return out


def _all_of(goal):
    """The statements that have to hold for this one, in their order and each once."""
    out, stack, seen = [], [goal], set()
    while stack:
        t = stack.pop()
        if t.id not in seen:
            seen.add(t.id)
            if t.op == "and":
                stack.extend(reversed(t.args))
            else:
                out.append(t)
    return out


def by_truth_table(hyps, goal, most=12):
    """Does the goal hold whatever the conditions in it are? Every combination of them at once: a condition is a number
    with one bit for each. Hypotheses that say something about the same conditions rule out combinations."""
    logic = lambda t: t.op in ("and", "or", "xor", "ite") and all(a.w == 1 for a in t.args)  # noqa: E731
    if not logic(goal):
        return False

    def atoms(t):
        out, seen, stack = set(), set(), [t]
        while stack and len(out) <= most:
            t = stack.pop()
            if t.id not in seen:
                seen.add(t.id)
                stack += t.args if logic(t) else ()
                out |= set() if logic(t) or t.op == "const" else {t.id}
        return out
    names = atoms(goal)
    if len(names) > most:
        return False
    rows = (1 << (1 << len(names))) - 1
    known = {n: rows // ((1 << (1 << i)) + 1) << (1 << i) for i, n in enumerate(names)}

    def value(t):
        root, stack = t.id, [t]
        while stack:
            t = stack[-1]
            todo = [a for a in t.args if a.id not in known] if t.id not in known else ()
            if todo:
                stack += todo
                continue
            stack.pop()
            if t.id not in known:
                v = [known[a.id] for a in t.args]
                known[t.id] = (rows if t.val else 0) if t.op == "const" else v[0] & v[1] if t.op == "and" else v[0] | v[1] if t.op == "or" else \
                    functools.reduce(int.__xor__, v, rows if t.val else 0) if t.op == "xor" else v[0] & v[1] | (rows ^ v[0]) & v[2]
        return known[root]

    def about(t):  # nothing but these conditions
        seen, stack = set(), [t]
        while stack:
            t = stack.pop()
            if t.id not in seen:
                seen.add(t.id)
                if logic(t):
                    stack += t.args
                elif t.op != "const" and t.id not in names:
                    return False
        return True
    possible = rows
    for h in hyps:
        if logic(h) and about(h):
            possible &= value(h)
    return not possible & ~value(goal)


def _by_cases(b, hyps, goal, stats, splits, cond, briefly=False):
    """`briefly`: only if it is easy. Where it is, a case takes a few milliseconds and the goal as a whole more than anybody would wait."""
    until = stats.until
    try:
        for value in (cond, b.inv(cond)):
            fix, memo = _literals(b, [value])[1], {}
            stats.until = min(until, (CLOCK.ms + 3 * FIRST_MS) / 1000) if briefly else until
            if not _prove(b, [b.rebuild(h, fix, memo) for h in hyps] + [value], b.rebuild(goal, fix, memo), stats, splits - 1):
                return False
        return True
    finally:
        stats.until = until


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
                    _prove(b, hyps, short if t is goal else b.inv(short), stats, splits)):
                return True
    return False


def _free_products(b, hyps, goal):
    """Forget what a widened product is and keep only its largest value. Enough for carry chains,
    and it takes multiplication out of the query. Proving more general statements is sound."""
    known, facts = {}, []
    for t in closure(hyps + [goal]):
        if t.op == "mul" and all(a.op == "zext" for a in t.args):
            top = mask(t.args[0].args[0].w) * mask(t.args[1].args[0].w)
            if top <= mask(t.w):
                known[t.id] = b.sym(f"product{t.id}", t.w)
                facts.append(b.ule(known[t.id], b.const(t.w, top)))
    memo = {}
    return ([b.rebuild(h, known, memo) for h in hyps] + facts, b.rebuild(goal, known, memo)) if known else None


def _generalized(b, ts):
    """The same statements with every loop-invariant shift, mask, product, quotient or narrow sum
    replaced by a new symbol, the same one everywhere. If it holds for all values of the symbol, it
    holds for the term. This strips the bit arithmetic that produced a length or distance."""
    hard = ("shl", "lshr", "ashr", "mul", "udiv", "urem", "sdiv", "srem", "and", "or", "xor")
    varies, known = set(), {}
    for t in sorted(closure(ts), key=lambda t: t.id):
        if t.op == "sym" and t.val == "K" or any(a.id in varies for a in t.args):
            varies.add(t.id)
        elif t.w > 1 and (t.op in hard or t.op == "lin" and t.w < 64):
            known[t.id] = b.sym(f"some{t.id}", t.w)
    if not known:
        return None
    memo = {}
    return [b.rebuild(t, known, memo) for t in ts]


def _untangle(b, hyps, goal):
    """Replace 64-bit unknowns x by z - y or z + y (z fresh) as long as that shortens the sums.
    Each step is a bijection on the unknowns, so the query keeps its answer. Pointer bounds such
    as p + i + 1 < p + n become comparisons of single variables."""
    sums = {}
    for t in closure(hyps + [goal]):
        for a in t.args if t.op != "lin" else ():
            if a.w == 64 and a.op in ("lin", "sym"):
                sums[a.id] = {x: k if k < 1 << 63 else k - (1 << 64) for x, k in b._parts(a)[1].items()}
    sums = [{x: k for x, k in s.items() if x.op == "sym"} for s in sums.values()]
    steps = []
    for _ in range(6):
        alone, both, gone = collections.Counter(), collections.Counter(), collections.Counter()
        for s in sums:
            alone.update(s.keys())
            for x, y in itertools.permutations(s, 2) if len(s) <= 12 else ():
                both[x, y] += 1
                for sign in (1, -1):
                    gone[x, y, sign] += s[y] == sign * s[x]
        # Where x stands without y, the step adds y. Where y goes away, it helps.
        gain = lambda p: gone[p] + both[p[:2]] - alone[p[0]]  # noqa: E731
        best = min((p for p, n in gone.items() if n), key=lambda p: (-gain(p), p[0].id, p[1].id, -p[2]), default=None)
        if best is None or gain(best) <= 0:
            break
        x, y, sign = best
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


def _divided(b, ts):
    """A count is often (end - start) / c, or >> s. With D for that distance, c * Q + R for D and R < c, every quotient,
    remainder and multiple of a turn number is linear. Returns (what to replace, facts about Q and R, the symbol that is
    gone with what stands for it) for the first division, or None. Every D has such a Q and R, so what holds for all of
    them holds for D."""
    for t in sorted(closure(t for t in ts if t.uses("udiv", "ext")), key=lambda t: t.id):
        shift = t.op == "ext" and 0 < t.val <= 12 and t.w == t.args[0].w - t.val  # the size of an element, at most a page
        if not (shift or t.op == "udiv" and t.args[1].op == "const" and t.args[1].val) or t.args[0].w < 32 or t.args[0].op == "const":
            continue
        top, w = t.args[0], t.args[0].w
        c, atoms = 1 << t.val if shift else t.args[1].val, b._parts(top)[1]
        x = next((x for x, k in atoms.items() if x.op == "sym" and k in (1, mask(w)) and not any(x.id in b.symbols(y) for y in atoms if y is not x)), None)
        if x is None and shift:
            continue
        q, r = b.sym(f"quotient{t.id}", w), b.sym(f"rest{t.id}", w)
        fix = {t.id: b.ext(q, 0, t.w), b.zext(t, w).id: q, b.apply("urem", w, [top, b.const(w, c)]).id: r}
        facts, d = [b.ult(r, b.const(w, c)), b.ule(q, b.const(w, mask(w) // c))], b.add(b.scale(q, c), r)
        if x is None:
            return fix, facts, b.eq(top, d), None
        fix[x.id] = b.scale(b.sub(d, b.sub(top, b.scale(x, atoms[x]))), atoms[x])
        return fix, facts, None, (x.val, fix[x.id])
    return None


def _without_division(b, ts):
    """The statements with one division less, facts to assume with them, and what `_divided` replaced. Or None."""
    moved = _divided(b, ts)
    if moved is None:
        return None
    memo, (fix, facts, same, back) = {}, moved
    return [b.rebuild(t, fix, memo) for t in ts], facts + ([b.rebuild(same, fix, memo)] if same is not None else []), back


def falsified(b, hyps, goal):
    """A sample input that meets every hypothesis and not the goal."""
    left = ~b.truth(goal) & (1 << b.many) - 1
    for h in hyps:
        if not left:
            return False
        left &= b.truth(h)
    return bool(left)


def prove(b, hyps, goal, stats, splits=SPLITS, guess=None, limit=None):
    """hyps |- goal. Remembered per builder: terms never change, so an answer stays right. All the attempts at one goal
    together get the time limit of a single question, and half of it again if that helped to make it smaller. For a
    mere `guess` it is that many milliseconds. Goals that stay open share a purse: a false claim comes back in every
    variant of a contract, and once some have cost that much, each of the others gets a short look."""
    if goal.w != 1 or any(h.w != 1 for h in hyps):
        raise ValueError("only something that is true or false can be proved or assumed")
    key = frozenset(h.id for h in hyps), goal.id
    done, given = b.answers.get(key, (None, 0))
    left = PURSE * TIMEOUT_MS - b.wasted
    most = min(1.5 * TIMEOUT_MS, guess or float("inf"), limit or float("inf"), max(LAST_MS if left > -DEBT_MS else EASIEST_MS, left))
    if done is not None and (done.ok or given >= most):
        stats.add(done.stats)
        return done.ok
    mine = Stats()
    if goal.op != "const" and falsified(b, hyps, goal):
        mine.sampled = mine.failed = 1
        ok = False
    else:
        start = CLOCK.ms
        mine.until, mine.guess = (start + most) / 1000, guess is not None
        ok = _prove(b, hyps, goal, mine, splits)
        if ok and STRICT_SMT:
            b.judge(hyps, goal)
        b.wasted += 0 if ok else CLOCK.ms - start
    b.answers[key] = SelfCheck(ok, [], mine), most
    stats.add(mine)
    return ok


def _prove(b, hyps, goal, stats, splits):
    """hyps |- goal. Hypotheses are first used as rewriting facts. If the solvers do not answer in a
    short first round: change variables, split on `ite` conditions, cancel pointer bases, and only
    then spend the full time limit. Every step is itself a rewrite or two solver answers."""
    while True:
        if CLOCK.ms > 1000 * stats.until:
            return False
        hyps, known = _literals(b, hyps)
        goal = b.rebuild(goal, known, {})
        if goal.op == "const" and goal.val:
            stats.rewritten += 1
            return True
        if any(h.op == "const" for h in hyps):  # a false hypothesis
            return True
        if goal.op == "and" and splits:
            return all(_prove(b, hyps, g, stats, splits) for g in _all_of(goal))
        if by_truth_table(hyps, goal):
            stats.rewritten += 1
            return True
        if any(_apart(b, hyps, t, stats) for t in _alternatives(b, goal)):
            return True
        neg = b.inv(goal)
        if not (splits and goal.w == 1 and (goal.op == "or" or neg.op == "and")):
            break
        x, y = goal.args if goal.op == "or" else (b.inv(t) for t in neg.args)  # assume one side, show the other
        if y.op == "eq0":
            x, y = y, x
        hyps, goal = hyps + [b.inv(x)], y
    if _shifted(b, hyps, goal, stats):
        return True
    about = b.symbols(goal)
    plain = [h for h in hyps if h.op != "or"]  # facts under a condition are rarely needed and slow
    near = [h for h in plain if b.symbols(h) <= about]  # often enough, and a much smaller question
    general, r = None, "unknown"
    large = goal.op != "const" and not stats.guess and more_than(LARGE, [*hyps, goal])
    for some in (near, plain, hyps) if goal.op != "const" and not stats.guess else (hyps,):
        if some is hyps or len(some) < len(hyps):
            if large:
                form = _generalized(b, [*some, goal])
                if form and _ask(b, form[:-1], form[-1], stats, EASY_MS if some is near else FIRST_MS) == "unsat":
                    return True
                general = form if some is hyps else None
            r = _ask(b, some, goal, stats, FIRST_MS if some is not hyps else 3 * FIRST_MS)  # a no ends it here, and saves all that follows
            if r == "unsat":
                return True
            if r == "sat" and some is hyps:
                _learn(b, hyps, goal, stats.moved)
            if r == "unknown" and some is not hyps:
                break  # more hypotheses would not make it easier
    if r == "unknown" and splits:
        if _by_slices(b, goal, stats):
            return True
        moved = None if _checksum(goal) else _without_division(b, [*hyps, goal])
        if moved:
            stats.moved += [moved[2]] if moved[2] else []
            return _prove(b, moved[0][:-1] + moved[1], moved[0][-1], stats, splits - 1)
        product = _split_on([goal]) if goal.uses("mul") else None
        while product is not None and product.op in ("and", "or", "xor"):  # one part of the condition at a time
            product = product.args[0]
        if product is not None and _by_cases(b, hyps, goal, stats, splits, product):  # in each case it is often the same product
            return True
        choice = next((t for t in sorted(closure([goal, *plain]), key=lambda t: -t.id) if t.op == "ite" and t.w > 8 and t.args[0].op in ("ult", "slt")), None)
        choice = choice.args[0] if choice is not None and goal.op != "eq0" else None  # a count is often a minimum
        if splits == SPLITS and not stats.guess:
            if choice is not None and _by_cases(b, hyps, goal, stats, splits, choice, briefly=True):
                return True
            if _ask(b, plain, goal, stats, 10 * FIRST_MS) == "unsat":  # splitting would repeat most of the work in every case
                return True
        if choice is not None and _by_cases(b, hyps, goal, stats, splits, choice):
            return True
        if _ask(b, hyps, goal, stats, 3 * FIRST_MS) == "unsat":
            return True
        flat = _untangle(b, hyps, goal)
        if flat and _ask(b, *flat, stats, FIRST_MS) == "unsat":
            return True
        general = general or _generalized(b, [*hyps, goal])
        if general and _prove(b, general[:-1], general[-1], stats, min(splits - 1, 3)):
            return True
        free = _free_products(b, hyps, goal)
        if free and _prove(b, *free, stats, splits - 1):
            return True
        cond = _split_on([goal]) or _split_on(hyps)
        if cond is not None:
            return _by_cases(b, hyps, goal, stats, splits, cond)
        if _by_length(b, hyps, goal, stats, splits - 1):
            return True
        lighter = _drop_base(b, hyps, goal, stats) or (flat and _drop_base(b, *flat, stats))
        if lighter:
            return _prove(b, *lighter, stats, splits - 1)
    if r == "unknown":
        r = _ask(b, hyps, goal, stats, TIMEOUT_MS)
    stats.failed += r != "unsat"
    return r == "unsat"


def satisfiable(b, hyps):
    """Guards against a vacuous proof: the hypotheses must have a model. A sample that meets them is one."""
    hyps = [h for h in hyps if h.op != "const" or not h.val]
    return not hyps or falsified(b, hyps, b.const(1, 0)) or session(b).ask(InBitwuzla, hyps, False, TIMEOUT_MS) == "sat"


# -- memory --------------------------------------------------------------------------------------

class Memory:
    """A flat byte array plus an ordered log of guarded writes. No aliasing assumption is made:
    whether two accesses overlap is decided by their addresses.

    Log entries are (guard, address, value) for a store, (guard, address, length, byte of, what) for a
    bulk write, where `byte of` maps the distance from the address to the byte written there and `what`
    identifies it, and (guard, name) for "anything may have happened, the array is now `name`"."""

    def __init__(self, b, name, log=()):
        self.b, self.name, self.log = b, name, tuple(log)

    def _then(self, entry):
        guard = entry[0]
        return self if guard.op == "const" and not guard.val else Memory(self.b, self.name, self.log + (entry,))

    def write(self, guard, addr, value):
        return self._then((guard, addr, value))

    def fill(self, guard, addr, value, n):
        return self._then((guard, addr, n, lambda d: value, f"fill {value.id}"))

    def copy(self, guard, dst, src, n):
        """Every byte is read before any is written, so this is memmove. A memcpy is one too."""
        return self._then((guard, dst, n, lambda d: self.byte(self.b.add(src, d)), f"copy {src.id} {self.key()}"))

    def forget(self, guard, name):
        return self._then((guard, name))

    def again(self):
        """The memory another try at the same turn starts from."""
        return self

    def key(self):
        """Equal keys mean equal contents."""
        log = [[x if isinstance(x, str) else x.id for x in e if not callable(x)] for e in self.log]
        return hashlib.sha256(repr((self.name, log)).encode()).hexdigest()

    def byte(self, addr):
        b = self.b
        cases = []
        value = None
        for entry in reversed(self.log):
            guard = entry[0]
            if len(entry) == 2:
                got, hit = b.select(entry[1], addr), guard
            elif len(entry) == 5:
                d = b.sub(addr, entry[1])
                hit = b.and_(guard, b.ult(d, entry[2]))
                if hit.op == "const" and not hit.val:
                    continue
                got = entry[3](d)
            else:
                _, at, v = entry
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

    def compare(self, tag, w, guard, p, q, n, ordered):
        """Result of bcmp or memcmp, and what is known about it. Whether it is zero, and for memcmp its
        sign, depend on the bytes alone. Which nonzero number comes back is up to the C library, so
        that stays an unknown of this one call (`tag`)."""
        b = self.b
        name = f"{self.key()}:{p.id}:{q.id}:{n.id}"
        same, less, any_ = b.sym("same:" + name, 1), b.sym("less:" + name, 1), b.sym("nonzero:" + tag, w)
        zero = b.const(w, 0)
        facts = [b.inv(b.eq(any_, zero)), b.implies(b.or_(b.eq(p, q), b.eq(n, b.const(64, 0))), same)]
        if ordered:
            facts.append(b.eq(b.slt(any_, zero), less))
        return b.ite(same, zero, any_), [b.implies(guard, f) for f in facts]

    def find(self, guard, p, c, n):
        """memchr: (address or null, facts, bytes looked at). It stops at the first match."""
        b = self.b
        name = f"{self.key()}:{p.id}:{c.id}:{n.id}"
        found, at = b.sym("found:" + name, 1), b.sym("at:" + name, 64)
        fact = b.implies(b.and_(guard, found), b.and_(b.ult(at, n), b.eq(self.byte(b.add(p, at)), c)))
        return b.ite(found, b.add(p, at), b.const(64, 0)), [fact], b.ite(found, b.add(at, b.const(64, 1)), n)


class Unknowns(Memory):
    """Memory about which nothing is known: every load is a new unknown. Claims proved with it hold with
    any contents, and the terms stay small when a region reads back what it wrote."""

    def __init__(self, b):
        super().__init__(b, "M")
        self.count = 0

    def again(self):
        return Unknowns(self.b)

    def _next(self):
        self.count += 1  # numbered in program order, so that the same turn gives the same terms every time
        return f"unknown{self.count - 1}"

    def _new(self, w):
        return self.b.sym(self._next(), w)

    def _then(self, entry):
        return self

    def copy(self, guard, dst, src, n):
        return self

    def byte(self, addr):
        return self._new(8)

    def read(self, guard, addr, n):
        return self._new(8 * n)

    def key(self):
        return self._next()


# -- one builder for everything about a region ---------------------------------------------------

_shared = None


def builder():
    """The builder in use, or a new one. A term means the same whoever built it: its symbols are free, and what was proved
    about them holds for all their values. So a goal that two claims have in common is proved once."""
    return _shared if _shared is not None else _new_builder()


def _once(name):
    """A constructor of Builder that remembers what it made. Terms are unique and never change, so it would make the same again."""
    make = getattr(Builder, name)

    def run(self, x, y):
        key = x.id, y.id
        made = self.made[name]
        t = made.get(key)
        if t is None:
            t = made[key] = make(self, x, y)
        return t
    return run


class Inputs(terms.Inputs):
    """Samples that put their work on solvers.CLOCK."""

    def column(self, t):
        n, columns = len(self.rows), self.columns
        done = columns.get(t.id)
        if done is not None and len(done) == n:
            return done
        stack, paid = [t], 0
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
                paid += 8 * (n - have)
            else:
                todo = [a for a in x.args if len(columns.get(a.id, ())) < n]
                if todo:
                    stack.extend(todo)
                    continue
                below = [columns[a.id][have:] if have else columns[a.id] for a in x.args]
                new = [self.byte(row, x.val, at) for row, at in zip(self.rows[have:], below[0])] if x.op == "select" else evaluate_all(x.op, x.w, x.val, x.args, below)
                paid += n - have + FEW_VALUES
            columns[x.id] = [*old, *new] if have else new
            stack.pop()
        CLOCK.spend(VALUE_MS * paid)
        return columns[t.id]


class Paid(Builder):
    """A Builder that puts its work on solvers.CLOCK, and does no rewriting twice. Under STRICT_SMT it is not used: there, strict.Watched
    looks at every step."""
    ONCE = "and_", "or_", "eq", "ult"

    def __init__(self):
        super().__init__()
        self.samples = Inputs(self.samples.rows)
        self.paid = 0  # terms
        self.made, self.opposite, self.redone = {name: {} for name in self.ONCE}, {}, {}
        self.applied, self.numbers = {}, {}

    and_, or_, eq, ult = map(_once, ONCE)

    def const(self, w, v):
        t = self.numbers.get((w, v))
        if t is None:
            t = self.numbers[w, v] = Builder.const(self, w, v)
        return t

    def apply(self, op, w, a, flags=()):
        """As in Builder. A claim that is written out as a tree asks for the same few hundred terms millions of times."""
        key = op, w, "disjoint" in flags, *[x.id for x in a]
        t = self.applied.get(key)
        if t is None:
            t = self.applied[key] = Builder.apply(self, op, w, a, flags)
        return t

    def inv(self, a):
        t = self.opposite.get(a.id)
        if t is None:
            t = self.opposite[a.id] = Builder.inv(self, a)
        return t

    def _again(self, t, a):
        key = t.id, *[x.id for x in a]
        u = self.redone.get(key)
        if u is None:
            u = self.redone[key] = Builder._again(self, t, a)
        return u

    def rebuild(self, t, known, memo):
        """As in Builder, in the same order. What is older than all that is replaced is not looked into."""
        out = memo.get(t.id)
        if out is not None:
            return out
        first = min(known, default=self.count)
        if t.id < first:
            memo[t.id] = t
            return t
        stack, n = [t], len(memo)
        while stack:
            x = stack[-1]
            i = x.id
            if i in memo:
                stack.pop()
                continue
            if i in known or not x.args:
                memo[i] = known.get(i, x)
                stack.pop()
                continue
            a, todo, same = [], [], True
            for y in x.args:
                z = memo.get(y.id)
                if z is None:
                    if y.id < first:
                        z = memo[y.id] = y
                    else:
                        todo.append(y)
                        continue
                a.append(z)
                same = same and z is y
            if todo:
                stack += todo
                continue
            memo[i] = x if same else self._again(x, a)
            stack.pop()
        CLOCK.spend(VISIT_MS * (len(memo) - n) + TERM_MS * (self.count - self.paid))
        self.paid = self.count
        return memo[t.id]


def _new_builder():
    if not STRICT_SMT:
        return Paid()
    from . import strict
    return strict.Watched()


@contextlib.contextmanager
def _own_z3():
    """What Z3 says can depend on what else was made in the same context, and that must not be what somebody else needed."""
    shared, main = InZ3.shared, z3.z3._main_ctx
    InZ3.shared, z3.z3._main_ctx = [None, 0], None  # the second is for float_laws.py
    try:
        yield
    finally:
        InZ3.shared, z3.z3._main_ctx = shared, main


@contextlib.contextmanager
def one_builder():
    global _shared
    if _shared is not None:
        yield _shared
        return
    with _own_z3():
        _shared = _new_builder()
        try:
            yield _shared
            if STRICT_SMT:
                STRICT_LOG.update(_shared.audit())
        finally:  # nobody can ask for it any more. Its terms go now and do not wait for a garbage collection
            _shared.models.clear()
            _shared.session = None
            _shared = None


@contextlib.contextmanager
def aside(seconds=float("inf")):
    """For work about something else than what the builder in use is about: with a builder, solvers and a clock of its own. What comes
    out is the same whoever asks and whatever was done before, so it can be remembered. And whoever asked goes on in the same way
    whether it was worked out just now or looked up."""
    global _shared
    old, _shared = _shared, None
    try:
        with CLOCK.apart(), CLOCK.within(seconds), one_builder():
            yield
    finally:
        _shared = old


TOO_DEEP = "nested too deeply to be checked"


@contextlib.contextmanager
def deep():
    """Expression graphs can be deeper than Python's usual limit. What is deeper than this limit as well ends in a RecursionError, and whoever
    has to give an answer says then that nothing is proved."""
    old = sys.getrecursionlimit()
    sys.setrecursionlimit(max(old, 20000))
    try:
        yield
    finally:
        sys.setrecursionlimit(old)


def on_its_own(compare):
    """compare(b, ...) gets a new builder. Under STRICT_SMT its steps are proved as well, whatever it says."""
    @functools.wraps(compare)
    def run(*args, **more):
        with _own_z3() if _shared is None else contextlib.nullcontext():
            b = _new_builder()
            try:
                with deep():
                    verdict = compare(b, *args, **more)
            except RecursionError:
                verdict = Verdict(False, TOO_DEEP, Stats())
        if STRICT_SMT:
            STRICT_LOG.update(b.audit())
        return verdict
    return run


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
    left_out: list = field(default_factory=list)  # facts about the address of a global. True, but nobody is told


class Region:
    """A loop or a function without loops, over the terms of one builder."""

    def __init__(self, contract, b, tag="", args=None, discharged_disjoint=frozenset()):
        """`discharged_disjoint`: `or disjoint` nodes whose sides have no bit in common whatever anybody promised, as evis_contract.blackboard reads
        off their bounds. What follows anyway need not be among the facts of every question. To leave out a fact can only make less provable, so
        nothing rests on that list being right. Under STRICT_SMT it is not looked at."""
        self.c, self.b, self.tag = contract, b, tag
        self.nodes = contract["body"]["nodes"]
        self.phis = contract["body"].get("phis", [])
        self.args = args if args is not None else {}
        self.places = {}  # concrete runs only: addresses of globals and stack slots
        self.live = {}  # concrete runs of a nested loop only: values of its live-ins
        self.child = None  # concrete runs only: runs the region a call names
        self.outer = {}  # concrete runs only: values loaded outside the loop
        self.base = {}  # values that do not change during the loop
        self.kept = {i for i, g in contract["body"]["no_poison_facts"] if self.nodes[g].get("v") == "1"}  # always have a value, or the source would be undefined
        self.apart = frozenset() if STRICT_SMT else frozenset(i for i in discharged_disjoint if self.nodes[i]["op"] == "or")
        self.chosen = {}  # name of an undefined value -> the term it is taken to be, see `_equivalent_acyclic`

    def _leaf(self, i, n, frame):
        b, op, w, x = self.b, n["op"], n["w"], n.get("x")
        if op == "const":
            return b.const(w, int(n["v"]))
        if op == "arg":
            if x not in self.args:
                self.args[x] = b.sym(f"arg{x}", w)
            return self.args[x]
        if op == "global":
            name = global_name(self.c, x)
            return b.const(w, self.places[name]) if name in self.places else b.sym("global:" + name, w)
        if op == "undef":
            return self._any("undef", i, w, frame)
        if op == "opaque":
            return b.const(w, self.places[x]) if x in self.places else b.sym(f"{self.tag}opaque{x}", w)
        if op == "oload":
            return self.outer[x] if x in self.outer else b.sym(f"{self.tag}oload{x}", w)
        if op == "livein":
            if x in self.live:
                return self.live[x]
            d = self.c["live_ins"][x]["def"]
            return self.value(d, {}) if d is not None else b.sym(f"{self.tag}livein{x}", w)
        if frame is None or op not in frame:
            raise KeyError(f"{op} outside an iteration")
        return frame[op](x, w)

    def _any(self, what, i, w, frame, of=""):
        """Any value. Two nodes never share one, nor do two turns of a loop or two regions: nothing says that they are equal.
        The names tell which stay the same during a loop: those that do not start with "new_"."""
        name = self._any_name(what, i, w, frame, of)
        return self.chosen[name] if name in self.chosen else self.b.sym(name, w)

    def _any_name(self, what, i, w, frame, of=""):
        turn = frame.get("turn") if frame else None
        return f"{what}{i}.{w}{of}{self.tag}" if turn is None else f"new_{what}{i}.{w}{of}{self.tag}@{turn}"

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
                if n["op"] in IEEE:  # nothing is known about the number, only what it was computed from
                    memo[j] = self._any("float", j, n["w"], frame, "".join(f":{x.id}" for x in a))
                elif n["op"] == "freeze":  # like an undefined value where there is none to freeze
                    gone, name = self.no_value(n["a"][0], memo, frame), self._any_name("undef", j, n["w"], frame)
                    memo[j] = self.b.ite(gone, self.chosen[name], a[0]) if gone is not None and name in self.chosen else self.b.frozen(a[0], gone, name)
                else:
                    memo[j] = self.b.apply(n["op"], n["w"], a, n.get("f", ()))
            else:
                v = self._leaf(j, n, frame)
                if n["op"] in ("phi", "load", "iter", "exit", "loopout", "mem_result", "call_exit", "call_out", "undef"):
                    memo[j] = v
                else:
                    self.base[j] = v
        return memo[i] if i in memo else self.base[i]

    def no_value(self, i, memo, frame):
        """When may the source leave the value of node i open? One bit, or None for never. Loads, arguments and results of calls count as
        values: a symbol stands for whatever is there. Of what the contract does not explain (`opaque`), only the address of a stack slot is one."""
        b, gone, stack = self.b, {}, [i]
        while stack:
            j = stack[-1]
            n = self.nodes[j]
            if j in gone:
                stack.pop()
                continue
            if n["op"] in IEEE or n["op"] in ("undef", "loopout") or n["op"] == "opaque" and self.c["body"]["opaque"][n["x"]] != "alloca":  # nnan and ninf are promises as well
                gone[j] = b.const(1, 1)
            elif "a" not in n and noundef_gate.promised(self.c, j) is False:  # an argument, a load, a result or a phi that nobody says is initialized
                gone[j] = b.const(1, 1)
            elif n["op"] == "livein":
                d = self.c["live_ins"][n["x"]]["def"] if n["x"] not in self.live else None
                gone[j] = None if d is None else self.no_value(d, {}, None)
            elif "a" not in n or n["op"] == "freeze":
                gone[j] = None
            else:
                todo = [k for k in n["a"] if k not in gone]
                if todo:
                    stack += todo
                    continue
                kept = frame is not None and j in self.kept  # facts that hold under a condition are left to the solvers
                gone[j] = None if kept else b.no_value(n["op"], n["w"], [self.value(k, memo, frame) for k in n["a"]], [gone[k] for k in n["a"]], n.get("f", ()))
            stack.pop()
        return gone[i]

    def flags_hold(self, i, memo, frame):
        n = self.nodes[i]
        a = [self.value(k, memo, frame) for k in n["a"]]
        return self.b.no_poison(n["op"], n["w"], a, n.get("f", ()))

    def step(self, phis, k, memory):
        """One turn from phi values `phis` at iteration number `k`, or a whole function."""
        c, b = self.c, self.b
        memo, loads, calls = {}, {}, {}
        frame = {"phi": lambda x, w: phis[x], "iter": lambda x, w: k, "load": lambda x, w: loads[x], "mem_result": lambda x, w: loads[x],
                 "call_exit": lambda x, w: calls["call_exit", x], "call_out": lambda x, w: calls["call_out", x], "turn": k.id if k is not None else None}
        reads, writes, exits, known = [], [], [None] * len(c["exits"]), []
        ranges = c["footprint"]["ranges"]
        events = [(e["ord"], 0, i) for i, e in enumerate(c["effects"])] + [(x["ord"], 1, i) for i, x in enumerate(c["exits"])]
        for _, is_exit, i in sorted(events):
            if is_exit:
                exits[i] = self.value(c["exits"][i]["cond"], memo, frame)
                continue
            e = c["effects"][i]
            kind = e["kind"]
            guard = self.value(e["guard"], memo, frame)
            if kind in CALLS:
                memory = self._call(i, e, guard, [self.value(a, memo, frame) for a in e["args"]], calls, k, memory)
                if e["writes"]:
                    writes.append((guard, None, None, i))
                if e["reads"]:
                    reads.append((guard, None, None, i))
                continue
            if ranges[i]["kind"] == "lut":
                g = c["globals"][e["global"]]
                off = self.value(e["object_offset"], memo, frame)
                loads[i] = (b.lut(bytes.fromhex(g["bytes"]), e["bytes"], off) if g["bytes"] is not None
                            else b.sym(f"{self.tag}table{e['global']}_{off.id}", 8 * e["bytes"]))
                continue
            at = [self.value(s.addr, memo, frame) for s in streams(e, ranges[i])]
            if kind == "load":
                loads[i] = memory.read(guard, at[0], e["bytes"])
                reads.append((guard, at[0], e["bytes"], i))
                continue
            if kind == "store":
                v = self.value(e["value"], memo, frame)
                memory = memory.write(guard, at[0], v)
                writes.append((guard, at[0], v, i))
                continue
            n = self.value(e["len"], memo, frame)
            if kind in COPIES:
                if kind == "bulk_copy_disjoint":  # anything else is undefined behaviour in the source
                    apart = b.and_(b.ule(n, b.sub(at[0], at[1])), b.ule(n, b.sub(at[1], at[0])))
                    known.append(b.implies(guard, b.or_(b.eq(at[0], at[1]), apart)))
                memory = memory.copy(guard, at[0], at[1], n)
                reads.append((guard, at[1], n, i))
            elif kind == "bulk_fill":
                memory = memory.fill(guard, at[0], self.value(e["val"], memo, frame), n)
            elif kind == "mem_compare":
                tag = f"{self.tag}{i}@{k.id if k is not None else 0}"
                loads[i], more = memory.compare(tag, self.nodes[e["value"]]["w"], guard, *at, n, e["ordered"])
                known += more
                reads += [(guard, p, n, i) for p in at]
            else:
                loads[i], more, seen = memory.find(guard, at[0], self.value(e["val"], memo, frame), n)
                known += more
                reads.append((guard, at[0], seen, i))
            if kind in BULK:
                writes.append((guard, at[0], n, i))
        facts = [b.implies(self.value(g, memo, frame), self.flags_hold(n, memo, frame)) for n, g in c["body"]["no_poison_facts"] if n not in self.apart]
        facts += [b.implies(self.value(g, memo, frame), self.value(n, memo, frame)) for n, g in c["body"]["assumes"]] + known
        # Where a constant table sits in memory never matters: its loads are not memory reads here.
        where = [any(t.op == "sym" and t.val.startswith("global:") for t in closure([f])) for f in facts]
        facts, left_out = ([f for f, x in zip(facts, where) if x == about] for about in (False, True))
        self.frame = frame
        back = self.value(c["body"]["backedge"], memo, frame) if c["kind"] == "loop" else b.const(1, 0)
        return Step(memo, memory, reads, writes, exits, back, [self.value(p["next"], memo, frame) for p in self.phis], facts, left_out)

    def _call(self, i, e, guard, args, calls, k, memory):
        """A nested loop or a called function runs. All that is assumed: it leaves by one of its exits. Its
        results and, if it may write, all of memory are unknown afterwards, whatever objects are named. So
        nothing moves across it. A concrete run asks for the real thing."""
        b = self.b
        here = results(e)
        if self.child is not None:
            if guard.op != "const":
                raise Unsupported("an undefined value decides whether something is called")
            if guard.val and any(a.op != "const" for a in args):
                raise Unsupported("the address of a global variable is passed on, but `places` does not say where it is")
            got = self.child(e, [a.val for a in args], memory) if guard.val else [0] * len(here)
            for n, v in zip(here, got):
                calls[self.nodes[n]["op"], self.nodes[n]["x"]] = b.const(self.nodes[n]["w"], v)
            return memory
        when = f"{self.tag}{i}@{k.id if k is not None else 0}"
        for n in here:
            op, x = self.nodes[n]["op"], self.nodes[n]["x"]
            calls[op, x] = b.sym(f"{op}{x}:{when}", self.nodes[n]["w"])
        return memory.forget(guard, f"after_{''.join(ch if ch.isalnum() else '_' for ch in when)}") if e["writes"] else memory

    def entry_hypotheses(self):
        b, out = self.b, [self.value(i, {}) for i in self.c["body"]["entry_conditions"]]
        fn = self.c.get("function", {})
        if self.c["kind"] == "loop" and fn.get("complete") and fn["enter"] is not None:
            out.append(self.value(fn["enter"], {}))
        for i, a in enumerate(self.c.get("args") or fn.get("args", ())):
            if i in self.args:
                out += self._argument_facts(a, self.args[i])
        for i, v in enumerate(self.c.get("live_ins", ())):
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

    def counts(self, conditional=False):
        """exit number -> count. Counts that hold only under a condition are left out unless asked for."""
        out = {}
        for i, x in enumerate(self.c["trip"]["counted_exits"]):
            t = self.value(x["count"], {})
            if t.w <= 64 and (conditional or x["requires"] is None):
                out[i] = self.b.zext(t, 64)
        return out

    def conditions(self):
        """What the conditional counts need to be true on entry."""
        return [self.value(x["requires"], {}) for x in self.c["trip"]["counted_exits"] if x["requires"] is not None]

    def seed(self, tried, memory):
        """Give the builder the inputs that met every condition in a `fingerprint.Trial`."""
        claims = self.claims(self.b.sym("K", 64)) if self.phis else {}
        s = self.step([claims.get(i, t) for i, t in enumerate(self.symbols())], self.b.sym("K", 64) if self.c["kind"] == "loop" else None, memory)
        self.b.seed(tried.seeds(lambda n: self.value(n, s.memo, self.frame)))

    def symbols(self, prefix="s"):
        return [self.b.sym(f"{self.tag}{prefix}{i}", self.nodes[p["node"]]["w"]) for i, p in enumerate(self.phis)]


Loop = Region


@dataclass
class Invariant:
    affine: set
    counted: set
    phis: list
    hyps: list
    step: Step
    k: Term


def _never(b, entry, hyps, k, value, stats):
    """The hypotheses cannot all hold when k has this value (a term that does not contain k)."""
    fix, memo = {k.id: value}, {}
    at = [b.rebuild(h, fix, memo) for h in hyps]
    if more_than(LARGE, at) and not falsified(b, at, b.const(1, 0)):
        general = _generalized(b, [*hyps, b.zext(value, 128)])  # before k is gone, so that what depends on it stays
        if general:
            memo = {}
            if _ask(b, [b.rebuild(h, {k.id: b.ext(general[-1], 0, 64)}, memo) for h in general[:-1]], b.const(1, 0), stats, FIRST_MS) == "unsat":
                return True
    moved = _without_division(b, [value, *at, *entry])
    if moved:
        at, entry = moved[0][1:len(at) + 1] + moved[1], moved[0][len(at) + 1:] + moved[1]
    if falsified(b, at, b.const(1, 0)):
        stats.sampled += 1
        return False
    # Usually one test alone is impossible there, given what is known on entry.
    hard = 0
    for h in _literals(b, at)[0]:
        if h.op == "const":
            return True
        if h.op != "or" and h not in entry and hard < 2:
            r = _ask(b, entry + [h], b.const(1, 0), stats, FIRST_MS)
            hard += r == "unknown"
            if r == "unsat":
                return True
    return prove(b, at, b.const(1, 0), stats)


def induct(loop, stats, k=None, memory=None, conditional=False, wrong=()):
    """Largest set of LLVM's affine and trip-count claims that is inductive (Houdini style).

    Claims: phi_i = start_i + K*step_i, and K <= count_e for every counted exit e. With `conditional`,
    counts that need a condition are claimed too, and the hypotheses contain those conditions. Claims in `wrong`
    are not even tried."""
    b = loop.b
    k = k if k is not None else b.sym("K", 64)
    memory = memory or Memory(b, "M")
    zero, one = b.const(64, 0), b.const(64, 1)
    entry = loop.entry_hypotheses() + (loop.conditions() if conditional else [])
    at0 = loop.claims(zero)
    affine = {i for i in at0 if ("affine", i) not in wrong and prove(b, entry, b.eq(at0[i], loop.value(loop.phis[i]["init"], {})), stats)}
    counts = loop.counts(conditional)
    counted = {i for i in counts if ("count", i) not in wrong}
    while True:
        now, then = loop.claims(k), loop.claims(b.add(k, one))
        phis = [now[i] if i in affine else s for i, s in enumerate(loop.symbols())]
        step = loop.step(phis, k, memory.again())
        hyps = entry + [b.ule(k, counts[i]) for i in sorted(counted)] + step.facts
        bad_a = {i for i in affine if not prove(b, hyps + [step.back], b.eq(step.next[i], then[i]), stats)}
        # K <= count holds now. If another turn were impossible at K = count, then K < count in every turn
        # that is followed by one, and so K + 1 <= count.
        bad_c = {i for i in counted if not _never(b, entry, hyps + [step.back], k, counts[i], stats)}
        if not bad_a and not bad_c:
            return Invariant(affine, counted, phis, hyps, step, k)
        affine -= bad_a
        counted -= bad_c


@dataclass
class SelfCheck:
    ok: bool
    problems: list
    stats: Stats
    lost: list = field(default_factory=list)  # the claims behind the problems, for `settle`


def trial(contract):
    """What samples say about a contract, or None if it cannot be run."""
    return _trial(json.dumps(contract, sort_keys=True))


@functools.lru_cache(8)
def _trial(text):
    try:
        return fingerprint.Trial(json.loads(text))
    except (KeyError, ValueError, OverflowError, MemoryError):
        return None


_checks = {}  # what `check_self` found out


def _check_key(contract):
    """Everything that the answer depends on: all of the contract, byte for byte, and the limits."""
    return hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest(), TIMEOUT_MS, STRICT_SMT


def check_self(contract):
    """Prove what the contract says about itself: strides, trip counts, footprints, exits. It is done once for each contract: the
    answer is kept under the digest of the whole contract, so one with any other word in it is checked again."""
    key = _check_key(contract)
    if key not in _checks:
        with aside():
            r = _check_self(contract)
        if r.problems == [TOO_DEEP]:  # that depends on who asks
            return r
        _keep(key, r)
    r = _checks[key]
    return SelfCheck(r.ok, list(r.problems), replace(r.stats), list(r.lost))


def check_here(contract, discharged_disjoint=frozenset()):
    """`check_self` with the builder in use, whether the answer is known or not. For the region that all the work to come is about:
    most of what is proved here is needed again. `discharged_disjoint` as for `Region`: if it does not work without those facts, it is done once
    more with them, so that the answer is the one of `check_self`."""
    r = _check_self(contract, discharged_disjoint)
    if discharged_disjoint and not r.ok and not STRICT_SMT:
        r = _check_self(contract)
    if r.problems != [TOO_DEEP]:
        _keep(_check_key(contract), r)
    return r


def _keep(key, r):
    while len(_checks) >= 1000:
        del _checks[next(iter(_checks))]
    _checks[key] = r


@contextlib.contextmanager
def _sooner(share):
    """Until the end of this, proofs have only this share of the time limit."""
    global TIMEOUT_MS
    old, TIMEOUT_MS = TIMEOUT_MS, share * TIMEOUT_MS
    try:
        yield
    finally:
        TIMEOUT_MS = old


def _check_self(contract, discharged_disjoint=frozenset()):
    try:
        with deep():
            return _check_twice(contract, discharged_disjoint)
    except RecursionError:  # no reason for a worker to die, and with it all that it was asked
        return SelfCheck(False, [TOO_DEEP], Stats(), [("run",)])


def _check_twice(contract, discharged_disjoint):
    """First with unknown memory contents, and if that is not enough with every load and store in order."""
    with one_builder(), _sooner(CHECK_SHARE):
        r = _check(contract, Unknowns, discharged_disjoint)
        if r.ok or not any(e["kind"] != "load" for e in contract["effects"]) and not any(n["op"] == "mem_result" for n in contract["body"]["nodes"]):
            return r
        if r.lost and not any(what in ("affine", "count", "early", "footprint", "trip") for what, *_ in r.lost):
            return r
        again = _check(contract, lambda b: Memory(b, "M"), discharged_disjoint)
    again.stats.queries += r.stats.queries
    again.stats.rewritten += r.stats.rewritten
    return again


def _check(contract, memory, discharged_disjoint=frozenset()):
    b, stats, problems, lost = builder(), Stats(), [], []
    tried = trial(contract)
    wrong = tried.wrong if tried else set()

    def problem(text, *claim):
        problems.append(text)
        lost.append(claim)

    region = Region(contract, b, discharged_disjoint=discharged_disjoint)
    if tried and tried.rows:
        region.seed(tried, memory(b))
    if contract["kind"] != "loop":
        step = region.step([], None, memory(b))
        hyps, k = region.entry_hypotheses() + step.facts, None
        if not satisfiable(b, hyps):
            problem("hypotheses are contradictory", "hypotheses")
        for text in _concrete_problems(contract):
            problem(text, "run")
    else:
        inv = induct(region, stats, memory=memory(b), conditional=True, wrong=wrong)
        step, hyps, k = inv.step, inv.hyps, inv.k
        if not satisfiable(b, hyps):
            problem("hypotheses are contradictory", "hypotheses")
        for i, p in enumerate(region.phis):
            if p["affine"] and i not in inv.affine:
                problem(f"phi {i}: affine claim not inductive", "affine", i)
        _count_problems(region, inv, stats, problem, wrong)
    # Exactly one way out, or on to the next turn: nothing is left over that the contract does not mention.
    ways = [*step.exits, step.back] if contract["kind"] == "loop" else step.exits
    if ("exits",) in wrong or not prove(b, hyps, _exactly_one(b, ways), stats):
        problem("exits overlap or leave a case out", "exits")
    for i, (e, r) in enumerate(zip(contract["effects"], contract["footprint"]["ranges"])):
        guard = region.value(e["guard"], step.memo, region.frame)
        if e["kind"] in CALLS:
            outs = [region.value(x, step.memo, region.frame) for x in e["exits"]]
            once = [b.implies(x, b.inv(b.any(outs[:j]))) for j, x in enumerate(outs)]
            if not prove(b, hyps, b.all([b.eq(b.any(outs), guard), *once]), stats):
                problem(f"effect {i}: a {'nested loop' if e['kind'] == 'loop_call' else 'called function'} that does not leave exactly once", "exits")
        for j, s in enumerate(streams(e, r)):
            if ("footprint", i, j) in wrong or not all(prove(b, hyps + more, goal, stats) for more, goal in _footprint_goals(region, step, k, guard, e, s)):
                problem(f"effect {i}: {s.range['kind']} footprint not proved", "footprint", i, j)
    return SelfCheck(not problems, problems, stats, lost)


def settle(contract, rounds=3, check=None):
    """(contract, its self check, claims dropped): the contract without the claims that cannot be proved.
    A dropped claim is gone from the result, not marked: a stride becomes unknown, a loop without a
    provable count becomes transition_only, a footprint opaque_addr. What the region computes is never
    touched. If the check still fails, the returned check says so and the contract is of no use."""
    dropped = []
    with one_builder():
        for _ in range(rounds):
            checked = (check or check_self)(contract)
            if checked.ok or any(what in ("hypotheses", "exits", "run") for what, *_ in checked.lost):
                break
            contract = _without(contract, checked.lost)
            dropped += checked.problems
    return contract, checked, dropped


def _without(contract, lost):
    c = dict(contract)
    lost = set(lost)
    ranges = [dict(r, second=dict(r["second"])) if "second" in r else dict(r) for r in c["footprint"]["ranges"]]
    for what, i, *more in (x for x in lost if x[0] == "footprint"):
        r = ranges[i] if not more[0] else ranges[i]["second"]
        if r["kind"] == "lut":  # still inside the table, or the source is undefined; what is read is unknown
            r["kind"] = "bounded_object"
        else:
            for k in ("base", "start", "stride", "lo", "hi"):
                r[k] = None
            r.update(kind="opaque_addr", is_affine=False, extent_proved=False)
    c["footprint"] = dict(c["footprint"], ranges=ranges)
    if c["kind"] != "loop":
        return c
    phis = [dict(p, affine=None) if ("affine", i) in lost else p for i, p in enumerate(c["body"]["phis"])]
    c["body"] = dict(c["body"], phis=phis)
    old = c["trip"]["counted_exits"]
    exits = [dict(x, exact=x["exact"] and ("early", i) not in lost) for i, x in enumerate(old) if ("count", i) not in lost]
    bounded = any(x["requires"] is None for x in exits)
    trip = c["trip"] = dict(c["trip"], counted_exits=exits, trip_kind="counted" if bounded else "transition_only", trip_bounded=bounded)
    if exits != old or any(what == "trip" for what, *_ in lost):
        trip.update(exact=None, symbolic_max=None, constant_max=None)
    for r in ranges:
        for x in (r, r.get("second", {})):
            if x.get("kind") == "affine":
                x["extent_proved"] = trip["trip_bounded"]
    return c


def _exactly_one(b, ts):
    one, none = b.const(1, 0), b.const(1, 1)
    for t in ts:
        one, none = b.ite(t, none, one), b.and_(none, b.inv(t))
    return one


def _count_problems(region, inv, stats, problem, wrong=()):
    b, k, contract = region.b, inv.k, region.c
    counts = region.counts(conditional=True)
    for i, x in enumerate(contract["trip"]["counted_exits"]):
        if i not in inv.counted:
            problem(f"exit block {x['block']}: count not inductive", "count", i)
            continue
        edges = [j for j, e in enumerate(contract["exits"]) if e["from_block"] == x["block"]]
        leaves = b.any(inv.step.exits[j] for j in edges)
        early = b.any(inv.step.exits[j] for j, e in enumerate(contract["exits"]) if j not in edges)
        entry = region.entry_hypotheses() + region.conditions()
        if not x["exact"]:
            if not _never(b, entry, inv.hyps + [inv.step.back], k, counts[i], stats):
                problem(f"exit block {x['block']}: loop may continue past its bound", "count", i)
            continue
        if not _never(b, entry, inv.hyps + [b.inv(leaves), b.inv(early)], k, counts[i], stats):
            problem(f"exit block {x['block']}: loop may continue past its count", "count", i)
        if ("early", i) in wrong or not prove(b, [*inv.hyps, b.ult(k, counts[i])], b.inv(leaves), stats, limit=EARLY_SHARE * TIMEOUT_MS):
            problem(f"exit block {x['block']}: may exit before its count", "early", i)
    # The summary of the whole loop has to follow from the exits.
    trip, wide = contract["trip"], lambda n: b.zext(region.value(n, {}), 64)
    if trip["symbolic_max"] is not None and (("trip", "symbolic_max") in wrong or not prove(b, inv.hyps, b.ule(k, wide(trip["symbolic_max"])), stats)):
        problem("symbolic_max: more turns are possible", "trip")
    if trip["constant_max"] is not None and (("trip", "constant_max") in wrong or not prove(b, inv.hyps, b.ule(k, b.const(64, int(trip["constant_max"]))), stats)):
        problem("constant_max: more turns are possible", "trip")
    if trip["exact"] is not None and not (len(contract["exits"]) == 1 and [(x["exact"], x["requires"]) for x in trip["counted_exits"]] == [(True, None)] and
                                          prove(b, inv.hyps, b.eq(wide(trip["exact"]), counts[0]), stats)):
        problem("exact: not the count of the only exit", "trip")


def _footprint_goals(region, step, k, guard, e, s):
    """What a footprint record claims, as (extra hypotheses, goal) pairs. Records of kind in_object and
    monotonic_cursor claim nothing about the region as a whole, opaque_addr claims nothing at all."""
    b, r, kind = region.b, s.range, s.range["kind"]
    at = lambda n: region.value(n, step.memo, region.frame)  # noqa: E731
    addr = at(s.addr)
    base = at(r["base"]) if r.get("base") is not None else b.const(64, 0)
    if kind in ("affine", "invariant"):
        where = b.add(base, at(r["start"]))
        if kind == "affine":
            where = b.add(where, b.mul(at(r["stride"]), k))
        elif not (region.nodes[r["stride"]]["op"] == "const" and region.nodes[r["stride"]]["v"] == "0"):
            return [([], b.const(1, 0))]
        return [([guard], b.eq(addr, where))]
    if kind == "bounded_range":
        d = b.sub(addr, base)
        return [([guard], b.and_(b.ule(b.const(64, r["offset_lo"]), d), b.ule(d, b.const(64, r["offset_hi"] - s.size))))]
    if kind == "lut":
        off = at(s.offset)
        name = global_name(region.c, s.glob)
        return [([guard], b.ule(off, b.const(64, r["offset_hi"] - s.size))), ([guard], b.eq(addr, b.add(b.sym("global:" + name, 64), off)))]
    if kind == "bounded_symbolic":
        index, bound = at(r["index"]), at(r["bound"])
        return [([guard], b.eq(addr, b.add(b.add(base, at(r["start"])), b.scale(index, r["scale"])))),
                ([guard], b.ule(index, bound) if r["inclusive"] else b.ult(index, bound))]
    if kind == "monotonic_cursor":
        p = region.phis[r["cursor_phi"]]
        now, then = at(p["node"]), at(p["next"])
        return [([guard], b.eq(addr, b.add(b.add(base, at(r["start"])), b.scale(now, r["scale"])))),
                ([step.back], b.ule(b.sub(then, now), b.const(64, r["max_advance"])))]
    if kind == "in_object":
        return [([guard], b.eq(addr, b.add(base, at(r["start"]))))]
    return []  # bounded_object: outside the object is undefined behaviour in the source


class Dream(dict):
    """Memory that makes up a byte the first time it is looked at."""

    def __init__(self, seed):
        super().__init__()
        self.seed = seed

    def __missing__(self, addr):
        self[addr] = random.Random(f"{self.seed}:{addr}").getrandbits(8)
        return self[addr]


def _anything(nodes, seed):
    """Stands in for every region that is called: leaves by some exit, with some results, and if it may write
    leaves other memory behind."""
    rng = random.Random(f"calls:{seed}")

    def child(e, values, memory):
        way = rng.randrange(len(e["selectors"]) + 1)
        if e["writes"]:
            memory.data = Dream(f"{seed}:{rng.random()}")
        given = results(e)[len(e["selectors"]):]
        return [int(way == i) for i in range(len(e["selectors"]))] + [rng.getrandbits(nodes[n]["w"]) >> rng.choice((0, nodes[n]["w"] // 2)) for n in given]
    return child


def _concrete_problems(contract, runs=4):
    """Execute a function on made-up inputs. Its exits and footprints must hold on numbers too: this does
    not go through the solvers, so it also catches a mistake in how a claim is posed."""
    problems = []
    for j in range(runs):
        b = Builder()
        region = Region(contract, b, "", {i: b.const(a["w"], b.sample(j, [b.sym(f"arg{i}", a["w"])])[0]) for i, a in enumerate(contract["args"]) if a["w"]})
        region.child = _anything(region.nodes, j)
        for x, name in enumerate(contract["body"]["opaque"]):
            region.places[x] = 0x7FFF00000000 + 0x10000 * x
        for x in range(len(contract["globals"])):
            region.places[global_name(contract, x)] = 0x555500000000 + 0x1000000 * x
        try:
            step = region.step([], None, ConcreteMemory(b, Dream(j)))
        except (Unsupported, OverflowError):
            continue  # a length no machine has
        if any(t.op != "const" for t in region.entry_hypotheses() + step.facts + step.exits + [region.value(e["guard"], step.memo, region.frame) for e in contract["effects"]]):
            continue  # depends on an undefined value
        if not all(t.val for t in region.entry_hypotheses() + step.facts):
            continue  # undefined behaviour in the source
        if sum(t.val for t in step.exits) != 1:
            problems.append(f"run {j}: {sum(t.val for t in step.exits)} exits taken")
        for i, (e, r) in enumerate(zip(contract["effects"], contract["footprint"]["ranges"])):
            guard = region.value(e["guard"], step.memo, region.frame)
            for s in streams(e, r):
                for more, goal in _footprint_goals(region, step, None, guard, e, s) if s.range["kind"] != "lut" else ():
                    if all(t.val for t in more) and not goal.val:
                        problems.append(f"run {j}: effect {i}: {s.range['kind']} footprint is wrong")
    return problems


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
            {"exit": lambda x, w: b.const(1, 0), "loopout": lambda x, w: b.sym(f"undef_out{x}.{w}{loop.tag}", w)}
    ends = [(loop.value(e["guard"], memo, frame), e) for e in fn["ends"]]
    rets = [(g, [loop.value(v, memo, frame) for v in e["values"]]) for g, e in ends if e["kind"] == "return"]
    values = list(rets[-1][1]) if rets else []
    for g, vs in reversed(rets[:-1]):
        values = [b.ite(g, x, y) for x, y in zip(vs, values)]
    return b.any(g for g, _ in rets), values


def _touched(b, accesses, x):
    return b.any(b.and_(a[0], b.ult(b.sub(x, a[1]), b.const(64, a[2]) if isinstance(a[2], int) else a[2])) for a in accesses)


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


def _returns(region, step):
    """(returns?, values) of an acyclic region."""
    b, exits = region.b, region.c["exits"]
    rets = [(step.exits[i], [region.value(v, step.memo, region.frame) for v in exits[i]["values"]]) for i in region.c["returns"]]
    values = list(rets[-1][1])
    for g, vs in reversed(rets[:-1]):
        values = [b.ite(g, x, y) for x, y in zip(vs, values)]
    return b.any(g for g, _ in rets), values


def _stack(region, step):
    """Stack slots nobody else can know the address of: it goes into addresses of loads and stores and
    nowhere else. Returns facts (accesses elsewhere miss the slot, accesses to it stay inside) and the
    slots as (address, size)."""
    b, c, nodes = region.b, region.c, region.nodes
    facts, slots = [], []
    at = lambda n: region.value(n, step.memo, region.frame)  # noqa: E731
    for o in c["objects"]:
        if o["kind"] != "alloca" or "opaque" not in o or "size" not in o:
            continue
        mine = set()
        for i, n in enumerate(nodes):
            if n["op"] == "opaque" and n["x"] == o["opaque"] or any(a in mine for a in n.get("a", ())):
                mine.add(i)
        used = [x["cond"] for x in c["exits"]] + [v for i in c["returns"] for v in c["exits"][i]["values"]]
        used += [e[k] for e in c["effects"] for k in ("guard", "len", "val") if k in e] + [e["value"] for e in c["effects"] if e["kind"] == "store"]
        if mine.intersection(used):
            continue
        slot, size = b.sym(f"{region.tag}opaque{o['opaque']}", 64), b.const(64, o["size"])
        slots.append((slot, size))
        facts.append(b.ule(slot, b.sub(b.const(64, 0), size)))
        for e, r in zip(c["effects"], c["footprint"]["ranges"]):
            for s in streams(e, r):
                addr, guard = at(s.addr), at(e["guard"])
                n = at(s.length) if s.length is not None else b.const(64, s.size)
                if s.addr in mine:
                    d = b.sub(addr, slot)
                    facts.append(b.implies(guard, b.and_(b.ule(d, size), b.ule(n, b.sub(size, d)))))
                elif r["kind"] != "lut":
                    facts.append(b.implies(guard, b.or_(b.eq(n, b.const(64, 0)), b.and_(b.ule(n, b.sub(slot, addr)), b.ule(size, b.sub(addr, slot))))))
    return facts, slots


def replaces(contract, other):
    """Can `other` stand in for `contract`, both functions without loops? Like `equivalent`, but nothing
    `other` says about itself is taken for granted: its argument attributes must be the same, and every
    condition it relies on must follow from the conditions of `contract`. Where `contract` returns an
    undefined value, `other` may return anything."""
    no = lambda why: Verdict(False, why, Stats())  # noqa: E731
    for c in (contract, other):
        if not straight(c) or not c["contract_complete"]:
            return no("not a complete contract of code without loops")
        if guarded(c):
            return no("only the fast path of a function is described")
    if contract["args"] != other["args"]:
        return no("argument attributes differ")
    if any(n["op"] in ("undef", "opaque") or n["op"] in IEEE for n in other["body"]["nodes"]):
        return no("the replacement contains an unknown value")
    return _equivalent_acyclic(contract, other, vouched_for=False)


def _namesakes(ca, cb):
    """Does a name stand for one thing in the first contract and for another in the second? Constants private to two
    modules can be called the same."""
    mine, other = ({g["name"]: (g["size"], g["bytes"], g["immutable"]) for g in c["globals"] if g["name"]} for c in (ca, cb))
    return any(mine[n] != other[n] for n in mine.keys() & other.keys())


@on_its_own
def _equivalent_acyclic(b, ca, cb, vouched_for=True):
    """The same question for two functions without loops. Panicking is an outcome like returning; which
    message is printed is not compared. If cb is not vouched for, see `replaces`."""
    stats = Stats()
    no = lambda why: Verdict(False, why, stats)  # noqa: E731
    if guarded(ca) or guarded(cb):
        return no("only the fast path of a function is described")
    if any(e["kind"] in CALLS for c in (ca, cb) for e in c["effects"]):
        return no("a call that was not inlined")  # what it does is unknown here, on both sides
    if _namesakes(ca, cb):
        return no("two different globals with one name")
    sig = [[(a["w"], a["ptr"]) for a in c["args"]] for c in (ca, cb)]
    if sig[0] != sig[1]:
        return no("signatures differ")
    if any(x.get("effects_on_the_way") for c in (ca, cb) for x in c["exits"]):
        return no("a panic path does more than panic")
    args = {i: b.sym(f"arg{i}", w) for i, (w, _) in enumerate(sig[0]) if w}
    regions = [Region(c, b, tag, args) for c, tag in ((ca, "A."), (cb, "B."))]

    def run(x, chosen):
        """All that a region does, what can be assumed about it, and its stack slots, where these undefined values are what they are taken to be."""
        x.chosen = chosen
        s = x.step([], None, Memory(b, "M"))
        facts, mine = _stack(x, s)
        return s, facts + x.entry_hypotheses() + s.facts, mine
    (first, known, slots), (second, more, others) = (run(x, {}) for x in regions)
    steps, slots, hyps = [first, second], slots + others, known + more if vouched_for else known
    if not vouched_for and not _together(b, hyps, [f for f in more if f not in hyps], stats):
        return no("the replacement assumes more than the original")
    if not satisfiable(b, hyps):
        return no("hypotheses are contradictory")
    (does, values), (did, others) = (_returns(x, s) for x, s in zip(regions, steps))

    # Which undefined value the original has is up to whoever replaces it, once for everything that depends on it. Two
    # functions are the same if their undefined values can be paired up, one with one. Such a choice is made for the whole region: what is assumed, when
    # it returns, and what it reads and writes speak of the same value. And it has to be one that the original has: `assume(u == 0)` leaves no other
    # than 0. So wherever the facts hold for some undefined values, they have to hold for the chosen ones too.
    chosen, twins = {}, {}
    if len(values) == len(others):
        undefined = lambda v: [t for t in closure([v]) if t.op == "sym" and t.val.startswith("undef")]  # noqa: E731
        taken = set()
        for v, o in zip(values, others):
            for t in undefined(v):
                if vouched_for:
                    twin = next((x for x in undefined(o) if x.w == t.w and x.id not in taken), None)
                    if t.val not in chosen and twin is not None:
                        chosen[t.val], twins[twin.val] = twin, t
                        taken.add(twin.id)
                elif t.w == v.w == o.w:
                    chosen.setdefault(t.val, o)
    if chosen:
        true = [*hyps, *first.left_out, *(second.left_out if vouched_for else ())]
        fixed = {t.val for t in closure(true) if t.op == "sym"}  # by the facts, at least in part
        free = {n: t for n, t in chosen.items() if n not in fixed and not (vouched_for and t.val in fixed)}
        for some in (chosen, free) if len(free) < len(chosen) else (chosen,):
            s, facts, _ = run(regions[0], some)
            goals = [*facts, *s.left_out]
            if vouched_for:  # and the other way round
                back, theirs, _ = run(regions[1], {n: t for n, t in twins.items() if t.val in some})
                goals += [*theirs, *back.left_out]
            if some and _together(b, hyps, [f for f in goals if f not in true], stats):
                steps[0], hyps = s, facts + (more if vouched_for else [])
                does, values = _returns(regions[0], s)
                break  # else none is known to be allowed, and the values stay open
    if not _same_outcome(b, hyps, (does, values), (did, others), stats):
        return no("results differ")
    x = b.sym("x", 64)
    elsewhere = hyps + [b.ule(size, b.sub(x, slot)) for slot, size in slots]
    if any(s.writes for s in steps) and not _same_log(b, hyps, *(s.memory.log for s in steps), stats) and \
            not prove(b, elsewhere, b.eq(*(s.memory.byte(x) for s in steps)), stats):
        return no("memory differs")
    # Bytes the caller vouches for may be read by one side only.
    vouched = [b.ult(b.sub(x, args[i]), b.const(64, n)) for i in args
               for n in [max(c["args"][i].get("dereferenceable", 0) for c in (ca, cb))] if n]
    if not prove(b, elsewhere + [b.inv(v) for v in vouched], b.eq(*(_touched(b, s.reads, x) for s in steps)), stats):
        return no("different bytes are read")
    return Verdict(True, "proved", stats)


def equivalent(ca, cb):
    """Do two complete one-loop functions, or two without loops, agree for every argument and memory?

    Lock-step induction. Hypothesis: same memory, both loops at iteration K, their carried values
    related. Shown for one iteration: same exit decision, same return values, same final memory,
    same bytes read, relation kept. A loop that tests at the top may leave one iteration later than
    one that tests at the bottom; that extra partial iteration must touch no memory."""
    if ca["contract_complete"] and cb["contract_complete"] and ca["kind"] == cb["kind"] and straight(ca):
        return _equivalent_acyclic(ca, cb)
    return _equivalent_loops(ca, cb)


@on_its_own
def _equivalent_loops(b, ca, cb):
    stats = Stats()
    no = lambda why: Verdict(False, why, stats)  # noqa: E731
    for c in (ca, cb):
        if guarded(c):
            return no("only the fast path of a region is described")
        for e in c.get("effects", ()):
            if e["kind"] in CALLS:
                return no("a nested loop that was not unrolled" if e["kind"] == "loop_call" else "a call that was not inlined")
    for c in (ca, cb):
        fn = c.get("function", {})
        if not c["contract_complete"] or c["kind"] != "loop" or not fn.get("complete"):
            return no("contract or function summary incomplete")
        if any(e["kind"] != "call" or not e["noreturn"] for e in fn["effects"]):
            return no("effects outside the loop")
    if _namesakes(ca, cb):
        return no("two different globals with one name")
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
    if not _same_log(b, hyps, ia.step.memory.log, ib.step.memory.log, stats):
        if not prove(b, hyps, b.eq(ia.step.memory.byte(x), ib.step.memory.byte(x)), stats):
            return no("memory differs after an iteration")
    if not prove(b, hyps, b.eq(_touched(b, ia.step.reads, x), _touched(b, ib.step.reads, x)), stats):
        return no("loops read different bytes")
    return Verdict(True, "proved", stats, rel)


def _same_log(b, hyps, la, lb, stats):
    """The same stores, one by one: guard, address and value. Enough for equal memory, and much easier."""
    return len(la) == len(lb) and all(
        len(p) == len(q) == 3 and p[1].w == q[1].w and p[2].w == q[2].w and prove(b, hyps, b.eq(p[0], q[0]), stats) and
        prove(b, hyps + [p[0]], b.and_(b.eq(p[1], q[1]), b.eq(p[2], q[2])), stats) for p, q in zip(la, lb))


def _same_outcome(b, hyps, a, c, stats):
    (ra, va), (rc, vc) = a, c
    if len(va) != len(vc) or any(x.w != y.w for x, y in zip(va, vc)):
        return False
    return prove(b, hyps, b.eq(ra, rc), stats) and _together(b, hyps + [ra], [b.eq(x, y) for x, y in zip(va, vc) if x is not y], stats)


def _together(b, hyps, goals, stats):
    """hyps |- all of these goals. They are made of much the same terms, so once one is not easy, all that are left in one question cost
    little more than that one. If it is too much, they are proved one by one, as long as it does not take too long in all."""
    if len(goals) < 2 or STRICT_SMT:
        return all(prove(b, hyps, g, stats) for g in goals)
    hard = next((i for i, g in enumerate(goals) if not prove(b, hyps, g, stats, guess=FIRST_MS)), None)
    if hard is None:
        return True
    r, start = _ask(b, hyps, b.all(goals[hard:]), stats, TOGETHER_MS), CLOCK.ms
    return r == "unsat" or r == "unknown" and all(CLOCK.ms - start < TIMEOUT_MS and prove(b, hyps, g, stats, guess=TIMEOUT_MS / 2) for g in goals[hard:])


# -- concrete execution --------------------------------------------------------------------------

class ConcreteMemory:
    """The same interface as Memory on real bytes. Writes happen in place."""
    LIMIT = 1 << 20  # bytes of one bulk operation

    def __init__(self, b, data):
        self.b, self.data = b, data

    def _known(self, *ts):
        if any(t.op != "const" for t in ts):
            raise Unsupported("an undefined value reaches memory")
        return [t.val for t in ts]

    def _bytes(self, addr, n):
        if n > self.LIMIT:
            raise Unsupported("length")
        return bytes(self.data[addr + i & mask(64)] for i in range(n))

    def _put(self, addr, values):
        for i, v in enumerate(values):
            self.data[addr + i & mask(64)] = v
        return self

    def _runs(self, guard):
        """Is this access made? Only if a number says so, not a value nobody knows."""
        return self._known(guard)[0]

    def read(self, guard, addr, n):
        if not self._runs(guard):  # a load that is not executed must not touch memory
            return self.b.const(8 * n, 0)
        return self.b.const(8 * n, int.from_bytes(self._bytes(*self._known(addr), n), "little"))

    def write(self, guard, addr, value):
        if not self._runs(guard):
            return self
        at, v = self._known(addr, value)
        return self._put(at, v.to_bytes(value.w // 8, "little"))

    def fill(self, guard, addr, value, n):
        if not self._runs(guard):
            return self
        at, v, n = self._known(addr, value, n)
        if n > self.LIMIT:
            raise Unsupported("length")
        return self._put(at, bytes([v]) * n)

    def copy(self, guard, dst, src, n):
        if not self._runs(guard):
            return self
        to, at, n = self._known(dst, src, n)
        return self._put(to, self._bytes(at, n))

    def compare(self, tag, w, guard, p, q, n, ordered):
        if not self._runs(guard):
            return self.b.const(w, 0), []
        x, y, n = self._known(p, q, n)
        x, y = self._bytes(x, n), self._bytes(y, n)
        return self.b.const(w, 0 if x == y else -1 if ordered and x < y else 1), []

    def find(self, guard, p, c, n):
        if not self._runs(guard):
            return self.b.const(64, 0), [], n
        at, v, most = self._known(p, c, n)
        for i in range(min(most, self.LIMIT)):
            if self.data[at + i & mask(64)] == v:
                return self.b.const(64, at + i), [], self.b.const(64, i + 1)
        if most > self.LIMIT:  # it may stand further on, so "not found" would be made up
            raise Unsupported("length")
        return self.b.const(64, 0), [], n


def _run_loop(contract, prepare, data, limit):
    """Turn by turn on integers. Every turn gets a new builder, so that terms do not pile up."""
    b = Builder()
    region = prepare(Region(contract, b))
    # An undefined start value is never read in a valid contract; a pattern makes a mistake visible.
    init = [region.value(p["init"], {}) for p in region.phis]
    phis = [t.val if t.op == "const" else int("a5" * 32, 16) & mask(t.w) for t in init]
    for k in range(limit):
        b = Builder()
        region = prepare(Region(contract, b))
        s = region.step([b.const(region.nodes[p["node"]]["w"], v) for p, v in zip(region.phis, phis)], b.const(64, k), ConcreteMemory(b, data))
        if s.back.op != "const":
            raise Unsupported("an undefined value decides whether the loop goes on")
        if not s.back.val:
            return region, s
        if any(t.op != "const" for t in s.next):
            raise Unsupported("a carried value is not determined by the inputs")
        phis = [t.val for t in s.next]
    raise RuntimeError("iteration limit")


class LeftFastPath(Unsupported):
    """A run came to a call without a contract. The contract does not say what happens next."""


def _way_out(contract, step):
    """The number of the exit a run took."""
    if any(x.op != "const" for x in step.exits):
        raise Unsupported("an undefined value decides which way out is taken")
    taken = [x.val for x in step.exits]
    if sum(taken) != 1:
        raise RuntimeError(f"{contract['metadata']['region_id']} leaves by {sum(taken)} exits")
    i = taken.index(1)
    if contract["exits"][i]["target_kind"] == "fallback":
        raise LeftFastPath(contract["metadata"]["region_id"])
    return i


def run_concrete(contract, args, data, places=None, limit=100000, children=None):
    """Execute the contract itself on integers. `data` maps address -> byte and is updated; a byte
    that is missing raises KeyError, so an over-read cannot go unnoticed. `places` gives addresses
    to globals (by name) and stack slots (by opaque number), `children` maps region ids to the
    contracts of nested loops and called functions. Returns the list of returned integers, or None if the
    function panics. Raises LeftFastPath where a guarded contract ends."""
    whole = contract["kind"] != "loop"
    fn = contract if whole else contract["function"]
    slots = [0x7FFE00000000]  # stack of called functions, downwards

    def prepare(owner, values, places, live):
        """A region of the function with the arguments `owner`, which have these values."""
        def set_up(region):
            b = region.b
            region.args = {i: b.const(a["w"], v) for i, (a, v) in enumerate(zip(owner, values)) if a["w"]}
            region.places = places or {}
            region.live = {i: b.const(region.nodes[region.c["live_ins"][i]["node"]]["w"], v) for i, v in (live or {}).items()}
            region.child = lambda e, given, memory: call(e, given, memory, owner, values, places)
            return region
        return set_up

    def call(e, given, memory, owner, values, places):
        name = e["child" if e["kind"] == "loop_call" else "callee"]
        child = (children or {}).get(name)
        if child is None or not full(child):
            raise Unsupported(f"no contract for {name}")
        if e["kind"] == "loop_call":
            region, s = _run_loop(child, prepare(owner, values, places, dict(enumerate(given))), memory.data, limit)
            way = _way_out(child, s)
            outs = [region.value(there, s.memo, region.frame) for _, there in e["outs"]]
            return [int(way == j) for j in range(len(e["selectors"]))] + [t.val if t.op == "const" else 0 for t in outs]
        places = {k: x for k, x in (places or {}).items() if isinstance(k, str)}
        sizes = {o["opaque"]: o.get("size", 0) for o in child["objects"] if "opaque" in o}
        for x in range(len(child["body"]["opaque"])):
            slots[0] -= sizes.get(x, 0) + 0x1000 & ~0xFFF
            places[x] = slots[0]
            for i in range(sizes.get(x, 0)):
                data[places[x] + i] = 0xA5  # nobody has written it yet
        ends, out = _run_function(child, prepare(child["args"], given, places, None), memory.data)
        if not ends and not e["selectors"]:
            raise RuntimeError(f"{name} panics, the call says that it cannot")
        return [int(ends)] * len(e["selectors"]) + ([v.val if v.op == "const" else 0 for v in out] if ends else [0] * len(e["returns"]))

    def result(outcome):
        returns, values = outcome
        returns = returns if isinstance(returns, bool) else bool(returns.val)
        return [v.val if v.op == "const" else None for v in values] if returns else None

    start = prepare(fn["args"], list(args), places, None)
    if whole:
        return result(_run_function(contract, start, data))
    if any(e["kind"] != "call" or not e["noreturn"] for e in fn["effects"]):
        raise Unsupported("effects outside the loop")
    region = start(Region(contract, Builder()))
    if not region.value(fn["enter"], {}).val:
        return result(_outcome(region, None, False))
    region, s = _run_loop(contract, start, data, limit)
    if guarded(contract):
        _way_out(contract, s)
    return result(_outcome(region, s, True))


def _run_function(contract, prepare, data):
    """(does it return, values) of a function on integers."""
    b = Builder()
    region = prepare(Region(contract, b))
    s = region.step([], None, ConcreteMemory(b, data))
    if guarded(contract) or any(e["kind"] in CALLS for e in contract["effects"]):
        _way_out(contract, s)
    returns, values = _returns(region, s)
    return bool(returns.val), values

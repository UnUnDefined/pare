"""The rewriter of terms.py under oath.

A goal that the rewriter turns into the constant 1 never reaches a solver. With `verify.STRICT_SMT` nothing is taken on trust:

  * `Watched` is a Builder that writes down every step as an equation: the operation that was asked for = the term that was built.
    `Watched.audit` has Bitwuzla and Z3 prove every one of them. Steps of the same form are proved once. What a rule did not
    look at is replaced by a fresh symbol, so one proof covers all its uses.
  * A goal that is closed without a solver, under whatever hypotheses, is put to both solvers as it was stated.

It adds checks and removes none, so nothing here has to be trusted for the usual mode. A refuted step raises `Disagreement`.
"""
import collections

from . import solvers
from .terms import Builder, Term, mask

DEPTHS = (0, 1, 2, 3, 4, 6, 9, 10 ** 6)  # how far below an operation its operands are looked at, until it can be proved
STEP_MS = 2000


def _sum(a, ka, b, kb):
    some = [(x, k & mask(a.w)) for x, k in ((a, ka), (b, kb)) if k & mask(a.w)]
    return ("lin", a.w, tuple(x for x, _ in some), (0, tuple(k for _, k in some))) if some else ("const", a.w, (), 0)


RAW = {  # what each constructor of Builder is asked for: (operator, width, operands, value)
    "combine": _sum,
    "mul": lambda a, b: ("mul", a.w, (a, b), None),
    "xor": lambda *ts: ("xor", ts[0].w, ts, 0),
    "and_": lambda a, b: ("and", a.w, (a, b), None),
    "or_": lambda a, b: ("or", a.w, (a, b), None),
    "ext": lambda a, lo, w: ("ext", w, (a,), lo),
    "zext": lambda a, w: ("zext", w, (a,), None),
    "sext": lambda a, w: ("sext", w, (a,), None),
    "concat": lambda *ts: ("concat", sum(t.w for t in ts), ts, None),
    "eq": lambda a, b: ("eq", 1, (a, b), None),
    "ult": lambda a, b: ("ult", 1, (a, b), None),
    "slt": lambda a, b: ("slt", 1, (a, b), None),
    "ite": lambda c, a, b: ("ite", a.w, (c, a, b), None),
    "_mk": lambda op, w, args, val=None: (op, w, tuple(args), val),
}
SHIFTS = ("shl", "lshr", "ashr", "udiv", "urem", "sdiv", "srem")  # what `apply` rewrites itself, before it calls a constructor


class Disagreement(Exception):
    """A solver has an input for which a rewrite step is wrong."""


class Watched(Builder):
    proved = {}  # form of a step -> 'unsat', 'sat' or 'unknown', for all builders of this process

    def __init__(self):
        super().__init__()
        self.steps, self.log = {}, collections.Counter()

    def note(self, op, w, args, val, made):
        if (op in ("zext", "sext") or op == "ext" and not val) and w == args[0].w and made is args[0]:
            return
        if (made.op, made.val) == (op, val) and len(made.args) == len(args) and all(a is b for a, b in zip(made.args, args)):
            return
        self.steps.setdefault((op, w, tuple(a.id for a in args), val, made.id), (args, made))

    def apply(self, op, w, a, flags=()):
        made = super().apply(op, w, a, flags)
        if op in SHIFTS:
            self.note(op, w, tuple(a), None, made)
        return made

    def audit(self, limit=STEP_MS):
        """Prove all steps so far. {'steps', 'forms', 'open'}: steps taken, different ones, and those that no solver settled in time."""
        for (op, w, _, val, _), (args, made) in self.steps.items():
            self.log["steps"] += 1
            answer = "unknown"
            for depth in DEPTHS:
                form, whole = _form(op, w, args, val, made, depth)
                key = form.key()
                if key not in self.proved:
                    self.log["forms"] += 1
                    self.proved[key] = form.refute(limit)
                answer = self.proved[key]
                if answer == "unsat" or whole:
                    break
            if answer == "sat":
                raise Disagreement(f"{op} of {[repr(a) for a in args]} is not {made!r}")
            self.log["open"] += answer != "unsat"
        self.steps = {}
        return dict(self.log)

    def judge(self, hyps, goal, limit=STEP_MS):
        """A goal that was closed without a solver, put to both of them."""
        if goal.op == "const":
            return  # then its steps say it all
        facts = [h for h in hyps if h.op != "const" or not h.val] + [Term("xor", 1, (goal,), 1, -1)]
        self.log["goals"] += 1
        answer = _refute(facts, limit)
        if answer == "sat":
            raise Disagreement(f"a goal that was closed by rewriting does not hold: {goal!r}")
        self.log["goals open"] += answer != "unsat"


def _watch(name):
    build, raw = getattr(Builder, name), RAW[name]

    def step(self, *args, **more):
        made = build(self, *args, **more)
        self.note(*raw(*args, **more), made)
        return made
    return step


for _name in RAW:
    setattr(Watched, _name, _watch(_name))


class _Form:
    """One equation between two terms of its own, with symbols numbered in the order in which they come up."""

    def __init__(self):
        self.table, self.symbols = {}, {}

    def term(self, op, w, args=(), val=None):
        key = op, w, tuple(a.id for a in args), val
        if key not in self.table:
            self.table[key] = Term(op, w, tuple(args), val, len(self.table))
        return self.table[key]

    def symbol(self, t):
        if t.id not in self.symbols:
            self.symbols[t.id] = self.term("sym", t.w, (), f"x{len(self.symbols)}")
        return self.symbols[t.id]

    def key(self):
        return tuple((op, w, args, val if op != "lut" else val[0]) for op, w, args, val in self.table) + ((self.left.id, self.right.id),)

    def refute(self, limit):
        same = self.term("eq0", 1, (self.term("lin", self.left.w, (self.left, self.right), (0, (1, mask(self.left.w)))),))
        return _refute([self.term("xor", 1, (same,), 1)], limit)


def _refute(facts, limit):
    session = solvers.Session()
    r = session.refute(facts, False, limit)
    if r != "unsat" and any(t.uses("lut") for t in facts):  # not true for every table, so for this one?
        try:
            return session.refute(facts, True, limit)
        except solvers.Unsupported:
            return "unknown"
    return r


def _form(op, w, args, val, made, depth):
    """(the equation with everything that lies deeper than `depth` replaced by symbols, was nothing replaced)"""
    out, inside, layer, whole = _Form(), {}, [t for t in args], True
    for _ in range(depth):
        layer = [t for t in layer if t.id not in inside]
        if not layer:
            break
        inside.update((t.id, t) for t in layer)
        layer = [a for t in layer for a in t.args]
    border = {t.id for t in layer if t.id not in inside and t.args}
    whole = not border
    done, stack = {}, [*reversed(args), made]
    order = [made, *reversed(args)]
    stack = order
    while stack:  # operands first, so that symbols get the same numbers in steps of the same form
        t = stack[-1]
        if t.id in done:
            stack.pop()
            continue
        if t.op == "const":
            done[t.id] = out.term("const", t.w, (), t.val)
        elif t.op == "sym" or t.id in border:
            done[t.id] = out.symbol(t)
        else:
            todo = [a for a in t.args if a.id not in done]
            if todo:
                stack.extend(reversed(todo))
                continue
            done[t.id] = out.term(t.op, t.w, [done[a.id] for a in t.args], t.val)
        stack.pop()
    below = [done[a.id] for a in args]
    if op == "eq":
        out.left = out.term("eq0", 1, (out.term("lin", args[0].w, below, (0, (1, mask(args[0].w)))),))
    else:
        out.left = out.term(op, w, below, val)
    out.right = done[made.id]
    return out, whole

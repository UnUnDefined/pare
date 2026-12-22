"""One formula language, two solvers, one integer evaluator, one isolated worker.

Formulas are Z3 terms, used only as a syntax.  Three independent readers exist:

  * Bitwuzla and Z3 both parse the same SMT-LIB text (`Printer`) in a child process
    with core dumps off and a bounded address space.  A proof needs `unsat` from
    both.  A child that dies from a signal is run once more; a second crash, a
    timeout or any other answer is a failure, never a pass.
  * `Evaluator` computes a term on Python integers without any solver.  The
    hardware check in `model_check.py` runs the instruction formulas through it.
"""

from __future__ import annotations

import concurrent.futures
import concurrent.futures.process
from dataclasses import dataclass, field, replace
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import z3 as z

TOOLS = str(Path(__file__).resolve().parents[1])
MEMORY_LIMIT = 12 << 30
Query = Union[str, z.BoolRef]


class Reject(ValueError):
    """Outside the model, an unsupported shape, or an unproved claim.  Never a warning."""


def require(test: bool, why: str = "unsupported shape") -> None:
    if not test:
        raise Reject(why)


def digest(data: bytes) -> str:
    return sha256(data).hexdigest()


# ---------------------------------------------------------------------------
# Terms
# ---------------------------------------------------------------------------


def bv(value: int, bits: int = 64) -> z.BitVecNumRef:
    return z.BitVecVal(value & ((1 << bits) - 1), bits)


def conj(*parts) -> z.BoolRef:
    """A conjunction that is never a one-argument `and`: Bitwuzla's reader refuses those."""
    return z.BoolVal(True) if not parts else parts[0] if len(parts) == 1 else z.And(*parts)


def disj(*parts) -> z.BoolRef:
    return z.BoolVal(False) if not parts else parts[0] if len(parts) == 1 else z.Or(*parts)


def extract(hi: int, lo: int, value: z.BitVecRef) -> z.BitVecRef:
    """Bits hi..lo, looking through concatenation, zero extension and extraction.

    Purely structural, so that a part written into a register reads back as itself.
    """
    if lo == 0 and hi == value.size() - 1:
        return value
    if z.is_bv_value(value):
        return bv(value.as_long() >> lo, hi - lo + 1)
    kind = value.decl().kind()
    if kind == z.Z3_OP_EXTRACT:
        base = value.decl().params()[1]
        return extract(base + hi, base + lo, value.arg(0))
    if kind == z.Z3_OP_ZERO_EXT:
        inner = value.arg(0)
        if hi < inner.size():
            return extract(hi, lo, inner)
        if lo >= inner.size():
            return bv(0, hi - lo + 1)
    if kind == z.Z3_OP_CONCAT:
        parts, at = [], 0
        for child in reversed(value.children()):
            top = at + child.size() - 1
            if lo <= top and hi >= at:
                parts.append(extract(min(hi, top) - at, max(lo, at) - at, child))
            at = top + 1
        return from_bytes(parts)
    return z.Extract(hi, lo, value)


def byte_of(value: z.BitVecRef, i: int) -> z.BitVecRef:
    return extract(8 * i + 7, 8 * i, value)


def from_bytes(parts: Sequence[z.BitVecRef]) -> z.BitVecRef:
    """Little-endian: parts[0] is the lowest byte."""
    return parts[0] if len(parts) == 1 else z.Concat(*reversed(list(parts)))


def widen(value: z.BitVecRef, extra: int, signed: bool) -> z.BitVecRef:
    """Sign or zero extension by `extra` bits; an extension of an extension is one extension."""
    kind = value.decl().kind()
    if kind == z.Z3_OP_ZERO_EXT or signed and kind == z.Z3_OP_SIGN_EXT:
        inner = value.arg(0)
        extra, value, signed = extra + value.size() - inner.size(), inner, kind == z.Z3_OP_SIGN_EXT
    return z.SignExt(extra, value) if signed else z.ZeroExt(extra, value)


def is_constant(term) -> bool:
    """A numeral or a truth constant."""
    return z.is_bv_value(term) or z.is_true(term) or z.is_false(term)


class Symbols:
    """The free symbols of terms, remembered per subterm."""

    def __init__(self) -> None:
        self._memo: Dict[int, Tuple[z.ExprRef, frozenset]] = {}     # terms stay alive with their ids

    def __call__(self, term: z.ExprRef) -> frozenset:
        memo, stack = self._memo, [term]
        while stack:
            node = stack[-1]
            if node.get_id() in memo:
                stack.pop()
                continue
            children = node.children()
            todo = [c for c in children if c.get_id() not in memo]
            if todo:
                stack.extend(todo)
                continue
            stack.pop()
            if children:
                sets = {memo[c.get_id()][1] for c in children}
                names = sets.pop() if len(sets) == 1 else frozenset().union(*sets)
            else:
                names = frozenset() if is_constant(node) else frozenset((node.decl().name(),))
            memo[node.get_id()] = (node, names)
        return memo[term.get_id()][1]


def lookup(table: Sequence[int], index: z.BitVecRef, bits: int = 8) -> z.BitVecRef:
    """`table[index]` as one shifted constant, for a table with a power of two entries."""
    total = len(table) * bits
    wide = index if index.size() >= total else z.ZeroExt(total - index.size(), index)
    packed = bv(sum(v << (bits * i) for i, v in enumerate(table)), total)
    return z.Extract(bits - 1, 0, z.LShR(packed, wide * bv(bits, total)))


# ---------------------------------------------------------------------------
# The integer backend
# ---------------------------------------------------------------------------


def _signed(value: int, bits: int) -> int:
    return value - (1 << bits) if value >> (bits - 1) else value


def _ashr(value: int, count: int, bits: int) -> int:
    return (_signed(value, bits) >> min(count, bits)) & ((1 << bits) - 1)


def _concat(args: Sequence[int], widths: Sequence[int]) -> int:
    out = 0
    for value, width in zip(args, widths):
        out = out << width | value
    return out


def _fold(op: Callable[[int, int], int]) -> Callable:
    def run(args, bits, widths, params):
        out = args[0]
        for value in args[1:]:
            out = op(out, value)
        return out & ((1 << bits) - 1)
    return run


_OPS: Dict[int, Callable] = {
    z.Z3_OP_EQ: lambda a, n, w, p: int(a[0] == a[1]),
    z.Z3_OP_DISTINCT: lambda a, n, w, p: int(len(set(a)) == len(a)),
    z.Z3_OP_ITE: lambda a, n, w, p: a[1] if a[0] else a[2],
    z.Z3_OP_AND: lambda a, n, w, p: int(all(a)),
    z.Z3_OP_OR: lambda a, n, w, p: int(any(a)),
    z.Z3_OP_XOR: lambda a, n, w, p: a[0] ^ a[1],
    z.Z3_OP_NOT: lambda a, n, w, p: 1 - a[0],
    z.Z3_OP_IMPLIES: lambda a, n, w, p: int(not a[0] or a[1]),
    z.Z3_OP_BNEG: lambda a, n, w, p: -a[0] & ((1 << n) - 1),
    z.Z3_OP_BNOT: lambda a, n, w, p: ~a[0] & ((1 << n) - 1),
    z.Z3_OP_BADD: _fold(lambda x, y: x + y),
    z.Z3_OP_BSUB: _fold(lambda x, y: x - y),
    z.Z3_OP_BMUL: _fold(lambda x, y: x * y),
    z.Z3_OP_BAND: _fold(lambda x, y: x & y),
    z.Z3_OP_BOR: _fold(lambda x, y: x | y),
    z.Z3_OP_BXOR: _fold(lambda x, y: x ^ y),
    z.Z3_OP_BSHL: lambda a, n, w, p: 0 if a[1] >= n else (a[0] << a[1]) & ((1 << n) - 1),
    z.Z3_OP_BLSHR: lambda a, n, w, p: 0 if a[1] >= n else a[0] >> a[1],
    z.Z3_OP_BASHR: lambda a, n, w, p: _ashr(a[0], a[1], n),
    z.Z3_OP_CONCAT: lambda a, n, w, p: _concat(a, w),
    z.Z3_OP_EXTRACT: lambda a, n, w, p: a[0] >> p[1] & ((1 << (p[0] - p[1] + 1)) - 1),
    z.Z3_OP_ZERO_EXT: lambda a, n, w, p: a[0],
    z.Z3_OP_SIGN_EXT: lambda a, n, w, p: _signed(a[0], w[0]) & ((1 << n) - 1),
    z.Z3_OP_ULT: lambda a, n, w, p: int(a[0] < a[1]),
    z.Z3_OP_ULEQ: lambda a, n, w, p: int(a[0] <= a[1]),
    z.Z3_OP_UGT: lambda a, n, w, p: int(a[0] > a[1]),
    z.Z3_OP_UGEQ: lambda a, n, w, p: int(a[0] >= a[1]),
    z.Z3_OP_SLT: lambda a, n, w, p: int(_signed(a[0], w[0]) < _signed(a[1], w[1])),
    z.Z3_OP_SLEQ: lambda a, n, w, p: int(_signed(a[0], w[0]) <= _signed(a[1], w[1])),
    z.Z3_OP_SGT: lambda a, n, w, p: int(_signed(a[0], w[0]) > _signed(a[1], w[1])),
    z.Z3_OP_SGEQ: lambda a, n, w, p: int(_signed(a[0], w[0]) >= _signed(a[1], w[1])),
}


class Evaluator:
    """Terms compiled once to a straight-line program over Python integers.

    Booleans are 0 and 1.  Every free symbol must be given a value by name.
    """

    def __init__(self, terms: Iterable[z.ExprRef]):
        self.code: List[tuple] = []
        slots: Dict[int, int] = {}
        roots = list(terms)
        self._keep = roots                       # AST ids are unique only while terms live
        for root in roots:
            stack = [(root, False)]
            while stack:
                node, ready = stack.pop()
                if node.get_id() in slots:
                    continue
                children = node.children()
                if not ready and children:
                    stack.append((node, True))
                    stack.extend((c, False) for c in children)
                    continue
                slots[node.get_id()] = len(self.code)
                self.code.append(self._compile(node, children, slots))
        self.outputs = [slots[t.get_id()] for t in roots]

    @staticmethod
    def _compile(node, children, slots) -> tuple:
        if z.is_bv_value(node):
            return (None, node.as_long())
        if z.is_true(node) or z.is_false(node):
            return (None, int(z.is_true(node)))
        kind = node.decl().kind()
        if kind == z.Z3_OP_UNINTERPRETED:
            require(not children, "uninterpreted function in an evaluated term")
            return (str, node.decl().name())
        require(kind in _OPS, f"operator {node.decl().name()} has no integer meaning")
        size = lambda t: t.size() if z.is_bv(t) else 1
        params = node.decl().params() if kind == z.Z3_OP_EXTRACT else ()
        return (_OPS[kind], [slots[c.get_id()] for c in children], size(node),
                [size(c) for c in children], params)

    def run(self, values: Mapping[str, int]) -> List[int]:
        out: List[int] = []
        for step in self.code:
            op = step[0]
            if op is None:
                out.append(step[1])
            elif op is str:
                out.append(int(values[step[1]]))
            else:
                out.append(op([out[i] for i in step[1]], step[2], step[3], step[4]))
        return [out[i] for i in self.outputs]


def evaluate(term, values: Mapping[str, int]) -> int:
    return Evaluator([term]).run(values)[0]


# ---------------------------------------------------------------------------
# Child processes
# ---------------------------------------------------------------------------


def python_child(snippet: str, payload: bytes = b"", args: Sequence[str] = (),
                 timeout: Optional[float] = None,
                 memory: int = MEMORY_LIMIT) -> subprocess.CompletedProcess:
    """One run of `snippet` with core dumps off and bounded memory.

    `tools/` is on the child's path, `payload` on its stdin, `args` in `sys.argv[1:]`.
    The stack limit is left alone.
    """
    prelude = ("import ctypes, resource, sys\n"
               "resource.setrlimit(resource.RLIMIT_CORE, (0, 0))\n"
               "try:\n    ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)\nexcept Exception:\n    pass\n"
               f"resource.setrlimit(resource.RLIMIT_AS, ({memory}, {memory}))\n"
               f"sys.path.insert(0, {TOOLS!r})\n")
    return subprocess.run([sys.executable, "-B", "-c", prelude + snippet, *args],
                          input=payload, capture_output=True, timeout=timeout)


def checked(run_once: Callable[[], subprocess.CompletedProcess], what: str) -> Tuple[bytes, bool]:
    """(stdout, retried).  One fresh run after a signal; any other failure is final.

    A solver that crashed gave no verdict, so the retry repeats the whole unit of work.
    """
    run = run_once()
    retried = run.returncode < 0
    if retried:
        print(f"warning: {what} died from signal {-run.returncode}, running it once more",
              file=sys.stderr)
        run = run_once()
    if run.returncode:
        err = run.stderr or b""
        err = err if isinstance(err, str) else err.decode(errors="replace")
        raise Reject(f"{what} exited {run.returncode}: {err.strip()[-1500:]}")
    return run.stdout, retried


def in_child(snippet: str, payload: bytes, what: str, args: Sequence[str] = (),
             timeout: Optional[float] = None) -> Tuple[bytes, bool]:
    return checked(lambda: python_child(snippet, payload, args, timeout), what)


def in_processes(task: Callable, items: Sequence, jobs: Optional[int] = None) -> List:
    """`[task(x) for x in items]` in pool processes; a broken pool is rebuilt once."""
    done: Dict[int, object] = {}
    for attempt in (0, 1):
        todo = [i for i in range(len(items)) if i not in done]
        if not todo:
            break
        try:
            with concurrent.futures.ProcessPoolExecutor(jobs or default_jobs()) as pool:
                futures = {pool.submit(task, items[i]): i for i in todo}
                for future in concurrent.futures.as_completed(futures):
                    done[futures[future]] = future.result()
        except concurrent.futures.process.BrokenProcessPool:
            if attempt:
                raise Reject("a proof construction process died twice")
    return [done[i] for i in range(len(items))]


def default_jobs() -> int:
    return min(16, max(1, (os.cpu_count() or 2) // 2))


# ---------------------------------------------------------------------------
# Both solvers
# ---------------------------------------------------------------------------

_WORKER = """
import json
import bitwuzla as bz
import z3 as z
budget, stop = int(sys.argv[1]), sys.argv[2] == "1"
out = []
for name, query in json.load(sys.stdin):
    solver = z.Solver()
    solver.set(timeout=budget)
    solver.from_string(query)
    third = str(solver.check())
    options = bz.Options()
    options.set(bz.Option.TIME_LIMIT_PER, budget)
    parser = bz.Parser(bz.TermManager(), options, "smt2")
    parser.parse(query, True, False)
    first = str(parser.bitwuzla().check_sat())
    out.append([name, first, third])
    if stop and (first, third) != ("unsat", "unsat"):
        break
json.dump(out, sys.stdout)
"""


Node = Tuple[z.ExprRef, int, List[z.ExprRef]]


def subterms(term: z.ExprRef) -> List[Node]:
    """(subterm, operator, arguments) for every distinct subterm, arguments first."""
    out: List[Node] = []
    seen, stack = set(), [(term, None)]
    while stack:
        node, children = stack.pop()
        if children is not None:
            out.append((node, node.decl().kind(), children))
        elif node.get_id() not in seen:
            seen.add(node.get_id())
            children = node.children()
            stack.append((node, children))
            stack.extend((c, None) for c in children)
    return out


class Printer:
    """SMT-LIB text of bit-vector terms, with one definition per distinct subterm.

    Queries about one kernel share most of their subterms, and asking Z3 for the parts of
    a term is slow.  A printer does that once per subterm, and numbers the definitions in
    the order it met them: the text of a query depends only on what was printed before.
    """

    def __init__(self) -> None:
        self._entries: Dict[int, Tuple[z.ExprRef, str, str, Tuple[int, ...], int]] = {}

    def _learn(self, term: z.ExprRef) -> None:
        """An entry (node, name, line, argument ids, number) per new subterm, arguments first."""
        entries, stack = self._entries, [(term, None)]
        while stack:
            node, children = stack.pop()
            key = node.get_id()
            if key in entries:
                continue
            if children is None:
                children = node.children()
                stack.append((node, children))
                stack.extend((c, None) for c in children)
                continue
            decl, kind = node.decl(), node.decl().kind()
            if not (z.is_bv(node) or z.is_bool(node)) or (children and kind == z.Z3_OP_UNINTERPRETED):
                raise NotImplementedError("not a term over bit-vectors")
            sort, line = f"(_ BitVec {node.size()})" if z.is_bv(node) else "Bool", ""
            if children:
                head, params = "ite" if kind == z.Z3_OP_ITE else decl.name(), decl.params()
                head = f"(_ {head} {' '.join(map(str, params))})" if params else head
                name = f"t{len(entries)}"
                line = (f"(define-fun {name} () {sort} "
                        f"({head} {' '.join(entries[c.get_id()][1] for c in children)}))")
            elif kind == z.Z3_OP_BNUM:
                name = f"(_ bv{node.as_long()} {node.size()})"
            elif kind == z.Z3_OP_UNINTERPRETED:
                name = f"|{decl.name()}|"
                line = f"(declare-fun {name} () {sort})"
            else:
                name = decl.name()                                  # true, false
            entries[key] = node, name, line, tuple(c.get_id() for c in children), len(entries)

    def lines(self, term: z.ExprRef, declare: bool = True) -> Tuple[List[str], str]:
        """The definitions `term` needs, and its name.  Without `declare` its free symbols
        are used but not declared, so a caller can define them."""
        self._learn(term)
        entries, found, stack = self._entries, set(), [term.get_id()]
        while stack:
            key = stack.pop()
            if key not in found:
                found.add(key)
                stack.extend(entries[key][3])
        used = sorted((entries[key] for key in found), key=lambda e: e[4])
        return [line for _, _, line, args, _ in used if line and (declare or args)], entries[term.get_id()][1]

    def query(self, bad: z.BoolRef) -> str:
        """`bad` as a closed query.  Terms with arrays or functions are left to Z3's own printer."""
        try:
            lines, name = self.lines(bad)
        except NotImplementedError:
            return _z3_text(bad)
        return "\n".join(["(set-logic QF_BV)", *lines, f"(assert {name})", "(check-sat)", ""])


def _z3_text(bad: z.BoolRef) -> str:
    solver = z.Solver()
    solver.add(bad)
    text = solver.sexpr()
    arrays = "(Array " in text
    functions = re.search(r"\(declare-fun \S+ \(\(", text) is not None
    logic = {(False, False): "QF_BV", (True, False): "QF_ABV",
             (False, True): "QF_UFBV", (True, True): "QF_AUFBV"}[arrays, functions]
    return f"(set-logic {logic})\n{text}"


def as_text(queries: Iterable[Tuple[str, Query]]) -> List[Tuple[str, str]]:
    printer = Printer()
    return [(name, bad if isinstance(bad, str) else printer.query(bad)) for name, bad in queries]


def _answers(batch: List[Tuple[str, str]], budget_ms: int, stop: bool) -> List[List[str]]:
    # Each solver polices its own budget; the outer limit is for a solver that does not.
    out, _ = in_child(_WORKER, json.dumps(batch).encode(), "solver worker",
                      (str(budget_ms), "1" if stop else "0"),
                      timeout=60 + 3 * len(batch) * budget_ms / 1000)
    return json.loads(out)


def _ask(texts: Sequence[Tuple[str, str]], jobs: int, budget_ms: int, stop: bool) -> List[List[str]]:
    """The rows of `_answers` for all of `texts`, spread over up to `jobs` children."""
    size = max(1, min(64, -(-len(texts) // jobs)))
    count = -(-len(texts) // size)
    batches = [texts[i::count] for i in range(count)]       # neighbours are often equally hard
    if count == 1:
        return _answers(batches[0], budget_ms, stop)
    with concurrent.futures.ThreadPoolExecutor(jobs) as pool:
        return [row for rows in pool.map(lambda b: _answers(b, budget_ms, stop), batches) for row in rows]


def decide(queries: Sequence[Tuple[str, Query]], *, jobs: Optional[int] = None,
           budget_ms: int = 120000, stop_early: bool = True) -> Dict[str, object]:
    """Both solvers must answer `unsat` to every query.  Anything else is a failure."""
    texts = as_text(queries)
    require(bool(texts), "nothing to prove")
    require(len({name for name, _ in texts}) == len(texts), "duplicate query names")
    got = {name: (first, third) for name, first, third in
           _ask(texts, jobs or default_jobs(), budget_ms, stop_early)}
    failed = {n: got[n] for n, _ in texts if got.get(n, ("unsat",) * 2) != ("unsat", "unsat")}
    missing = [n for n, _ in texts if n not in got]
    transcript = sha256()
    for name, text in texts:
        transcript.update(name.encode() + b"\0" + text.encode() + b"\0")
    return dict(queries=len(texts), failed=failed, missing=missing,
                proved=not failed and not missing, transcript_sha256=transcript.hexdigest())


_ANSWERED: Dict[Tuple[str, bool], Dict[str, str]] = {}


def answers(queries: Sequence[str], fixed: bool = False) -> List[Dict[str, str]]:
    """Both answers to each closed query, remembered for the life of the process.

    `fixed` marks a proof that must not time out.
    """
    keys = [digest(q.encode()) for q in queries]
    todo = {k: q for k, q in zip(keys, queries) if (k, fixed) not in _ANSWERED}
    if todo:
        rows = _ask(list(todo.items()), default_jobs(), 120000 if fixed else 10000, False)
        for key, first, third in rows:
            _ANSWERED[key, fixed] = dict(bitwuzla=first, z3=third, smt2_sha256=key)
    return [dict(_ANSWERED[k, fixed]) for k in keys]


def dual(query: str, fixed: bool = False) -> Dict[str, str]:
    return answers([query], fixed)[0]


def prove_all(claims: Sequence[Tuple[str, Query]], *, fixed: bool = False) -> List[Dict[str, str]]:
    """Evidence that none of the named counterexample queries has a model, or `Reject`."""
    results = answers([text for _, text in as_text(claims)], fixed)
    for (name, _), result in zip(claims, results):
        require(result["bitwuzla"] == result["z3"] == "unsat", f"{name}: {result}")
    return [dict(property=name, **result) for (name, _), result in zip(claims, results)]


def prove(bad: z.BoolRef, name: str, *, fixed: bool = False) -> Dict[str, str]:
    return prove_all([(name, bad)], fixed=fixed)[0]


@dataclass(frozen=True)
class DualSmtResult:
    """The outcome of one property over all of its queries."""

    property_name: str
    bitwuzla_status: str
    z3_status: str
    verified: bool
    elapsed_ms: float
    details: Dict[str, object] = field(default_factory=dict)


def conclude(property_name: str, queries: Callable[[], Sequence[Tuple[str, Query]]],
             details: Optional[Mapping[str, object]] = None, **options) -> DualSmtResult:
    """Build and decide the queries of one property.

    The statuses are the solvers' answers to the clearest failure, or "error" when the
    queries could not even be stated; `details["error"]` then says why.
    """
    began, info = time.perf_counter(), dict(details or {})
    first = third = "unsat"
    proved = False
    try:
        answers = decide(queries(), **options)
        proved = answers["proved"]
        info.update(queries=answers["queries"], transcript_sha256=answers["transcript_sha256"])
        if not proved:
            info["failed"] = list(answers["failed"])[:8]
            first, third = min(answers["failed"].values(), key=lambda a: a != ("sat", "sat"),
                               default=("unknown", "unknown"))
    except Reject as why:
        first = third = "error"
        info["error"] = str(why)
    return DualSmtResult(property_name, first, third, proved,
                         (time.perf_counter() - began) * 1000, info)


def for_all_lengths(property_name: str, prove: Callable[[Optional[int]], Sequence[Tuple[str, Query]]],
                    lengths: Sequence[int], details: Optional[Mapping[str, object]] = None) -> DualSmtResult:
    """`prove(None)` states the property for every length, `prove(n)` for the length n.

    Only the first can verify it.  When that fails, the listed lengths are tried for a
    concrete one that shows the failure, which reads better than a broken invariant.
    An empty list means the caller lost its lengths, and is refused.
    """
    info = dict(details or {}, lengths=list(lengths))
    if not lengths:
        return DualSmtResult(property_name, "error", "error", False, 0.0, dict(info, error="no lengths given"))
    whole = conclude(property_name, lambda: prove(None), dict(info, all_lengths=True))
    if whole.verified:
        return whole
    length_of, refused = {}, []

    def listed():
        out = []
        for n in lengths:
            try:
                claims = prove(n)
            except Reject as why:
                refused.append((n, str(why)))
                break
            length_of.update((name, n) for name, _ in claims)
            out += claims
        return out

    some = conclude(property_name, listed, dict(info, all_lengths=False), stop_early=False)
    if "failed" in some.details:
        return replace(some, details=dict(some.details, failing_len=length_of[some.details["failed"][0]]))
    if refused:
        n, why = refused[0]
        return DualSmtResult(property_name, "error", "error", False, whole.elapsed_ms + some.elapsed_ms,
                             dict(info, all_lengths=False, failing_len=n, error=why))
    return whole

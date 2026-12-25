"""One formula language, two solvers, one integer evaluator, one isolated worker.

Formulas are Z3 terms, used only as a syntax.  Three independent readers exist:

  * Bitwuzla and Z3 both parse the same SMT-LIB text (`Printer`) in a child process
    with core dumps off and a bounded address space.  A proof needs `unsat` from
    both.  When a child dies from a signal, the query that it was at is asked once
    more in a new one; a second crash, a timeout or any other answer is a failure,
    never a pass.  Children stay alive between queries (`_Worker`).
  * `Evaluator` computes a term on Python integers without any solver.  The
    hardware check in `model_check.py` runs the instruction formulas through it.

Environment: EVIS_WORKERS or PARE_WORKERS is the number of processes that may work at a
time (the gate for processors sets both).  EVIS_NO_PROOF_CACHE=1 and EVIS_FRESH_PROOFS=1
ignore what earlier runs proved.  EVIS_SOLVER_SERIAL=1 asks the two solvers one after the
other instead of side by side.
"""

from __future__ import annotations

import atexit
import concurrent.futures
import concurrent.futures.process
from dataclasses import dataclass, field, replace
import functools
from hashlib import sha256
import importlib
import json
import os
from pathlib import Path
import queue
import re
import select
import subprocess
import sys
import tempfile
import threading
import time
from typing import Callable, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple, Union

import z3 as z

from . import cache, fast_reject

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


# ---------------------------------------------------------------------------
# Child processes
# ---------------------------------------------------------------------------


def _command(snippet: str, args: Sequence[str] = (), memory: int = MEMORY_LIMIT) -> List[str]:
    """How to run `snippet` with core dumps off (4 is PR_SET_DUMPABLE) and bounded memory.

    `tools/` is on the child's path and `args` in `sys.argv[1:]`.  The stack limit is left alone.
    """
    prelude = ("import ctypes, resource, sys\n"
               "resource.setrlimit(resource.RLIMIT_CORE, (0, 0))\n"
               "try:\n    ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)\nexcept Exception:\n    pass\n"
               f"resource.setrlimit(resource.RLIMIT_AS, ({memory}, {memory}))\n"
               f"sys.path.insert(0, {TOOLS!r})\n")
    return [sys.executable, "-B", "-c", prelude + snippet, *args]


def python_child(snippet: str, payload: bytes = b"", args: Sequence[str] = (),
                 timeout: Optional[float] = None,
                 memory: int = MEMORY_LIMIT) -> subprocess.CompletedProcess:
    """One run of `snippet` as `_command` says, with `payload` on its stdin."""
    return subprocess.run(_command(snippet, args, memory),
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


def workers(default: int = 1) -> int:
    """How many processes may work at a time, as the gate for processors says it."""
    for name in ("EVIS_WORKERS", "PARE_WORKERS"):
        value = os.environ.get(name, "")
        if value.isdigit() and int(value):
            return int(value)
    return default


def default_jobs() -> int:
    return workers(min(16, max(1, (os.cpu_count() or 2) // 2)))


# ---------------------------------------------------------------------------
# What earlier runs proved
# ---------------------------------------------------------------------------


def fresh() -> bool:
    """Has everything to be proved again?"""
    return "1" in (os.environ.get("EVIS_NO_PROOF_CACHE"), os.environ.get("EVIS_FRESH_PROOFS"))


def shared_cache(part: str):
    """The module `evis_cache.<part>`, which all worktrees share, or None if there is none or it is off."""
    if os.environ.get("EVIS_NO_PROOF_CACHE") == "1":
        return None
    try:
        config = importlib.import_module("evis_cache.config")
        module = importlib.import_module(f"evis_cache.{part}")
    except ImportError:
        return None
    return module if config.enabled() else None


@functools.lru_cache(None)
def solver_versions() -> str:
    """Both solvers to the exact build: part of the key of everything that is remembered."""
    import bitwuzla
    return f"z3 {z.get_full_version()}, bitwuzla {bitwuzla.version()} {bitwuzla.git_id()}"


_KEPT: Dict[Tuple[str, str], object] = {}       # proved by this process, or by the one it was forked from


def recall(kind: str, key: str, folder: Path):
    """What `keep` was given under this key, or None.  A key has to name all that the proof depends on."""
    if (kind, key) in _KEPT:
        return _KEPT[kind, key]
    if fresh():
        return None
    shared = shared_cache("artifact_cache")
    found = shared.get(kind, key) if shared else None
    if found is None:
        try:
            found = json.loads((folder / f"{key}.json").read_text())
        except (OSError, ValueError):            # not there, or not readable: then it is proved again
            return None
    _KEPT[kind, key] = found
    return found


def keep(kind: str, key: str, folder: Path, value) -> None:
    """Remember `value`, in one step: a reader sees all of it or nothing."""
    _KEPT[kind, key] = value
    folder.mkdir(parents=True, exist_ok=True)
    cache.publish(folder / f"{key}.json", json.dumps(value, indent=1).encode())
    shared = shared_cache("artifact_cache")
    if shared:
        shared.put(kind, key, value)


# ---------------------------------------------------------------------------
# Both solvers
# ---------------------------------------------------------------------------

# One question at a time, as the length of a JSON text, a new line, the text and a new line on
# stdin.  The answers come in the same form on what was stdout.  Each query gets a Z3 context
# and a Bitwuzla term manager of its own, so that no answer depends on what was asked before.
#
# Z3 has a solver for each logic.  A text that is not of the logic it names goes to Z3's
# general solver.  Bitwuzla holds Python's lock while it works and Z3 does not: Z3 has to be
# on its way before Bitwuzla starts.
#
# The budget holds for reading the text and once more for the search.  The limits of both
# solvers count from the search on, so reading needs a guard of its own:
#   Bitwuzla  asks a callback between two commands.  It then stops without an error, with a part
#             of the assertions, and that part may have a model that the whole has not.  So a
#             text that was not read to its end is `unknown`, and nothing is searched.
#   Z3        looks at neither its timeout nor an interrupt.  Only the end of the process ends it:
#             the answer is `unknown`, and the child is not used again.
#
# `unsat` is never cut short: each solver has to come to it by itself, in its whole budget.  A model
# of one solver ends the search of the other, since nothing is proved any more.  A model is only
# believed after a look at it: the other solver gets the query with a definition in the place of
# each declaration that this model has a value for.  That leaves nothing to search for, and it has
# to answer `sat` as well.  So `sat` and `sat` still means that both have found it satisfiable.  If
# the look fails, the search goes on as if there were no model.
#   Z3 first        it puts the values into all assertions, and only then Bitwuzla is stopped, by the
#                   callback that also polices the reading.  The callback waits while Z3 writes its
#                   model down, for Bitwuzla has Python's lock at all other times.
#   Bitwuzla first  gives no model unless it is told so before the search.  Z3 gets a moment to
#                   finish.  Then Bitwuzla searches once more, for a model, and if Z3 confirms that
#                   one, the search that is still running is interrupted.
_WORKER = r"""
import json, os, re, threading, time, traceback
import bitwuzla as bz
import z3 as z

serial = sys.argv[1] == "1"
questions, replies = os.fdopen(os.dup(0), "rb"), os.fdopen(os.dup(1), "wb")
os.dup2(os.open(os.devnull, os.O_RDONLY), 0)
os.dup2(2, 1)


GRACE, LOOK = 0.25, 5000  # seconds for Z3 to finish after Bitwuzla has a model, ms to look at the model of the other one


def parts(text, at):
    # What the list in parentheses that begins at `at` is made of, and where it ends
    out, depth, began = [], 0, at
    for m in re.compile(r"\|[^|]*\||[()]|[^\s()|]+").finditer(text, at):
        if m[0] == ")":
            depth -= 1
            if not depth:
                return out, m.end()
        if depth == 1:
            began = m.start() if m[0] == "(" else began
            if m[0] != "(":
                out.append(text[began if m[0] == ")" else m.start():m.end()])
        depth += m[0] == "("
    raise ValueError("a list without an end")


def with_values(query, values):
    # The question whether this assignment is a model.  `values`: {symbol: ([(arguments, value)], value for all others)}.
    # One that is left out stays declared, so there is more to find, and that is no mistake.
    out, done = [], 0
    for m in re.finditer(r"^\s*(\(declare-(?:fun|const)\s)", query, re.M):
        (_, name, *sorts, sort), end = parts(query, m.start(1))
        if name.strip("|") in values:
            rows, body = values[name.strip("|")]
            sorts = parts(sorts[0], 0)[0] if sorts else []
            for given, value in rows:
                same = [f"(= |look {i}| {x})" for i, x in enumerate(given)]
                body = f"(ite {same[0] if len(same) == 1 else '(and ' + ' '.join(same) + ')'} {value} {body})"
            of = " ".join(f"(|look {i}| {s})" for i, s in enumerate(sorts))
            out += [query[done:m.start(1)], f"(define-fun {name} ({of}) {sort} {body})"]
            done = end
    return "".join([*out, query[done:]])


def number(value):
    # A value of Z3 as text, or None if it is no bit vector and no truth value
    if z.is_bv_value(value):
        return f"(_ bv{value.as_long()} {value.size()})"
    return str(value).lower() if z.is_true(value) or z.is_false(value) else None


def values_of(solver):
    # The model for `with_values`, or None if it is none after all.  Arrays are left to whoever looks at it.
    model, out = solver.model(), {}
    if not all(z.is_true(model.eval(a, model_completion=True)) for a in solver.assertions()):
        return None
    for d in model.decls():
        value, rows = model[d], []
        if isinstance(value, z.FuncInterp):
            rows = [([number(e.arg_value(k)) for k in range(e.num_args())], number(e.value())) for e in map(value.entry, range(value.num_entries()))]
            value = value.else_value()
        if number(value) and all(x and all(given) for given, x in rows):
            out[d.name()] = rows, number(value)
    return out


def look_at(solve, query, values, budget, *more):
    # Does this solver say that it is a model?
    return timed(lambda: solve(with_values(query, values), min(budget, LOOK), *more))


def by_z3(query, budget, on_its_way, found=None, model=None):
    logic = re.match(r"\s*\(set-logic (QF_A?BV)\)", query)
    beyond = re.search(r"\(declare-fun (\|[^|]*\||\S+) \(\s*[^)\s]", query) or logic and logic[1] == "QF_BV" and "(Array " in query
    ctx = z.Context()
    solver = z.SolverFor(logic[1], ctx=ctx) if logic and not beyond else z.Solver(ctx=ctx)
    solver.set(timeout=budget)
    try:
        solver.from_string(query)
    except z.Z3Exception as why:
        if str(why).strip() not in ("canceled", "timeout"):
            raise
        return "unknown"
    on_its_way(ctx)
    answer = str(solver.check())
    if answer == "unknown" and "memory" in solver.reason_unknown():
        raise MemoryError(solver.reason_unknown())
    if answer == "sat" and model is not None:
        found.set()
        try:
            values = values_of(solver)
        except Exception:  # without the model the other solver goes on, and the answer is what it was
            values = None
        if values is not None:
            model.append(values)
    return answer


def by_bitwuzla(query, budget, stop=lambda: False, model=None):
    options = bz.Options()
    options.set(bz.Option.TIME_LIMIT_PER, budget)
    if model is not None:
        options.set(bz.Option.PRODUCE_MODELS, True)
    parser = bz.Parser(bz.TermManager(), options, "smt2")
    end, late = time.monotonic() + budget / 1000, []

    def over():
        if time.monotonic() > end or stop():
            late.append(True)
        return bool(late)
    parser.configure_terminator(over)
    try:
        parser.parse(query, True, False)
    except bz.BitwuzlaException:
        if not late:
            raise
    if late:
        return "unknown"
    parser.configure_terminator(stop)  # the search has TIME_LIMIT_PER.  None would be called like a function
    if model is None:
        return str(parser.bitwuzla().check_sat())
    solver = parser.bitwuzla()
    answer = str(solver.check_sat())
    if answer == "sat":
        model.append({t.symbol().strip("|"): ([], f"(_ bv{solver.get_value(t).value(10)} {t.sort().bv_size()})") for t in parser.get_declared_funs() if t.sort().is_bv()})
    return answer


def timed(call, *args):
    began = time.monotonic()
    try:
        return call(*args), round((time.monotonic() - began) * 1000, 3), None
    except Exception as why:
        return None, 0, why


def both(query, budget):
    # What `timed` says about Bitwuzla and about Z3, and whether Z3 is still at work.
    started, found, got, model, context, stopped = threading.Event(), threading.Event(), [], [], [], []

    def on_its_way(ctx):
        context.append(ctx)
        started.set()

    def run():
        got.append(timed(by_z3, query, budget, on_its_way, found, model))
        started.set()

    def stop():
        if found.is_set() and not stopped:
            thread.join()  # it only writes its model down
            if model:
                stopped.append(True)
        return bool(stopped)
    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    if not started.wait(budget / 1000):
        return ("unknown", 0, None), ("unknown", budget, None), True
    if serial:
        thread.join()
    first = timed(by_bitwuzla, query, budget, stop)
    if first[0] == "unknown" and found.is_set():
        thread.join()
        look = look_at(by_bitwuzla, query, model[0], budget) if model else (None, 0, None)
        if look[0] == "sat":
            first = "sat", round(first[1] + look[1], 3), None
        elif stopped:  # for nothing
            more = timed(by_bitwuzla, query, max(1, int(budget - first[1])))
            first = more[0], round(first[1] + look[1] + more[1], 3), more[2]
    elif first[0] == "sat":
        thread.join(GRACE)
        if thread.is_alive():
            mine, limit = [], int(min(budget, 2 * first[1] + 1000))
            timed(by_bitwuzla, query, limit, lambda: not thread.is_alive(), mine)
            look = look_at(by_z3, query, mine[0], budget, lambda ctx: None) if mine and thread.is_alive() else (None, 0, None)
            if look[0] == "sat":
                end = time.monotonic() + 5
                while thread.is_alive() and time.monotonic() < end:  # an interrupt that comes too early is not heard
                    context[0].interrupt()
                    thread.join(0.02)
                return first, ("sat", look[1], None), thread.is_alive()
    thread.join()
    return first, got[0], False


while True:
    size = questions.readline()
    if not size:
        break
    query, budget = json.loads(questions.read(int(size) + 1))
    (first, bz_ms, bad), (third, z3_ms, worse), stuck = both(query, budget)
    reply = {"answers": [first, third], "ms": [bz_ms, z3_ms], "peak": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss << 10, "stuck": stuck}
    why = bad or worse
    if why:
        text = "".join(traceback.format_exception(why))
        reply = {"error": text[-1500:], "memory": isinstance(why, MemoryError) or bool(re.search("out of memory|bad_alloc", text))}
    data = json.dumps(reply).encode()
    replies.write(b"%d\n%s\n" % (len(data), data))
    replies.flush()
    if stuck:
        os._exit(0)
"""


class _Broken(Exception):
    """A worker gave no answer.  `again`: a new one may."""

    def __init__(self, why: str, again: bool):
        super().__init__(why)
        self.again = again


class _Worker:
    """A child process that answers one query after the other."""

    MOST = 4096                                 # queries, then a new one takes over

    def __init__(self) -> None:
        self.log = tempfile.TemporaryFile()     # a file: nobody has to read it for the child to go on
        self.process = subprocess.Popen(_command(_WORKER, (os.environ.get("EVIS_SOLVER_SERIAL", "0"),)), bufsize=0,
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log)
        self.asked, self.tired = 0, False
        _WORKERS.append(self)

    def ask(self, query: str, budget_ms: int) -> Dict[str, object]:
        """Both answers.  Each solver polices its own budget; the limit here is for one that does not."""
        data = json.dumps([query, budget_ms]).encode()
        limit = 60 + 3 * budget_ms / 1000
        try:
            rest = memoryview(b"%d\n%s\n" % (len(data), data))
            while rest:
                rest = rest[self.process.stdin.write(rest):]
            reply = self._read(time.monotonic() + limit)
        except (BrokenPipeError, EOFError):
            code = self.process.wait()
            if code < 0:
                raise _Broken(f"died from signal {-code}", True) from None
            raise _Broken(f"exited {code}: {self._said()}", self.asked > 0) from None
        except TimeoutError:
            raise _Broken(f"no answer within {limit:.0f} s", False) from None
        if "error" in reply:                    # memory may have been short because of earlier queries
            raise _Broken(reply["error"].strip(), reply["memory"] and self.asked > 0)
        self.asked += 1
        self.tired = self.asked >= self.MOST or reply["peak"] > MEMORY_LIMIT // 4 or reply["stuck"]
        return reply

    def _read(self, deadline: float) -> Dict[str, object]:
        data, out = b"", self.process.stdout.fileno()
        poll = select.poll()
        poll.register(out, select.POLLIN)
        while True:
            size, line, rest = data.partition(b"\n")
            if line and len(rest) > int(size):
                return json.loads(rest[:int(size)])
            left = deadline - time.monotonic()
            if left <= 0 or not poll.poll(left * 1000):
                raise TimeoutError
            more = os.read(out, 1 << 16)
            if not more:
                raise EOFError
            data += more

    def _said(self) -> str:
        self.log.seek(0)
        return self.log.read().decode(errors="replace").strip()[-1500:]

    def close(self, kill: bool = True) -> None:
        """`kill` is False in a process that was forked: there only the copies of the pipes are closed."""
        if self in _WORKERS:
            _WORKERS.remove(self)
        for pipe in (self.process.stdin, self.process.stdout, self.log):
            pipe.close()
        if kill:
            self.process.kill()
            self.process.wait()
        else:
            self.process.returncode = 0


_WORKERS: List[_Worker] = []                    # all of this process
_IDLE: List[_Worker] = []                       # those that nobody is asking
_POOL = threading.Lock()


def close_workers() -> None:
    """End all children of this process that wait for queries.  The next query starts a new one."""
    with _POOL:
        idle, _IDLE[:] = list(_IDLE), []
    for worker in idle:
        worker.close()


def _forked() -> None:
    """A forked process shares the pipes of its parent's workers.  It must never write into them."""
    global _POOL
    _POOL = threading.Lock()
    _IDLE.clear()
    for worker in list(_WORKERS):
        worker.close(kill=False)


atexit.register(close_workers)
os.register_at_fork(before=lambda: _POOL.acquire(), after_in_parent=lambda: _POOL.release(), after_in_child=_forked)


def _judge(query: str, budget_ms: int) -> Dict[str, object]:
    """Both answers to one query, from a worker that is there already or from a new one."""
    for last in (False, True):
        with _POOL:
            worker = _IDLE.pop() if _IDLE and not last else None
        worker = worker or _Worker()
        try:
            reply = worker.ask(query, budget_ms)
        except _Broken as why:
            worker.close()
            if last or not why.again:
                raise Reject(f"solver worker {why}") from None
            print(f"warning: solver worker {why}, asking a new one once more", file=sys.stderr)
            continue
        except BaseException:                   # its answer to this query may still come
            worker.close()
            raise
        if worker.tired:
            worker.close()
        else:
            with _POOL:
                _IDLE.append(worker)
        return reply
    raise AssertionError("unreachable")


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
    """SMT-LIB text of terms over bit-vectors and arrays of them, with one definition per distinct subterm.

    Queries about one kernel share most of their subterms, and asking Z3 for the parts of
    a term is slow.  A printer does that once per subterm.  The definitions of each query are
    numbered from t0 on, arguments first and in the order of a walk from its root: the text
    of a query depends on the query alone, so `evis_cache` knows it again wherever it comes up.
    """

    ON_ARRAYS = (z.Z3_OP_SELECT, z.Z3_OP_STORE, z.Z3_OP_ITE, z.Z3_OP_EQ, z.Z3_OP_DISTINCT)

    def __init__(self) -> None:
        self._entries: Dict[int, Tuple[z.ExprRef, str, str, Tuple[int, ...]]] = {}

    @staticmethod
    def _sort(node: z.ExprRef) -> str:
        if z.is_bv(node):
            return f"(_ BitVec {node.size()})"
        if z.is_bool(node):
            return "Bool"
        if z.is_array(node):
            index, element = node.sort().domain(), node.sort().range()
            if z.is_bv_sort(index) and z.is_bv_sort(element) and z.Z3_get_array_arity(node.ctx_ref(), node.sort().ast) == 1:
                return f"(Array (_ BitVec {index.size()}) (_ BitVec {element.size()}))"
        raise NotImplementedError("not a term over bit-vectors and arrays of them")

    def _learn(self, term: z.ExprRef) -> None:
        """An entry (node, name, text, argument ids) per new subterm, arguments first.  A subterm with arguments has
        no name yet, and its text is (its sort, its operator).  For the others that is the declaration, if there is one."""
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
            sort, name, line = self._sort(node), "", ""
            if children and (kind == z.Z3_OP_UNINTERPRETED or kind not in self.ON_ARRAYS and
                             any(z.is_array(t) for t in (node, *children))):
                raise NotImplementedError("a function, or an unusual operator on arrays")
            if children:
                head, params = "ite" if kind == z.Z3_OP_ITE else decl.name(), decl.params()
                head = f"(_ {head} {' '.join(map(str, params))})" if params else head
                line = f"{sort} ({head} "
            elif kind == z.Z3_OP_BNUM:
                name = f"(_ bv{node.as_long()} {node.size()})"
            elif kind == z.Z3_OP_UNINTERPRETED:
                name = f"|{decl.name()}|"
                line = f"(declare-fun {name} () {sort})"
            else:
                name = decl.name()                                  # true, false
            entries[key] = node, name, line, tuple(c.get_id() for c in children)

    def lines(self, term: z.ExprRef, declare: bool = True) -> Tuple[List[str], str]:
        """The definitions `term` needs, and its name.  Without `declare` its free symbols
        are used but not declared, so a caller can define them."""
        self._learn(term)
        entries, order, seen, stack = self._entries, [], set(), [(term.get_id(), False)]
        while stack:
            key, ready = stack.pop()
            if ready:
                order.append(key)
            elif key not in seen:
                seen.add(key)
                args = entries[key][3]
                stack.append((key, True))
                stack.extend((a, False) for a in args if a not in seen)
        prefix = "t"
        while any(entries[key][1].startswith("|" + prefix) and entries[key][1][1 + len(prefix):-1].isdigit() for key in order):
            prefix += "_"                                           # |t0| and t0 are one name
        out, names, made = [], {}, 0
        for key in order:
            _, name, line, args = entries[key]
            if args:
                name, made = f"{prefix}{made}", made + 1
                line = f"(define-fun {name} () {line}{' '.join([names[a] for a in args])}))"
            names[key] = name
            if line and (declare or args):
                out.append(line)
        return out, names[term.get_id()]

    def query(self, bad: z.BoolRef) -> str:
        """`bad` as a closed query.  Terms with functions are left to Z3's own printer."""
        try:
            lines, name = self.lines(bad)
        except NotImplementedError:
            return _z3_text(bad)
        # An array is a symbol or made from one, and the declaration of that one says so.
        logic = "QF_ABV" if any("(Array " in line for line in lines) else "QF_BV"
        return "\n".join([f"(set-logic {logic})", *lines, f"(assert {name})", "(check-sat)", ""])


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


Row = Tuple[str, str, str]                      # name, Bitwuzla's answer, Z3's answer
DEFINITE = (("unsat", "unsat"), ("sat", "sat"))
FLUSH_EVERY = 16                                # definite answers, then they go into `evis_cache`
Answer = Tuple[str, str, Dict[str, object]]     # name, text, reply of the worker


def _answers(batch: Sequence[Tuple[str, str]], budget_ms: int, stop: bool) -> Iterator[Answer]:
    """One after the other, each as soon as it is there.  `stop`: not further than the first that is not proved."""
    for name, query in batch:
        reply = _judge(query, budget_ms)
        yield name, query, reply
        if stop and reply["answers"] != ["unsat", "unsat"]:
            break


def _side_by_side(batches: Sequence[Sequence[Tuple[str, str]]], jobs: int, budget_ms: int, stop: bool,
                  heard: Callable[..., None]) -> None:
    """`heard` gets every answer to all batches, always in this thread: the cache has a connection for each thread.

    When one batch fails, the others end after the query that they are at, and what they found is heard before the
    error goes on.
    """
    came, failed = queue.SimpleQueue(), threading.Event()

    def run(batch):
        for answer in _answers(batch, budget_ms, stop):
            came.put(answer)
            if failed.is_set():
                break

    with concurrent.futures.ThreadPoolExecutor(jobs) as pool:
        futures = [pool.submit(run, b) for b in batches]
        for future in futures:
            future.add_done_callback(came.put)
        left = len(futures)
        try:
            while left:
                got = came.get()
                if isinstance(got, concurrent.futures.Future):
                    left -= 1
                    got.result()                # raises what ended the batch
                else:
                    heard(*got)
        except BaseException:
            failed.set()
            pool.shutdown(cancel_futures=True)
            while not came.empty():
                if isinstance(got := came.get(), tuple):
                    heard(*got)
            raise


def _fingerprint(config) -> str:
    return config.solver_fingerprint({"z3": "SolverFor(QF_BV or QF_ABV)", "bitwuzla": "defaults"})


def _ask(texts: Sequence[Tuple[str, str]], jobs: int, budget_ms: int, stop: bool) -> List[Row]:
    """Both answers to all of `texts`, from up to `jobs` children, or from `evis_cache` if both solvers once said the
    same about the same text.  That one holds for every budget; anything else is asked again.

    What both solvers agree on is kept while the others are still asked, and also if one of them ends all this with an
    error or somebody interrupts it.  The next run asks only what was not answered."""
    shared, known = shared_cache("smt_cache"), {}
    if shared:
        about = dict(mode="dual_unsat", solver_fp=_fingerprint(shared.config))
        if not fresh():
            known = {i: tuple(got) for i, got in shared.get_many([text for _, text in texts], **about).items() if tuple(got) in DEFINITE}
    rows = [(texts[i][0], *got) for i, got in known.items()]
    todo = [x for i, x in enumerate(texts) if i not in known]
    if not todo or stop and any(got != ("unsat", "unsat") for got in known.values()):
        return rows
    size = max(1, min(64, -(-len(todo) // jobs)))
    count = -(-len(todo) // size)
    batches = [todo[i::count] for i in range(count)]        # neighbours are often equally hard
    unkept: List[tuple] = []                    # definite, and not in the cache yet

    def flush():
        if unkept:
            shared.put_many(list(unkept), **about)
            unkept.clear()

    def heard(name, text, reply):
        rows.append((name, *reply["answers"]))
        if shared and tuple(reply["answers"]) in DEFINITE:
            unkept.append((text, *reply["answers"], *reply["ms"]))
            if len(unkept) >= FLUSH_EVERY:
                flush()

    try:
        if count == 1 or jobs == 1:
            for batch in batches:
                for answer in _answers(batch, budget_ms, stop):
                    heard(*answer)
        else:
            _side_by_side(batches, jobs, budget_ms, stop, heard)
    finally:
        flush()
    return rows


def decide(queries: Sequence[Tuple[str, Query]], *, jobs: Optional[int] = None,
           budget_ms: int = 120000, stop_early: bool = True) -> Dict[str, object]:
    """Both solvers must answer `unsat` to every query.  Anything else is a failure."""
    texts = as_text(queries)
    require(bool(texts), "nothing to prove")
    require(len({name for name, _ in texts}) == len(texts), "duplicate query names")
    models = fast_reject.refute_batch(queries, stop_early)   # a no that needs no solver.  Everything else is asked
    got = {name: ("sat", "sat") for name in models}
    if not (models and stop_early):
        got.update((name, (first, third)) for name, first, third in
                   _ask([x for x in texts if x[0] not in models], jobs or default_jobs(), budget_ms, stop_early))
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

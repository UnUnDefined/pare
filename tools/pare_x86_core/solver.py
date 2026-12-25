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
import shutil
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


def second_solver_mode() -> str:
    """Configured 2nd independent solver routing mode: 'auto' (default), 'yices2', 'z3', or 'lee'."""
    mode = (os.environ.get("EVIS_SECOND_SOLVER") or "auto").strip().lower()
    return mode if mode in ("auto", "yices2", "z3", "lee") else "auto"


def lee_sat_mode() -> str:
    """Configured Lee-SAT (`pare-bv-sat`) mode: 'auto' (default), '1', or '0'."""
    raw = (os.environ.get("EVIS_LEE_SAT") or "auto").strip().lower()
    if raw in ("0", "off", "false", "no"):
        return "0"
    if raw in ("1", "on", "true", "yes"):
        return "1"
    return "auto"


def bitwuzla_sat_mode() -> str:
    """Configured Bitwuzla SAT backend mode: 'auto' (default), 'cadical', 'kissat', or 'cms'."""
    mode = (os.environ.get("EVIS_BZ_SAT_SOLVER") or "auto").strip().lower()
    return mode if mode in ("auto", "cadical", "kissat", "cms") else "auto"


def yices_delegate_mode() -> str:
    """Configured Yices2 SAT delegate override: 'auto' (default, disjoint from Bitwuzla), 'kissat', 'cadical', 'cryptominisat', or 'native'."""
    mode = (os.environ.get("EVIS_YICES_DELEGATE") or "auto").strip().lower()
    return mode if mode in ("auto", "kissat", "cadical", "cryptominisat", "native") else "auto"


@functools.lru_cache(None)
def bitwuzla_sat_backends() -> Tuple[str, ...]:
    """SAT backends compiled into the imported Bitwuzla build."""
    import bitwuzla
    found = []
    for name in ("cadical", "kissat", "cms"):
        opts = bitwuzla.Options()
        try:
            opts.set(bitwuzla.Option.SAT_SOLVER, name)
            found.append(name)
        except Exception:
            pass
    return tuple(found)


def yices2_binary() -> Optional[str]:
    """Locate an installed `yices-smt2` binary (EVIS_YICES_BIN, PATH, or ~/.cache/evis-solvers/yices2)."""
    env_bin = (os.environ.get("EVIS_YICES_BIN") or "").strip()
    if env_bin:
        p = Path(env_bin).expanduser()
        return str(p) if p.is_file() and os.access(p, os.X_OK) else None
    found = shutil.which("yices-smt2")
    if found:
        return found
    root = Path.home() / ".cache/evis-solvers/yices2"
    if root.is_dir():
        for cand in sorted(root.glob("*/bin/yices-smt2"), reverse=True):
            if cand.is_file() and os.access(cand, os.X_OK):
                return str(cand)
        direct = root / "bin/yices-smt2"
        if direct.is_file() and os.access(direct, os.X_OK):
            return str(direct)
    return None


@functools.lru_cache(16)
def _yices2_version_for(binary_path: str) -> Optional[str]:
    try:
        r = subprocess.run([binary_path, "--version"], capture_output=True, text=True, timeout=5)
        if r.returncode != 0:
            return None
        lines = [line.strip() for line in (r.stdout + "\n" + r.stderr).splitlines() if line.strip()]
        ver = next((l for l in lines if l.startswith("Yices ")), None)
        rev = next((l.split(":", 1)[1].strip()[:12] for l in lines if l.startswith("Revision:")), "")
        return f"{ver} {rev}".strip() if ver else None
    except Exception:
        return None


def yices2_version() -> Optional[str]:
    """Exact installed Yices2 version string, or None if unavailable."""
    binary = yices2_binary()
    return _yices2_version_for(binary) if binary else None


def lee_sat_binary() -> Optional[str]:
    """Locate an installed `pare-bv-sat` binary (EVIS_PARE_BV_SAT, PATH, or ~/.cache/evis-solvers/pare-bv-sat)."""
    env_bin = (os.environ.get("EVIS_PARE_BV_SAT") or "").strip()
    if env_bin:
        p = Path(env_bin).expanduser()
        return str(p) if p.is_file() and os.access(p, os.X_OK) else None
    found = shutil.which("pare-bv-sat")
    if found:
        return found
    root = Path.home() / ".cache/evis-solvers/pare-bv-sat"
    if root.is_dir():
        direct = root / "bin/pare-bv-sat"
        if direct.is_file() and os.access(direct, os.X_OK):
            return str(direct)
        for cand in sorted(root.glob("*/bin/pare-bv-sat"), reverse=True):
            if cand.is_file() and os.access(cand, os.X_OK):
                return str(cand)
    return None


@functools.lru_cache(16)
def _lee_sat_version_for(binary_path: str, mtime_ns: int, size: int) -> Optional[str]:
    try:
        p = Path(binary_path)
        h = sha256()
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        bin_sha = h.hexdigest()
        rev = ""
        ver_file = p.parent.parent / "VERSION"
        if ver_file.is_file():
            meta = {}
            for line in ver_file.read_text(errors="replace").splitlines():
                if "=" in line:
                    k, v = line.split("=", 1)
                    meta[k.strip()] = v.strip()
            if meta.get("sha256") == bin_sha and meta.get("git_short"):
                rev = meta["git_short"]
        return f"pare-bv-sat {rev} {bin_sha[:12]}".strip() if rev else f"pare-bv-sat {bin_sha[:12]}"
    except Exception:
        return None


def lee_sat_version() -> Optional[str]:
    """Exact installed `pare-bv-sat` identity string, or None if unavailable."""
    binary = lee_sat_binary()
    if not binary:
        return None
    try:
        st = os.stat(binary)
    except OSError:
        return None
    return _lee_sat_version_for(binary, st.st_mtime_ns, st.st_size)


def classify_query(query: str) -> Dict[str, object]:
    """Fast syntactic classification of an SMT-LIB2 query for solver routing."""
    logic_m = re.match(r"\s*\(set-logic\s+([A-Za-z0-9_]+)\)", query)
    logic = logic_m[1] if logic_m else ""
    has_uf = bool(re.search(r"\(declare-fun\s+(?:\|[^|]*\||\S+)\s+\(\s*[^)\s]", query))
    has_arr = "(Array " in query
    has_fp = (
        "FP" in logic
        or "FloatingPoint" in query
        or "(fp." in query
        or "Float32" in query
        or "Float64" in query
        or "RoundingMode" in query
    )
    pure_qfbv = logic == "QF_BV" and not has_uf and not has_arr and not has_fp
    return {
        "logic": logic,
        "has_uf": has_uf,
        "has_arr": has_arr,
        "has_fp": has_fp,
        "pure_qfbv": pure_qfbv,
        "size": len(query),
        "nxor": query.count("(bvxor "),
    }


def route_query(query: str, *, bz_backends: Optional[Sequence[str]] = None,
                yices_bin: Optional[str] = None, second_mode: Optional[str] = None,
                bz_mode: Optional[str] = None, delegate_mode: Optional[str] = None,
                lee_bin: Optional[str] = None, lee_mode: Optional[str] = None) -> Dict[str, object]:
    """Choose Bitwuzla backend/options, Lee-SAT (`pare-bv-sat`) participation, and independent peer with disjoint SAT backends."""
    backends = tuple(bz_backends) if bz_backends is not None else bitwuzla_sat_backends()
    ybin = yices2_binary() if yices_bin is None else (yices_bin or None)
    smode = second_solver_mode() if second_mode is None else second_mode
    bmode = bitwuzla_sat_mode() if bz_mode is None else bz_mode
    dmode = yices_delegate_mode() if delegate_mode is None else delegate_mode
    lbin = lee_sat_binary() if lee_bin is None else (lee_bin or None)
    lmode = lee_sat_mode() if lee_mode is None else lee_mode
    info = classify_query(query)
    pure_qfbv, logic, size, nxor = info["pure_qfbv"], info["logic"], info["size"], info["nxor"]

    # 1. Bitwuzla SAT backend: CMS for huge XOR-heavy QF_BV, Kissat for pure QF_BV, CaDiCaL for UF/Array theories
    if bmode in ("cadical", "kissat", "cms"):
        bz_sat = bmode if bmode in backends else "cadical"
    elif not pure_qfbv:
        bz_sat = "cadical"
    elif size >= 100_000 and nxor >= 256 and "cms" in backends:
        bz_sat = "cms"
    elif "kissat" in backends:
        bz_sat = "kissat"
    else:
        bz_sat = "cadical"

    # 2. Bitwuzla abstraction threshold: 16 gives 22x speedup on QF_UFBV (cgmath_scene) and 15/15 on QF_ABV
    bz_abs_bv = 16 if (logic in ("QF_UFBV", "QF_AUFBV", "QF_ABV") or info["has_uf"]) else 33

    # 3. 2nd independent solver: Yices2 on large pure QF_BV (>=50KB under auto, where Yices2 is 7x-42x faster than Z3
    # and never hits 11KB PCLMULQDQ regressions; or all pure QF_BV under explicit EVIS_SECOND_SOLVER=yices2), else Z3.
    if smode == "z3" or not ybin or not pure_qfbv:
        peer = "z3"
    elif smode == "yices2":
        peer = "yices2"
    elif size >= 50_000:
        peer = "yices2"
    else:
        peer = "z3"

    # 4. Disjoint SAT backend guarantee for Yices2 (never matches Bitwuzla's SAT solver!)
    if dmode in ("kissat", "cadical", "cryptominisat", "native"):
        yices_delegate = dmode
    else:
        yices_delegate = "cadical" if bz_sat == "kissat" else "kissat"

    # 5. Lee-SAT (`pare-bv-sat`) 2-of-N independent quorum participation on pure QF_BV:
    #    - Active by default (`EVIS_LEE_SAT=auto|1`, `EVIS_SECOND_SOLVER=auto|lee`) when binary is installed.
    #    - Explicit `EVIS_SECOND_SOLVER=z3|yices2` pins the classic 2-solver pair without Lee-SAT racing ahead.
    #    - Large pure QF_BV (>=50KB): hedge peer immediately (0ms) so fastest 2 of {pare-bv-sat, Bitwuzla, Yices2} win.
    #    - Small/medium pure QF_BV (<50KB): run {Bitwuzla, pare-bv-sat} first, hedge Z3 after 150ms or on unknown.
    use_lee = bool(pure_qfbv and lbin and lmode != "0" and smode in ("auto", "lee"))
    if not use_lee:
        lee_hedge_ms = 0
    elif smode == "lee":
        lee_hedge_ms = None
    elif size >= 50_000:
        lee_hedge_ms = 0
    else:
        lee_hedge_ms = 150

    return {
        "bz_sat": bz_sat,
        "bz_abs_bv": bz_abs_bv,
        "peer": peer,
        "yices_delegate": yices_delegate,
        "pure_qfbv": pure_qfbv,
        "logic": logic,
        "use_lee": use_lee,
        "lee_hedge_ms": lee_hedge_ms,
    }


def solver_versions() -> str:
    """All active solvers to the exact build: part of the key of everything that is remembered."""
    import bitwuzla
    parts = [f"z3 {z.get_full_version()}", f"bitwuzla {bitwuzla.version()} {bitwuzla.git_id()}"]
    mode = second_solver_mode()
    if mode not in ("z3", "lee"):
        yv = yices2_version()
        if yv:
            parts.append(f"yices2({mode}) {yv}")
    lmode = lee_sat_mode()
    if lmode != "0" and mode in ("auto", "lee"):
        lv = lee_sat_version()
        if lv:
            parts.append(f"lee({lmode}) {lv}")
    bmode = bitwuzla_sat_mode()
    backends = bitwuzla_sat_backends()
    if bmode != "cadical" and (bmode != "auto" or any(b in backends for b in ("kissat", "cms"))):
        parts.append(f"bz_sat({bmode}:{','.join(backends)})")
    return ", ".join(parts)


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
    logic = re.match(r"\s*\(set-logic (QF_A?(?:UF)?BV)\)", query)
    has_uf = re.search(r"\(declare-fun (\|[^|]*\||\S+) \(\s*[^)\s]", query)
    beyond = (has_uf and (not logic or "UF" not in logic[1])) or (logic and "A" not in logic[1] and "(Array " in query)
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

_DEFAULT_WORKER = _WORKER

# Persistent Bitwuzla child process (separate OS process from Z3/Yices2: zero Python GIL contention).
_BZ_CHILD = r"""
import ctypes, json, os, re, resource, signal, sys, time, traceback
import bitwuzla as bz

try:
    ctypes.CDLL(None).prctl(1, signal.SIGKILL, 0, 0, 0)  # PR_SET_PDEATHSIG
except Exception:
    pass
if os.getppid() == 1:
    os._exit(0)

questions, replies = os.fdopen(os.dup(0), "rb"), os.fdopen(os.dup(1), "wb")
os.dup2(os.open(os.devnull, os.O_RDONLY), 0)
os.dup2(2, 1)


def solve_bz(query, budget, sat_solver, abs_bv, want_model):
    options = bz.Options()
    if sat_solver and sat_solver != "cadical":
        options.set(bz.Option.SAT_SOLVER, sat_solver)
    if abs_bv and abs_bv != 33:
        options.set(bz.Option.ABSTRACTION_BV_SIZE, int(abs_bv))
    if sat_solver != "cms":
        options.set(bz.Option.TIME_LIMIT_PER, budget)
    if want_model:
        options.set(bz.Option.PRODUCE_MODELS, True)
    parser = bz.Parser(bz.TermManager(), options, "smt2")
    end, late = time.monotonic() + budget / 1000.0, []
    if sat_solver != "cms":
        def over():
            if time.monotonic() > end:
                late.append(True)
            return bool(late)
        parser.configure_terminator(over)
    try:
        parser.parse(query, True, False)
    except bz.BitwuzlaException:
        if not late:
            raise
    if late:
        return "unknown", None
    if sat_solver != "cms":
        parser.configure_terminator(lambda: False)
    solver = parser.bitwuzla()
    answer = str(solver.check_sat())
    model = None
    if answer == "sat" and want_model:
        model = {}
        for t in parser.get_declared_funs():
            s = t.sort()
            if s.is_bv():
                model[t.symbol().strip("|")] = ([], f"(_ bv{solver.get_value(t).value(10)} {s.bv_size()})")
            elif s.is_bool():
                model[t.symbol().strip("|")] = ([], "true" if solver.get_value(t).value() else "false")
    return answer, model


while True:
    size = questions.readline()
    if not size:
        break
    query, budget, sat_solver, abs_bv, want_model = json.loads(questions.read(int(size) + 1))
    began = time.monotonic()
    try:
        ans, model = solve_bz(query, budget, sat_solver, abs_bv, want_model)
        reply = {
            "ans": ans,
            "ms": round((time.monotonic() - began) * 1000.0, 3),
            "model": model,
            "peak": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss << 10,
            "solver": f"bitwuzla:{sat_solver}",
        }
    except Exception as why:
        text = "".join(traceback.format_exception(why))
        reply = {
            "error": text[-1500:],
            "memory": isinstance(why, MemoryError) or bool(re.search("out of memory|bad_alloc", text)),
        }
    data = json.dumps(reply).encode()
    replies.write(b"%d\n%s\n" % (len(data), data))
    replies.flush()
"""

# Persistent 2nd-solver child process (Z3 4.16 + lazy persistent Yices2 subprocesses, disjoint from Bitwuzla's GIL).
_PEER_CHILD = r"""
import atexit, ctypes, json, os, re, resource, select, signal, subprocess, sys, time, traceback
import z3 as z

try:
    ctypes.CDLL(None).prctl(1, signal.SIGKILL, 0, 0, 0)  # PR_SET_PDEATHSIG
except Exception:
    pass
if os.getppid() == 1:
    os._exit(0)

yices_bin = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] else None
questions, replies = os.fdopen(os.dup(0), "rb"), os.fdopen(os.dup(1), "wb")
os.dup2(os.open(os.devnull, os.O_RDONLY), 0)
os.dup2(2, 1)

CHECKSAT_RE = re.compile(r"\(\s*check-sat\s*\)")
DECL0_RE = re.compile(r"\(declare-(?:fun|const)\s+(\|[^|]*\||\S+)\s+(?:\(\s*\)\s+)?((?:\(_ BitVec \d+\)|Bool))")
BV_VAL_RE = re.compile(r"^\(_\s+bv\d+\s+\d+\)$")
TOKEN_RE = re.compile(r"\|[^|]*\||[()]|[^\s()|]+")


def parts(text, at):
    out, depth, began = [], 0, at
    for m in TOKEN_RE.finditer(text, at):
        tok = m[0]
        if tok == ")":
            depth -= 1
            if not depth:
                return out, m.end()
        if depth == 1:
            began = m.start() if tok == "(" else began
            if tok != "(":
                out.append(text[began if tok == ")" else m.start():m.end()])
        depth += tok == "("
    raise ValueError("a list without an end")


def number(value):
    if z.is_bv_value(value):
        return f"(_ bv{value.as_long()} {value.size()})"
    return str(value).lower() if z.is_true(value) or z.is_false(value) else None


def values_of(solver):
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


def by_z3(query, budget, want_model):
    logic = re.match(r"\s*\(set-logic (QF_A?(?:UF)?BV)\)", query)
    has_uf = re.search(r"\(declare-fun (\|[^|]*\||\S+) \(\s*[^)\s]", query)
    beyond = (has_uf and (not logic or "UF" not in logic[1])) or (logic and "A" not in logic[1] and "(Array " in query)
    ctx = z.Context()
    solver = z.SolverFor(logic[1], ctx=ctx) if logic and not beyond else z.Solver(ctx=ctx)
    solver.set(timeout=budget)
    try:
        solver.from_string(query)
    except z.Z3Exception as why:
        if str(why).strip() not in ("canceled", "timeout"):
            raise
        return "unknown", None
    answer = str(solver.check())
    if answer == "unknown" and "memory" in solver.reason_unknown():
        raise MemoryError(solver.reason_unknown())
    model = None
    if answer == "sat" and want_model:
        try:
            model = values_of(solver)
        except Exception:
            model = None
    return answer, model


def _pdeathsig():
    try:
        ctypes.CDLL(None).prctl(1, signal.SIGKILL, 0, 0, 0)
    except Exception:
        pass


class _YicesProc:
    def __init__(self, binary, delegate):
        self.binary = binary
        self.delegate = delegate
        self.proc = None

    def _start(self):
        self.close()
        cmd = [self.binary, "--bvconst-in-decimal"]
        if self.delegate and self.delegate != "native":
            cmd.append(f"--delegate={self.delegate}")
        self.proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            bufsize=0, preexec_fn=_pdeathsig,
        )
        os.set_blocking(self.proc.stdin.fileno(), False)
        os.set_blocking(self.proc.stdout.fileno(), False)
        os.set_blocking(self.proc.stderr.fileno(), False)

    def _pump(self, payload, deadline, need_balanced=False):
        in_fd, out_fd, err_fd = self.proc.stdin.fileno(), self.proc.stdout.fileno(), self.proc.stderr.fileno()
        view = memoryview(payload)
        sent = 0
        out_buf, err_buf = bytearray(), bytearray()
        poll = select.poll()
        poll.register(out_fd, select.POLLIN)
        poll.register(err_fd, select.POLLIN)
        if view:
            poll.register(in_fd, select.POLLOUT)
        while True:
            if sent == len(view):
                if need_balanced:
                    if self._balanced(out_buf):
                        return bytes(out_buf), bytes(err_buf), False
                elif b"\n" in out_buf:
                    return bytes(out_buf), bytes(err_buf), False
            left = deadline - time.monotonic()
            if left <= 0:
                return bytes(out_buf), bytes(err_buf), True
            events = poll.poll(min(left, 0.25) * 1000.0)
            for fd, ev in events:
                if fd == in_fd and (ev & select.POLLOUT):
                    try:
                        n = os.write(in_fd, view[sent:sent + 65536])
                        sent += n
                        if sent >= len(view):
                            poll.unregister(in_fd)
                    except BlockingIOError:
                        pass
                    except OSError:
                        return bytes(out_buf), bytes(err_buf), False
                elif fd == out_fd and (ev & (select.POLLIN | select.POLLHUP)):
                    try:
                        chunk = os.read(out_fd, 65536)
                    except BlockingIOError:
                        chunk = b""
                    if not chunk:
                        return bytes(out_buf), bytes(err_buf), False
                    out_buf.extend(chunk)
                elif fd == err_fd and (ev & select.POLLIN):
                    try:
                        chunk = os.read(err_fd, 65536)
                        if chunk:
                            err_buf.extend(chunk[-4096:])
                    except BlockingIOError:
                        pass

    @staticmethod
    def _balanced(buf):
        text = buf.decode("utf-8", "replace")
        depth, seen_open, in_bar = 0, False, False
        for ch in text:
            if ch == "|":
                in_bar = not in_bar
            elif not in_bar:
                if ch == "(":
                    depth += 1
                    seen_open = True
                elif ch == ")":
                    depth -= 1
                    if seen_open and depth == 0:
                        return True
        return False

    def _parse_model(self, raw):
        text = raw.decode("utf-8", "replace").strip()
        at = text.find("(")
        if at < 0:
            return None
        entries, _ = parts(text, at)
        out = {}
        for entry in entries:
            pair, _ = parts(entry, 0)
            if len(pair) != 2:
                continue
            sym, val = pair[0].strip("|"), pair[1].strip()
            if val in ("true", "false") or BV_VAL_RE.match(val):
                out[sym] = ([], val)
        return out

    def ask(self, query, budget_ms, want_model):
        if self.proc is None or self.proc.poll() is not None:
            self._start()
        t0 = time.monotonic()
        deadline = t0 + budget_ms / 1000.0
        q_body = query if CHECKSAT_RE.search(query) else (query.rstrip() + "\n(check-sat)")
        syms = []
        if want_model:
            seen = set()
            for m in DECL0_RE.finditer(query):
                s = m.group(1)
                if s not in seen:
                    seen.add(s)
                    syms.append(s)
        payload = (q_body.rstrip() + ("\n" if want_model else "\n(reset)\n")).encode("utf-8")
        out_b, _, timed_out = self._pump(payload, deadline, need_balanced=False)
        if timed_out:
            self.close()
            return "unknown", None, (time.monotonic() - t0) * 1000.0
        line = out_b.split(b"\n", 1)[0].decode("utf-8", "replace").strip()
        if line not in ("sat", "unsat", "unknown"):
            self.close()
            return "error", None, (time.monotonic() - t0) * 1000.0
        model = None
        if want_model:
            if line == "sat":
                if syms:
                    gv = f"(get-value ({' '.join(syms)}))\n(reset)\n".encode("utf-8")
                    gv_deadline = min(deadline, time.monotonic() + 2.0)
                    m_out, _, m_to = self._pump(gv, gv_deadline, need_balanced=True)
                    if m_to:
                        self.close()
                    else:
                        try:
                            model = self._parse_model(m_out)
                        except Exception:
                            self.close()
                            model = None
                else:
                    model = {}
                    try:
                        os.write(self.proc.stdin.fileno(), b"(reset)\n")
                    except OSError:
                        self.close()
            else:
                try:
                    os.write(self.proc.stdin.fileno(), b"(reset)\n")
                except OSError:
                    self.close()
        return line, model, (time.monotonic() - t0) * 1000.0

    def close(self):
        if self.proc is not None:
            try:
                self.proc.kill()
                self.proc.wait(timeout=2)
            except Exception:
                pass
            for s in (self.proc.stdin, self.proc.stdout, self.proc.stderr):
                try:
                    if s:
                        s.close()
                except Exception:
                    pass
            self.proc = None


_YICES = {}


def _yices(delegate):
    if delegate not in _YICES:
        _YICES[delegate] = _YicesProc(yices_bin, delegate)
    return _YICES[delegate]


def _close_all():
    for y in list(_YICES.values()):
        y.close()
    _YICES.clear()


atexit.register(_close_all)

try:
    while True:
        size = questions.readline()
        if not size:
            break
        query, budget, want_model, peer_mode, yices_delegate, allow_fallback = json.loads(questions.read(int(size) + 1))
        began = time.monotonic()
        try:
            used = "z3"
            if peer_mode == "yices2" and yices_bin:
                # Cap Yices2 before Z3 fallback so an unfavorable query can never burn 60s
                # (all huge QF_BV wins finish in <=3.3s; fallback gives remaining budget to Z3).
                cap = 6000 if len(query) >= 100_000 else 4000
                soft = min(budget, cap) if (allow_fallback and budget >= cap + 1000) else budget
                ans, model, _ = _yices(yices_delegate).ask(query, soft, want_model)
                used = f"yices2:{yices_delegate}"
                if ans not in ("sat", "unsat") and allow_fallback:
                    rem = int(budget - (time.monotonic() - began) * 1000.0)
                    if rem >= 100:
                        ans, model = by_z3(query, rem, want_model)
                        used = "z3:fallback"
                    elif ans == "error":
                        ans = "unknown"
                elif ans == "error":
                    ans = "unknown"
            else:
                ans, model = by_z3(query, budget, want_model)
                used = "z3"
            reply = {
                "ans": ans,
                "ms": round((time.monotonic() - began) * 1000.0, 3),
                "model": model,
                "peak": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss << 10,
                "solver": used,
            }
        except Exception as why:
            text = "".join(traceback.format_exception(why))
            reply = {
                "error": text[-1500:],
                "memory": isinstance(why, MemoryError) or bool(re.search("out of memory|bad_alloc", text)),
            }
        data = json.dumps(reply).encode()
        replies.write(b"%d\n%s\n" % (len(data), data))
        replies.flush()
finally:
    _close_all()
"""

# De-GIL multi-process supervisor worker: Bitwuzla, Lee-SAT (`pare-bv-sat`), and Peer (Yices2/Z3) run in separate
# persistent OS processes with zero Python GIL contention, strict 2-of-N independent quorum, and sound early `sat` cancellation.
_PARALLEL_WORKER = r"""
import atexit, ctypes, json, os, re, resource, select, signal, subprocess, sys, time

serial = sys.argv[1] == "1"
second_mode = sys.argv[2]
bz_mode = sys.argv[3]
delegate_mode = sys.argv[4]
yices_bin = sys.argv[5] if len(sys.argv) > 5 and sys.argv[5] else ""
lee_mode = sys.argv[6] if len(sys.argv) > 6 and sys.argv[6] else "auto"
lee_bin = sys.argv[7] if len(sys.argv) > 7 and sys.argv[7] else ""

questions, replies = os.fdopen(os.dup(0), "rb"), os.fdopen(os.dup(1), "wb")
os.dup2(os.open(os.devnull, os.O_RDONLY), 0)
os.dup2(2, 1)

from pare_x86_core import solver as _mod

GRACE, PEER_SAT_GRACE, QUORUM_GRACE, LOOK = 0.25, 0.25, 0.03, 5000
TOKEN_RE = re.compile(r"\|[^|]*\||[()]|[^\s()|]+")
DECL_RE = re.compile(r"(?:^|\s)(\(declare-(?:fun|const)\s)")
DECL0_SORT_RE = re.compile(
    r"\(declare-(?:fun|const)\s+(\|[^|]*\||\S+)\s+(?:\(\s*\)\s+)?(?:\(_\s+BitVec\s+(\d+)\)|(Bool))"
)


def parts(text, at):
    out, depth, began = [], 0, at
    for m in TOKEN_RE.finditer(text, at):
        tok = m[0]
        if tok == ")":
            depth -= 1
            if not depth:
                return out, m.end()
        if depth == 1:
            began = m.start() if tok == "(" else began
            if tok != "(":
                out.append(text[began if tok == ")" else m.start():m.end()])
        depth += tok == "("
    raise ValueError("a list without an end")


def with_values(query, values):
    out, done = [], 0
    for m in DECL_RE.finditer(query):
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


def _lee_preexec():
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_AS, (_mod.MEMORY_LIMIT, _mod.MEMORY_LIMIT))
    try:
        libc = ctypes.CDLL(None)
        libc.prctl(4, 0, 0, 0, 0)  # PR_SET_DUMPABLE = 0
        libc.prctl(1, signal.SIGKILL, 0, 0, 0)  # PR_SET_PDEATHSIG = SIGKILL
    except Exception:
        pass
    if os.getppid() == 1:
        os._exit(0)


def _convert_lee_model(query, raw_model):
    if not isinstance(raw_model, dict):
        return None
    sorts = {}
    for m in DECL0_SORT_RE.finditer(query):
        sym = m.group(1).strip("|")
        if m.group(2):
            sorts[sym] = int(m.group(2))
        elif m.group(3) == "Bool":
            sorts[sym] = "Bool"
    out = {}
    for k, v in raw_model.items():
        sym = k.strip("|")
        sort = sorts.get(sym)
        if isinstance(v, bool) and sort == "Bool":
            out[sym] = ([], "true" if v else "false")
        elif isinstance(v, str) and v.startswith("0x") and isinstance(sort, int):
            try:
                out[sym] = ([], f"(_ bv{int(v, 16)} {sort})")
            except ValueError:
                return None
        elif sort is None:
            continue
        else:
            return None
    return out


class _LeeProc:
    def __init__(self, binary):
        self.binary = binary
        self.proc = None
        self.buf = bytearray()

    def ensure(self):
        if self.proc is None or self.proc.poll() is not None:
            self.close()
            self.proc = subprocess.Popen(
                [self.binary, "--serve", "--threads", "1"],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                bufsize=0, preexec_fn=_lee_preexec,
            )
            os.set_blocking(self.proc.stdin.fileno(), False)
            os.set_blocking(self.proc.stdout.fileno(), False)
            os.set_blocking(self.proc.stderr.fileno(), False)
            self.buf = bytearray()

    def close(self):
        if self.proc is not None:
            try:
                self.proc.kill()
                self.proc.wait(timeout=2)
            except Exception:
                pass
            for s in (self.proc.stdin, self.proc.stdout, self.proc.stderr):
                try:
                    if s:
                        s.close()
                except Exception:
                    pass
            self.proc = None
            self.buf = bytearray()

    @staticmethod
    def frame(query, budget_ms, want_model):
        return (json.dumps({
            "cmd": "solve_smt2",
            "smt2": query,
            "timeout_ms": max(1, int(budget_ms)),
            "produce_model": bool(want_model),
            "fraig": True,
            "emit_cuts": False,
            "max_threads": 1,
        }, separators=(",", ":")) + "\n").encode("utf-8")

    def peak_rss(self):
        if self.proc is None:
            return 0
        try:
            with open(f"/proc/{self.proc.pid}/status", "r") as f:
                for line in f:
                    if line.startswith("VmHWM:"):
                        return int(line.split()[1]) << 10
        except Exception:
            pass
        return 0

    def try_pop(self, query, t0):
        nl = self.buf.find(b"\n")
        if nl < 0:
            return None
        line = bytes(self.buf[:nl])
        del self.buf[:nl + 1]
        elapsed = round((time.monotonic() - t0) * 1000.0, 3)
        try:
            obj = json.loads(line.decode("utf-8", "replace"))
        except Exception as why:
            return {"ans": "unknown", "ms": elapsed, "model": None, "peak": 0, "solver": "pare-bv-sat", "lee_error": str(why)}
        if not isinstance(obj, dict) or not obj.get("ok"):
            return {"ans": "unknown", "ms": elapsed, "model": None, "peak": 0, "solver": "pare-bv-sat", "lee_error": str(obj.get("error", "bad_response")) if isinstance(obj, dict) else "bad_response"}
        ans = obj.get("status", "unknown")
        if ans not in ("unsat", "sat", "unknown"):
            return {"ans": "unknown", "ms": elapsed, "model": None, "peak": 0, "solver": "pare-bv-sat", "lee_error": f"bad status {ans!r}"}
        model = _convert_lee_model(query, obj.get("model")) if ans == "sat" and "model" in obj else None
        return {
            "ans": ans,
            "ms": round(float(obj.get("elapsed_ms", elapsed)), 3),
            "model": model,
            "peak": self.peak_rss(),
            "solver": "pare-bv-sat",
        }

    def ask_one(self, query, budget_ms, want_model, deadline):
        t0 = time.monotonic()
        try:
            self.ensure()
        except Exception as why:
            return {"ans": "unknown", "ms": 0.0, "model": None, "peak": 0, "solver": "pare-bv-sat", "lee_error": str(why)}
        payload = memoryview(self.frame(query, budget_ms, want_model))
        sent = 0
        in_fd, out_fd, err_fd = self.proc.stdin.fileno(), self.proc.stdout.fileno(), self.proc.stderr.fileno()
        poll = select.poll()
        poll.register(in_fd, select.POLLOUT)
        poll.register(out_fd, select.POLLIN)
        poll.register(err_fd, select.POLLIN)
        while True:
            got = self.try_pop(query, t0)
            if got is not None:
                return got
            left = deadline - time.monotonic()
            if left <= 0:
                self.close()
                return {"ans": "unknown", "ms": round((time.monotonic() - t0) * 1000.0, 3), "model": None, "peak": 0, "solver": "pare-bv-sat"}
            for fd, ev in poll.poll(min(left, 0.2) * 1000.0):
                if fd == in_fd and (ev & select.POLLOUT):
                    try:
                        n = os.write(in_fd, payload[sent:sent + 65536])
                        sent += n
                        if sent >= len(payload):
                            poll.unregister(in_fd)
                    except BlockingIOError:
                        pass
                    except OSError:
                        self.close()
                        return {"ans": "unknown", "ms": round((time.monotonic() - t0) * 1000.0, 3), "model": None, "peak": 0, "solver": "pare-bv-sat", "lee_error": "pipe_write_error"}
                elif fd == out_fd and (ev & (select.POLLIN | select.POLLHUP)):
                    try:
                        chunk = os.read(out_fd, 65536)
                    except BlockingIOError:
                        chunk = b""
                    if not chunk:
                        self.close()
                        return {"ans": "unknown", "ms": round((time.monotonic() - t0) * 1000.0, 3), "model": None, "peak": 0, "solver": "pare-bv-sat", "lee_error": "eof"}
                    self.buf.extend(chunk)
                elif fd == err_fd and (ev & select.POLLIN):
                    try:
                        os.read(err_fd, 65536)
                    except BlockingIOError:
                        pass


class _Sub:
    def __init__(self, script, args=()):
        self.script = script
        self.args = tuple(args)
        self.proc = None
        self.buf = bytearray()

    def ensure(self):
        if self.proc is None or self.proc.poll() is not None:
            self.close()
            self.proc = subprocess.Popen(
                _mod._command(self.script, self.args),
                bufsize=0, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=None,
            )
            os.set_blocking(self.proc.stdin.fileno(), False)
            os.set_blocking(self.proc.stdout.fileno(), False)
            self.buf = bytearray()

    def close(self):
        if self.proc is not None:
            try:
                self.proc.kill()
                self.proc.wait(timeout=2)
            except Exception:
                pass
            for s in (self.proc.stdin, self.proc.stdout):
                try:
                    if s:
                        s.close()
                except Exception:
                    pass
            self.proc = None
            self.buf = bytearray()

    def frame(self, obj):
        data = json.dumps(obj).encode()
        return b"%d\n%s\n" % (len(data), data)

    def try_pop(self):
        nl = self.buf.find(b"\n")
        if nl < 0:
            return None
        size = int(self.buf[:nl])
        if len(self.buf) >= nl + 1 + size + 1:
            msg = json.loads(self.buf[nl + 1:nl + 1 + size])
            del self.buf[:nl + 1 + size + 1]
            return msg
        return None


def _ask_one(sub, obj, deadline):
    sub.ensure()
    payload = memoryview(sub.frame(obj))
    sent = 0
    in_fd, out_fd = sub.proc.stdin.fileno(), sub.proc.stdout.fileno()
    poll = select.poll()
    poll.register(out_fd, select.POLLIN)
    poll.register(in_fd, select.POLLOUT)
    while True:
        msg = sub.try_pop()
        if msg is not None:
            return msg
        left = deadline - time.monotonic()
        if left <= 0:
            sub.close()
            return {"timeout": True}
        for fd, ev in poll.poll(min(left, 0.2) * 1000.0):
            if fd == in_fd and (ev & select.POLLOUT):
                try:
                    n = os.write(in_fd, payload[sent:sent + 65536])
                    sent += n
                    if sent >= len(payload):
                        poll.unregister(in_fd)
                except BlockingIOError:
                    pass
                except OSError:
                    code = sub.proc.wait() if sub.proc else -1
                    sub.close()
                    return {"eof": True, "code": code}
            elif fd == out_fd and (ev & (select.POLLIN | select.POLLHUP)):
                try:
                    chunk = os.read(out_fd, 65536)
                except BlockingIOError:
                    chunk = b""
                if not chunk:
                    code = sub.proc.wait() if sub.proc else -1
                    sub.close()
                    return {"eof": True, "code": code}
                sub.buf.extend(chunk)


bz_sub = _Sub(_mod._BZ_CHILD)
peer_sub = _Sub(_mod._PEER_CHILD, (yices_bin,))
lee_sub = _LeeProc(lee_bin) if lee_bin else None
bz_backends = _mod.bitwuzla_sat_backends()


def _cleanup(*_):
    bz_sub.close()
    peer_sub.close()
    if lee_sub is not None:
        lee_sub.close()


atexit.register(_cleanup)
signal.signal(signal.SIGTERM, lambda *_: (_cleanup(), os._exit(0)))


def _wait_dual(bz_req, peer_req, t0, bz_deadline, peer_deadline, bz_sat):
    bz_sub.ensure()
    peer_sub.ensure()
    bz_pay, peer_pay = memoryview(bz_sub.frame(bz_req)), memoryview(peer_sub.frame(peer_req))
    bz_sent = peer_sent = 0
    bz_in, bz_out = bz_sub.proc.stdin.fileno(), bz_sub.proc.stdout.fileno()
    peer_in, peer_out = peer_sub.proc.stdin.fileno(), peer_sub.proc.stdout.fileno()
    poll = select.poll()
    poll.register(bz_in, select.POLLOUT)
    poll.register(bz_out, select.POLLIN)
    poll.register(peer_in, select.POLLOUT)
    poll.register(peer_out, select.POLLIN)
    bz_msg = peer_msg = None
    bz_grace_until = peer_grace_until = None

    while bz_msg is None or peer_msg is None:
        now = time.monotonic()
        if bz_msg is None and now >= bz_deadline:
            bz_sub.close()
            bz_msg = {"ans": "unknown", "ms": round((now - t0) * 1000.0, 3), "model": None, "peak": 0, "solver": f"bitwuzla:{bz_sat}"}
            for fd in (bz_in, bz_out):
                try:
                    poll.unregister(fd)
                except KeyError:
                    pass
            continue
        if peer_msg is None and now >= peer_deadline:
            peer_sub.close()
            peer_msg = {"ans": "unknown", "ms": round((now - t0) * 1000.0, 3), "model": None, "peak": 0, "solver": peer_req[3]}
            for fd in (peer_in, peer_out):
                try:
                    poll.unregister(fd)
                except KeyError:
                    pass
            continue
        if peer_msg is not None and bz_msg is None and peer_grace_until is not None and now >= peer_grace_until:
            break
        if bz_msg is not None and peer_msg is None and bz_grace_until is not None and now >= bz_grace_until:
            break
        waits = [0.1]
        if bz_msg is None:
            waits.append(max(0.001, bz_deadline - now))
        if peer_msg is None:
            waits.append(max(0.001, peer_deadline - now))
        if bz_grace_until is not None and peer_msg is None:
            waits.append(max(0.001, bz_grace_until - now))
        if peer_grace_until is not None and bz_msg is None:
            waits.append(max(0.001, peer_grace_until - now))
        for fd, ev in poll.poll(min(waits) * 1000.0):
            if fd == bz_in and (ev & select.POLLOUT):
                try:
                    n = os.write(bz_in, bz_pay[bz_sent:bz_sent + 65536])
                    bz_sent += n
                    if bz_sent >= len(bz_pay):
                        poll.unregister(bz_in)
                except BlockingIOError:
                    pass
                except OSError:
                    code = bz_sub.proc.wait() if bz_sub.proc else -1
                    bz_sub.close()
                    bz_msg = {"eof": True, "code": code}
                    for ufd in (bz_in, bz_out):
                        try:
                            poll.unregister(ufd)
                        except KeyError:
                            pass
            elif fd == peer_in and (ev & select.POLLOUT):
                try:
                    n = os.write(peer_in, peer_pay[peer_sent:peer_sent + 65536])
                    peer_sent += n
                    if peer_sent >= len(peer_pay):
                        poll.unregister(peer_in)
                except BlockingIOError:
                    pass
                except OSError:
                    code = peer_sub.proc.wait() if peer_sub.proc else -1
                    peer_sub.close()
                    peer_msg = {"eof": True, "code": code}
                    for ufd in (peer_in, peer_out):
                        try:
                            poll.unregister(ufd)
                        except KeyError:
                            pass
            elif fd == bz_out and (ev & (select.POLLIN | select.POLLHUP)):
                try:
                    chunk = os.read(bz_out, 65536)
                except BlockingIOError:
                    chunk = b""
                if not chunk:
                    code = bz_sub.proc.wait() if bz_sub.proc else -1
                    bz_sub.close()
                    bz_msg = {"eof": True, "code": code}
                    for ufd in (bz_in, bz_out):
                        try:
                            poll.unregister(ufd)
                        except KeyError:
                            pass
                else:
                    bz_sub.buf.extend(chunk)
                    got = bz_sub.try_pop()
                    if got is not None:
                        bz_msg = got
                        try:
                            poll.unregister(bz_out)
                        except KeyError:
                            pass
                        if peer_msg is None and got.get("ans") == "sat":
                            bz_grace_until = time.monotonic() + GRACE
            elif fd == peer_out and (ev & (select.POLLIN | select.POLLHUP)):
                try:
                    chunk = os.read(peer_out, 65536)
                except BlockingIOError:
                    chunk = b""
                if not chunk:
                    code = peer_sub.proc.wait() if peer_sub.proc else -1
                    peer_sub.close()
                    peer_msg = {"eof": True, "code": code}
                    for ufd in (peer_in, peer_out):
                        try:
                            poll.unregister(ufd)
                        except KeyError:
                            pass
                else:
                    peer_sub.buf.extend(chunk)
                    got = peer_sub.try_pop()
                    if got is not None:
                        peer_msg = got
                        try:
                            poll.unregister(peer_out)
                        except KeyError:
                            pass
                        if bz_msg is None and got.get("ans") == "sat" and got.get("model") is not None:
                            peer_grace_until = time.monotonic() + PEER_SAT_GRACE
    return bz_msg, peer_msg


def _drain_pending(sub, deadline):
    if sub.proc is None:
        return {"eof": True}
    out_fd = sub.proc.stdout.fileno()
    poll = select.poll()
    poll.register(out_fd, select.POLLIN)
    while True:
        got = sub.try_pop()
        if got is not None:
            return got
        left = deadline - time.monotonic()
        if left <= 0:
            sub.close()
            return {"timeout": True}
        for _, ev in poll.poll(min(left, 0.2) * 1000.0):
            if ev & (select.POLLIN | select.POLLHUP):
                try:
                    chunk = os.read(out_fd, 65536)
                except BlockingIOError:
                    chunk = b""
                if not chunk:
                    code = sub.proc.wait() if sub.proc else -1
                    sub.close()
                    return {"eof": True, "code": code}
                sub.buf.extend(chunk)


def _check_quorum(done):
    bz = done.get("bz")
    if bz is not None and (bz.get("eof") or "error" in bz):
        return "fatal", bz, done.get("peer") or done.get("lee") or bz
    sats = [k for k in ("bz", "lee", "peer") if k in done and done[k].get("ans") == "sat"]
    unsats = [k for k in ("bz", "lee", "peer") if k in done and done[k].get("ans") == "unsat"]
    if sats and unsats:
        if "bz" in sats:
            return "disagree", done["bz"], done[unsats[0]]
        if "bz" in unsats:
            return "disagree", done["bz"], done[sats[0]]
        return "disagree", done[unsats[0]], done[sats[0]]
    if len(unsats) >= 2:
        return "quorum", done[unsats[0]], done[unsats[1]]
    if len(sats) >= 2:
        return "quorum", done[sats[0]], done[sats[1]]
    peer = done.get("peer")
    if peer is not None and (peer.get("eof") or "error" in peer):
        return "peer_fatal", bz or peer, peer
    return None, None, None


def _run_quorum_lee(query, budget, plan):
    global peer_sub, lee_sub
    bz_sat, bz_abs = plan["bz_sat"], plan["bz_abs_bv"]
    peer_mode, y_del = plan["peer"], plan["yices_delegate"]
    hedge_ms = plan["lee_hedge_ms"]
    bz_pad = 0.05 if bz_sat == "cms" else 10.0
    peer_pad = 10.0
    lee_pad = 2.0
    t0 = time.monotonic()

    if serial:
        bz_msg = _ask_one(bz_sub, [query, budget, bz_sat, bz_abs, False], t0 + budget / 1000.0 + bz_pad)
        if bz_msg.get("timeout"):
            bz_msg = {"ans": "unknown", "ms": float(budget), "model": None, "peak": 0, "solver": f"bitwuzla:{bz_sat}"}
        if bz_msg.get("eof") or "error" in bz_msg:
            return bz_msg, {"ans": "unknown", "ms": 0.0, "peak": 0, "solver": "pare-bv-sat"}
        t1 = time.monotonic()
        lee_msg = lee_sub.ask_one(query, budget, False, t1 + budget / 1000.0 + lee_pad)
        done = {"bz": bz_msg, "lee": lee_msg}
        kind, a, b = _check_quorum(done)
        if kind in ("quorum", "disagree"):
            if kind == "disagree":
                print(f"warning: SOLVER DISAGREEMENT: {a.get('solver')}={a.get('ans')} vs {b.get('solver')}={b.get('ans')}", file=sys.stderr, flush=True)
            return a, b
        t2 = time.monotonic()
        peer_msg = _ask_one(peer_sub, [query, budget, False, peer_mode, y_del, True], t2 + budget / 1000.0 + peer_pad)
        if peer_msg.get("timeout"):
            peer_msg = {"ans": "unknown", "ms": float(budget), "model": None, "peak": 0, "solver": peer_mode}
        done["peer"] = peer_msg
        kind, a, b = _check_quorum(done)
        if kind == "disagree":
            print(f"warning: SOLVER DISAGREEMENT: {a.get('solver')}={a.get('ans')} vs {b.get('solver')}={b.get('ans')}", file=sys.stderr, flush=True)
            return a, b
        if kind in ("quorum", "peer_fatal", "fatal"):
            return a, b
        return bz_msg, peer_msg

    poll = select.poll()
    active = {}     # slot -> dict(sub, in_fd, out_fd, err_fd, pay, sent, start, deadline)
    started = set()
    done = {}

    def _unreg(fd):
        if fd is not None:
            try:
                poll.unregister(fd)
            except KeyError:
                pass

    def _close_slot(slot):
        info = active.pop(slot, None)
        if info is None:
            return
        _unreg(info["in_fd"])
        _unreg(info["out_fd"])
        _unreg(info["err_fd"])
        info["sub"].close()

    def _close_all_active():
        for s in list(active):
            _close_slot(s)

    def _launch_bz(now):
        bz_sub.ensure()
        pay = memoryview(bz_sub.frame([query, budget, bz_sat, bz_abs, False]))
        in_fd, out_fd = bz_sub.proc.stdin.fileno(), bz_sub.proc.stdout.fileno()
        poll.register(in_fd, select.POLLOUT)
        poll.register(out_fd, select.POLLIN)
        active["bz"] = {"sub": bz_sub, "in_fd": in_fd, "out_fd": out_fd, "err_fd": None, "pay": pay, "sent": 0, "start": now, "deadline": now + budget / 1000.0 + bz_pad}
        started.add("bz")

    def _launch_lee(now):
        try:
            lee_sub.ensure()
        except Exception as why:
            done["lee"] = {"ans": "unknown", "ms": 0.0, "model": None, "peak": 0, "solver": "pare-bv-sat", "lee_error": str(why)}
            started.add("lee")
            return
        pay = memoryview(lee_sub.frame(query, budget, True))
        in_fd, out_fd, err_fd = lee_sub.proc.stdin.fileno(), lee_sub.proc.stdout.fileno(), lee_sub.proc.stderr.fileno()
        poll.register(in_fd, select.POLLOUT)
        poll.register(out_fd, select.POLLIN)
        poll.register(err_fd, select.POLLIN)
        active["lee"] = {"sub": lee_sub, "in_fd": in_fd, "out_fd": out_fd, "err_fd": err_fd, "pay": pay, "sent": 0, "start": now, "deadline": now + budget / 1000.0 + lee_pad}
        started.add("lee")

    def _launch_peer(now):
        if "peer" in started:
            return
        rem = max(50, int(budget - (now - t0) * 1000.0))
        peer_sub.ensure()
        pay = memoryview(peer_sub.frame([query, rem, True, peer_mode, y_del, True]))
        in_fd, out_fd = peer_sub.proc.stdin.fileno(), peer_sub.proc.stdout.fileno()
        poll.register(in_fd, select.POLLOUT)
        poll.register(out_fd, select.POLLIN)
        active["peer"] = {"sub": peer_sub, "in_fd": in_fd, "out_fd": out_fd, "err_fd": None, "pay": pay, "sent": 0, "start": now, "deadline": now + rem / 1000.0 + peer_pad}
        started.add("peer")

    _launch_bz(t0)
    _launch_lee(t0)
    if hedge_ms == 0 or "lee" in done:
        _launch_peer(t0)
    hedge_at = None if (hedge_ms is None or "peer" in started) else (t0 + hedge_ms / 1000.0)
    quorum_grace_until = None
    sat_grace_until = None
    tried_confirm = set()

    def _try_confirm_sat():
        global peer_sub, lee_sub
        # Try sound independent model verification before cancelling any busy solver.
        # 1. Lee-SAT found `sat` + model while Bitwuzla (and maybe Peer) is busy.
        if "lee" in done and done["lee"].get("ans") == "sat" and "lee" not in tried_confirm:
            tried_confirm.add("lee")
            raw_m = done["lee"].get("model")
            if raw_m is not None:
                try:
                    q_model = with_values(query, raw_m)
                except Exception:
                    q_model = None
                if q_model is not None:
                    look_budget = min(budget, LOOK)
                    if "peer" not in active:
                        look = _ask_one(peer_sub, [q_model, look_budget, False, peer_mode, y_del, True], time.monotonic() + look_budget / 1000.0 + 5.0)
                        if look.get("ans") == "sat":
                            _close_all_active()
                            return done["lee"], {"ans": "sat", "ms": look.get("ms", 0.0), "peak": look.get("peak", 0), "solver": look.get("solver", peer_mode)}
                    else:
                        alt_peer = _Sub(_mod._PEER_CHILD, (yices_bin,))
                        look = _ask_one(alt_peer, [q_model, look_budget, False, peer_mode, y_del, True], time.monotonic() + look_budget / 1000.0 + 5.0)
                        if look.get("ans") == "sat":
                            _close_all_active()
                            peer_sub = alt_peer
                            return done["lee"], {"ans": "sat", "ms": look.get("ms", 0.0), "peak": look.get("peak", 0), "solver": look.get("solver", peer_mode)}
                        alt_peer.close()
        # 2. Peer found `sat` + model while Bitwuzla (and maybe Lee-SAT) is busy.
        if "peer" in done and done["peer"].get("ans") == "sat" and "peer" not in tried_confirm:
            tried_confirm.add("peer")
            raw_m = done["peer"].get("model")
            if raw_m is not None:
                try:
                    q_model = with_values(query, raw_m)
                except Exception:
                    q_model = None
                if q_model is not None:
                    look_budget = min(budget, LOOK)
                    if "lee" not in active and lee_sub is not None:
                        look = lee_sub.ask_one(q_model, look_budget, False, time.monotonic() + look_budget / 1000.0 + 2.0)
                        if look.get("ans") == "sat":
                            _close_all_active()
                            return look, done["peer"]
                    elif lee_bin:
                        alt_lee = _LeeProc(lee_bin)
                        look = alt_lee.ask_one(q_model, look_budget, False, time.monotonic() + look_budget / 1000.0 + 2.0)
                        if look.get("ans") == "sat":
                            _close_all_active()
                            lee_sub = alt_lee
                            return look, done["peer"]
                        alt_lee.close()
        # 3. Bitwuzla found `sat` while Lee-SAT (and maybe Peer) is busy.
        if "bz" in done and done["bz"].get("ans") == "sat" and "bz" not in tried_confirm:
            tried_confirm.add("bz")
            limit = int(min(budget, max(5000, 4 * float(done["bz"].get("ms", 0.0)) + 2000)))
            bz_model_sat = "cadical" if bz_sat == "cms" else bz_sat
            m_msg = _ask_one(bz_sub, [query, limit, bz_model_sat, bz_abs, True], time.monotonic() + limit / 1000.0 + 5.0)
            if m_msg.get("ans") == "sat" and m_msg.get("model") is not None:
                try:
                    q_model = with_values(query, m_msg["model"])
                except Exception:
                    q_model = None
                if q_model is not None:
                    look_budget = min(budget, LOOK)
                    if "peer" not in active:
                        look = _ask_one(peer_sub, [q_model, look_budget, False, peer_mode, y_del, True], time.monotonic() + look_budget / 1000.0 + 5.0)
                        if look.get("ans") == "sat":
                            _close_all_active()
                            return done["bz"], {"ans": "sat", "ms": look.get("ms", 0.0), "peak": look.get("peak", 0), "solver": look.get("solver", peer_mode)}
                    else:
                        alt_peer = _Sub(_mod._PEER_CHILD, (yices_bin,))
                        look = _ask_one(alt_peer, [q_model, look_budget, False, peer_mode, y_del, True], time.monotonic() + look_budget / 1000.0 + 5.0)
                        if look.get("ans") == "sat":
                            _close_all_active()
                            peer_sub = alt_peer
                            return done["bz"], {"ans": "sat", "ms": look.get("ms", 0.0), "peak": look.get("peak", 0), "solver": look.get("solver", peer_mode)}
                        alt_peer.close()
        return None

    while active:
        now = time.monotonic()
        # Check deadlines of active slots
        for slot in list(active):
            if now >= active[slot]["deadline"]:
                _close_slot(slot)
                solver_name = f"bitwuzla:{bz_sat}" if slot == "bz" else ("pare-bv-sat" if slot == "lee" else peer_mode)
                done[slot] = {"ans": "unknown", "ms": round((now - t0) * 1000.0, 3), "model": None, "peak": 0, "solver": solver_name}
                if "peer" not in started:
                    _launch_peer(now)
                    hedge_at = None

        kind, a, b = _check_quorum(done)
        if kind == "fatal":
            _close_all_active()
            return a, b
        if kind == "disagree":
            _close_all_active()
            print(f"warning: SOLVER DISAGREEMENT: {a.get('solver')}={a.get('ans')} vs {b.get('solver')}={b.get('ans')}", file=sys.stderr, flush=True)
            return a, b
        if kind == "quorum":
            if not active:
                return a, b
            if list(active.keys()) == ["lee"]:
                _close_slot("lee")
                return a, b
            if quorum_grace_until is None:
                quorum_grace_until = now + QUORUM_GRACE
            elif now >= quorum_grace_until:
                _close_all_active()
                return a, b

        if not active:
            break

        # Launch hedged peer if hedge timer fired (and we don't have a pending sat confirmation)
        if hedge_at is not None and "peer" not in started and now >= hedge_at and sat_grace_until is None:
            _launch_peer(now)
            hedge_at = None

        # Early `sat` sound model confirmation after grace
        if sat_grace_until is not None and now >= sat_grace_until:
            sat_grace_until = None
            confirmed = _try_confirm_sat()
            if confirmed is not None:
                return confirmed
            # Model confirmation failed or rejected -> make sure peer is also running if not started!
            if "peer" not in started and hedge_ms is not None:
                _launch_peer(time.monotonic())
                hedge_at = None
            continue

        waits = [0.1]
        for info in active.values():
            waits.append(max(0.001, info["deadline"] - now))
        if hedge_at is not None and "peer" not in started and sat_grace_until is None:
            waits.append(max(0.001, hedge_at - now))
        if quorum_grace_until is not None:
            waits.append(max(0.001, quorum_grace_until - now))
        if sat_grace_until is not None:
            waits.append(max(0.001, sat_grace_until - now))

        fd_map = {}
        for slot, info in active.items():
            if info["in_fd"] is not None:
                fd_map[info["in_fd"]] = (slot, "in")
            if info["out_fd"] is not None:
                fd_map[info["out_fd"]] = (slot, "out")
            if info["err_fd"] is not None:
                fd_map[info["err_fd"]] = (slot, "err")

        for fd, ev in poll.poll(min(waits) * 1000.0):
            target = fd_map.get(fd)
            if target is None or target[0] not in active:
                continue
            slot, role = target
            info = active[slot]
            if role == "in" and (ev & select.POLLOUT):
                try:
                    n = os.write(fd, info["pay"][info["sent"]:info["sent"] + 65536])
                    info["sent"] += n
                    if info["sent"] >= len(info["pay"]):
                        _unreg(fd)
                        info["in_fd"] = None
                except BlockingIOError:
                    pass
                except OSError:
                    code = info["sub"].proc.wait() if info["sub"].proc else -1
                    _close_slot(slot)
                    if slot == "lee":
                        print(f"warning: pare-bv-sat write error (code={code}), falling back to remaining solvers", file=sys.stderr, flush=True)
                        done["lee"] = {"ans": "unknown", "ms": round((time.monotonic() - info["start"]) * 1000.0, 3), "model": None, "peak": 0, "solver": "pare-bv-sat"}
                        if "peer" not in started:
                            _launch_peer(time.monotonic())
                            hedge_at = None
                    else:
                        done[slot] = {"eof": True, "code": code}
            elif role == "err" and (ev & select.POLLIN):
                try:
                    os.read(fd, 65536)
                except BlockingIOError:
                    pass
            elif role == "out" and (ev & (select.POLLIN | select.POLLHUP)):
                try:
                    chunk = os.read(fd, 65536)
                except BlockingIOError:
                    chunk = b""
                if not chunk:
                    code = info["sub"].proc.wait() if info["sub"].proc else -1
                    _close_slot(slot)
                    if slot == "lee":
                        print(f"warning: pare-bv-sat exited unexpectedly (code={code}), falling back to remaining solvers", file=sys.stderr, flush=True)
                        done["lee"] = {"ans": "unknown", "ms": round((time.monotonic() - info["start"]) * 1000.0, 3), "model": None, "peak": 0, "solver": "pare-bv-sat"}
                        if "peer" not in started:
                            _launch_peer(time.monotonic())
                            hedge_at = None
                    else:
                        done[slot] = {"eof": True, "code": code}
                else:
                    info["sub"].buf.extend(chunk)
                    got = info["sub"].try_pop(query, info["start"]) if slot == "lee" else info["sub"].try_pop()
                    if got is not None:
                        _unreg(info["in_fd"])
                        _unreg(info["out_fd"])
                        _unreg(info["err_fd"])
                        active.pop(slot, None)
                        done[slot] = got
                        if got.get("ans") == "unknown" and "peer" not in started:
                            _launch_peer(time.monotonic())
                            hedge_at = None
                        elif got.get("ans") == "sat" and sat_grace_until is None:
                            sats_now = sum(1 for m in done.values() if m.get("ans") == "sat")
                            unsats_now = sum(1 for m in done.values() if m.get("ans") == "unsat")
                            if sats_now == 1 and unsats_now == 0 and active:
                                sat_grace_until = time.monotonic() + GRACE

    _close_all_active()
    kind, a, b = _check_quorum(done)
    if kind == "disagree":
        print(f"warning: SOLVER DISAGREEMENT: {a.get('solver')}={a.get('ans')} vs {b.get('solver')}={b.get('ans')}", file=sys.stderr, flush=True)
        return a, b
    if kind in ("quorum", "fatal", "peer_fatal"):
        return a, b
    # If peer never ran yet and we still have remaining budget + one definite answer, run peer to complete quorum!
    if "peer" not in started:
        rem = int(budget - (time.monotonic() - t0) * 1000.0)
        if rem >= 100:
            peer_msg = _ask_one(peer_sub, [query, rem, False, peer_mode, y_del, True], time.monotonic() + rem / 1000.0 + peer_pad)
            if peer_msg.get("timeout"):
                peer_msg = {"ans": "unknown", "ms": float(rem), "model": None, "peak": 0, "solver": peer_mode}
            done["peer"] = peer_msg
            kind, a, b = _check_quorum(done)
            if kind == "disagree":
                print(f"warning: SOLVER DISAGREEMENT: {a.get('solver')}={a.get('ans')} vs {b.get('solver')}={b.get('ans')}", file=sys.stderr, flush=True)
                return a, b
            if kind in ("quorum", "fatal", "peer_fatal"):
                return a, b
    bz_out = done.get("bz", {"ans": "unknown", "ms": float(budget), "peak": 0, "solver": f"bitwuzla:{bz_sat}"})
    other_out = done.get("peer") or done.get("lee") or {"ans": "unknown", "ms": float(budget), "peak": 0, "solver": peer_mode}
    return bz_out, other_out


def run_query(query, budget):
    global peer_sub
    plan = _mod.route_query(
        query, bz_backends=bz_backends, yices_bin=yices_bin,
        second_mode=second_mode, bz_mode=bz_mode, delegate_mode=delegate_mode,
        lee_bin=lee_bin, lee_mode=lee_mode,
    )
    if plan["use_lee"] and lee_sub is not None:
        return _run_quorum_lee(query, budget, plan)

    bz_sat, bz_abs = plan["bz_sat"], plan["bz_abs_bv"]
    peer_mode, y_del = plan["peer"], plan["yices_delegate"]
    t0 = time.monotonic()
    bz_req = [query, budget, bz_sat, bz_abs, False]
    peer_req = [query, budget, not serial, peer_mode, y_del, True]
    bz_pad = 0.05 if bz_sat == "cms" else 10.0
    peer_pad = 10.0

    if serial:
        bz_msg = _ask_one(bz_sub, bz_req, t0 + budget / 1000.0 + bz_pad)
        if bz_msg.get("timeout"):
            bz_msg = {"ans": "unknown", "ms": float(budget), "model": None, "peak": 0, "solver": f"bitwuzla:{bz_sat}"}
        t1 = time.monotonic()
        peer_msg = _ask_one(peer_sub, peer_req, t1 + budget / 1000.0 + peer_pad)
        if peer_msg.get("timeout"):
            peer_msg = {"ans": "unknown", "ms": float(budget), "model": None, "peak": 0, "solver": peer_mode}
        return bz_msg, peer_msg

    bz_deadline = t0 + budget / 1000.0 + bz_pad
    peer_deadline = t0 + budget / 1000.0 + peer_pad
    bz_msg, peer_msg = _wait_dual(bz_req, peer_req, t0, bz_deadline, peer_deadline, bz_sat)

    # Case A: Peer found `sat` + valid model while Bitwuzla is still busy -> cancel Bitwuzla & confirm model!
    if peer_msg is not None and bz_msg is None and peer_msg.get("ans") == "sat" and peer_msg.get("model") is not None:
        elapsed_bz = (time.monotonic() - t0) * 1000.0
        bz_sub.close()
        try:
            q_model = with_values(query, peer_msg["model"])
        except Exception:
            q_model = None
        look_ms = 0.0
        confirmed = False
        if q_model is not None:
            look_budget = min(budget, LOOK)
            look = _ask_one(bz_sub, [q_model, look_budget, "cadical", bz_abs, False], time.monotonic() + look_budget / 1000.0 + 5.0)
            look_ms = float(look.get("ms", 0.0))
            if look.get("ans") == "sat":
                confirmed = True
                bz_msg = {"ans": "sat", "ms": round(elapsed_bz + look_ms, 3), "peak": look.get("peak", 0), "solver": f"bitwuzla:{bz_sat}"}
        if not confirmed:
            rem = max(1, int(budget - elapsed_bz))
            more = _ask_one(bz_sub, [query, rem, bz_sat, bz_abs, False], time.monotonic() + rem / 1000.0 + bz_pad)
            if more.get("timeout"):
                more = {"ans": "unknown", "ms": float(rem), "peak": 0, "solver": f"bitwuzla:{bz_sat}"}
            if "ans" in more:
                more["ms"] = round(elapsed_bz + look_ms + float(more.get("ms", 0.0)), 3)
            bz_msg = more

    # Case B: Bitwuzla found `sat` while Peer is still busy -> get Bitwuzla model, confirm in fresh peer, kill busy peer!
    elif bz_msg is not None and peer_msg is None and bz_msg.get("ans") == "sat":
        limit = int(min(budget, max(5000, 4 * float(bz_msg.get("ms", 0.0)) + 2000)))
        bz_model_sat = "cadical" if bz_sat == "cms" else bz_sat
        m_msg = _ask_one(bz_sub, [query, limit, bz_model_sat, bz_abs, True], time.monotonic() + limit / 1000.0 + 5.0)
        got_peer = peer_sub.try_pop()
        if got_peer is None and peer_sub.proc is not None:
            while got_peer is None:
                try:
                    chunk = os.read(peer_sub.proc.stdout.fileno(), 65536)
                except BlockingIOError:
                    break
                if not chunk:
                    break
                peer_sub.buf.extend(chunk)
                got_peer = peer_sub.try_pop()
        if got_peer is not None:
            peer_msg = got_peer
        elif m_msg.get("ans") == "sat" and m_msg.get("model") is not None:
            try:
                q_model = with_values(query, m_msg["model"])
            except Exception:
                q_model = None
            if q_model is not None:
                look_budget = min(budget, LOOK)
                alt_peer = _Sub(_mod._PEER_CHILD, (yices_bin,))
                look = _ask_one(alt_peer, [q_model, look_budget, False, peer_mode, y_del, True], time.monotonic() + look_budget / 1000.0 + 5.0)
                if look.get("ans") == "sat":
                    peer_sub.close()
                    peer_sub = alt_peer
                    peer_msg = {"ans": "sat", "ms": look.get("ms", 0.0), "peak": look.get("peak", 0), "solver": look.get("solver", peer_mode)}
                else:
                    alt_peer.close()
        if peer_msg is None:
            peer_msg = _drain_pending(peer_sub, peer_deadline)
            if peer_msg.get("timeout"):
                peer_msg = {"ans": "unknown", "ms": float(budget), "peak": 0, "solver": peer_mode}

    return bz_msg, peer_msg


try:
    while True:
        size = questions.readline()
        if not size:
            break
        query, budget = json.loads(questions.read(int(size) + 1))
        bz_msg, peer_msg = run_query(query, budget)
        if bz_msg.get("eof") or peer_msg.get("eof"):
            bad_code = bz_msg.get("code") if bz_msg.get("eof") else peer_msg.get("code")
            if isinstance(bad_code, int) and bad_code < 0:
                _cleanup()
                os.kill(os.getpid(), -bad_code)
            reply = {"error": f"solver child exited unexpectedly ({bad_code})", "memory": False}
        elif "error" in bz_msg or "error" in peer_msg:
            err_src = bz_msg if "error" in bz_msg else peer_msg
            reply = {"error": err_src["error"], "memory": bool(err_src.get("memory"))}
        else:
            self_peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss << 10
            peak = max(self_peak, int(bz_msg.get("peak", 0)), int(peer_msg.get("peak", 0)))
            reply = {
                "answers": [bz_msg["ans"], peer_msg["ans"]],
                "ms": [bz_msg["ms"], peer_msg["ms"]],
                "peak": peak,
                "stuck": False,
                "solvers": [bz_msg.get("solver", "bitwuzla"), peer_msg.get("solver", "z3")],
            }
        data = json.dumps(reply).encode()
        replies.write(b"%d\n%s\n" % (len(data), data))
        replies.flush()
finally:
    _cleanup()
"""


class _Broken(Exception):
    """A worker gave no answer.  `again`: a new one may."""

    def __init__(self, why: str, again: bool):
        super().__init__(why)
        self.again = again


def _worker_cfg() -> Tuple[object, ...]:
    return (
        os.environ.get("EVIS_SOLVER_SERIAL", "0"),
        second_solver_mode(),
        bitwuzla_sat_mode(),
        yices_delegate_mode(),
        yices2_binary() or "",
        lee_sat_mode(),
        lee_sat_binary() or "",
        _WORKER != _DEFAULT_WORKER,
    )


class _Worker:
    """A child process that answers one query after the other."""

    MOST = 4096                                 # queries, then a new one takes over

    def __init__(self) -> None:
        self.log = tempfile.TemporaryFile()     # a file: nobody has to read it for the child to go on
        self.cfg = _worker_cfg()
        serial, smode, bmode, dmode, ybin, lmode, lbin, patched = self.cfg
        if patched:                             # test monkeypatched `_WORKER` directly -> honor patched script
            cmd = _command(_WORKER, (serial,))
        else:
            cmd = _command(_PARALLEL_WORKER, (serial, smode, bmode, dmode, ybin, lmode, lbin))
        self.process = subprocess.Popen(cmd, bufsize=0,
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
    cfg = _worker_cfg()
    for last in (False, True):
        worker = None
        stale: List[_Worker] = []
        with _POOL:
            while _IDLE and not last:
                cand = _IDLE.pop()
                if cand.cfg == cfg:
                    worker = cand
                    break
                stale.append(cand)
        for old in stale:
            old.close()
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
    opts = {
        "z3": "SolverFor(QF_A?U?F?BV)",
        "bitwuzla": f"{bitwuzla_sat_mode()}({','.join(bitwuzla_sat_backends())})+abs16_ufabv",
        "second_solver": second_solver_mode(),
    }
    if second_solver_mode() not in ("z3", "lee"):
        yv = yices2_version()
        if yv:
            opts["yices2"] = yv
    if lee_sat_mode() != "0" and second_solver_mode() in ("auto", "lee"):
        lv = lee_sat_version()
        if lv:
            opts["pare_bv_sat"] = f"{lee_sat_mode()}:{lv}"
    return config.solver_fingerprint(opts)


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

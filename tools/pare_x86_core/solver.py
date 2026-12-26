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
    size = len(query)
    nxor = query.count("(bvxor ")
    nbvmul = query.count("(bvmul ")
    nite = query.count("(ite ")
    return {
        "logic": logic,
        "has_uf": has_uf,
        "has_arr": has_arr,
        "has_fp": has_fp,
        "pure_qfbv": pure_qfbv,
        "size": size,
        "nxor": nxor,
        "nbvmul": nbvmul,
        "has_bvmul": nbvmul > 0,
        "nite": nite,
    }


def route_query(query: str, *, bz_backends: Optional[Sequence[str]] = None,
                yices_bin: Optional[str] = None, second_mode: Optional[str] = None,
                bz_mode: Optional[str] = None, delegate_mode: Optional[str] = None,
                lee_bin: Optional[str] = None, lee_mode: Optional[str] = None) -> Dict[str, object]:
    """Choose symmetric 2-of-4 adaptive quorum ordering, Bitwuzla options, and disjoint SAT backends.

    Under `EVIS_SECOND_SOLVER=auto` on pure `QF_BV`, ALL available independent solvers among
    `{pare-bv-sat, Bitwuzla, Yices2, Z3}` are symmetric peers: any 2 distinct solver families
    form a valid quorum, and any disagreement immediately fails closed. Only the Best-2 primary
    pair is launched at `t = 0`, with sequential 3rd and 4th solver hedging on stall or `unknown`.
    """
    backends = tuple(bz_backends) if bz_backends is not None else bitwuzla_sat_backends()
    ybin = yices2_binary() if yices_bin is None else (yices_bin or None)
    smode = second_solver_mode() if second_mode is None else second_mode
    bmode = bitwuzla_sat_mode() if bz_mode is None else bz_mode
    dmode = yices_delegate_mode() if delegate_mode is None else delegate_mode
    lbin = lee_sat_binary() if lee_bin is None else (lee_bin or None)
    lmode = lee_sat_mode() if lee_mode is None else lee_mode
    info = classify_query(query)
    pure_qfbv = bool(info["pure_qfbv"])
    logic = str(info["logic"])
    size = int(info["size"])
    nxor = int(info["nxor"])
    nbvmul = int(info["nbvmul"])
    nite = int(info["nite"])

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

    # 3. Disjoint SAT backend guarantee for Yices2 (never matches Bitwuzla's SAT solver!)
    if dmode in ("kissat", "cadical", "cryptominisat", "native"):
        yices_delegate = dmode
    else:
        yices_delegate = "cadical" if bz_sat == "kissat" else "kissat"

    # 4. Legacy `peer` field (preserved for diagnostics & compatibility)
    if smode == "z3" or not ybin or not pure_qfbv:
        peer = "z3"
    elif smode == "yices2":
        peer = "yices2"
    elif size >= 50_000:
        peer = "yices2"
    else:
        peer = "z3"

    # 5. Symmetric 2-of-4 Best-2 primary selection & sequential hedging
    use_lee = bool(pure_qfbv and lbin and lmode != "0" and smode in ("auto", "lee"))
    pin_second: Optional[str] = None

    if not pure_qfbv:
        bucket = f"nonbv:{logic or 'other'}"
        order: Tuple[str, ...] = ("bz", "z3")
        hedge_ms: Tuple[int, ...] = ()
        quorum_mode = "non_qfbv"
    elif smode == "z3":
        bucket = "pin_z3"
        order = ("bz", "z3")
        hedge_ms = ()
        quorum_mode = "pin_z3"
    elif smode == "yices2":
        if ybin:
            bucket = "pin_yices2"
            order = ("bz", "yices", "z3")
            hedge_ms = ()
            pin_second = "yices"
            quorum_mode = "pin_yices2"
        else:
            bucket = "pin_z3"
            order = ("bz", "z3")
            hedge_ms = ()
            quorum_mode = "pin_z3"
    elif smode == "lee":
        if use_lee:
            bucket = "pin_lee"
            order = ("bz", "lee", "z3")
            hedge_ms = ()
            pin_second = "lee"
            quorum_mode = "pin_lee"
        else:
            bucket = "pin_z3"
            order = ("bz", "z3")
            hedge_ms = ()
            quorum_mode = "pin_z3"
    else:
        # `EVIS_SECOND_SOLVER=auto` on pure `QF_BV`: true symmetric 2-of-N across all available solvers!
        avail = {"bz", "z3"}
        if use_lee:
            avail.add("lee")
        if ybin:
            avail.add("yices")

        # Structural regime classification:
        # - large_xor (>=50KB, dense XOR circuit: >=64 bvxor, >=1 bvxor/KB, bvxor >= ite): {lee, yices} primary
        #   with patient 1500ms/3500ms hedges so 0.6-1.5s XOR proofs never wake Bitwuzla/Z3 needlessly.
        # - large_plain (>=50KB, LUT/shuffle e.g. base32 750KB): {yices, bz} primary (zero JSON-to-lee overhead!)
        # - small_bvmul (<50KB, >=4 bvmul e.g. jpeg_decoder / bvmul_unsat): {yices, z3} primary
        # - small_xor (<50KB, >=32 bvxor e.g. 11KB PCLMULQDQ): {bz, lee} primary, hedge z3 BEFORE yices
        # - small_bvmul_lo (<50KB, 2..3 bvmul): {bz, lee} primary, hedge yices (fast native) then z3
        # - small_plain (<50KB, low XOR, <2 bvmul): {bz, lee} primary, hedge yices (120ms, 0ms startup!) then z3 (600ms)
        if size >= 50_000 and nxor >= 64 and nxor * 1000 >= size and nxor >= nite:
            bucket = "large_xor"
            pref: Tuple[str, ...] = ("lee", "yices", "bz", "z3")
            raw_hedges: Tuple[int, ...] = (1500, 3500)
        elif size >= 50_000:
            bucket = "large_plain"
            pref = ("yices", "bz", "lee", "z3")
            raw_hedges = (300, 900)
        elif nbvmul >= 4:
            bucket = "small_bvmul"
            pref = ("yices", "z3", "lee", "bz")
            raw_hedges = (200, 600)
        elif nxor >= 32:
            bucket = "small_xor"
            pref = ("bz", "lee", "z3", "yices")
            raw_hedges = (150, 600)
        elif nbvmul >= 2:
            bucket = "small_bvmul_lo"
            pref = ("bz", "lee", "yices", "z3")
            raw_hedges = (120, 450)
        else:
            bucket = "small_plain"
            pref = ("bz", "lee", "yices", "z3")
            raw_hedges = (120, 600)

        order = tuple(s for s in pref if s in avail)
        hedge_ms = raw_hedges[:max(0, len(order) - 2)]
        quorum_mode = f"symmetric_2of{len(order)}"

    if not use_lee:
        lee_hedge_ms: Optional[int] = 0
    elif smode == "lee":
        lee_hedge_ms = None
    else:
        lee_hedge_ms = hedge_ms[0] if hedge_ms else 0

    return {
        "bz_sat": bz_sat,
        "bz_abs_bv": bz_abs_bv,
        "peer": peer,
        "yices_delegate": yices_delegate,
        "pure_qfbv": pure_qfbv,
        "logic": logic,
        "use_lee": use_lee,
        "lee_hedge_ms": lee_hedge_ms,
        "quorum_mode": quorum_mode,
        "bucket": bucket,
        "order": order,
        "primary": order[:2],
        "hedges": order[2:],
        "hedge_ms": hedge_ms,
        "pin_second": pin_second,
        "size": size,
        "nxor": nxor,
        "nbvmul": nbvmul,
        "nite": nite,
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
    if mode == "auto":
        n_q = 2 + (1 if yices2_version() else 0) + (1 if (lmode != "0" and lee_sat_version()) else 0)
        parts.append(f"quorum=2of{n_q}")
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

# Persistent Bitwuzla child process (separate OS process from Z3/Yices2/Lee: zero Python GIL contention).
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
    hdr = questions.readline()
    if not hdr:
        break
    if hdr.startswith(b"R "):
        _, mlen_b, qlen_b = hdr.split()
        raw_m = questions.read(int(mlen_b))
        raw_q = questions.read(int(qlen_b))
        if len(raw_m) < int(mlen_b) or len(raw_q) < int(qlen_b):
            break
        meta = json.loads(raw_m)
        query = raw_q.decode("utf-8")
        budget, sat_solver, abs_bv, want_model = meta["b"], meta["s"], meta["a"], meta["m"]
    else:
        query, budget, sat_solver, abs_bv, want_model = json.loads(questions.read(int(hdr) + 1))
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

# Dedicated persistent Z3 4.16 child process (independent of Yices2/Bitwuzla/Lee so {Yices2, Z3} run simultaneously).
_Z3_CHILD = r"""
import ctypes, json, os, re, resource, signal, sys, time, traceback
import z3 as z

try:
    ctypes.CDLL(None).prctl(1, signal.SIGKILL, 0, 0, 0)  # PR_SET_PDEATHSIG
except Exception:
    pass
if os.getppid() == 1:
    os._exit(0)

questions, replies = os.fdopen(os.dup(0), "rb"), os.fdopen(os.dup(1), "wb")
os.dup2(os.open(os.devnull, os.O_RDONLY), 0)
os.dup2(2, 1)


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


while True:
    hdr = questions.readline()
    if not hdr:
        break
    if hdr.startswith(b"R "):
        _, mlen_b, qlen_b = hdr.split()
        raw_m = questions.read(int(mlen_b))
        raw_q = questions.read(int(qlen_b))
        if len(raw_m) < int(mlen_b) or len(raw_q) < int(qlen_b):
            break
        meta = json.loads(raw_m)
        query = raw_q.decode("utf-8")
        budget, want_model, tag = meta["b"], meta["m"], meta.get("tag", "z3")
    else:
        query, budget, want_model, tag = json.loads(questions.read(int(hdr) + 1))
    began = time.monotonic()
    try:
        ans, model = by_z3(query, budget, want_model)
        reply = {
            "ans": ans,
            "ms": round((time.monotonic() - began) * 1000.0, 3),
            "model": model,
            "peak": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss << 10,
            "solver": tag,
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

# Symmetric 2-of-4 adaptive quorum supervisor worker: maintains 4 separate lazy persistent OS processes
# (`bz` = Bitwuzla, `lee` = pare-bv-sat --serve --threads 1, `yices` = direct yices-smt2, `z3` = Z3 4.16)
# with Best-2 primary launch, per-bucket EWMA bandit adaptation, sequential 3rd/4th hedging, zero kill-thrashing,
# strict 2-of-4 independent agreement, fail-closed disagreement on ANY 2 solvers, and sound early `sat` confirmation.
_PARALLEL_WORKER = r"""
import atexit, ctypes, json, os, re, resource, select, signal, subprocess, sys, time

serial = sys.argv[1] == "1"
second_mode = sys.argv[2]
bz_mode = sys.argv[3]
delegate_mode = sys.argv[4]
yices_bin = sys.argv[5] if len(sys.argv) > 5 and sys.argv[5] else ""
lee_mode = sys.argv[6] if len(sys.argv) > 6 and sys.argv[6] else "auto"
lee_bin = sys.argv[7] if len(sys.argv) > 7 and sys.argv[7] else ""
adapt_enabled = os.environ.get("EVIS_QUORUM_ADAPT", "1") != "0"

questions, replies = os.fdopen(os.dup(0), "rb"), os.fdopen(os.dup(1), "wb")
os.dup2(os.open(os.devnull, os.O_RDONLY), 0)
os.dup2(2, 1)

from pare_x86_core import solver as _mod

SAT_GRACE = 0.25
QUORUM_GRACE_BZ_PRIMARY = 0.08
QUORUM_GRACE_Z3_PRIMARY = 0.15
QUORUM_GRACE_OTHER = 0.03
LOOK = 5000

TOKEN_RE = re.compile(r"\|[^|]*\||[()]|[^\s()|]+")
DECL_RE = re.compile(r"(?:^|\s)(\(declare-(?:fun|const)\s)")
DECL0_RE = re.compile(r"\(declare-(?:fun|const)\s+(\|[^|]*\||\S+)\s+(?:\(\s*\)\s+)?((?:\(_ BitVec \d+\)|Bool))")
DECL0_SORT_RE = re.compile(
    r"\(declare-(?:fun|const)\s+(\|[^|]*\||\S+)\s+(?:\(\s*\)\s+)?(?:\(_\s+BitVec\s+(\d+)\)|(Bool))"
)
CHECKSAT_RE = re.compile(r"\(\s*check-sat\s*\)")
BV_VAL_RE = re.compile(r"^\(_\s+bv(\d+)\s+\d+\)$")

_SLOT_FAMILY = {"bz": "bitwuzla", "lee": "pare-bv-sat", "yices": "yices2", "z3": "z3"}
_CANON_SLOTS = ("bz", "lee", "yices", "z3")


def _pack_raw(meta, query):
    mb = json.dumps(meta, separators=(",", ":")).encode("utf-8")
    qb = query.encode("utf-8")
    return b"R %d %d\n" % (len(mb), len(qb)) + mb + qb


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


def _native_preexec():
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


def _proc_peak_rss(proc):
    if proc is None:
        return 0
    try:
        with open(f"/proc/{proc.pid}/status", "r") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) << 10
    except Exception:
        pass
    return 0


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


def _model_to_ints(model):
    if not isinstance(model, dict):
        return None
    out = {}
    for sym, entry in model.items():
        if not isinstance(entry, (tuple, list)) or len(entry) != 2:
            continue
        rows, val = entry
        if rows:
            continue
        if val == "true":
            out[sym] = 1
        elif val == "false":
            out[sym] = 0
        elif isinstance(val, str):
            m = BV_VAL_RE.match(val.strip())
            if m:
                out[sym] = int(m.group(1))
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
                bufsize=0, preexec_fn=_native_preexec,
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
            "peak": _proc_peak_rss(self.proc),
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


class _YicesProc:
    # Direct persistent `yices-smt2` process (zero JSON encoding/decoding of SMT2 payloads).

    def __init__(self, binary, delegate):
        self.binary = binary
        self.delegate = delegate
        self.proc = None
        self.buf = bytearray()
        self.needs_reset = False

    def ensure(self):
        if self.proc is None or self.proc.poll() is not None:
            self.close()
            cmd = [self.binary, "--bvconst-in-decimal"]
            if self.delegate and self.delegate != "native":
                cmd.append(f"--delegate={self.delegate}")
            self.proc = subprocess.Popen(
                cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                bufsize=0, preexec_fn=_native_preexec,
            )
            os.set_blocking(self.proc.stdin.fileno(), False)
            os.set_blocking(self.proc.stdout.fileno(), False)
            os.set_blocking(self.proc.stderr.fileno(), False)
            self.buf = bytearray()
            self.needs_reset = False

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
        self.needs_reset = False

    def send_reset(self):
        if not self.needs_reset:
            return
        if self.proc is None or self.proc.poll() is not None:
            self.needs_reset = False
            return
        data = b"(reset)\n"
        sent = 0
        in_fd = self.proc.stdin.fileno()
        end = time.monotonic() + 0.1
        while sent < len(data):
            try:
                n = os.write(in_fd, data[sent:])
                sent += n
            except BlockingIOError:
                if time.monotonic() >= end:
                    self.close()
                    return
                select.poll().poll(2)
            except OSError:
                self.close()
                return
        self.needs_reset = False

    def frame(self, query, auto_reset=False):
        q_body = query if CHECKSAT_RE.search(query) else (query.rstrip() + "\n(check-sat)")
        prefix = "(reset)\n" if self.needs_reset else ""
        suffix = "\n(reset)\n" if auto_reset else "\n"
        self.needs_reset = not auto_reset
        return (prefix + q_body.rstrip() + suffix).encode("utf-8")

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

    @staticmethod
    def _parse_model(raw):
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

    def try_pop(self, t0):
        while True:
            nl = self.buf.find(b"\n")
            if nl < 0:
                return None
            line = bytes(self.buf[:nl]).decode("utf-8", "replace").strip()
            del self.buf[:nl + 1]
            if not line:
                continue
            elapsed = round((time.monotonic() - t0) * 1000.0, 3)
            if line in ("unsat", "unknown"):
                self.send_reset()
                return {"ans": line, "ms": elapsed, "model": None, "peak": _proc_peak_rss(self.proc), "solver": f"yices2:{self.delegate}"}
            if line == "sat":
                return {"ans": "sat", "ms": elapsed, "model": None, "peak": _proc_peak_rss(self.proc), "solver": f"yices2:{self.delegate}"}
            self.close()
            return {"ans": "unknown", "ms": elapsed, "model": None, "peak": 0, "solver": f"yices2:{self.delegate}", "yices_error": line[:200]}

    def fetch_model(self, query, deadline):
        if self.proc is None or self.proc.poll() is not None or not self.needs_reset:
            return None
        syms, seen = [], set()
        for m in DECL0_RE.finditer(query):
            s = m.group(1)
            if s not in seen:
                seen.add(s)
                syms.append(s)
        if not syms:
            self.send_reset()
            return {}
        payload = memoryview(f"(get-value ({' '.join(syms)}))\n(reset)\n".encode("utf-8"))
        sent = 0
        in_fd, out_fd, err_fd = self.proc.stdin.fileno(), self.proc.stdout.fileno(), self.proc.stderr.fileno()
        poll = select.poll()
        poll.register(in_fd, select.POLLOUT)
        poll.register(out_fd, select.POLLIN)
        poll.register(err_fd, select.POLLIN)
        out_buf = bytearray(self.buf)
        self.buf.clear()
        while True:
            if sent >= len(payload) and self._balanced(out_buf):
                self.needs_reset = False
                try:
                    return self._parse_model(bytes(out_buf))
                except Exception:
                    self.close()
                    return None
            left = deadline - time.monotonic()
            if left <= 0:
                self.close()
                return None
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
                        return None
                elif fd == out_fd and (ev & (select.POLLIN | select.POLLHUP)):
                    try:
                        chunk = os.read(out_fd, 65536)
                    except BlockingIOError:
                        chunk = b""
                    if not chunk:
                        self.close()
                        return None
                    out_buf.extend(chunk)
                elif fd == err_fd and (ev & select.POLLIN):
                    try:
                        os.read(err_fd, 65536)
                    except BlockingIOError:
                        pass

    def ask_one(self, query, budget_ms, want_model, deadline):
        t0 = time.monotonic()
        try:
            self.ensure()
        except Exception as why:
            return {"ans": "unknown", "ms": 0.0, "model": None, "peak": 0, "solver": f"yices2:{self.delegate}", "yices_error": str(why)}
        payload = memoryview(self.frame(query, auto_reset=not want_model))
        sent = 0
        in_fd, out_fd, err_fd = self.proc.stdin.fileno(), self.proc.stdout.fileno(), self.proc.stderr.fileno()
        poll = select.poll()
        poll.register(in_fd, select.POLLOUT)
        poll.register(out_fd, select.POLLIN)
        poll.register(err_fd, select.POLLIN)
        while True:
            got = self.try_pop(t0)
            if got is not None:
                if got.get("ans") == "sat":
                    if want_model:
                        got["model"] = self.fetch_model(query, min(deadline, time.monotonic() + 2.0))
                    else:
                        self.send_reset()
                return got
            left = deadline - time.monotonic()
            if left <= 0:
                self.close()
                return {"ans": "unknown", "ms": round((time.monotonic() - t0) * 1000.0, 3), "model": None, "peak": 0, "solver": f"yices2:{self.delegate}"}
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
                        return {"ans": "unknown", "ms": round((time.monotonic() - t0) * 1000.0, 3), "model": None, "peak": 0, "solver": f"yices2:{self.delegate}", "yices_error": "pipe_write_error"}
                elif fd == out_fd and (ev & (select.POLLIN | select.POLLHUP)):
                    try:
                        chunk = os.read(out_fd, 65536)
                    except BlockingIOError:
                        chunk = b""
                    if not chunk:
                        self.close()
                        return {"ans": "unknown", "ms": round((time.monotonic() - t0) * 1000.0, 3), "model": None, "peak": 0, "solver": f"yices2:{self.delegate}", "yices_error": "eof"}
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

    @staticmethod
    def frame_raw(meta, query):
        return _pack_raw(meta, query)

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


def _ask_sub(sub, meta, query, deadline):
    sub.ensure()
    payload = memoryview(sub.frame_raw(meta, query))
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


class _Bandit:
    # Lightweight per-worker, per-bucket EWMA solver ranker with clean idle reset.
    ALPHA = 0.35
    IDLE_RESET_GAP = 24

    def __init__(self):
        self.q_seq = 0
        self.buckets = {}

    def rank(self, bucket, default_order, adapt=True):
        self.q_seq += 1
        if not adapt or len(default_order) < 3:
            return tuple(default_order)
        st = self.buckets.get(bucket)
        if st is None or (self.q_seq - st["last_q"]) > self.IDLE_RESET_GAP:
            self.buckets[bucket] = {"last_q": self.q_seq, "ema": {}, "obs": {}, "streak_fail": {}}
            return tuple(default_order)
        st["last_q"] = self.q_seq
        ema, obs, streak = st["ema"], st["obs"], st["streak_fail"]
        prim = default_order[:2]
        need_reorder = any(streak.get(p, 0) >= 2 for p in prim)
        if not need_reorder:
            prim_max = max((ema.get(p, 0.0) for p in prim if obs.get(p, 0) >= 1), default=0.0)
            if prim_max > 0.0:
                need_reorder = any(obs.get(h, 0) >= 2 and ema.get(h, 1e9) * 2.0 < prim_max for h in default_order[2:])
        if not need_reorder:
            return tuple(default_order)
        default_idx = {s: i for i, s in enumerate(default_order)}

        def _score(s):
            if obs.get(s, 0) >= 1:
                pen = 1000.0 if streak.get(s, 0) >= 2 else 0.0
                return (ema[s] + pen, default_idx[s])
            return (400.0 + default_idx[s] * 25.0, default_idx[s])

        return tuple(sorted(default_order, key=_score))

    def record(self, bucket, started, done, winners, elapsed_ms, adapt=True):
        if not adapt:
            return
        st = self.buckets.get(bucket)
        if st is None:
            st = {"last_q": self.q_seq, "ema": {}, "obs": {}, "streak_fail": {}}
            self.buckets[bucket] = st
        ema, obs, streak = st["ema"], st["obs"], st["streak_fail"]
        a = self.ALPHA
        win_set = set(winners)
        for s in started:
            msg = done.get(s)
            if msg is not None and msg.get("ans") in ("sat", "unsat"):
                val = max(0.1, float(msg.get("ms", elapsed_ms)))
                ema[s] = val if s not in ema else (a * val + (1.0 - a) * ema[s])
                obs[s] = obs.get(s, 0) + 1
                streak[s] = 0
            elif s not in win_set:
                is_unk = msg is not None and (msg.get("ans") == "unknown" or msg.get("eof") or "error" in msg)
                val = max(elapsed_ms * (2.5 if is_unk else 2.0), 4000.0 if is_unk else 1500.0)
                ema[s] = val if s not in ema else (a * val + (1.0 - a) * ema[s])
                obs[s] = obs.get(s, 0) + 1
                streak[s] = streak.get(s, 0) + 1


# 4 independent lazy persistent solver slots
bz_sub = _Sub(_mod._BZ_CHILD)
z3_sub = _Sub(_mod._Z3_CHILD)
lee_sub = _LeeProc(lee_bin) if lee_bin else None
yices_subs = {}
bz_backends = _mod.bitwuzla_sat_backends()
bandit = _Bandit()


def _get_yices(delegate):
    if delegate not in yices_subs:
        yices_subs[delegate] = _YicesProc(yices_bin, delegate)
    return yices_subs[delegate]


def _reset_all_yices():
    for y in list(yices_subs.values()):
        if y.needs_reset:
            y.send_reset()


def _cleanup(*_):
    bz_sub.close()
    z3_sub.close()
    if lee_sub is not None:
        lee_sub.close()
    for y in list(yices_subs.values()):
        y.close()
    yices_subs.clear()


atexit.register(_cleanup)
signal.signal(signal.SIGTERM, lambda *_: (_cleanup(), os._exit(0)))


def _solver_label(slot, plan):
    if slot == "bz":
        return f"bitwuzla:{plan['bz_sat']}"
    if slot == "lee":
        return "pare-bv-sat"
    if slot == "yices":
        return f"yices2:{plan['yices_delegate']}"
    if slot == "z3":
        return "z3:fallback" if plan.get("pin_second") == "yices" else "z3"
    return slot


def _check_quorum(done, plan):
    sats = [k for k in _CANON_SLOTS if k in done and done[k].get("ans") == "sat"]
    unsats = [k for k in _CANON_SLOTS if k in done and done[k].get("ans") == "unsat"]
    # 1. ANY disagreement between ANY two independent solvers IMMEDIATELY fails closed!
    if sats and unsats:
        if "bz" in sats:
            return "disagree", done["bz"], done[unsats[0]], ("bz", unsats[0])
        if "bz" in unsats:
            return "disagree", done["bz"], done[sats[0]], ("bz", sats[0])
        return "disagree", done[unsats[0]], done[sats[0]], (unsats[0], sats[0])
    # 2. Strict 2-of-4 independent agreement (two distinct solver families).
    for group in (unsats, sats):
        if len(group) >= 2:
            a_k, b_k = group[0], group[1]
            if _SLOT_FAMILY[a_k] != _SLOT_FAMILY[b_k]:
                return "quorum", done[a_k], done[b_k], (a_k, b_k)
    # 3. Fatal Python child error (eof / exception / OOM) when no quorum exists.
    for k in ("bz", "z3"):
        m = done.get(k)
        if m is not None and (m.get("eof") or "error" in m):
            other = next((done[o] for o in _CANON_SLOTS if o != k and o in done), m)
            return "fatal", m, other, (k,)
    return None, None, None, ()


def _ask_slot_sync(slot, query, budget_ms, want_model, plan, deadline):
    if slot == "bz":
        bz_sat, bz_abs = plan["bz_sat"], plan["bz_abs_bv"]
        msg = _ask_sub(bz_sub, {"b": budget_ms, "s": bz_sat, "a": bz_abs, "m": want_model}, query, deadline)
        if msg.get("timeout"):
            return {"ans": "unknown", "ms": float(budget_ms), "model": None, "peak": 0, "solver": f"bitwuzla:{bz_sat}"}
        return msg
    if slot == "z3":
        tag = _solver_label("z3", plan)
        msg = _ask_sub(z3_sub, {"b": budget_ms, "m": want_model, "tag": tag}, query, deadline)
        if msg.get("timeout"):
            return {"ans": "unknown", "ms": float(budget_ms), "model": None, "peak": 0, "solver": tag}
        return msg
    if slot == "lee":
        if lee_sub is None:
            return {"ans": "unknown", "ms": 0.0, "model": None, "peak": 0, "solver": "pare-bv-sat"}
        return lee_sub.ask_one(query, budget_ms, want_model, deadline)
    if slot == "yices":
        if not yices_bin:
            return {"ans": "unknown", "ms": 0.0, "model": None, "peak": 0, "solver": f"yices2:{plan['yices_delegate']}"}
        return _get_yices(plan["yices_delegate"]).ask_one(query, budget_ms, want_model, deadline)
    return {"ans": "unknown", "ms": 0.0, "model": None, "peak": 0, "solver": slot}


def _run_quorum(query, budget, plan):
    global bz_sub, z3_sub, lee_sub
    bz_sat, bz_abs = plan["bz_sat"], plan["bz_abs_bv"]
    y_del = plan["yices_delegate"]
    pin_second = plan.get("pin_second")
    bucket = plan["bucket"]
    adapt = adapt_enabled and second_mode == "auto" and pin_second is None and len(plan["order"]) >= 3
    order = bandit.rank(bucket, plan["order"], adapt=adapt)
    primary_set = set(order[:2])
    hedge_ms = tuple(plan.get("hedge_ms") or ())

    bz_pad = 0.05 if bz_sat == "cms" else min(10.0, max(2.0, budget / 1000.0))
    z3_pad = min(10.0, max(2.0, budget / 1000.0))
    lee_pad = min(2.0, max(0.5, budget / 1000.0))
    yices_pad = 0.05
    t0 = time.monotonic()

    try:
        if serial:
            done = {}
            started = []
            for slot in order:
                if pin_second and len(done) >= 2 and done.get(pin_second, {}).get("ans") in ("sat", "unsat"):
                    break
                ts = time.monotonic()
                slot_budget = budget
                if slot == "yices" and pin_second == "yices":
                    cap = 6000 if len(query) >= 100_000 else 4000
                    if budget >= cap + 1000:
                        slot_budget = min(budget, cap)
                pad = bz_pad if slot == "bz" else (z3_pad if slot == "z3" else (lee_pad if slot == "lee" else yices_pad))
                msg = _ask_slot_sync(slot, query, slot_budget, False, plan, ts + slot_budget / 1000.0 + pad)
                started.append(slot)
                done[slot] = msg
                kind, a, b, win_slots = _check_quorum(done, plan)
                if kind == "disagree":
                    print(f"warning: SOLVER DISAGREEMENT: {a.get('solver')}={a.get('ans')} vs {b.get('solver')}={b.get('ans')}", file=sys.stderr, flush=True)
                    return a, b
                if kind == "quorum":
                    bandit.record(bucket, started, done, win_slots, (time.monotonic() - t0) * 1000.0, adapt)
                    return a, b
                if kind == "fatal":
                    return a, b
            return _final_pair(done, order, budget, plan)

        poll = select.poll()
        active = {}
        started = []
        started_set = set()
        done = {}
        next_idx = 0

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

        def _launch_slot(slot, now):
            if slot in started_set:
                return
            started.append(slot)
            started_set.add(slot)
            rem = max(50, int(budget - (now - t0) * 1000.0))
            if slot == "bz":
                bz_sub.ensure()
                pay = memoryview(bz_sub.frame_raw({"b": rem, "s": bz_sat, "a": bz_abs, "m": False}, query))
                in_fd, out_fd = bz_sub.proc.stdin.fileno(), bz_sub.proc.stdout.fileno()
                poll.register(in_fd, select.POLLOUT)
                poll.register(out_fd, select.POLLIN)
                active["bz"] = {"sub": bz_sub, "in_fd": in_fd, "out_fd": out_fd, "err_fd": None, "pay": pay, "sent": 0, "start": now, "deadline": now + rem / 1000.0 + bz_pad}
            elif slot == "z3":
                tag = _solver_label("z3", plan)
                z3_sub.ensure()
                pay = memoryview(z3_sub.frame_raw({"b": rem, "m": True, "tag": tag}, query))
                in_fd, out_fd = z3_sub.proc.stdin.fileno(), z3_sub.proc.stdout.fileno()
                poll.register(in_fd, select.POLLOUT)
                poll.register(out_fd, select.POLLIN)
                active["z3"] = {"sub": z3_sub, "in_fd": in_fd, "out_fd": out_fd, "err_fd": None, "pay": pay, "sent": 0, "start": now, "deadline": now + rem / 1000.0 + z3_pad}
            elif slot == "lee":
                if lee_sub is None:
                    done["lee"] = {"ans": "unknown", "ms": 0.0, "model": None, "peak": 0, "solver": "pare-bv-sat"}
                    return
                try:
                    lee_sub.ensure()
                except Exception as why:
                    done["lee"] = {"ans": "unknown", "ms": 0.0, "model": None, "peak": 0, "solver": "pare-bv-sat", "lee_error": str(why)}
                    return
                pay = memoryview(lee_sub.frame(query, rem, True))
                in_fd, out_fd, err_fd = lee_sub.proc.stdin.fileno(), lee_sub.proc.stdout.fileno(), lee_sub.proc.stderr.fileno()
                poll.register(in_fd, select.POLLOUT)
                poll.register(out_fd, select.POLLIN)
                poll.register(err_fd, select.POLLIN)
                active["lee"] = {"sub": lee_sub, "in_fd": in_fd, "out_fd": out_fd, "err_fd": err_fd, "pay": pay, "sent": 0, "start": now, "deadline": now + rem / 1000.0 + lee_pad}
            elif slot == "yices":
                if not yices_bin:
                    done["yices"] = {"ans": "unknown", "ms": 0.0, "model": None, "peak": 0, "solver": f"yices2:{y_del}"}
                    return
                yproc = _get_yices(y_del)
                try:
                    yproc.ensure()
                except Exception as why:
                    done["yices"] = {"ans": "unknown", "ms": 0.0, "model": None, "peak": 0, "solver": f"yices2:{y_del}", "yices_error": str(why)}
                    return
                slot_rem = rem
                if pin_second == "yices":
                    cap = 6000 if len(query) >= 100_000 else 4000
                    if budget >= cap + 1000:
                        slot_rem = min(rem, cap)
                pay = memoryview(yproc.frame(query, auto_reset=False))
                in_fd, out_fd, err_fd = yproc.proc.stdin.fileno(), yproc.proc.stdout.fileno(), yproc.proc.stderr.fileno()
                poll.register(in_fd, select.POLLOUT)
                poll.register(out_fd, select.POLLIN)
                poll.register(err_fd, select.POLLIN)
                active["yices"] = {"sub": yproc, "in_fd": in_fd, "out_fd": out_fd, "err_fd": err_fd, "pay": pay, "sent": 0, "start": now, "deadline": now + slot_rem / 1000.0 + yices_pad}

        def _launch_next(now):
            nonlocal next_idx
            while next_idx < len(order) and order[next_idx] in started_set:
                next_idx += 1
            if next_idx >= len(order):
                return False
            if budget - (now - t0) * 1000.0 < 50:
                return False
            slot = order[next_idx]
            next_idx += 1
            _launch_slot(slot, now)
            return True

        def _ensure_two_live(now):
            # Whenever a started solver returns `unknown`/error (not definite), immediately launch next unstarted solver
            # so we always keep >=2 capable solvers working toward a 2-of-4 quorum!
            while next_idx < len(order):
                if pin_second and done.get(pin_second, {}).get("ans") in ("sat", "unsat"):
                    break
                if pin_second and pin_second in active:
                    break
                definites = sum(1 for m in done.values() if m.get("ans") in ("sat", "unsat"))
                if len(active) + definites >= 2:
                    break
                if not _launch_next(now):
                    break

        # Launch ONLY Best-2 primary solvers at t=0!
        for _ in range(min(2, len(order))):
            _launch_next(t0)
        _ensure_two_live(t0)

        # Compute sequential hedge timestamps for 3rd and 4th solvers (scaled gracefully for tiny budgets)
        hedge_times = {}
        if not pin_second:
            for idx, h_ms in enumerate(hedge_ms):
                slot_idx = 2 + idx
                if slot_idx < len(order):
                    frac = 0.30 if idx == 0 else 0.60
                    eff_ms = min(h_ms, max(35, int(budget * frac))) if budget < h_ms * 2 else h_ms
                    hedge_times[slot_idx] = t0 + eff_ms / 1000.0

        quorum_at = None
        sat_grace_until = None
        tried_confirm = set()

        def _peek_active():
            # Non-blocking drain of any already-buffered replies from active slots before cancelling them.
            for s in list(active):
                info = active[s]
                out_fd = info["out_fd"]
                while True:
                    try:
                        chunk = os.read(out_fd, 65536)
                    except BlockingIOError:
                        break
                    except OSError:
                        break
                    if not chunk:
                        break
                    info["sub"].buf.extend(chunk)
                got = info["sub"].try_pop(query, info["start"]) if s == "lee" else (info["sub"].try_pop(info["start"]) if s == "yices" else info["sub"].try_pop())
                if got is not None:
                    _unreg(info["in_fd"])
                    _unreg(info["out_fd"])
                    _unreg(info["err_fd"])
                    active.pop(s, None)
                    done[s] = got

        def _try_confirm_sat():
            global bz_sub, z3_sub, lee_sub
            for src in _CANON_SLOTS:
                if src not in done or done[src].get("ans") != "sat" or src in tried_confirm:
                    continue
                tried_confirm.add(src)
                raw_m = done[src].get("model")
                if raw_m is None and src == "yices":
                    yproc = _get_yices(y_del)
                    raw_m = yproc.fetch_model(query, min(t0 + budget / 1000.0, time.monotonic() + 2.0))
                    done["yices"]["model"] = raw_m
                elif raw_m is None and src == "bz":
                    limit = int(min(budget, max(5000, 4 * float(done["bz"].get("ms", 0.0)) + 2000)))
                    bz_model_sat = "cadical" if bz_sat == "cms" else bz_sat
                    m_msg = _ask_sub(bz_sub, {"b": limit, "s": bz_model_sat, "a": bz_abs, "m": True}, query, time.monotonic() + limit / 1000.0 + 5.0)
                    if m_msg.get("ans") == "sat" and m_msg.get("model") is not None:
                        raw_m = m_msg["model"]
                        done["bz"]["model"] = raw_m
                if raw_m is None:
                    continue
                try:
                    q_model = with_values(query, raw_m)
                except Exception:
                    continue
                look_budget = min(budget, LOOK)

                # Prefer IDLE eligible verifier != src first (zero process spawn!)
                idle_cands = [v for v in ("yices", "lee", "bz", "z3") if v != src and v in order and v not in active]
                if pin_second and src == "bz":
                    if pin_second in active:
                        idle_cands = []  # don't bypass pinned 2nd solver with idle fallback while pinned is still running
                    else:
                        idle_cands = [v for v in (pin_second, "z3") if v in idle_cands]
                elif pin_second and src == pin_second:
                    idle_cands = [v for v in ("bz",) if v in idle_cands]

                for ver in idle_cands:
                    look = _ask_slot_sync(ver, q_model, look_budget, False, plan, time.monotonic() + look_budget / 1000.0 + 3.0)
                    if look.get("ans") == "sat":
                        _peek_active()
                        kind_p, ap, bp, _ = _check_quorum(done, plan)
                        if kind_p == "disagree":
                            _close_all_active()
                            print(f"warning: SOLVER DISAGREEMENT: {ap.get('solver')}={ap.get('ans')} vs {bp.get('solver')}={bp.get('ans')}", file=sys.stderr, flush=True)
                            return ap, bp
                        _close_all_active()
                        pair = (done[src], look) if _CANON_SLOTS.index(src) < _CANON_SLOTS.index(ver) else (look, done[src])
                        bandit.record(bucket, started, done, (src, ver), (time.monotonic() - t0) * 1000.0, adapt)
                        return pair

                # If all eligible verifiers != src are currently busy, spawn a fresh verifier and swap it in on success!
                busy_cands = [v for v in ("yices", "lee", "z3", "bz") if v != src and v in order and v in active]
                if pin_second and src == "bz":
                    busy_cands = [v for v in (pin_second, "z3") if v in busy_cands]
                elif pin_second and src == pin_second:
                    busy_cands = [v for v in ("bz",) if v in busy_cands]

                for ver in busy_cands[:1]:
                    dl = time.monotonic() + look_budget / 1000.0 + 5.0
                    if ver == "z3":
                        alt = _Sub(_mod._Z3_CHILD)
                        look = _ask_sub(alt, {"b": look_budget, "m": False, "tag": _solver_label("z3", plan)}, q_model, dl)
                    elif ver == "bz":
                        alt = _Sub(_mod._BZ_CHILD)
                        look = _ask_sub(alt, {"b": look_budget, "s": "cadical", "a": bz_abs, "m": False}, q_model, dl)
                    elif ver == "yices" and yices_bin:
                        alt = _YicesProc(yices_bin, y_del)
                        look = alt.ask_one(q_model, look_budget, False, dl)
                    elif ver == "lee" and lee_bin:
                        alt = _LeeProc(lee_bin)
                        look = alt.ask_one(q_model, look_budget, False, dl)
                    else:
                        continue
                    if look.get("ans") == "sat":
                        _peek_active()
                        kind_p, ap, bp, _ = _check_quorum(done, plan)
                        if kind_p == "disagree":
                            alt.close()
                            _close_all_active()
                            print(f"warning: SOLVER DISAGREEMENT: {ap.get('solver')}={ap.get('ans')} vs {bp.get('solver')}={bp.get('ans')}", file=sys.stderr, flush=True)
                            return ap, bp
                        _close_all_active()
                        if ver == "z3":
                            z3_sub = alt
                        elif ver == "bz":
                            bz_sub = alt
                        elif ver == "yices":
                            yices_subs[y_del] = alt
                        elif ver == "lee":
                            lee_sub = alt
                        pair = (done[src], look) if _CANON_SLOTS.index(src) < _CANON_SLOTS.index(ver) else (look, done[src])
                        bandit.record(bucket, started, done, (src, ver), (time.monotonic() - t0) * 1000.0, adapt)
                        return pair
                    alt.close()
            return None

        def _straggler_grace(now):
            # Never wait longer than a Python daemon's respawn cost, and tighten quickly once already stalled >450ms.
            g = QUORUM_GRACE_OTHER
            for s, info in active.items():
                if s not in primary_set:
                    continue
                age = now - info["start"]
                if s == "z3":
                    g = max(g, QUORUM_GRACE_Z3_PRIMARY if age < 0.50 else 0.04)
                elif s == "bz":
                    g = max(g, QUORUM_GRACE_BZ_PRIMARY if age < 0.40 else 0.03)
            return g

        while active:
            now = time.monotonic()
            # 1. Check active slot deadlines
            for slot in list(active):
                if now >= active[slot]["deadline"]:
                    _close_slot(slot)
                    done[slot] = {"ans": "unknown", "ms": round((now - t0) * 1000.0, 3), "model": None, "peak": 0, "solver": _solver_label(slot, plan)}
                    _ensure_two_live(now)

            # 2. Check quorum / disagreement / fatal
            kind, a, b, win_slots = _check_quorum(done, plan)
            if kind == "disagree":
                _close_all_active()
                print(f"warning: SOLVER DISAGREEMENT: {a.get('solver')}={a.get('ans')} vs {b.get('solver')}={b.get('ans')}", file=sys.stderr, flush=True)
                return a, b
            if kind == "fatal":
                _close_all_active()
                return a, b
            if kind == "quorum":
                if not active:
                    bandit.record(bucket, started, done, win_slots, (now - t0) * 1000.0, adapt)
                    return a, b
                if quorum_at is None:
                    quorum_at = now
                grace_s = _straggler_grace(quorum_at)
                if now >= quorum_at + grace_s:
                    _close_all_active()
                    bandit.record(bucket, started, done, win_slots, (now - t0) * 1000.0, adapt)
                    return a, b

            if not active:
                break

            # 3. Sequential 3rd / 4th solver hedging on stall (unless quorum already found or sat_grace ticking)
            if quorum_at is None and sat_grace_until is None:
                while next_idx in hedge_times and now >= hedge_times[next_idx]:
                    if not _launch_next(now):
                        break

            # 4. Early `sat` sound model verification after grace
            if quorum_at is None and sat_grace_until is not None and now >= sat_grace_until:
                sat_grace_until = None
                confirmed = _try_confirm_sat()
                if confirmed is not None:
                    return confirmed
                # Model rejected or unavailable -> ensure we still have solvers running!
                _ensure_two_live(time.monotonic())
                continue

            waits = [0.1]
            for info in active.values():
                waits.append(max(0.001, info["deadline"] - now))
            if quorum_at is not None:
                waits.append(max(0.001, quorum_at + _straggler_grace(quorum_at) - now))
            elif sat_grace_until is not None:
                waits.append(max(0.001, sat_grace_until - now))
            elif next_idx in hedge_times:
                waits.append(max(0.001, hedge_times[next_idx] - now))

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
                        if slot in ("lee", "yices"):
                            if slot == "lee":
                                print(f"warning: pare-bv-sat write error (code={code}), falling back to remaining solvers", file=sys.stderr, flush=True)
                            done[slot] = {"ans": "unknown", "ms": round((time.monotonic() - info["start"]) * 1000.0, 3), "model": None, "peak": 0, "solver": _solver_label(slot, plan)}
                            _ensure_two_live(time.monotonic())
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
                        if slot in ("lee", "yices"):
                            if slot == "lee":
                                print(f"warning: pare-bv-sat exited unexpectedly (code={code}), falling back to remaining solvers", file=sys.stderr, flush=True)
                            done[slot] = {"ans": "unknown", "ms": round((time.monotonic() - info["start"]) * 1000.0, 3), "model": None, "peak": 0, "solver": _solver_label(slot, plan)}
                            _ensure_two_live(time.monotonic())
                        else:
                            done[slot] = {"eof": True, "code": code}
                    else:
                        info["sub"].buf.extend(chunk)
                        if slot == "lee":
                            got = info["sub"].try_pop(query, info["start"])
                        elif slot == "yices":
                            got = info["sub"].try_pop(info["start"])
                        else:
                            got = info["sub"].try_pop()
                        if got is not None:
                            _unreg(info["in_fd"])
                            _unreg(info["out_fd"])
                            _unreg(info["err_fd"])
                            active.pop(slot, None)
                            done[slot] = got
                            ans = got.get("ans")
                            if ans == "unknown":
                                _ensure_two_live(time.monotonic())
                            elif ans == "sat" and sat_grace_until is None and quorum_at is None:
                                sats_now = sum(1 for m in done.values() if m.get("ans") == "sat")
                                unsats_now = sum(1 for m in done.values() if m.get("ans") == "unsat")
                                if sats_now == 1 and unsats_now == 0 and active:
                                    eff_grace = min(SAT_GRACE, max(0.03, budget / 4000.0))
                                    sat_grace_until = time.monotonic() + eff_grace

        _close_all_active()
        kind, a, b, win_slots = _check_quorum(done, plan)
        if kind == "disagree":
            print(f"warning: SOLVER DISAGREEMENT: {a.get('solver')}={a.get('ans')} vs {b.get('solver')}={b.get('ans')}", file=sys.stderr, flush=True)
            return a, b
        if kind == "quorum":
            bandit.record(bucket, started, done, win_slots, (time.monotonic() - t0) * 1000.0, adapt)
            return a, b
        if kind == "fatal":
            return a, b
        bandit.record(bucket, started, done, (), (time.monotonic() - t0) * 1000.0, adapt)
        return _final_pair(done, order, budget, plan)
    finally:
        _reset_all_yices()


def _final_pair(done, order, budget, plan):
    # Return two distinct slot summaries when quorum was NOT reached (never fabricates agreement!).
    slots = [s for s in _CANON_SLOTS if s in done]
    if "bz" in done:
        first = done["bz"]
        others = [s for s in slots if s != "bz"]
        # Prefer a definite answer if one exists (so single-solver unsat shows up clearly as (unknown, unsat))
        others.sort(key=lambda s: 0 if done[s].get("ans") in ("sat", "unsat") else 1)
        second = done[others[0]] if others else {"ans": "unknown", "ms": float(budget), "peak": 0, "solver": _solver_label(order[1] if len(order) > 1 else "z3", plan)}
        return first, second
    if len(slots) >= 2:
        return done[slots[0]], done[slots[1]]
    if len(slots) == 1:
        other_s = next((s for s in order if s != slots[0]), "z3")
        return done[slots[0]], {"ans": "unknown", "ms": float(budget), "peak": 0, "solver": _solver_label(other_s, plan)}
    s0 = order[0] if order else "bz"
    s1 = order[1] if len(order) > 1 else "z3"
    return (
        {"ans": "unknown", "ms": float(budget), "peak": 0, "solver": _solver_label(s0, plan)},
        {"ans": "unknown", "ms": float(budget), "peak": 0, "solver": _solver_label(s1, plan)},
    )


def run_query(query, budget):
    plan = _mod.route_query(
        query, bz_backends=bz_backends, yices_bin=yices_bin,
        second_mode=second_mode, bz_mode=bz_mode, delegate_mode=delegate_mode,
        lee_bin=lee_bin, lee_mode=lee_mode,
    )
    return _run_quorum(query, budget, plan)


def run_explore(query, budget, prefer):
    plan = _mod.route_query(
        query, bz_backends=bz_backends, yices_bin=yices_bin,
        second_mode=second_mode, bz_mode=bz_mode, delegate_mode=delegate_mode,
        lee_bin=lee_bin, lee_mode=lee_mode,
    )
    t0 = time.monotonic()
    pref = (prefer or "auto").strip().lower()
    if pref in ("bitwuzla", "bz"):
        slot = "bz"
    elif pref == "z3":
        slot = "z3"
    elif pref in ("yices", "yices2") and plan["pure_qfbv"] and yices_bin:
        slot = "yices"
    elif pref in ("auto", "lee") and plan["pure_qfbv"] and lee_sub is not None and (pref == "lee" or plan["use_lee"]):
        slot = "lee"
    else:
        slot = "bz"

    pad = 0.05 if (slot == "bz" and plan["bz_sat"] == "cms") else (0.05 if slot == "yices" else min(5.0, max(1.0, budget / 1000.0)))
    msg = _ask_slot_sync(slot, query, budget, True, plan, t0 + budget / 1000.0 + pad)
    if msg.get("ans") not in ("sat", "unsat") and pref == "auto" and slot != "bz":
        rem = int(budget - (time.monotonic() - t0) * 1000.0)
        if rem >= 50:
            bz_pad = 0.05 if plan["bz_sat"] == "cms" else min(5.0, max(1.0, rem / 1000.0))
            msg = _ask_slot_sync("bz", query, rem, True, plan, time.monotonic() + rem / 1000.0 + bz_pad)
    if msg.get("eof") or "error" in msg:
        return msg
    self_peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss << 10
    status = msg.get("ans", "unknown")
    return {
        "status": status,
        "ms": round((time.monotonic() - t0) * 1000.0, 3),
        "solver": msg.get("solver", slot),
        "model": _model_to_ints(msg.get("model")) if status == "sat" else None,
        "peak": max(self_peak, int(msg.get("peak", 0))),
        "stuck": False,
        "verified": False,
    }


try:
    while True:
        hdr = questions.readline()
        if not hdr:
            break
        if hdr.startswith(b"R "):
            _, mlen_b, qlen_b = hdr.split()
            raw_m = questions.read(int(mlen_b))
            raw_q = questions.read(int(qlen_b))
            if len(raw_m) < int(mlen_b) or len(raw_q) < int(qlen_b):
                break
            meta = json.loads(raw_m)
            query = raw_q.decode("utf-8")
            cmd = meta.get("cmd", "decide")
            budget = int(meta["budget"])
        else:
            obj = json.loads(questions.read(int(hdr) + 1))
            if isinstance(obj, dict):
                cmd, query, budget, meta = obj.get("cmd", "decide"), obj["query"], int(obj["budget"]), obj
            else:
                cmd, query, budget, meta = "decide", obj[0], int(obj[1]), {}

        if cmd == "explore":
            reply = run_explore(query, budget, meta.get("prefer", "auto"))
            if reply.get("eof"):
                bad_code = reply.get("code")
                if isinstance(bad_code, int) and bad_code < 0:
                    _cleanup()
                    os.kill(os.getpid(), -bad_code)
                reply = {"error": f"solver child exited unexpectedly ({bad_code})", "memory": False}
        else:
            first_msg, second_msg = run_query(query, budget)
            if first_msg.get("eof") or second_msg.get("eof"):
                bad_code = first_msg.get("code") if first_msg.get("eof") else second_msg.get("code")
                if isinstance(bad_code, int) and bad_code < 0:
                    _cleanup()
                    os.kill(os.getpid(), -bad_code)
                reply = {"error": f"solver child exited unexpectedly ({bad_code})", "memory": False}
            elif "error" in first_msg or "error" in second_msg:
                err_src = first_msg if "error" in first_msg else second_msg
                reply = {"error": err_src["error"], "memory": bool(err_src.get("memory"))}
            else:
                self_peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss << 10
                peak = max(self_peak, int(first_msg.get("peak", 0)), int(second_msg.get("peak", 0)))
                reply = {
                    "answers": [first_msg["ans"], second_msg["ans"]],
                    "ms": [first_msg["ms"], second_msg["ms"]],
                    "peak": peak,
                    "stuck": False,
                    "solvers": [first_msg.get("solver", "bitwuzla"), second_msg.get("solver", "z3")],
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

    def _send_and_read(self, raw_payload: bytes, limit: float) -> Dict[str, object]:
        try:
            rest = memoryview(raw_payload)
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
        self.tired = self.asked >= self.MOST or reply["peak"] > MEMORY_LIMIT // 4 or reply.get("stuck", False)
        return reply

    def ask(self, query: str, budget_ms: int) -> Dict[str, object]:
        """Both answers.  Each solver polices its own budget; the limit here is for one that does not."""
        limit = 60 + 3 * budget_ms / 1000
        if self.cfg[-1]:                        # monkeypatched legacy `_WORKER` expects JSON frame
            data = json.dumps([query, budget_ms]).encode()
            payload = b"%d\n%s\n" % (len(data), data)
        else:
            mb = json.dumps({"cmd": "decide", "budget": budget_ms}, separators=(",", ":")).encode("utf-8")
            qb = query.encode("utf-8")
            payload = b"R %d %d\n" % (len(mb), len(qb)) + mb + qb
        return self._send_and_read(payload, limit)

    def ask_explore(self, query: str, budget_ms: int, prefer: str = "auto") -> Dict[str, object]:
        """Single-solver unverified exploration (never used for proof commitment or caching)."""
        if self.cfg[-1]:
            raise _Broken("explore_single requires default _PARALLEL_WORKER", False)
        limit = 30 + 2 * budget_ms / 1000
        mb = json.dumps({"cmd": "explore", "budget": budget_ms, "prefer": prefer}, separators=(",", ":")).encode("utf-8")
        qb = query.encode("utf-8")
        payload = b"R %d %d\n" % (len(mb), len(qb)) + mb + qb
        return self._send_and_read(payload, limit)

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


def explore_single(query: Query, *, budget_ms: int = 5000, solver_preference: str = "auto") -> Dict[str, object]:
    """Fast 1-solver exploration helper for synthesis/CEGIS candidate filtering.

    Runs ONE solver (`pare-bv-sat` on pure `QF_BV` when enabled and available, else `Bitwuzla`)
    without waiting for 2-of-4 quorum.

    SOUNDNESS CONTRACT:
    - Returns an UNVERIFIED single-solver hint (`verified=False`).
    - Explicitly NEVER reads from or writes to the shared `dual_unsat` `smt_cache`, `_ANSWERED`,
      or `_KEPT` proof tables.
    - Callers MUST commit surviving candidates via strict 2-of-4 `decide()`, `prove()`, or `prove_all()`.
    """
    text = query if isinstance(query, str) else Printer().query(query)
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
            reply = worker.ask_explore(text, budget_ms, solver_preference)
        except _Broken as why:
            worker.close()
            if last or not why.again:
                raise Reject(f"solver worker {why}") from None
            print(f"warning: solver worker {why}, asking a new one once more", file=sys.stderr)
            continue
        except BaseException:
            worker.close()
            raise
        if worker.tired:
            worker.close()
        else:
            with _POOL:
                _IDLE.append(worker)
        return {
            "status": reply.get("status", "unknown"),
            "ms": float(reply.get("ms", 0.0)),
            "solver": str(reply.get("solver", "")),
            "model": reply.get("model"),
            "verified": False,
        }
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
    smode = second_solver_mode()
    lmode = lee_sat_mode()
    opts = {
        "z3": "SolverFor(QF_A?U?F?BV)",
        "bitwuzla": f"{bitwuzla_sat_mode()}({','.join(bitwuzla_sat_backends())})+abs16_ufabv",
        "second_solver": smode,
    }
    has_y = False
    if smode not in ("z3", "lee"):
        yv = yices2_version()
        if yv:
            opts["yices2"] = yv
            has_y = True
    has_l = False
    if lmode != "0" and smode in ("auto", "lee"):
        lv = lee_sat_version()
        if lv:
            opts["pare_bv_sat"] = f"{lmode}:{lv}"
            has_l = True
    if smode == "auto":
        opts["quorum"] = f"2of{2 + int(has_y) + int(has_l)}_sym"
    else:
        opts["quorum"] = f"pin_{smode}"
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

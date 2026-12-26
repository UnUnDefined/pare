#!/usr/bin/env python3
"""Proofs behind the loops that llvm-plugin/evis/evis_vec_symbolic.cpp rewrites. Bitwuzla and Z3 both have to agree to everything.
`planner.py` asks for them, loop by loop. What the instructions mean is checked in `meaning.py`.

  turn      One turn of the loop, as the contract of layer 1 has it, is what the plugin says it is: what it writes and where, what it
            carries on, which conditions keep it in the loop. `planner.Check`; it needs the contract.
            Where data chooses between two ways, a block does both of them in every turn. So here is also asked that every lookup is
            inside of its table and every shift has a value on the way that is not taken. `Check.both_ways`
  block     The machine code of a block does W of these turns, for all data and all values from outside. It reads and writes nothing
            else. With data that can end the loop: it says so if one of its turns ends it. `block`
  entrance  The conditions that the plugin puts in front of the fast loop are enough: for every turn that it allows, every counting
            condition holds, all other conditions hold, and no two areas share a byte unless both are only read. Read from the
            LLVM IR that the plugin itself emits. `entrance`
  order     Turns may be done together: none of them reads what an earlier one wrote, and each writes its own bytes. `order`
  page      When data can end the loop, a block stays inside a page of which the loop itself reads a byte. For that it may do some turns
            twice, so nothing that a turn reads may be written by the loop. `page`
  copy      The copy kernel is dst[i] = dst[i - dist], one byte after the other, for every length and distance. `copy`

Not proved, only tested: that LLVM compiles a block next to other code to the same thing as alone; what `lower` does around these pieces
(the phis behind the fast loop, the branches); and what is taken from LLVM's own analyses (a fixed address may be read before the loop,
two areas have nothing in common). `test_pare_opt_x86_ext.py` compares some hundred random loops with rustc's own code for that reason.
"""
import concurrent.futures
import contextlib
import functools
import hashlib
import json
import multiprocessing
import os
import random
import re
import signal
import struct
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import iced_x86 as iced  # noqa: E402
import z3 as z  # noqa: E402
from evis_contract import fp_lemmas  # noqa: E402
from pare_opt_x86_ext import cuts, kernels, machine, turns  # noqa: E402
from pare_opt_x86_ext.machine import I, M, X, Z3  # noqa: E402
from pare_x86_core import elf, solver  # noqa: E402
from pare_x86_core.solver import bv, conj, disj, extract, from_bytes, require  # noqa: E402

try:  # results that all worktrees share. This module works without it
    from evis_cache import artifact_cache, config as evis_cache_config
except ImportError:
    artifact_cache = evis_cache_config = None

JOBS = None  # processes at once. A caller that sets a number means it. Else see `workers`
solver.default_jobs = lambda: 1  # whole proofs run side by side
MOST = 1 << 56  # turns: `turnsOf` in the plugin
ONE = bv(1, 1)
ARGS = (X.RDI, X.RSI, X.RDX, X.RCX, X.R8, X.R9)
BUDGET_MS = 40000
PROOF_SECONDS = int(os.environ.get("EVIS_PROOF_SECONDS", "45"))  # for one whole proof of a planner, whatever it spends them on. 0: as long as it takes
STACK = 4088  # bytes that a block may use there. Below a page nobody has to touch the stack step by step

# These choose what to ask, or measure and test what came out. No proof goes through them, and nothing that proves imports them: there is a test for that.
APART = frozenset(("__init__", "bench_ext", "crate_tests", "micro", "coldexit_planner", "dynout_planner", "fission_planner", "reduce_planner", "strided_planner", "walker_planner"))
# Every other file of this package has a say in what is proved, whichever of them a proof goes through, and a new one has it from its first day on.
HERE = (*sorted(f for f in Path(__file__).resolve().parent.glob("*.py") if f.stem not in APART), Path(fp_lemmas.__file__), ROOT / "tools/pare_x86_audit/binary_check.py")


@functools.lru_cache(64)
def key(files):
    """What a proof depends on besides its subject: these files, the core, and both solvers to the exact build."""
    h = hashlib.sha256(solver.solver_versions().encode())
    for f in (*files, *sorted((ROOT / "tools/pare_x86_core").glob("*.py"))):
        h.update(f"{f.name}\0".encode() + hashlib.sha256(f.read_bytes()).digest())
    return h.hexdigest()


def workers():
    """How many processes may run at once: JOBS if somebody has set it, else what the CPU gate granted, else two."""
    if JOBS:
        return JOBS
    for name in ("EVIS_WORKERS", "PARE_WORKERS", "PARE_JOBS"):
        if (os.environ.get(name) or "").isdigit() and int(os.environ[name]) > 0:
            return int(os.environ[name])
    return 2


def publish(path, text):
    """The file is there as a whole or not at all, also when two processes write it at the same time or one of them is stopped."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, new = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(new, path)
    except BaseException:
        Path(new).unlink(missing_ok=True)
        raise


def reread(path):
    """The JSON in this file, or None if there is none. Half a file, from before `publish`, is none."""
    try:
        return json.loads(Path(path).read_text())
    except (FileNotFoundError, ValueError):
        return None


def solvers():
    """Both solvers to the exact build, and what counts as proved"""
    return evis_cache_config.solver_fingerprint() if evis_cache_config is not None else solver.solver_versions()


def _path(name, subject, files):
    return machine.OUT / "proofs" / kernels.sha(json.dumps([key(tuple(files)), machine.rules_digest(), solvers(), name, subject], sort_keys=True))[:32]


def _place(name, subject, files):
    """Where the answer to this question is kept. The name of the file says all that it depends on, also what the instructions mean at this moment."""
    path = _path(name, subject, files)
    if _looking and reread(path) is None:
        raise Unseen
    return path


@functools.lru_cache(None)
def _code():
    """One hash over every file of tools/ that a proof here may load. `key` names only those that this package is made of. The wide copies are proved by
    the parsers, with a copy of the proofs of pare_opt_x86."""
    tools, h = ROOT / "tools", hashlib.sha256()
    older = [tools / f"{d}/{f}.py" for d, fs in (("pare_opt_x86", ("proofs", "kernels")), ("pare_opt_parsers", ("proofs", "kernels", "prefix_xor"))) for f in fs]
    for f in sorted({tools / "pare_alive2/noundef_gate.py", *HERE, *older, *(f for d in ("evis_contract", "pare_contract", "pare_x86_audit", "pare_x86_core") for f in (tools / d).glob("*.py"))}):
        h.update(f"{f.relative_to(tools)} {hashlib.sha256(f.read_bytes()).hexdigest()}\n".encode())
    return h.hexdigest()


def _question(name, subject, files):
    """For the shared cache. It believes its caller, and other worktrees read it, so everything that has a say stands here: the question, all code
    that proves, what the instructions mean at this moment, both solvers."""
    return ["proof", name, subject, key(tuple(files)), _code(), machine.rules_digest(), solvers()]


def known(name, subject, files=HERE):
    """What was proved about this subject by these very files, here or in another worktree. Else None."""
    path = _path(name, subject, files)
    row = reread(path)
    if row is None and artifact_cache is not None and evis_cache_config.enabled():
        row = artifact_cache.get("x86-ext", _question(name, subject, files))
        if not (isinstance(row, dict) and row.get("name") == name and row.get("proved") is True):
            return None
        publish(path, json.dumps(row))
    return row


# -- the time for a proof, and what could not be proved in it ---------------------------------------------------------------

class Late(BaseException):
    """The time for this proof is over. No `Exception`, and no `TimeoutError`: those are caught on the way here, and then the solver would look broken."""


class Unseen(BaseException):
    """While `looking`: nobody has answered this question yet. It says which one, as (what `refuse` wants, its name), if it is one of `remembered`."""


_limit = 0  # seconds that the proof which runs now has. 0: nobody has set a limit
_over = False  # are they over?
_looking = False
_depth = 0  # proofs that others wait for: a division needs its theorem
# What a solver that broke leaves behind in a text. The next one may do better, so nothing of this kind is remembered.
_BROKEN = re.compile(r"solver worker|proof construction|\b(died|exited|killed|signal \d+|broken pipe|bad_alloc|out of memory|crash\w*|\w*Error)\b", re.I)


def _late(*_):
    global _over
    if _limit:
        _over = True
        raise Late


def _no_more():
    global _limit
    signal.setitimer(signal.ITIMER_REAL, 0)
    _limit = 0


def end_solvers():
    """The answer to what they were asked last may still come, and nobody waits for it."""
    solver.close_workers()
    for worker in list(solver._WORKERS):
        worker.close()


@contextlib.contextmanager
def within(seconds):
    """`Late` after so many seconds. Inside of another one that one counts. A signal can come while a `__del__` runs, and there nobody hears the exception, so it comes again
    each second. No limit for 0, and none outside of the main thread, which gets no signals."""
    global _limit, _over
    if not seconds or _limit or threading.current_thread() is not threading.main_thread():
        yield
        return
    before = signal.signal(signal.SIGALRM, _late)
    _limit, _over = seconds, False
    try:
        try:
            signal.setitimer(signal.ITIMER_REAL, seconds, 1)
            yield
        finally:
            _no_more()
    except Late:  # also one that came at the last moment, between two lines from here
        _no_more()
        raise
    finally:
        signal.signal(signal.SIGALRM, before)
        if _over:
            end_solvers()


@contextlib.contextmanager
def looking(seconds):
    """In here nothing is proved: whoever asks something that is not remembered gets `Unseen`. `seconds`: the limit that the proof would have."""
    global _looking, _limit
    before, _looking, _limit = (_looking, _limit), True, seconds
    try:
        yield
    finally:
        _looking, _limit = before


def too_late(name, seconds, queries=0):
    return {"name": name, "proved": False, "queries": queries, "seconds": seconds, "why": f"proof exceeded {seconds}s", "timeout": True}


def fresh():
    """Shall everything be tried again that could not be proved?"""
    return solver.fresh() or os.environ.get("EVIS_FRESH") == "1"


def doubt(name, subject, files, *more):
    """The question under which a refusal is kept. A proof holds however it was found, but whether one is found is also a matter of time and of the code that looks for
    it. So here are the budget of a query, the limit for the proof, and the functions of the core as they are now: a test that puts others there keeps its refusals."""
    core = [[(k, v) for k, v in machine.functions_of(solver) if k != "default_jobs"], machine.functions_of(sys.modules[__name__])]
    return ["refused", *_question(name, subject, files), BUDGET_MS, _limit, hashlib.sha256(repr(core).encode()).hexdigest(), *more]


def refusal(question):
    """The row that `refuse` got for this question, here or in another worktree. Else None."""
    if fresh():
        return None
    path = machine.OUT / "proofs" / f"not-{kernels.sha(json.dumps(question, sort_keys=True))[:32]}"
    row = reread(path)
    if row is None and artifact_cache is not None and evis_cache_config.enabled():
        row = artifact_cache.get("x86-ext-not", question)
        if isinstance(row, dict) and row.get("proved") is False:
            publish(path, json.dumps(row))
    return row if isinstance(row, dict) and row.get("proved") is False else None


def refuse(question, row):
    """Remembers that this could not be proved. `lasting` has to say that it is the answer of the solvers, or the time, and not an accident."""
    publish(machine.OUT / "proofs" / f"not-{kernels.sha(json.dumps(question, sort_keys=True))[:32]}", json.dumps(row))
    if artifact_cache is not None and evis_cache_config.enabled():
        artifact_cache.put("x86-ext-not", question, row)


def lasting(details):
    """Would the same question get the same no again? Yes if both solvers have answered, or if the question is one that nobody can state. Not if a solver broke."""
    return bool(details.get("failed")) and not details.get("error") or bool(details.get("error")) and not _BROKEN.search(str(details["error"]))


def remembered(name, subject, prove, files=HERE):
    """The answer of `prove` for this subject, or what it was before. What is proved counts for good. That something is not proved, or not within the time that `within`
    allows, is remembered as well, for the same time and the same code, until `fresh`. An exception goes on to the caller, and nothing of it stays."""
    global _depth
    if (row := known(name, subject, files)) is not None:
        return row
    question = doubt(name, subject, files)
    if (row := refusal(question)) is not None:
        return row
    if _looking:
        raise Unseen(question, name)
    began, seconds, _depth = time.monotonic(), _limit, _depth + 1
    try:
        r = prove()
    except Late:
        if _depth > 1:  # the time is that of the proof that waits for this one
            raise
        _no_more()
        row = {**too_late(name, seconds), "seconds": round(time.monotonic() - began, 1)}
        refuse(question, row)
        return row
    finally:
        _depth -= 1
    row = {"name": name, "proved": r.verified, "queries": r.details.get("queries", 0), "seconds": round(r.elapsed_ms / 1000, 1), "why": str(r.details.get("error") or r.details.get("failed") or "")}
    if "fp" in r.details:
        row["fp"] = r.details["fp"]
    if r.verified:
        publish(_path(name, subject, files), json.dumps(row))
        if artifact_cache is not None and evis_cache_config.enabled():
            artifact_cache.put("x86-ext", _question(name, subject, files), row)
    elif lasting(r.details):
        refuse(question, row)
    return row


# -- a block does W turns -------------------------------------------------------------------------------------------------

def extent(s, turns_, lo=None, hi=None):
    """The bytes [from, to) of a stream that this many turns touch, seen from byte 0 of the first one."""
    lo, hi, far = s["lo"] if lo is None else lo, s["hi"] if hi is None else hi, (turns_ - 1) * s["stride"]
    return min(lo, lo + far), max(hi, hi + far)


def sliced(hi, lo, x):
    """Bits of a term, taken from the operands of bitwise operations, a whole byte at a time."""
    kind = x.decl().kind()
    if kind not in (z.Z3_OP_BXOR, z.Z3_OP_BOR, z.Z3_OP_BAND) or x.num_args() != 2 or x.size() == 8:
        return extract(hi, lo, x)
    low, parts = lo // 8 * 8, []
    for at in range(low, min(hi + 1, x.size()), 8):
        a, b = (sliced(min(at + 7, x.size() - 1), at, y) for y in x.children())
        parts.append(a ^ b if kind == z.Z3_OP_BXOR else a | b if kind == z.Z3_OP_BOR else a & b)
    return extract(hi - low, lo - low, from_bytes(parts))


def parts_of(roots):
    """All parts of some terms, each once, arguments first: `solver.subterms` for many terms that share most of what they are."""
    out, seen, stack = [], set(), [(r, None) for r in reversed(roots)]
    while stack:
        x, args = stack.pop()
        if args is not None:
            out.append((x, x.decl().kind(), args))
        else:
            xid = x.get_id()
            if xid not in seen:
                seen.add(xid)
                args = x.children()
                stack.append((x, args))
                stack += [(a, None) for a in args]
    return out


def narrow(roots):
    """The same terms, with bits taken from the operands of bitwise operations instead of from their results. Then a byte of a vector
    does not mention the other bytes."""
    new = {}
    for x, kind, args in parts_of(roots):
        xid = x.get_id()
        now = [new[a.get_id()] for a in args]
        if kind == z.Z3_OP_EXTRACT:
            new[xid] = sliced(*x.decl().params(), now[0])
        else:
            new[xid] = x if all(a.eq(b) for a, b in zip(args, now)) else x.decl()(*now) if kind != z.Z3_OP_CONCAT else z.Concat(*now)
    return [new[r.get_id()] for r in roots]


def renamed(x, prefix="stream"):
    """The same question about any bytes: what the streams hold gets names in the order in which it is met. So the same table looked up
    in a hundred places is one question."""
    names = [y for y, kind, args in solver.subterms(x) if kind == z.Z3_OP_UNINTERPRETED and not args and str(y).startswith(prefix)]
    return z.substitute(x, *[(y, z.BitVec(f"any{i}", y.size())) for i, y in enumerate(names)])


def seems(question):
    """Does it hold for a few hundred random inputs?"""
    run, rng = solver.Evaluator([question]), random.Random(2)
    widths = {str(x): x.size() for x, kind, args in parts_of([question]) if kind == z.Z3_OP_UNINTERPRETED and not args}
    return all(run.run({k: rng.getrandbits(w) for k, w in widths.items()})[0] for _ in range(400))


def equal_parts(wanted, given, roots):
    """{number of a wanted byte: [(a part of `roots`, which of its bytes)]}, where they are the same for some random inputs with
    given[number]. Only a guess: what is used of it is proved."""
    widths, info, kids = {}, {}, {}
    seen = set()
    r_items = [(r, r.get_id()) for r in roots]
    wg_items = [(r, r.get_id()) for r in (*wanted, *given)]
    stack = [(r, rid, None) for r, rid in reversed([*wg_items, *r_items])]
    while stack:
        x, xid, args = stack.pop()
        if args is not None:
            kind = x.decl().kind()
            if kind == z.Z3_OP_UNINTERPRETED and not args:
                widths[x.decl().name()] = x.size() if z.is_bv(x) else 1
            info[xid] = (x, kind, bool(args))
        elif xid not in seen:
            seen.add(xid)
            args = x.children()
            arg_items = [(a, a.get_id()) for a in args]
            kids[xid] = [aid for _, aid in arg_items]
            stack.append((x, xid, args))
            stack.extend((a, aid, None) for a, aid in arg_items)
    parts, rseen = [], set()
    rstack = [(rid, False) for _, rid in reversed(r_items)]
    while rstack:
        xid, ready = rstack.pop()
        if ready:
            x, kind, has_args = info[xid]
            if has_args and z.is_bv(x) and (x.size() == 8 or x.size() in (64, 128, 256) and kind != z.Z3_OP_CONCAT):
                parts.append(x)
        elif xid not in rseen:
            rseen.add(xid)
            rstack.append((xid, True))
            rstack.extend((aid, False) for aid in kids[xid])
    try:
        run = solver.Evaluator([*wanted, *given, *parts])
    except solver.Reject:  # floating point has no value here
        return {}
    rng, n = random.Random(1), len(wanted)
    marks = list(zip(*[run.run({k: rng.getrandbits(w) for k, w in widths.items()}) for _ in range(32)]))
    places, found = {}, {}
    for x, m in zip(parts, marks[2 * n:]):
        for b in range(x.size() // 8):
            places.setdefault(tuple(v >> 8 * b & 255 for v in m), []).append((x, b))
    for i in range(n):
        good = tuple(k for k, ok in enumerate(marks[n + i]) if ok)
        if len(good) >= 8:
            if good not in found:
                found[good] = {}
                for m, at in places.items():
                    found[good].setdefault(tuple(m[k] for k in good), []).extend(at)
            yield i, found[good].get(tuple(marks[i][k] for k in good), [])


def same_number(x, y):
    """Two results of arithmetic in LLVM's sense: the same bits, or a NaN each."""
    w = x.size()
    e, p = fp_lemmas.FORMAT[w]
    nan = lambda v: z.UGT(v & bv((1 << w - 1) - 1, w), bv((1 << e) - 1 << p - 1, w))  # noqa: E731
    return disj(conj(nan(x), nan(y)), x == y)


def block_queries(turn, spec, code, loose=False):
    """`loose`: results of arithmetic are compared as numbers, see `turns.OnZ3`. For a turn that does not look at the bits of its NaNs. If the machine
    code does, there are no questions."""
    with Z3.being(loose):
        return _block_queries(turn, spec, code)


def _block_queries(turn, spec, code):
    w, streams, tables = spec["lanes"], turn.streams, turn.tables
    name = spec["name"]
    pointers = z.BitVecs(" ".join(["numbers", *(f"stream{i}" for i in range(len(streams))), *(f"table{i}" for i in range(len(tables)))]), 64)
    require(len(pointers) <= 6, "too many arguments")
    regions = [I.Region("numbers", pointers[0], 8 * len(spec["numbers"]), word=8)]
    for i, s in enumerate(streams):
        lo, hi = extent(s, w)
        reads = (lo, hi) if not turn.d["stop"] or i != turn.d["paged"][0] else (spec["low"], spec["high"])
        # A stream that is only written must not be read, and the other way round.
        regions.append(I.Region(f"stream{i}", pointers[1 + i], hi - lo, writable=s["writes"], reads=(reads if s["reads"] else (0, 0),), writes=((lo, hi) if s["writes"] else (0, 0),)))
    for i, t in enumerate(tables):
        regions.append(I.Region(f"table{i}", pointers[1 + len(streams) + i], max(t["size"], 16)))
    proof = I.Bounded(I.Program(code), name, dict(zip(ARGS, pointers)), regions)
    # The calling convention: rsp + 8 is a multiple of 16 when a function starts.
    proof.start.env.regions["stack"] = I.Region("stack", proof.entry[X.RSP] - bv(STACK), STACK, writable=True, align=16, unset=lambda d: True)
    (st,) = proof.paths()
    env, first = st.env, None
    atoms = {}
    for k, node in enumerate(spec["numbers"]):
        v = env.initial("numbers", 8 * k, 8)
        if node < 0:
            first = v
        else:
            atoms[node] = extract(turn.nodes[node]["w"] - 1, 0, v)
    memos = [{} for _ in range(w)]
    cut = {}  # (turn, load) of a lookup -> a symbol of its own

    def value(lane, node):
        """The formula of a node in one of these turns. Memory is what it was before the block."""
        def leaf(j, n):
            if j in atoms:
                return atoms[j]
            if n["op"] == "turn":
                require(first is not None, "the block does not know the turn")
                return extract(n["w"] - 1, 0, first + bv(lane))
            if n["op"] == "load":
                kind, k, at = turn.place(j)
                if kind == "stream":
                    return env.initial(f"stream{k}", at + lane * streams[k]["stride"], n["w"] // 8)
                if (lane, j) in cut:
                    return cut[lane, j]
                size = tables[k]["size"]
                rows = [env.initial(f"table{k}", e, 1) for e in range(size)]
                index = value(lane, at)
                return X.mux(rows + [rows[-1]] * ((1 << (size - 1).bit_length()) - size), extract(max((size - 1).bit_length(), 1) - 1, 0, index)) if size > 1 else rows[0]
            require(n["op"] not in ("sym", "init", "start"), f"the block does not know node {j}")
            return None
        return turn.value(Z3, node, leaf, memos[lane])

    stop = lambda lane: [value(lane, g["node"]) == bv(0 if g["is"] else 1, 1) for g in turn.d["stop"]]  # noqa: E731
    written = {(out["stream"], off + lane * streams[out["stream"]]["stride"]): env.read(f"stream{out['stream']}", off + lane * streams[out["stream"]]["stride"], turn.nodes[node]["w"] // 8)
               for out in turn.d["outs"] for off, node in out["elements"] for lane in range(w)}
    if Z3.loose:
        require(not turns.nan_bits_decide(written, [st.gpr[X.RAX]] if turn.d["stop"] else [], Z3.made), "the machine code looks at the bits of a NaN")
    *rest, rax = narrow([*written.values(), st.gpr[X.RAX]])
    written = dict(zip(written, rest))
    # A table row by row, found by shuffles, and the same table found by an index: that is one question for each lookup. Everywhere
    # else a byte from a table is a symbol, the same one on both sides. That makes the other questions small, and says more than needed.
    looked = [j for j, n in enumerate(turn.nodes) if n["op"] == "load" and n["w"] == 8 and turn.place(j)[0] == "table" and tables[turn.place(j)[1]]["size"] > 1]
    swaps = []
    if looked:
        terms = {(lane, j): value(lane, j) for lane in range(w) for j in looked}
        within = lambda lane, j: z.ULT(value(lane, turn.place(j)[2]), bv(tables[turn.place(j)[1]]["size"]))  # noqa: E731
        questions, bytes_of = {}, {}  # number of a part -> the part, {byte: symbol}
        for k, alike in equal_parts(list(terms.values()), [within(*x) for x in terms], [*written.values(), rax]):
            (lane, j), term = list(terms.items())[k]
            index, size, here = value(lane, turn.place(j)[2]), tables[turn.place(j)[1]]["size"], z.BitVec("index", 64)
            for x, b in alike:
                if x.eq(term):
                    continue
                asked = renamed(z.Implies(conj(index == here, z.ULT(index, bv(size))), sliced(8 * b + 7, 8 * b, x) == term))
                if asked.get_id() not in questions:
                    questions[asked.get_id()] = asked, seems(renamed(z.Implies(z.ULT(index, bv(size)), sliced(8 * b + 7, 8 * b, x) == term)))
                    for row in range(0, size, 16) if questions[asked.get_id()][1] else ():
                        proof.claim(f"lookup {lane} {j} {b} row {row // 16}", st, z.Implies(conj(z.UGE(here, bv(row)), z.ULT(here, bv(row + 16))), asked))
                if questions[asked.get_id()][1]:
                    mine, there = cut.setdefault((lane, j), z.BitVec(f"lookup{j}_{lane}", 8)), bytes_of.setdefault(x.get_id(), (x, {}))[1]
                    if b in there and not there[b].eq(mine):  # two lookups of the loop are one in the block
                        for names in (cut, *(known for _, known in bytes_of.values())):
                            names.update({k: there[b] for k, v in names.items() if v.eq(mine)})
                    there.setdefault(b, mine)
        swaps = [(x, from_bytes([known.get(b, extract(8 * b + 7, 8 * b, x)) for b in range(x.size() // 8)])) for x, known in bytes_of.values()]
        memos[:] = [{} for _ in range(w)]
    swapped = lambda x: z.substitute(x, *swaps) if swaps else x  # noqa: E731
    # `Check` proves that every index is inside of its table, also on a way that a turn does not take.
    inside = lambda lane: [z.ULT(value(lane, turn.place(j)[2]), bv(tables[turn.place(j)[1]]["size"])) for j in lookups]  # noqa: E731
    given = []
    if turn.d["stop"]:
        gone = extract(31, 0, swapped(rax)) != bv(0, 32)
        for lane in range(w):
            for i, leaves in enumerate(stop(lane)):
                lookups = [j for j in turn.below([turn.d["stop"][i]["node"]]) if j in looked]
                proof.claim(f"stop {lane} {i}", st, z.Implies(conj(leaves, *inside(lane)), gone))
        given = [z.Not(gone)]
    for out in turn.d["outs"]:
        s = streams[out["stream"]]
        for off, node in out["elements"]:
            n, below = turn.nodes[node]["w"] // 8, turn.below([node])
            lookups = [j for j in below if turn.nodes[j]["op"] == "load" and turn.place(j)[0] == "table"]
            counts = turn.counts(below)
            for lane in range(w):
                at = off + lane * s["stride"]
                # A shift by too much has no value in the source, and `Check` proves that there is none that only one of two ways does.
                sane = inside(lane) + [z.ULT(value(lane, turn.nodes[j]["a"][1]), bv(turn.nodes[j]["w"], turn.nodes[j]["w"])) for j in counts]
                number = Z3.loose and turn.nodes[node]["op"] in turns.ARITHMETIC and turn.nodes[node]["w"] in (32, 64)
                # Any NaN will do for a NaN here, also that of y for a stored y * 1.0. Not if the source says that y is copied: then its bits count.
                same = (lambda x, y: same_number(Z3.bare(x), y)) if number else lambda x, y: x == y
                proof.claim(f"stream {out['stream']} byte {at}", st, z.Implies(conj(*given, *sane), same(swapped(written[out["stream"], at]), value(lane, node))))
                require(all((f"stream{out['stream']}", at + k) in env.written for k in range(n)), "a byte that a turn writes is left out")
    return proof.queries()


def conclude_block(text, spec, code, about, queries):
    """The answer of the solvers to `queries(turn, spec, code)`. With the lemmas about floating point if nobody looks at the bits of a NaN, and bit for
    bit if that is not so or not enough."""
    turn = turns.Turn(text)
    real, used, broke = any(n["op"] in turns.ARITHMETIC for n in turn.nodes), set(), None
    for loose in (True, "value", False) if real and not turns.turn_observes_nan_payload(turn) else (False,):
        if loose == "value" and not {fp_lemmas.COMMUTES[x] for x in turns.COMMUTE} & used:
            continue  # nothing was put in order, so it is the same question again
        used = set()

        def asked():
            with Z3.being(loose):
                out = queries(turn, spec, code)
                used.update(Z3.lemmas)
                return out
        r = cuts.conclude(spec["name"], asked, about, budget_ms=BUDGET_MS)
        if real:
            r.details["fp"] = {"nan": "any NaN for a NaN" if loose else "bit for bit", "lemmas": sorted(used)}
        if r.verified:
            return r
        broke = broke or not lasting(r.details) and r.details.get("error")
    if broke:  # one of the other ways might have proved it, so this is not the last word
        r.details["error"] = broke
    return r


def block(text, spec, code):
    about = {"code": hashlib.sha256(code).hexdigest(), "lanes": spec["lanes"]}
    return remembered(f"block {spec['name']}", [text, spec, about["code"]], lambda: conclude_block(text, spec, code, about, _block_queries))


# -- the conditions in front ----------------------------------------------------------------------------------------------

_LINE = re.compile(r"\s*(%[\w.]+) = (.*?)(?:, !.*)?$")
_FLAGS = r"(?:(?:nuw|nsw|disjoint|exact|nneg|samesign|inbounds|nusw|tail) )*"


def read_ir(body, load):
    """What a function without branches returns: (its value, {quotient: x, D, product}, {minimum: the two}). Flags only ever promise
    more, and nothing here is computed with them: a result that would be poison gets a value, which is what `freeze` in the program
    does to what comes from outside. Quotients and unsigned minima are symbols of their own; `Count` says what is known of them."""
    env, quotients, minima = {}, {}, {}

    def quotient(x, d):
        require(z.is_bv_value(d) and d.as_long(), "a division by something that is not a constant")
        q = z.BitVec(f"quotient{len(quotients)}", x.size())
        quotients[q] = x, d.as_long(), z.BitVec(f"product{len(quotients)}", x.size())
        return q

    def umin(a, b):
        m = z.BitVec(f"minimum{len(minima)}", a.size())
        minima[m] = a, b
        return m

    def get(w, x):
        x = x.strip()
        return env[x] if x[0] == "%" else bv({"true": 1, "false": 0}.get(x) if x in ("true", "false") else int(x), w)
    two = {"add": lambda a, b: a + b, "sub": lambda a, b: a - b, "mul": lambda a, b: a * b, "udiv": quotient, "and": lambda a, b: a & b, "or": lambda a, b: a | b, "xor": lambda a, b: a ^ b,
           "shl": lambda a, b: a << b, "lshr": z.LShR, "ashr": lambda a, b: a >> b}
    less = {"eq": lambda a, b: a == b, "ne": lambda a, b: a != b, "ult": z.ULT, "ule": z.ULE, "ugt": z.UGT, "uge": z.UGE, "slt": lambda a, b: a < b, "sle": lambda a, b: a <= b,
            "sgt": lambda a, b: a > b, "sge": lambda a, b: a >= b}
    def times(a, b):  # by a small number, not by 2 ** 64 minus it
        v = turns.signed(b.as_long(), b.size()) if z.is_bv_value(b) else 0
        return -(a * bv(-v, b.size())) if v < 0 else a * b
    two["mul"] = times
    # `x << 3` and `x * 8` are the same number. With one form on each side of a question nothing cancels out, and the solvers do not finish: the formulas of a turn have the second.
    two["shl"] = lambda a, b: times(a, bv(1 << b.as_long(), b.size())) if z.is_bv_value(b) and b.as_long() < b.size() else a << b
    order = {"umax": z.UGT, "smin": lambda a, b: a < b, "smax": lambda a, b: a > b}
    for line in body.splitlines():
        if not line.strip() or line.strip().endswith(":"):
            continue
        if m := re.match(r"\s*ret i64 (\S+)$", line):
            return get(64, m[1]), quotients, minima
        m = _LINE.match(line)
        require(m is not None, f"a line of IR: {line}")
        name, rhs = m.groups()
        if m := re.fullmatch(rf"getelementptr {_FLAGS}i8, ptr %0, i64 (\d+)", rhs):
            env[name] = int(m[1])
        elif m := re.fullmatch(r"load i64, ptr (%[\w.]+), align 1", rhs):
            env[name] = load(0 if m[1] == "%0" else env[m[1]])
        elif (m := re.fullmatch(rf"(\w+) {_FLAGS}i(\d+) ([^,]+), ([^,]+)", rhs)) and m[1] in two:
            w = int(m[2])
            env[name] = two[m[1]](get(w, m[3]), get(w, m[4]))
        elif m := re.fullmatch(rf"icmp {_FLAGS}(\w+) i(\d+) ([^,]+), ([^,]+)", rhs):
            w = int(m[2])
            env[name] = Z3.bit(less[m[1]](get(w, m[3]), get(w, m[4])))
        elif m := re.fullmatch(rf"(trunc|zext|sext) {_FLAGS}i(\d+) (\S+) to i(\d+)", rhs):
            x, w = get(int(m[2]), m[3]), int(m[4])
            env[name] = extract(w - 1, 0, x) if m[1] == "trunc" else getattr(Z3, m[1])(x, w)
        elif m := re.fullmatch(r"select i1 ([^,]+), i(\d+) ([^,]+), i\d+ ([^,]+)", rhs):
            env[name] = z.If(get(1, m[1]) == ONE, get(int(m[2]), m[3]), get(int(m[2]), m[4]))
        elif m := re.fullmatch(rf"{_FLAGS}call {_FLAGS}i(\d+) @llvm\.(umin|umax|smin|smax|usub\.sat)\.i\d+\(i\d+ ([^,]+), i\d+ ([^)]+)\)", rhs):
            a, b = get(int(m[1]), m[3]), get(int(m[1]), m[4])
            env[name] = umin(a, b) if m[2] == "umin" else z.If(z.UGE(a, b), a - b, bv(0, a.size())) if m[2] == "usub.sat" else z.If(order[m[2]](a, b), a, b)
        elif m := re.fullmatch(r"freeze i(\d+) (\S+)", rhs):
            env[name] = get(int(m[1]), m[2])
        else:
            raise solver.Reject(f"an instruction of IR: {rhs}")
    raise solver.Reject("no return")


def functions(path):
    """function name -> body, of a module of blocks"""
    return dict(re.findall(r"^define [^@\n]*@(pare_enter_\w+)\([^\n]*\{\n(.*?)^\}", Path(path).read_text(), re.M | re.S))


class Outside:
    """The formulas of a turn over one symbol per value from outside, for any turn."""

    def __init__(self, turn, numbers):
        self.turn, self.atoms = turn, {n: z.BitVec(f"node{n}", turn.nodes[n]["w"]) for n in numbers}
        self.memos = {}

    def at(self, node, time):
        """Node at a turn, or as it is before the loop if `time` is None."""
        def leaf(j, n):
            if j in self.atoms:
                return self.atoms[j]
            require(n["op"] not in ("sym", "init", "load", "start") and (n["op"] != "turn" or time is not None), f"node {j} is not known in front of the loop")
            return extract(n["w"] - 1, 0, time) if n["op"] == "turn" else None
        return self.turn.value(Z3, node, leaf, self.memos.setdefault(None if time is None else time.get_id(), {}))


def fact(turn, on, get, g, time):
    """A guard at a turn, as one bit. `get(node, time)`; a count that is widened later must not wrap before."""
    if g["kind"] == "fact":
        x = get(g["node"], time)
        return x if g["is"] else on.inv(x)
    # X = Base + D * t in fewer than 64 bits is the same number in 64 bits, and then it is in every width between.
    w, (c, parts) = turn.nodes[g["node"]]["w"], turn.lin(g["node"])
    moving = [(k, f) for k, f in parts.items() if turn.nodes[k]["op"] == "turn"]
    require(len(moving) == 1 and not any(turn.moving[k] for k in parts if k != moving[0][0]), "a count of another kind")
    base = on.const(w, c)
    for k, f in parts.items():
        if k != moving[0][0]:
            base = on.add(base, on.mul(get(k, None), on.const(w, f)))
    wide = on.sext if g["kind"] == "signed" else on.zext
    step = turns.signed(moving[0][1], w)
    far = on.mul(on.zext(time, 128), on.const(128, abs(step)))
    return on.eq(wide(get(g["node"], time), 128), on.add(wide(base, 128), far) if step > 0 else on.sub(wide(base, 128), far))


_VARIABLES = {}


def variables(x):
    """The names of the symbols in a formula."""
    if x.get_id() not in _VARIABLES:
        if len(_VARIABLES) > 65536:
            _VARIABLES.clear()
        seen, out, todo = set(), set(), [x]
        while todo:
            y = todo.pop()
            if y.get_id() not in seen:
                seen.add(y.get_id())
                if z.is_const(y) and y.decl().kind() == z.Z3_OP_UNINTERPRETED:
                    out.add(str(y))
                todo += y.children()
        _VARIABLES[x.get_id()] = x, out  # the formula itself keeps the number from being used again
    return _VARIABLES[x.get_id()][1]


def product_queries(d, w):
    """What `Count.about` says about products, for all t <= q in w bits with q D below 2^w: t D <= q D, and t D <= q D - D with q D >= D if t < q; and x D is the same
    number in 128 bits as in w for all x that are no larger than such a q.

    A solver that has to compare t D with q D multiplies two unknown numbers bit by bit, and for D = 2359 neither of the two came to an end. So r = q - t is a number of
    its own. `split`: q is t + r in 128 bits too, all three are small enough, and r is not 0 if t < q. `fits`: the third claim, which is then true of t, r and q.
    `share`: (t + r) D is t D + r D. So q D = t D + r D without a wrap. `least`: r D is at least D if r is not 0. The last two are about any numbers P, S and Q with
    Q = P + S, for t D, r D and q D: `monotone` and `strict` are the first two claims, and nobody multiplies there."""
    q, t, x, P, S, Q = z.BitVecs("q t x P S Q", w)
    r, top, factor = q - t, bv(((1 << w) - 1) // d, w), bv(d, w)
    wide = lambda y: z.ZeroExt(128 - w, y)  # noqa: E731
    yield f"split {d} {w}", conj(z.ULE(q, top), z.ULE(t, q), z.Not(conj(wide(q) == wide(t) + wide(r), z.ULE(t, top), z.ULE(r, top), z.Implies(z.ULT(t, q), z.UGE(r, bv(1, w))))))
    yield f"fits {d} {w}", conj(z.ULE(x, top), wide(x) * bv(d, 128) != wide(x * factor))
    a, b = z.BitVecs("a b", 128)
    yield f"share {d} {w}", (a + b) * bv(d, 128) != a * bv(d, 128) + b * bv(d, 128)
    yield f"least {d} {w}", conj(z.UGE(x, bv(1, w)), z.ULE(x, top), z.ULT(x * factor, factor))
    yield f"monotone {d} {w}", conj(wide(Q) == wide(P) + wide(S), z.UGT(P, Q))
    yield f"strict {d} {w}", conj(wide(Q) == wide(P) + wide(S), z.UGE(S, factor), z.Not(conj(z.ULE(P, Q - factor), z.UGE(Q, factor))))


class Count:
    """How often the fast loop may turn, taken apart: the count is at most each of the numbers that it is the minimum of. With `ahead` it is so many less
    than that minimum, and what is asked about the turns is asked about those that are left alone as well, or about the first `need` of them.

    A question about D * t with t below a count that comes from x / D is asked without any multiplication: P stands for D * t, Q for
    D * q. What is said about P and Q is true by `lemmas`, which are asked too."""

    def __init__(self, value, quotients, minima, t, ahead=0, need=None):
        self.t, self.quotients, self.lemmas = t, quotients, {}
        self.count, self.least = z.BitVec("turns", 64), []
        self.all = self.count + bv(ahead) if ahead else self.count
        self.asked = self.all if need is None else self.count + bv(need)
        self.sure = [z.UGE(self.count, bv(1))]
        shorter = lambda x: ahead and self.less(x) == ahead  # noqa: E731
        while not shorter(value) and self.gate(value):  # it is not 0, so it is this
            value = value.arg(1)
        self.value = value
        self.sure.append(self.count == value)
        if ahead:
            require(shorter(value) and self.gate(value), "the last turns are not left alone")
            value = value.arg(1).arg(0)
        todo = [value]
        while todo:  # value >= self.all >= 1
            x = todo.pop()
            if self.gate(x):
                todo.append(x.arg(1))
            elif any(x is m or x.eq(m) for m in minima):
                todo += next(v for m, v in minima.items() if x.eq(m))
            else:
                self.least.append(z.ULE(self.all, x))
        self.given = self.sure + self.least
        flat = []
        for c in self.given:
            flat += self.pieces(c)
        self.given = flat

    @staticmethod
    def less(x):
        """n if x is `if all >= n then all - n else 0`, else 0"""
        if z.is_app_of(x, z.Z3_OP_ITE) and z.is_app_of(x.arg(1), z.Z3_OP_BSUB) and z.is_bv_value(x.arg(1).arg(1)) and z.is_bv_value(x.arg(2)) and x.arg(2).as_long() == 0:
            return x.arg(1).arg(1).as_long()
        return 0

    @staticmethod
    def left_alone(value):
        """How many turns this number leaves to the loop, whatever else has to hold"""
        while z.is_app_of(value, z.Z3_OP_ITE) and not Count.less(value):
            value = value.arg(1)
        return Count.less(value)

    def gate(self, x):
        """`if c then .. else 0`: c is true then"""
        if z.is_app_of(x, z.Z3_OP_ITE) and z.is_bv_value(x.arg(2)) and x.arg(2).as_long() == 0:
            self.sure.append(x.arg(0))
            return True
        return False

    @staticmethod
    def pieces(c):
        """A condition as a list: `(if a then 1 else 0) & .. == 1`. The 1 may stand on either side: z3 writes `1 == x` for `x == 1`, since Python asks the number first."""
        if z.is_and(c):
            return [p for x in c.children() for p in Count.pieces(x)]
        if z.is_eq(c) and c.arg(0).sort() == z.BitVecSort(1):
            one, x = c.children() if z.is_bv_value(c.arg(0)) else c.children()[::-1]
            if z.is_bv_value(one) and one.as_long() == 1:
                if z.is_bv_value(x) and x.as_long() == 1:
                    return []
                if z.is_app_of(x, z.Z3_OP_BAND):
                    return [p for y in x.children() for p in Count.pieces(y == ONE)]
                if z.is_app_of(x, z.Z3_OP_ITE) and z.is_bv_value(x.arg(1)) and x.arg(1).as_long() == 1 and z.is_bv_value(x.arg(2)) and x.arg(2).as_long() == 0:
                    return Count.pieces(x.arg(0))
        return [c]

    def about(self, goal, only=None):
        """The query: is there a turn below the count, or one of those `ahead` of it, for which `goal` is false? With `only`, the count is at most this one bound."""
        t, out, swaps = self.t, [z.ULT(self.t, self.asked)], []
        given = self.given if only is None else [c for c in self.given if c not in self.least or c is only]
        names = set().union(*(variables(c) for c in given if only is None or c is only), set())
        for q, (x, d, product) in self.quotients.items():
            if str(q) not in names:
                continue
            w = q.size()
            low, wide = extract(w - 1, 0, t), z.ZeroExt(64 - w, q) if w < 64 else q
            step, far = z.BitVec(f"step{d}_{w}", w), z.BitVec(f"far{d}_{w}", 128)
            swaps += [(low * bv(d, w), step), (z.ZeroExt(64, t) * bv(d, 128), far)]
            out += [z.ULE(product, x), z.ULT(x - product, bv(d, w)), z.Implies(z.ULE(t, wide), conj(z.ULE(step, product), far == z.ZeroExt(128 - w, step))),
                    z.Implies(z.ULT(t, wide), conj(z.ULE(step, product - bv(d, w)), z.UGE(product, bv(d, w))))]
            self.lemmas[d, w] = True
        return conj(*given, *out, z.Not(z.substitute(goal, *swaps) if swaps else goal))

    def proofs(self):
        """q = x / D and Q = q * D: Q <= x < Q + D is what a quotient is. The rest is about t <= q."""
        for d, w in self.lemmas:
            yield from product_queries(d, w)


def solved(turn, known, k, x, y):
    """x == y with y = the root of an area + something: (the symbol of a pointer that the root of this area has once, what it is then), or None if there is no such
    symbol or more than one place where it stands. With the pointer gone a question is about distances only. Nobody has to believe this: `entrance_queries` asks both
    solvers whether it is so."""
    root = (turn.streams + turn.tables + turn.blocks + turn.d["scratch"])[k]["root"]
    for n, f in turn.lin(root)[1].items():
        s = known.atoms.get(n)
        if s is not None and f == 1 and s.size() == 64:
            here = x - z.substitute(y, (s, bv(0)))
            if str(s) not in variables(here):
                return s, here
    return None


def inside_queries(streams, limit):
    """The first and the last turn bound what a stream touches: byte lo <= o < hi of turn t < count <= limit is not in front of the first of these two turns nor behind the
    last, and the way from one to the other is at most `limit` steps long.

    With both products in one question the solvers run out of time for steps like 6, -24 and 2000. So now = far t and rest = far (count - 1 - t) are symbols there, and what is
    said about them is asked on its own. `turns`: t, count - 1 - t and count - 1 are below the limit. `share`: far (count - 1) is now + rest. `no wrap`: far x is below
    2^63 and at most `limit` steps for each such x. `sign`: for a loop that goes backwards the turn has moved by -now."""
    t, count, x, o, now, rest = z.BitVecs("t count x o now rest", 64)
    yield "inside: turns", conj(z.UGE(count, bv(1)), z.ULE(count, bv(limit)), z.ULT(t, count), z.Not(conj(z.ULT(t, bv(limit)), z.ULT(count - bv(1), bv(limit)), z.ULT(count - bv(1) - t, bv(limit)))))
    for k, a in enumerate(streams):
        step, far, last = a["stride"], abs(a["stride"]), now + rest
        yield f"inside {k}: share", (count - bv(1)) * bv(far) != t * bv(far) + (count - bv(1) - t) * bv(far)
        yield f"inside {k}: no wrap", conj(z.ULT(x, bv(limit)), z.Not(conj(z.ULT(x * bv(far), bv(1 << 63)), z.ULE(x * bv(far), bv(limit * far)))))
        if step < 0:
            yield f"inside {k}: sign", t * bv(step) != -(t * bv(far))
        moved, up, down = (now, last, bv(0)) if step > 0 else (-now, bv(0), last)
        yield f"inside {k}", conj(z.ULT(now, bv(1 << 63)), z.ULT(rest, bv(1 << 63)), z.ULE(last, bv(limit * far)), o >= bv(a["lo"]), o < bv(a["hi"]),
                                  z.Not(conj(o + moved >= bv(a["lo"]) - down, o + moved < bv(a["hi"]) + up)))


def entrance_queries(turn, spec, body, lanes, left=None):
    """`left`: so many turns the code leaves to the loop, for a walker that reads it off the code. `lookahead` says how many it has to be, and that is asked. Without it
    the code has to have the form that belongs to `lookahead`."""
    known, t = Outside(turn, spec["numbers"]), z.BitVec("t", 64)

    def number(at):
        x = known.atoms[spec["numbers"][at // 8]]
        return z.ZeroExt(64 - x.size(), x) if x.size() < 64 else x
    # A turn may look at bytes that only a turn up to `ahead` later reads for certain: `planner.readable`. So all conditions are asked for those turns too.
    ahead = turn.d.get("lookahead", 0)
    require(0 <= ahead < 4 + (left is not None) and not (ahead and turn.d["stop"]), "turns that look ahead too far, or where data can end the loop")
    bound = Count(*read_ir(body, number), t, ahead) if left is None else Count(*read_ir(body, number), t, left, ahead)
    count, given = bound.count, bound.given
    require(len(bound.least) == 1 + len(turn.d["count"]), "one bound for each counting condition, and one for all")
    yield "at most", conj(*given, z.UGT(count, bv(MOST)))
    # `turnsUntil` was asked for the conditions one after the other. Taking the wrong one of its answers could only lose a proof.
    for i, (g, only) in enumerate(zip(turn.d["count"], bound.least[::-1][1:] if len(bound.least) > 1 else [])):
        yield f"count {i}", bound.about(fact(turn, Z3, known.at, g, t) == ONE, only)
    yield from bound.proofs()
    for i, g in enumerate(turn.d["once"]):
        yield f"once {i}", conj(*given, fact(turn, Z3, known.at, g, None) == bv(0, 1))
    for i, n in enumerate(turn.d["late"]):
        yield f"late {i}", conj(*given, known.at(n, None) == bv(0, 1))
    areas = turn.streams + turn.tables + turn.blocks + turn.d["scratch"]

    far = lambda k: abs(areas[k]["stride"])  # noqa: E731

    def extent_of(k):
        """(the address of the first byte that any of the turns touches in area k, how many bytes there are from it to the last one). `inside k` says where they lie as seen from
        the root, first <= x < end, and `offsets` that x - first is then below end - first."""
        a, root = areas[k], known.at(areas[k]["root"], None)
        lo, hi = (0, max(a["size"], 16)) if "size" in a else (a["lo"], a["hi"])
        if k >= len(turn.streams):
            return root + bv(lo), bv(hi - lo)
        reach = z.BitVec(f"reach{far(k)}", 64)
        return root + (bv(lo) if a["stride"] > 0 else bv(lo) - reach), bv(hi - lo) + reach
    yield from inside_queries(turn.streams, MOST)
    first, x, end = z.BitVecs("first x end", 64)
    yield "offsets", conj(first <= x, x < end, z.Not(z.ULT(x - first, end - first)))
    # [a, a + m) and [b, b + n) have no byte in common if b - a >= m and a - b >= n, in 64 bits that wrap. If either of the two is wrong they have one, unless m or n is 0: so nothing
    # is lost by asking `apart` for the two distances and not for bytes, and that is what the code in front of the loop asks as well.
    a, b, m, n, o, p = z.BitVecs("a b m n o p", 64)
    yield "intervals", conj(z.UGE(b - a, m), z.UGE(a - b, n), z.ULT(o, m), z.ULT(p, n), a + o == b + p)
    reaches = sorted({far(k) for k in range(len(turn.streams))})
    swaps = [((bound.value - bv(1)) * bv(d), z.BitVec(f"reach{d}", 64)) for d in reaches]
    limits = [z.ULE(new, bv(MOST * d)) for d, (_, new) in zip(reaches, swaps)]
    target = source = None
    if not lanes:
        target = turn.d["outs"][0]["stream"]
        source = turn.place(turn.d["outs"][0]["elements"][0][1])[1]
    for a, b, ask in turn.d["apart"]:
        if not ask or {a, b} == {target, source}:
            continue  # LLVM's alias analysis answers for these; the copy kernel has a condition of its own
        (x, m), (y, n) = extent_of(a), extent_of(b)
        # Only the conditions about both areas: with fewer, what is proved is more.
        names = variables(known.at(areas[a]["root"], None)) | variables(known.at(areas[b]["root"], None))
        near, gap = [z.substitute(g, *swaps) for g in given if names <= variables(g)], z.BitVec("gap", 64)
        for one, l, r in ((b, x + gap, y), (a, y - gap, x)):
            if (pointer := solved(turn, known, one, l, r)) is not None:
                # The distance is a symbol, and one of the pointers is what follows from it. So it may stand in its place, and the first question is whether that is true. What is
                # left are two conditions about `gap` in which all else cancels out: 38 s and no answer became 6 ms for pixels of three bytes, and for loops that read backwards.
                yield f"pointer {a} {b}", conj(gap == y - x, pointer[0] != pointer[1])
                yield f"apart {a} {b}", z.substitute(conj(*near, *limits, z.Not(conj(z.UGE(gap, m), z.UGE(-gap, n)))), pointer)
                break
        else:
            yield f"apart {a} {b}", conj(*near, *limits, z.Not(conj(z.UGE(y - x, m), z.UGE(x - y, n))))
    if not lanes:
        to, off = (known.at(turn.streams[k]["root"], None) + bv(turn.streams[k]["lo"]) for k in (target, source))
        step = turn.streams[target]["stride"]
        yield "distance", conj(*given, z.Not(conj(z.UGE(to - off, bv(step)), z.ULE(count, bv(MOST)), z.ULE(to - off, ~(count * bv(step))))))


def entrance(text, spec, body, lanes):
    return remembered(f"entrance {spec['name']}", [text, spec, body], lambda: solver.conclude(spec["name"], lambda: list(entrance_queries(turns.Turn(text), spec, body, lanes)), {}, budget_ms=BUDGET_MS))


# -- turns together, and pages ------------------------------------------------------------------------------------------

def order_queries(turn):
    """Turn s < t. All numbers are offsets in one stream, below 2^63, so nothing wraps."""
    s, t, o, p = z.BitVecs("s t o p", 80)
    wide = lambda x: bv(x, 80)  # noqa: E731
    given = [z.ULT(s, t), z.ULT(t, wide(MOST))]
    within = lambda x, lo, hi: conj(x >= wide(lo), x < wide(hi))  # noqa: E731
    final = turn.below([x["now"] for x in turn.slots + turn.d["kept"]])
    for out in turn.d["outs"]:
        k = out["stream"]
        step, lo = turn.streams[k]["stride"], out["elements"][0][0]
        hi = max(off + turn.nodes[n]["w"] // 8 for off, n in out["elements"])
        covered = sorted((off, off + turn.nodes[n]["w"] // 8) for off, n in out["elements"])
        require(hi - lo == abs(step) and all(a[1] == b[0] for a, b in zip(covered, covered[1:])), "elements with gaps or twice")
        yield f"own bytes {k}", conj(*given, within(o, lo, hi), within(p, lo, hi), wide(step) * s + o == wide(step) * t + p)
        for j, n in enumerate(turn.nodes):
            if n["op"] == "load" and turn.place(j)[:2] == ("stream", k):  # what only the first turn asks for comes before any store
                require(j not in final, "what the loop carries on was read from what it writes")
                a = turn.place(j)[2]
                yield f"load {j}", conj(*given, within(o, lo, hi), within(p, a, a + n["w"] // 8), wide(step) * s + o == wide(step) * t + p)


def order(text):
    return remembered("order", text, lambda: solver.conclude("order", lambda: list(order_queries(turns.Turn(text)))))


def page_queries(turn, spec):
    """The arithmetic of `Page` in the plugin. The first turn of a block is K; the block may start `By` turns earlier. The turns that are
    then done for a second time must do the same again: nothing that a turn reads may be in a stream that the loop writes."""
    k, first, w = turn.d["paged"][0], turn.d["paged"][1], spec["lanes"]
    step, low, high = turn.streams[k]["stride"], spec["low"], spec["high"]
    start, x = z.BitVecs("start x", 64)  # the address of byte 0 of the stream in turn K; any byte that the block reads
    page = lambda a: z.LShR(a, bv(12))  # noqa: E731
    sure, far = start + bv(first), start + bv(high - 1)
    here = conj(z.UGE(x, start + bv(low)), z.ULT(x, start + bv(high)), z.ULT(start, bv(1 << 62)), z.UGT(start, bv(1 << 16)))
    # Without going back: from `sure`, which turn K reads, to the last byte it is one page. In front of `sure` the block begins with `low`. That one is
    # a byte of a load, and as it is not behind `sure`, turn K reads it for certain too: `planner.readable`. A block that goes back begins with the byte
    # `low` of an earlier turn. Whatever lies in between must be in a page with one of the two.
    require(0 <= turn.streams[k]["lo"] <= low <= first < high <= 4096 and high - low <= 2048 and 0 < step <= 2048, "a block of this size and place")
    require(low in {turn.place(j)[2] for j, n in enumerate(turn.nodes) if n["op"] == "load" and turn.place(j)[:2] == ("stream", k)}, "a block that begins where no turn reads")
    written = {out["stream"] for out in turn.d["outs"]}
    for j, n in enumerate(turn.nodes):
        if n["op"] == "load":
            place = turn.place(j)
            require(place[0] != "stream" or place[1] not in written, "a block that goes back would read what it wrote")
    yield "same page", conj(here, z.LShR(sure ^ far, bv(12)) == bv(0), z.UGE(x, sure), page(x) != page(sure))
    yield "in front", conj(here, z.ULT(x, sure), page(x) != page(start + bv(low)), page(x) != page(sure))
    by = z.UDiv(far & bv(4095), bv(step)) + bv(1)
    moved = start - by * bv(step)
    back = conj(z.UGE(x, moved + bv(low)), z.ULT(x, moved + bv(high)), z.ULT(start, bv(1 << 62)), z.UGT(start, bv(1 << 16)), z.ULT(by, bv(w)), z.LShR(sure ^ (far - by * bv(step)), bv(12)) == bv(0))
    yield "one page back", conj(back, z.UGE(x, sure), page(x) != page(sure))
    yield "in front, one page back", conj(back, z.ULT(x, sure), page(x) != page(moved + bv(low)), page(x) != page(sure))


def page(text, spec):
    t = turns.Turn(text)
    return remembered(f"page {spec['lanes']}", [text, spec], lambda: solver.conclude("page", lambda: list(page_queries(t, spec))))


# -- the copy kernel ----------------------------------------------------------------------------------------------------

def _copy_kernel():
    """(the kernel, its machine code, the files that prove it). `kCopy` in the plugin has to be this very kernel."""
    from pare_x86_core import lz77_copy, lz77_proof
    kernel = lz77_copy.synth_lz77_copy_avx2()
    code, _ = elf.assemble("copy", kernels.copy_text())
    require(code == kernel.code_bytes, "kCopy is not the kernel that synth_lz77_copy_avx2 makes")
    return kernel, code, (Path(lz77_proof.__file__), Path(lz77_copy.__file__))


def copy_part(what):
    """`kCopy` is the kernel of `pare_x86_core/lz77_copy.py`, and that one is proved by induction for all lengths: for each distance below 32 by
    itself, and for all others together ("far"). "cases": there are no other distances."""
    from pare_x86_core import lz77_proof
    kernel, code, files = _copy_kernel()
    task = ("cases", kernel, None, ()) if what == "cases" else ("inductive", kernel, None if what == "far" else what, ())
    return remembered(f"copy {what}", hashlib.sha256(code).hexdigest(), lambda: solver.conclude(f"copy {what}", lambda: lz77_proof.build_queries([task], 1), {}, budget_ms=120000), files)


COPY = (*range(1, 16), "far", *range(16, 32), 0, "cases")  # the longest first, so that no process is left with one of them in the end


def copy_known():
    """{part: its row} for all parts that need no solver any more."""
    _, code, files = _copy_kernel()
    subject = hashlib.sha256(code).hexdigest()
    return {x: row for x in COPY if (row := known(f"copy {x}", subject, files)) is not None}


def _copy_worker(what):
    machine.quiet()
    return copy_part(what)


def copy():
    """The copy kernel for every length and every distance: 34 proofs that do not depend on each other, `workers()` at a time. In a single process
    the first time takes the better part of an hour. Every part is kept as soon as it is proved."""
    done = copy_known()
    todo = [x for x in COPY if x not in done]
    n = min(workers(), len(todo))
    if n > 1:
        with concurrent.futures.ProcessPoolExecutor(n, mp_context=multiprocessing.get_context("forkserver")) as pool:
            done.update(zip(todo, pool.map(_copy_worker, todo)))
    else:
        done.update((x, copy_part(x)) for x in todo)
    rows = [done[x] for x in COPY]
    return {"name": "copy", "proved": all(r["proved"] for r in rows), "queries": sum(r["queries"] for r in rows), "seconds": round(sum(r["seconds"] for r in rows), 1),
            "why": "; ".join(f"{r['name']}: {r['why']}" for r in rows if not r["proved"])}


def element_queries():
    """A loop that copies elements of E bytes and a loop that copies single bytes do the same when the distance is at least E: turn t
    reads [E t, E t + E) - dist before it writes; none of these bytes is written by the turn itself."""
    a, b, d, t = z.BitVecs("a b d t", 80)
    for e in (1, 2, 4, 8):
        yield f"element {e}", conj(z.UGE(d, bv(e, 80)), z.ULT(a, bv(e, 80)), z.ULT(b, bv(e, 80)), z.ULT(t, bv(1 << 60, 80)), z.ULT(d, bv(1 << 64, 80)), bv(e, 80) * t + a - d == bv(e, 80) * t + b)


def elements():
    return remembered("elements", "", lambda: solver.conclude("elements", lambda: list(element_queries())))

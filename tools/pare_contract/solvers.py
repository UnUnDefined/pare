"""Bitwuzla and Z3, asked about terms.

`Session` is the way every proof takes. It builds each term of a Builder once in each solver and keeps it, so a
question that shares most of its terms with the last one costs next to nothing to pose.

Z3, and Bitwuzla for all that may take long, get a new solver object for every question. The many short ones go to a Bitwuzla object
that is kept as long as its Session (`Kept`). Its facts are assumptions that end with the question, so its answers mean the same. Whether
it finds one within the limit depends on what it was asked before, and that is the same every time: a Session is about one region and
never shared with another. No proof rests on it alone, since Z3 has to refute the same facts, or fewer of them.

`smtlib` writes the same question as text, for people, for audits, and for the tests that compare the two ways.

Limits are given in milliseconds and counted in steps. Bitwuzla asks now and then whether it should stop, always at the same places of
the same search, and it says how many clauses it made. Z3 counts what it does (`rlimit`). So an answer is there or not whatever else the
machine is doing, and it is the same one tomorrow. What a step and a clause cost was measured on 2400 questions about regions of Train and
Val-1 (`Price`, `UNITS`). Seconds of the real clock only end what hangs, at PATIENCE times the limit: `CLOCK.overdue` counts how often
that happened, and 0 means that nothing depended on time. The limit of a question is for both solvers together.

`CLOCK` adds the steps up. Whoever wants to stop after a while reads it instead of `time`, and gets the same answer every time.

Before a question goes to the solvers, evis_cache/smt_cache.py is asked whether both of them have answered the same text before, in any worktree. Only answers
on which they agree are kept there, never `unknown`. What the question cost at that time is put on `CLOCK` again, and an answer that took a longer
limit than there is now does not count, so budgets last as long as without it. One thing does differ: a solver that is kept (`Kept`) has not seen the
questions that were answered here, so a later one that is close to its limit can come out another way, as `unknown` or not. To compare two runs step by step,
turn it off with EVIS_NO_PROOF_CACHE=1. It is also off with verify.STRICT_SMT and in a process where somebody has put another function in the place of one
of those here (`_untouched`).
"""
import atexit
import contextlib
import ctypes
import functools
import json
import os
from pathlib import Path
import re
import resource
import select
import shutil
import signal
import subprocess
import sys
import threading
import time

import bitwuzla
import z3
from z3 import z3core as z

from . import ackermann
from .solver_pool import Disagreement, DualRunner, KeptZ3, side_by_side
from .terms import closure, mask, table_value

try:
    from evis_cache import config as shared_config, smt_cache
except ImportError:  # there is only this package
    shared_config = smt_cache = None

TIMEOUT_MS = 60000
CORE_MS = 500  # for the SMT core of Z3, and for Bitwuzla to say which facts were needed
EASY_MS = 30  # for Z3 on all facts, before it is given fewer
NORMAL_MS = 250  # a question with less time than this goes without the slowest pass of Bitwuzla, see `_options`
UNITS = 13000  # of Z3's rlimit in a millisecond, for its SMT core
CLAUSE_MS, WEIGHT_MS = 3.7e-4, 2e-3  # what a clause costs it, and what is expected for a bit of `weight` before it is asked
QUESTION_MS = 0.3  # what the easiest question costs
PATIENCE, AT_LEAST = 30, 10000  # the real clock ends a question after so many times its limit, and not before so many ms


class Unsupported(Exception):
    pass


class Hung(TimeoutError):
    """The real clock ran out, and not the counted one. What this ends might have an answer on another day."""


class Clock:
    """Milliseconds as they are counted here, by what was done and not by how long it took. Has the functions of `time` that
    are used to measure how long something takes, and can stand in for it."""

    def __init__(self):
        self.ms, self.end, self.overdue = 0.0, float("inf"), 0

    def spend(self, ms):
        self.ms += ms
        if self.ms > self.end:
            raise TimeoutError("all steps are used up")

    def monotonic(self):
        return self.ms / 1000

    process_time = perf_counter = monotonic

    @contextlib.contextmanager
    def within(self, seconds):
        """A TimeoutError comes out of `spend` when so many counted seconds are over."""
        old, self.end = self.end, min(self.end, self.ms + 1000 * seconds)
        try:
            yield
        finally:
            self.end = old

    @contextlib.contextmanager
    def apart(self):
        """What is done inside costs nobody outside anything, and has no limit but its own."""
        old, self.ms, self.end = (self.ms, self.end), 0.0, float("inf")
        try:
            yield
        finally:
            self.ms, self.end = old


CLOCK = Clock()


class Price:
    """What a question costs Bitwuzla in ms. Its own counters say how often it rewrote something (`rewrites`) and how large the question
    was as clauses (`literals`), and the terminator how many steps the search took. Those are cheaper the more there are, until there are
    very many. Fitted to 2400 questions. Before it is asked, only its `weight` is known, and the clauses are an estimate."""
    START, REWRITE, READ, CLAUSES, SEARCH, STEP, LATE = 0.35, 6.7e-4, 2.6e-4, 1.7e-4, 4.7e-4, 1.3e-3, 2e-9
    MUCH, MOST, MANY = 40000, 12, 10000  # reading takes longer the larger a question is, up to `MOST` times `MUCH`; and the steps after which half of the clauses were seen

    def __init__(self, bits, literals=None, rewrites=None):
        self.literals = 5 * bits if literals is None else literals
        self.start = self.START + self.READ * bits * min(bits / self.MUCH, self.MOST) + self.REWRITE * (bits / 10 if rewrites is None else rewrites) + self.CLAUSES * self.literals

    def of(self, steps):
        return self.start + self.SEARCH * self.literals * steps / (steps + self.MANY) + (self.STEP + self.LATE * steps) * steps

    def steps(self, limit):
        """How many of them are within so many ms."""
        few, many = 0, 1
        while self.of(many) <= limit:
            few, many = many, 2 * many
        while many - few > 1 + few // 50:
            half = (few + many) // 2
            few, many = (half, many) if self.of(half) <= limit else (few, half)
        return few


class Again(Price):
    """The same for a solver that is kept, see `Kept`. What is new has to be turned into clauses. What is there makes the search slower,
    but only up to a point, since most of it has nothing to do with the question. Fitted to 5600 questions."""
    START, REWRITE, CLAUSES, STAY, SEARCH, STEP, LATE, MANY = 0.1, 1.5e-3, 2.5e-4, 7e-7, 2e-4, 4e-3, 0, 1000
    IN_THE_WAY = 100000  # literals

    def __init__(self, new, literals, rewrites):
        self.literals = min(literals, self.IN_THE_WAY)
        self.start = self.START + self.REWRITE * rewrites + self.CLAUSES * new + self.STAY * literals


MIDDLE_MS, QUICK_MS = 300, 50  # questions with no more time than the first go to a solver that is kept. In a proof it gets half of the time and
# no more than the second, and then a new one gets all there is: some need the passes that only a new one makes
FULL, TIMES = 100000, 2  # a new one takes its place when it has so many literals and so many times what its first question needed: by then most of
# them have nothing to do with what is asked, and are in the way
UNKNOWNS = 32  # and when it had no answer to so many questions. Each of those leaves clauses behind that every later step has to look at: the next one takes 1.3 times
# what is counted while there were fewer than 16 of them, 5 times after 32 and 8 times after 128. A solver that finds its answers gets no slower with the number of
# questions, and what it learned is needed: with a limit of 4 unknowns and 64 questions, 7 of 358 claims were lost
TOO_MANY = 250000  # if the first question alone needs so many, it does not pay to keep a solver
BITS = 6000  # of a question that nobody weighed
TOO_LARGE = 2  # a question is not asked at all if to read it costs so many times its limit
FIRST_LOOK = 6  # step at which it has begun to search, and it is seen how many clauses there are
AT_ONCE = 60  # steps that cost next to nothing once the clauses are made


def _digits(k):
    """How many powers of two have to be added or subtracted to make k."""
    return (k ^ 3 * k).bit_count()


def weight(ts):
    """About how many bits these terms compute."""
    return _bits(closure(ts))


def _bits(ts):
    """The same for these terms alone. What is only wires counts nothing."""
    n = 0
    for t in ts:
        op, w = t.op, t.w
        if op == "lin":
            n += w * len(t.args)
            for k in t.val[1]:
                if k & k - 1:
                    n += 0.3 * w * min(_digits(k), _digits(-k & mask(w)))
        elif op in ("xor", "ite", "and", "or", "shl", "lshr", "ashr"):
            n += w * len(t.args)
        elif op in ("eq0", "ult", "slt"):
            n += t.args[0].w
        elif op == "mul":
            n += 0.05 * w * w
        elif op in ("udiv", "urem", "sdiv", "srem"):
            n += 0.15 * w * w
    return n


def _asked(s, limit, bits=BITS):
    """What a Bitwuzla object answers within so many ms, counted in steps. How many that are is seen better once it has made clauses, and
    more of them can come later."""
    return _within(s, limit, Price(bits), lambda: _price(s, bits))


def _within(s, limit, price, look_up, facts=()):
    """The answer of `s`, with these facts assumed, if it takes no more than so many ms. `price`: what is expected, `look_up`: says
    it again from what the solver has counted."""
    n, look = 0, FIRST_LOOK
    if price.start > TOO_LARGE * limit:
        CLOCK.spend(QUESTION_MS)
        return "unknown"
    most, late = max(AT_ONCE, price.steps(limit)), time.monotonic() + max(AT_LEAST, PATIENCE * limit) / 1000

    def enough():
        nonlocal n, most, look
        n += 1
        if n == look:
            most, look = max(AT_ONCE, look_up().steps(limit)), 4 * look
        if n > most:
            return True
        if n & 63 or time.monotonic() < late:
            return False
        CLOCK.overdue += 1
        return True
    s.configure_terminator(enough)
    r = _said(s.check_sat(*facts))
    CLOCK.spend(look_up().of(min(n, most)))
    return r


def _price(s, bits):
    count = s.statistics()
    return Price(bits, *(int(count.get(k, 0)) for k in ("solver::bv::bitblast::cnf::num_literals", "rewriter::num_rewrites")))


def _options(limit, wanted, sat_solver=None):
    """For one question. The pass that puts sums and products in a normal form is left out where there is little time: it can take ten
    times as long as all the rest."""
    opts = bitwuzla.Options()
    opts.set(wanted, True)
    if sat_solver and sat_solver != "cadical":
        opts.set(bitwuzla.Option.SAT_SOLVER, sat_solver)
    if limit < NORMAL_MS:
        opts.set(bitwuzla.Option.PP_NORMALIZE, False)
    return opts


XOR_KISSAT_MIN = 32  # XOR-heavy CRC/GF(2) queries run 9x-54x faster in Kissat without regressing bvmul queries


@functools.lru_cache(None)
def _bz_has_kissat():
    opts = bitwuzla.Options()
    try:
        opts.set(bitwuzla.Option.SAT_SOLVER, "kissat")
        return True
    except Exception:
        return False


def _xor_sat_solver():
    """SAT backend for non-incremental XOR-heavy Bitwuzla calls (falls back cleanly to 'cadical' if Kissat is not compiled in)."""
    mode = (os.environ.get("EVIS_BZ_SAT_SOLVER") or "auto").strip().lower()
    if mode == "cadical":
        return "cadical"
    if mode in ("auto", "kissat") and _bz_has_kissat():
        return "kissat"
    return "cadical"


_L1_UF_RE = re.compile(r"\(declare-fun\s+(?:\|[^|]*\||\S+)\s+\(\s*[^)\s]")


def _lee_binary():
    raw = (os.environ.get("EVIS_LEE_SAT") or "auto").strip().lower()
    if raw in ("0", "off", "false", "no"):
        return None
    if shared_config is not None:
        return shared_config.lee_sat_binary()
    env_bin = (os.environ.get("EVIS_PARE_BV_SAT") or "").strip()
    if env_bin:
        p = Path(env_bin).expanduser()
        return str(p) if p.is_file() and os.access(p, os.X_OK) else None
    found = shutil.which("pare-bv-sat")
    if found:
        return found
    direct = Path.home() / ".cache/evis-solvers/pare-bv-sat/bin/pare-bv-sat"
    return str(direct) if direct.is_file() and os.access(direct, os.X_OK) else None


def _lee_enabled():
    return _lee_binary() is not None


def _ackermann_mode():
    if shared_config is not None:
        return shared_config.ackermann_lee_mode()
    raw = (os.environ.get("EVIS_ACKERMANN_LEE") or "auto").strip().lower()
    if raw in ("0", "off", "false", "no"):
        return "0"
    if raw in ("1", "on", "true", "yes"):
        return "1"
    return "auto"


def _ackermann_enabled():
    return _ackermann_mode() != "0" and _lee_enabled()


def _ackermann_verify_mode():
    """2nd-solver verification mode for Ackermann-primary proofs: 'orig' (zero-trust original QF_AUFBV), 'ack' (pure QF_BV Ack), or 'auto' (orig then ack fallback)."""
    if shared_config is not None:
        return shared_config.ackermann_verify_mode()
    raw = (os.environ.get("EVIS_ACKERMANN_VERIFY") or "auto").strip().lower()
    return raw if raw in ("auto", "orig", "ack") else "auto"


def _ackermann_order_mode():
    """Layer-1 Session routing order: 'second' (default), 'after_kept', or 'first'."""
    if shared_config is not None:
        return shared_config.ackermann_order_mode()
    raw = (os.environ.get("EVIS_ACKERMANN_ORDER") or "second").strip().lower()
    return raw if raw in ("after_kept", "second", "first") else "second"


ACKERMANN_STATS = {
    "queries_total": 0,
    "ack_lowered": 0,
    "ack_bailed": 0,
    "lee_primary_sat": 0,
    "lee_primary_unsat": 0,
    "lee_second_unsat": 0,
    "lee_rescued_unsat": 0,
    "lee_rescued_sat": 0,
    "z3_fallback": 0,
}


def reset_ackermann_stats():
    for k in ACKERMANN_STATS:
        ACKERMANN_STATS[k] = 0


def _is_pure_bv_text(text):
    return (
        "(Array " not in text
        and "FloatingPoint" not in text
        and "(fp." not in text
        and not _L1_UF_RE.search(text)
    )


def _l1_lee_preexec():
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_AS, (12 << 30, 12 << 30))
    try:
        libc = ctypes.CDLL(None)
        libc.prctl(4, 0, 0, 0, 0)
        libc.prctl(1, signal.SIGKILL, 0, 0, 0)
    except Exception:
        pass
    if os.getppid() == 1:
        os._exit(0)


class _L1LeeProc:
    """Persistent single-threaded `pare-bv-sat --serve --threads 1` worker for Layer-1 pure-BV & Ackermannized queries."""

    def __init__(self):
        self.binary = None
        self.proc = None
        self.buf = bytearray()

    def close(self, kill=True):
        proc = self.proc
        self.proc = None
        self.buf = bytearray()
        if proc is not None:
            for s in (proc.stdin, proc.stdout, proc.stderr):
                try:
                    if s:
                        s.close()
                except BaseException:
                    pass
            if kill:
                try:
                    proc.kill()
                except BaseException:
                    pass
                try:
                    proc.wait(timeout=2)
                except BaseException:
                    pass
            else:
                # Detached in a forked child: parent owns this subprocess, silence Popen.__del__ ResourceWarning.
                proc._child_created = False
                if proc.returncode is None:
                    proc.returncode = 0

    def _ensure(self, binary):
        if self.proc is None or self.proc.poll() is not None or self.binary != binary:
            self.close()
            self.binary = binary
            self.proc = subprocess.Popen(
                [binary, "--serve", "--threads", "1"],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                bufsize=0, preexec_fn=_l1_lee_preexec,
            )
            os.set_blocking(self.proc.stdin.fileno(), False)
            os.set_blocking(self.proc.stdout.fileno(), False)
            os.set_blocking(self.proc.stderr.fileno(), False)
            self.buf = bytearray()

    def ask(self, binary, text, limit_ms, want_model=False, fraig=None):
        try:
            self._ensure(binary)
        except Exception:
            return "unknown", None, QUESTION_MS, False
        use_fraig = (text.count("(bvxor ") >= XOR_KISSAT_MIN) if fraig is None else bool(fraig)
        payload = memoryview((json.dumps({
            "cmd": "solve_smt2",
            "smt2": text,
            "timeout_ms": max(1, int(limit_ms)),
            "produce_model": bool(want_model),
            "fraig": use_fraig,
            "emit_cuts": False,
            "max_threads": 1,
        }, separators=(",", ":")) + "\n").encode("utf-8"))
        sent = 0
        deadline = time.monotonic() + max(AT_LEAST, PATIENCE * limit_ms) / 1000.0
        in_fd, out_fd, err_fd = self.proc.stdin.fileno(), self.proc.stdout.fileno(), self.proc.stderr.fileno()
        poll = select.poll()
        poll.register(in_fd, select.POLLOUT)
        poll.register(out_fd, select.POLLIN)
        poll.register(err_fd, select.POLLIN)
        try:
            while True:
                nl = self.buf.find(b"\n")
                if nl >= 0:
                    line = bytes(self.buf[:nl])
                    del self.buf[:nl + 1]
                    try:
                        obj = json.loads(line.decode("utf-8", "replace"))
                    except Exception:
                        self.close()
                        return "unknown", None, QUESTION_MS, False
                    if not isinstance(obj, dict) or not obj.get("ok"):
                        return "unknown", None, QUESTION_MS, False
                    ans = obj.get("status", "unknown")
                    if ans not in ("unsat", "sat", "unknown"):
                        return "unknown", None, QUESTION_MS, False
                    cost = QUESTION_MS + 1e-4 * int(obj.get("aig_nodes", 0)) + 0.05 * int(obj.get("fraig_sat_checks", 0))
                    model = obj.get("model") if (want_model and ans == "sat" and isinstance(obj.get("model"), dict)) else None
                    return ans, model, cost, False
                left = deadline - time.monotonic()
                if left <= 0:
                    self.close()
                    return "unknown", None, float(limit_ms), True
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
                            return "unknown", None, QUESTION_MS, False
                    elif fd == out_fd and (ev & (select.POLLIN | select.POLLHUP)):
                        try:
                            chunk = os.read(out_fd, 65536)
                        except BlockingIOError:
                            chunk = b""
                        if not chunk:
                            self.close()
                            return "unknown", None, QUESTION_MS, False
                        self.buf.extend(chunk)
                    elif fd == err_fd and (ev & select.POLLIN):
                        try:
                            os.read(err_fd, 65536)
                        except BlockingIOError:
                            pass
        except BaseException:
            # SIGALRM (`Hung`) or any interrupt mid-request can leave partial bytes in stdin
            # or an unread response in stdout: kill & reset immediately so the next query is spotless.
            self.close(kill=True)
            raise


_L1_LEE = _L1LeeProc()
_L1_LEE_LOCK = threading.RLock()


def _l1_lee_close():
    with _L1_LEE_LOCK:
        _L1_LEE.close(kill=True)


def _l1_lee_forked():
    global _L1_LEE_LOCK
    _L1_LEE_LOCK = threading.RLock()
    _L1_LEE.close(kill=False)


atexit.register(_l1_lee_close)
os.register_at_fork(before=lambda: _L1_LEE_LOCK.acquire(), after_in_parent=lambda: _L1_LEE_LOCK.release(), after_in_child=_l1_lee_forked)


def _run_lee_text(text, limit, want_model=False, fraig=None):
    binary = _lee_binary()
    if not binary:
        return "unknown", None
    with _L1_LEE_LOCK:
        ans, model, cost, late = _L1_LEE.ask(binary, text, limit, want_model, fraig=fraig)
    if ans in ("unsat", "sat"):
        CLOCK.overdue += late
        CLOCK.spend(cost)
    return ans, model


def _bz_xor_count(facts, stop_at=XOR_KISSAT_MIN):
    """Count distinct Bitwuzla BV_XOR terms in `facts`, stopping early at `stop_at`."""
    n, seen, stack = 0, set(), list(facts)
    bv_xor = bitwuzla.Kind.BV_XOR
    while stack:
        t = stack.pop()
        tid = t.id()
        if tid not in seen:
            seen.add(tid)
            if t.kind() == bv_xor:
                n += 1
                if n >= stop_at:
                    return n
            stack.extend(t.children())
    return n


def _checked(s, limit, blast=False, bits=BITS, names=()):
    """The same for a Z3 solver. It has a count of its own, and what it takes to make clauses comes on top of that. In its other way
    (`blast`), one of its units takes longer for a large question. `names`: what is assumed, see `KeptZ3`."""
    r, ms, late = _measured(s, limit, blast, bits, names)
    CLOCK.overdue += late
    CLOCK.spend(ms)
    return r


def _measured(s, limit, blast=False, bits=BITS, names=(), started=lambda: None):
    """(answer, what it costs, did the real clock end it?). Leaves CLOCK alone, so that a thread can do it. `started` is called right before Z3 begins."""
    if blast:
        start, units = 1, 7400 * (max(bits, 600) / 600) ** -0.2
    else:
        start, units = 0, UNITS
        if WEIGHT_MS * bits > TOO_LARGE * limit:
            started()
            return "unknown", QUESTION_MS, False
    s.set("rlimit", max(1, int((limit - start) * units)))
    s.set("timeout", int(max(AT_LEAST, PATIENCE * limit)))
    started()  # from here to the solver nothing may give the lock of Python away: Bitwuzla would take it and keep it
    r = str(s.check(*names) if names else z3.CheckSatResult(z.Z3_solver_check(s.ctx.ref(), s.solver)))
    late = r == "unknown" and "timeout" in s.reason_unknown()
    st = s.statistics()
    count = {k: st.get_key_value(k) for k in st.keys() if k in ("rlimit count", "mk clause")}
    now = count.get("rlimit count", 0)  # of all that was asked in this context
    used, s.ctx.used = now - getattr(s.ctx, "used", 0), now
    clauses = count.get("mk clause", 0)
    s.clauses, clauses = clauses, max(0, clauses - getattr(s, "clauses", 0))  # a solver that is kept counts on
    return r, QUESTION_MS + start + max(0, used) / units + (0 if blast else CLAUSE_MS * clauses), late


# -- for code that talks to a solver by itself -----------------------------------------------------

class Counted:
    """Stands in for the module of a solver in code that sets limits in ms of the real clock (float_laws.py). Everything is as it was,
    but for these limits, which are counted in steps."""

    def __init__(self, module, **own):
        self.__dict__.update(own, module=module)

    def __getattr__(self, name):
        return getattr(self.module, name)


class _Options:
    def __init__(self):
        self.real, self.limit = bitwuzla.Options(), TIMEOUT_MS

    def set(self, option, value):
        if option == bitwuzla.Option.TIME_LIMIT_PER:
            self.limit = value
        else:
            self.real.set(option, value)


class _Bitwuzla:
    ANSWERS = {"sat": bitwuzla.Result.SAT, "unsat": bitwuzla.Result.UNSAT, "unknown": bitwuzla.Result.UNKNOWN}

    def __init__(self, tm, options):
        self.real, self.limit, self.facts = bitwuzla.Bitwuzla(tm, options.real), options.limit, []

    def assert_formula(self, *ts):
        self.facts += ts
        self.real.assert_formula(*ts)

    def check_sat(self):
        return self.ANSWERS[_asked(self.real, self.limit, _weight(self.facts))]

    def __getattr__(self, name):
        return getattr(self.real, name)


def _weight(ts):
    """`weight` for terms of Bitwuzla. Rounding makes a floating-point operation large."""
    n, seen, stack = 0, set(), list(ts)
    while stack:
        t = stack.pop()
        if t.id() not in seen:
            seen.add(t.id())
            stack += t.children()
            kind, sort = t.kind().name, t.sort()
            if kind in FLOATS:
                n += FLOATS[kind] * (sort.fp_exp_size() + sort.fp_sig_size() if sort.is_fp() else 64)
            elif kind.startswith("BV_") and sort.is_bv():
                n += sort.bv_size() * (0.05 * sort.bv_size() if kind == "BV_MUL" else 2)
    return n


FLOATS = {"FP_ADD": 30, "FP_SUB": 30, "FP_MUL": 100, "FP_DIV": 100, "FP_FMA": 200, "FP_SQRT": 100, "FP_REM": 200, "FP_RTI": 20, "FP_TO_FP_FROM_FP": 20,
          "FP_TO_FP_FROM_SBV": 20, "FP_TO_FP_FROM_UBV": 20, "FP_TO_SBV": 20, "FP_TO_UBV": 20}  # bits for each bit of the result


class _Z3:
    ANSWERS = {"sat": z3.sat, "unsat": z3.unsat, "unknown": z3.unknown}

    def __init__(self, *args, real=None, **more):
        self.real, self.limit = real or z3.Solver(*args, **more), TIMEOUT_MS

    def set(self, option, value):
        if option == "timeout":
            self.limit = value
        else:
            self.real.set(option, value)

    def check(self):
        return self.ANSWERS[_checked(self.real, self.limit, True)]

    def measured(self, started):
        """For a thread, see `_measured`. Whoever started that has to `pay`."""
        return _measured(self.real, self.limit, True, started=started)

    @staticmethod
    def pay(got):
        CLOCK.overdue += got[2]
        CLOCK.spend(got[1])

    def __getattr__(self, name):
        return getattr(self.real, name)


COUNTED = {"bitwuzla": Counted(bitwuzla, Options=_Options, Bitwuzla=_Bitwuzla), "z3": Counted(z3, Solver=_Z3, SolverFor=lambda logic, ctx=None: _Z3(real=z3.SolverFor(logic, ctx=ctx)))}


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


def _in_order(assertions):
    """The terms of a question, each after its arguments."""
    order, seen, stack = [], set(), [(t, False) for t in reversed(assertions)]
    while stack:
        t, done = stack.pop()
        if done:
            order.append(t)
        elif t.id not in seen:
            seen.add(t.id)
            stack.append((t, True))
            stack.extend((a, False) for a in reversed(t.args))
    return order


def smtlib(assertions, exact_tables, own_numbers=False):
    """SMT-LIB text asserting every term equals 1. With exact_tables off, a constant table is an
    uninterpreted function keyed by its contents, which only makes unsat harder to reach. With `own_numbers` a term is called by its
    place in this question and not in its Builder, so that the same question has the same text whatever was built before."""
    decl, lines, name, fresh, memories, tables, number = [], [], {}, [0], set(), set(), {}
    for i, t in enumerate(_in_order(assertions)):
        w, a = t.w, [name[x.id] for x in t.args]
        number[t.id] = i if own_numbers else t.id
        me = name[t.id] = f"t{number[t.id]}"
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
            body = _table(t, a[0], lines, fresh, tables, exact_tables, number)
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


def _table(t, offset, lines, fresh, tables, exact, number):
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
        return _mux(lines, f"t{number[y.id]}", y.w, 0, values, t.w, {}, fresh)
    body = _bv(values[0], t.w)
    for i, v in enumerate(columns):
        body = f"(bvxor {body} (ite (= ((_ extract {i} {i}) t{number[y.id]}) #b1) {_bv(v, t.w)} {_bv(0, t.w)}))"
    return body


def _xor_of(columns, i):
    r = 0
    for j, c in enumerate(columns):
        if i >> j & 1:
            r ^= c
    return r


def _run_bitwuzla(text, limit):
    opts = bitwuzla.Options()
    if text.count("(bvxor ") >= XOR_KISSAT_MIN:
        sat = _xor_sat_solver()
        if sat != "cadical":
            opts.set(bitwuzla.Option.SAT_SOLVER, sat)
    p = bitwuzla.Parser(bitwuzla.TermManager(), opts)
    p.parse(text.replace("(check-sat)\n", ""), True, False)
    return _asked(p.bitwuzla(), limit, len(text) // 8)


class _TextInZ3:
    """The same text for Z3, in both of its ways, in contexts of its own. `ask` may run in a thread. Whoever started that has to `pay`."""

    def __init__(self, text, limit):
        self.text, self.limit, self.ended, self.now = text, limit, False, None

    def ask(self, started=lambda: None):
        ms = late = 0
        for make, limit in ((z3.SimpleSolver, min(self.limit, CORE_MS)), (None, self.limit)):
            ctx = z3.Context()
            s = make(ctx=ctx) if make else z3.SolverFor("QF_AUFBV", ctx=ctx)
            s.from_string(self.text)
            self.now = ctx
            r, cost, over = _measured(s, limit, not make, started=started)
            ms, late = ms + cost, late + over
            if r != "unknown" or self.ended:
                break
        return r, ms, late

    def stop(self):
        self.ended = True
        if self.now:
            self.now.interrupt()

    @staticmethod
    def pay(got):
        CLOCK.overdue += got[2]
        CLOCK.spend(got[1])


def _run_z3(text, limit):
    asked = _TextInZ3(text, limit)
    got = asked.ask()
    asked.pay(got)
    return got[0]


def _run_primary_text(text, limit):
    if _lee_enabled() and _is_pure_bv_text(text) and text.count("(bvxor ") >= XOR_KISSAT_MIN:
        r, _ = _run_lee_text(text, limit, want_model=False)
        if r in ("unsat", "sat"):
            return r
    return _run_bitwuzla(text, limit)


def _run_both(text, limit):
    """(what primary solver says, what Z3 says or None if it was not needed, what the first one cost). Both at once if there is time enough for that to pay."""
    start = CLOCK.ms
    if side_by_side(limit):
        other = _TextInZ3(text, limit)
        a, b = DualRunner().run(lambda: (_run_primary_text(text, limit), CLOCK.ms - start), other.ask, other.stop)
        if b:
            other.pay(b)
        return a[0], b and b[0], a[1]
    a, first = _run_primary_text(text, limit), CLOCK.ms - start
    return a, _run_z3(text, limit) if a == "unsat" else None, first


def _run_ackermann_text(text, limit):
    """Attempt bounded-memory Ackermannization of non-pure QF_AUFBV SMT-LIB2 text.

    Returns `(verdict, first_ms)` if decided with strict 2-solver independence for `unsat`,
    or `None` to fall back cleanly to original `_run_both(text, limit)`.
    """
    vmode = _ackermann_verify_mode()
    xor_heavy = text.count("(bvxor ") >= XOR_KISSAT_MIN
    start = CLOCK.ms

    # Option A (`ack`) or XOR-heavy: Ackermannize first -> pare-bv-sat -> Bitwuzla(Ack)/orig verification.
    if vmode == "ack" or xor_heavy:
        ack = ackermann.ackermannize_smt2(text)
        if ack is None:
            ACKERMANN_STATS["ack_bailed"] += 1
            return None
        ACKERMANN_STATS["ack_lowered"] += 1
        a, _ = _run_lee_text(ack.smt2, limit, want_model=False)
        first = CLOCK.ms - start
        if a == "unknown":
            return None
        if a == "sat":
            ACKERMANN_STATS["lee_primary_sat"] += 1
            return "sat", first
        ACKERMANN_STATS["lee_primary_unsat"] += 1
        b = _run_bitwuzla(ack.smt2, limit)
        if b == "sat":
            raise Disagreement("pare-bv-sat(Ack) says unsat, Bitwuzla(Ack) says sat")
        if b == "unknown":
            b = _run_bitwuzla(text, limit)
            if b == "sat":
                raise Disagreement("pare-bv-sat(Ack) says unsat, Bitwuzla says sat")
        if b == "unknown":
            ACKERMANN_STATS["z3_fallback"] += 1
            b = _run_z3(text, limit)
            if b == "sat":
                raise Disagreement("pare-bv-sat(Ack) says unsat, Z3 says sat")
        return b, first

    # Default / Option B (`orig`/`auto`): run Bitwuzla on original QF_AUFBV first (zero parse overhead on `sat`,
    # zero-trust on Ackermannizer!), then verify `unsat` via `pare-bv-sat(Ack)` instead of slow Z3!
    a = _run_bitwuzla(text, limit)
    first = CLOCK.ms - start
    if a == "sat":
        return "sat", first
    ack = ackermann.ackermannize_smt2(text)
    if ack is None:
        ACKERMANN_STATS["ack_bailed"] += 1
        if a == "unsat":
            ACKERMANN_STATS["z3_fallback"] += 1
            b = _agree(_run_z3(text, limit))
            return b, first
        return None
    ACKERMANN_STATS["ack_lowered"] += 1
    r_lee, _ = _run_lee_text(ack.smt2, limit, want_model=False)
    if a == "unsat":
        if r_lee == "sat":
            raise Disagreement("Bitwuzla says unsat, pare-bv-sat(Ack) says sat")
        if r_lee == "unsat":
            ACKERMANN_STATS["lee_second_unsat"] += 1
            return "unsat", first
        ACKERMANN_STATS["z3_fallback"] += 1
        b = _agree(_run_z3(text, limit))
        return b, first
    # Bitwuzla(orig) returned `unknown` -> rescue via pare-bv-sat(Ack) + Bitwuzla(Ack) / Z3!
    if r_lee == "sat":
        ACKERMANN_STATS["lee_rescued_sat"] += 1
        return "sat", CLOCK.ms - start
    if r_lee == "unsat":
        b = _run_bitwuzla(ack.smt2, limit) if vmode == "auto" else "unknown"
        if b == "sat":
            raise Disagreement("pare-bv-sat(Ack) says unsat, Bitwuzla(Ack) says sat")
        if b == "unknown":
            ACKERMANN_STATS["z3_fallback"] += 1
            b = _run_z3(text, limit)
            if b == "sat":
                raise Disagreement("pare-bv-sat(Ack) says unsat, Z3 says sat")
        if b == "unsat":
            ACKERMANN_STATS["lee_rescued_unsat"] += 1
        return b, CLOCK.ms - start
    return None


def refute(text, limit=None):
    """The answer of both solvers to SMT-LIB text: 'unsat' only if both say so."""
    limit, kept = limit or TIMEOUT_MS, _shared()
    hit = _known(text, limit) if kept else None
    if hit is not None:
        return hit.bz_res
    start = CLOCK.ms
    ACKERMANN_STATS["queries_total"] += 1
    if _ackermann_enabled() and not _is_pure_bv_text(text):
        got = _run_ackermann_text(text, limit)
        if got is not None:
            res, first = got
            if kept and res == "unsat":
                smt_cache.put_many([(text, "unsat", "unsat", first, CLOCK.ms - start - first, [limit])], MODE, _how())
            return res
    a, b, first = _run_both(text, limit)
    if a != "unsat":
        return a
    b = _agree(b)
    if kept and b == "unsat":
        smt_cache.put_many([(text, "unsat", "unsat", first, CLOCK.ms - start - first, [limit])], MODE, _how())
    return b


def _agree(b):
    """What Z3 says when Bitwuzla has said unsat. A disagreement is an error, not a result."""
    if b == "sat":
        raise Disagreement("Bitwuzla says unsat, Z3 says sat")
    return b


def _said(r):
    return {bitwuzla.Result.SAT: "sat", bitwuzla.Result.UNSAT: "unsat"}.get(r, "unknown")


# -- answers that all worktrees share --------------------------------------------------------------

MODE = "pare_contract"  # Bitwuzla on all facts, and Z3 on all of them or on a few that are enough. With a `sat` there are the values that Bitwuzla found


def _how():
    extra = {"logic": "QF_AUFBV"}
    sat = _xor_sat_solver()
    if sat != "cadical":
        extra["bz_xor"] = sat
    if _lee_enabled():
        lv = shared_config.lee_sat_version() if shared_config is not None else None
        if lv:
            extra["lee_xor"] = lv
            if _ackermann_enabled():
                extra["ack_lee"] = f"{ackermann.VERSION}:{lv}"
                vmode = _ackermann_verify_mode()
                if vmode != "auto":
                    extra["ack_verify"] = vmode
                omode = _ackermann_order_mode()
                if omode != "second":
                    extra["ack_order"] = omode
    return shared_config.solver_fingerprint(extra)


def _shared():
    """Can a question of this process be answered from the cache, and its answer be kept there?"""
    strict = getattr(sys.modules.get(f"{__package__}.verify"), "STRICT_SMT", False)
    return smt_cache is not None and shared_config.enabled() and not strict and _untouched()


def _untouched():
    """Is everything here what this file says? A test or a tool that listens to a solver, or that puts a mistake into this module to see whether it
    is found, gets the solvers themselves, and nothing it does is kept for others."""
    return all(space.get(name) is x for space, name, x in _OURS)


def _known(text, limit):
    """What both solvers said to this text, if they would have said it within this limit too. The cost is put on the clock as if they had been asked."""
    hit = smt_cache.lookup_many([text], MODE, _how()).get(0)
    if hit is None or limit < hit.note[0] and limit < hit.ms:
        return None
    CLOCK.spend(hit.ms)
    return hit


# -- the same, without text ----------------------------------------------------------------------

class Kept:
    """A Bitwuzla object that is asked again and again. Nothing is asserted: the facts of a question are assumed, for this question only.
    So what it learned from one is true for all, and an answer means the same as from a new solver. How long it takes does depend on
    what was asked before, which is the same every time, since all of it is about one region."""

    def __init__(self, tm):
        opts = bitwuzla.Options()
        for option, value in (("PRODUCE_MODELS", True), ("PRODUCE_UNSAT_ASSUMPTIONS", True), ("PREPROCESS", False)):  # that would start from nothing each time
            opts.set(getattr(bitwuzla.Option, option), value)
        self.solver, self.literals, self.rewrites, self.known = bitwuzla.Bitwuzla(tm, opts), 0, 0, set()
        self.first = 0  # literals of the first question
        self.unknowns = 0  # questions without an answer. They are counted and not timed, so the solver is replaced at the same question every time

    def tired(self):
        return self.literals > max(FULL, TIMES * self.first) or self.unknowns >= UNKNOWNS

    def ask(self, facts, limit, ts):
        new, stack = {}, list(ts)
        while stack:
            t = stack.pop()
            if t.id not in self.known and t.id not in new:
                new[t.id] = t
                stack += t.args
        bits = _bits(new.values())
        price = Again(5 * bits, self.literals + 5 * bits, bits / 10)
        r = _within(self.solver, limit, price, self.price, facts)
        if price.start <= TOO_LARGE * limit:  # if not, it was not asked
            self.known.update(new)
            self.literals, self.rewrites = self.count()
            self.first = self.first or self.literals
            self.unknowns += r == "unknown"
        return r

    def count(self):
        count = self.solver.statistics()
        return [int(count.get(k, 0)) for k in ("solver::bv::bitblast::cnf::num_literals", "rewriter::num_rewrites")]

    def price(self):
        literals, rewrites = self.count()
        return Again(literals - self.literals, literals, rewrites - self.rewrites)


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
        self.kept = self.few = None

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

    def check(self, facts, limit, sure=False, ts=None, fresh_only=False):
        """`ts`: the same facts as terms of a Builder, to see how much there is to do. `sure`: not only a solver that is kept is asked."""
        self.few = None
        if not fresh_only and limit <= MIDDLE_MS and ts is not None and not (self.kept and self.kept.first > TOO_MANY):
            r = self.briefly(facts, min(limit / 2, QUICK_MS) if sure else limit, ts)
            if r != "unknown" or not sure:
                return r
        sat = _xor_sat_solver() if _bz_xor_count(facts) >= XOR_KISSAT_MIN else None
        self.last = s = bitwuzla.Bitwuzla(self.tm, _options(limit, bitwuzla.Option.PRODUCE_MODELS, sat_solver=sat))
        for f in facts:
            s.assert_formula(f)
        return _asked(s, limit, BITS if ts is None else weight(ts))

    def briefly(self, facts, limit, ts):
        """The questions about one region are much alike. Here they all go to one solver, which makes clauses of a term only once and
        keeps what it learned. An unsat comes with the facts it took (`few`)."""
        if self.kept is None or self.kept.tired():
            self.kept = Kept(self.tm)
        self.last = self.kept.solver
        r = self.kept.ask(facts, limit, ts)
        if r == "unsat":
            some = set(self.last.get_unsat_assumptions())
            self.few = [i for i, f in enumerate(facts) if f in some]
        return r

    def core(self, facts, limit, bits=BITS):
        """The numbers of a few facts that cannot hold together, or None if it takes too long this time."""
        s = bitwuzla.Bitwuzla(self.tm, _options(limit, bitwuzla.Option.PRODUCE_UNSAT_CORES))
        for f in facts:
            s.assert_formula(f)
        if _asked(s, limit, bits) != "unsat":
            return None
        some = set(s.get_unsat_core())
        return [i for i, f in enumerate(facts) if f in some]

    def value(self, x):
        """A number from the last answer, which was sat."""
        return int(self.last.get_value(x).value(10))


KEEP_Z3 = os.environ.get("EVIS_KEEP_Z3") == "1"
SMALL = 4000  # bits of a question that may go to a KeptZ3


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
        self.kept = None  # a KeptZ3, from the first short question on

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

    def check(self, facts, limit, blast=False, values=None, ts=None):
        """The plain SMT core is faster on most questions, and settles many about arrays that the bit-blasting tactic
        (`blast`) cannot. That one in turn can take no time where the core never ends. `values`: name of a symbol -> the only value it may have."""
        if values is not None:
            facts = [*facts, *(self.binary("eq", self.sym(f"t{t.id}", t.w), self.const(values[t.val], t.w)) for t in closure(ts) if t.op == "sym")]
        elif KEEP_Z3 and not blast and limit <= EASY_MS and ts is not None and (bits := weight(ts)) <= SMALL:
            if self.kept is None or self.kept.tired():
                self.kept = KeptZ3(self.owner)
            names = self.kept.assume(facts)
            r = _checked(self.kept.solver, limit, False, bits, names)
            self.kept.clauses = self.kept.solver.clauses
            return r
        s = z3.Solver(z.Z3_mk_solver_for_logic(self.c, self._name("QF_AUFBV")) if blast else z.Z3_mk_simple_solver(self.c), self.owner)
        for f in facts:
            z.Z3_solver_assert(self.c, s.solver, f)
        return _checked(s, limit, blast, BITS if ts is None else weight(ts))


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
        self.learned = 0  # samples that verify.py made from answers
        self.new = False  # was the last answer given just now?
        self.given, self.values_of = None, {}  # values that came with the last answer if it was in the cache, and question -> those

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

    def ask(self, kind, ts, exact, limit, *how, **more):
        to, facts = self._terms(kind, ts, exact)
        self.calls += 1
        self.given = None
        return to.check(facts, limit, *how, ts=ts, **more)

    def refute(self, ts, exact, limit):
        """Can all of these be 1 at once? 'unsat' only if both solvers say no. Without `exact`, a constant table is an
        unknown function, which only makes unsat harder to reach. Answers are remembered."""
        key = (frozenset(t.id for t in ts), exact and any(t.uses("lut") for t in ts))
        self.new = False
        if key in self.asked:
            r, given = self.asked[key]
            if r != "unknown" or limit <= given:
                self.given = self.values_of.get(key)
                return r
        self.new = True
        text = self._text(ts, exact)
        hit = _known(text, limit) if text else None
        if hit is not None:
            if hit.bz_res == "sat":
                names = [t.val for t in _in_order(ts) if t.op == "sym"]
                self.given = self.values_of[key] = dict(zip(names, hit.note[1], strict=True))
            self.asked[key] = hit.bz_res, limit
            return hit.bz_res
        start = CLOCK.ms
        ACKERMANN_STATS["queries_total"] += 1
        r = "unknown"
        primary_is_lee = False
        lee_ack = None
        lee_suspected_lie_sat = False
        ack_tried = False
        has_mem_or_uf = any(t.uses("select") or (t.uses("lut") and not exact) for t in ts)
        ack_on = _ackermann_enabled()
        order_mode = _ackermann_order_mode() if ack_on else "off"

        def _try_lee_ack(cand_limit, require_xor=False):
            nonlocal ack_tried, lee_ack, lee_suspected_lie_sat
            cand = ackermann.ackermannize_terms(ts, exact_tables=exact, own_numbers=True)
            if cand is None:
                ack_tried = True
                ACKERMANN_STATS["ack_bailed"] += 1
                return "unknown", None
            if require_xor and cand.smt2.count("(bvxor ") < XOR_KISSAT_MIN:
                return "unknown", None
            ack_tried = True
            ACKERMANN_STATS["ack_lowered"] += 1
            r_l, model = _run_lee_text(cand.smt2, cand_limit, want_model=True)
            if r_l == "unsat":
                lee_ack = cand
                return "unsat", None
            if r_l == "sat":
                vals = ackermann.verify_term_model(ts, exact, cand, model)
                if vals is not None:
                    return "sat", vals
                lee_suspected_lie_sat = True
            return "unknown", None

        # 1. Pure-BV or Ackermannized XOR-heavy (>=32 bvxor, limit > MIDDLE_MS), OR explicit `order_mode == "first"` on QF_AUFBV.
        if _lee_enabled() and limit > MIDDLE_MS and (not has_mem_or_uf or ack_on):
            r_l, vals = _try_lee_ack(limit, require_xor=not (ack_on and order_mode == "first" and has_mem_or_uf))
            if r_l == "sat":
                self.given = self.values_of[key] = vals
                r, primary_is_lee = "sat", True
                ACKERMANN_STATS["lee_primary_sat"] += 1
            elif r_l == "unsat":
                r, primary_is_lee = "unsat", True
                ACKERMANN_STATS["lee_primary_unsat"] += 1
        elif ack_on and order_mode == "first" and has_mem_or_uf:
            r_l, vals = _try_lee_ack(limit, require_xor=False)
            if r_l == "sat":
                self.given = self.values_of[key] = vals
                r, primary_is_lee = "sat", True
                ACKERMANN_STATS["lee_primary_sat"] += 1
            elif r_l == "unsat":
                r, primary_is_lee = "unsat", True
                ACKERMANN_STATS["lee_primary_unsat"] += 1

        # 2. Primary `InBitwuzla` (with optional `after_kept` Lee-Ack fast path once incremental `Kept` returns `unknown`!).
        bz_ran_full = False
        if r == "unknown":
            if ack_on and order_mode == "after_kept" and not ack_tried and limit <= MIDDLE_MS:
                # First try incremental `Kept` Bitwuzla (0.2-5 ms on easy queries, zero SMT2 serialization).
                r = self.ask(InBitwuzla, ts, exact, min(limit / 2, QUICK_MS), False)
                if r == "unknown":
                    # Query is non-trivial: run `pare-bv-sat(Ack)` BEFORE spawning a fresh Bitwuzla!
                    r_l, vals = _try_lee_ack(limit, require_xor=False)
                    if r_l == "sat":
                        self.given = self.values_of[key] = vals
                        r, primary_is_lee = "sat", True
                        ACKERMANN_STATS["lee_primary_sat"] += 1
                    elif r_l == "unsat":
                        r, primary_is_lee = "unsat", True
                        ACKERMANN_STATS["lee_primary_unsat"] += 1
                    else:
                        r = self.ask(InBitwuzla, ts, exact, limit, True, fresh_only=True)
                        bz_ran_full = True
            else:
                r = self.ask(InBitwuzla, ts, exact, limit, True)
                bz_ran_full = True

        # 2b. Rescue path: if `InBitwuzla` returned `unknown` on a QF_AUFBV query (array-lemma stall)
        #     or a generous-budget query (> MIDDLE_MS), try `pare-bv-sat(Ack)`!
        if r == "unknown" and ack_on and not ack_tried and (has_mem_or_uf or limit > MIDDLE_MS):
            r_l, vals = _try_lee_ack(limit, require_xor=False)
            if r_l == "sat":
                self.given = self.values_of[key] = vals
                r, primary_is_lee = "sat", True
                ACKERMANN_STATS["lee_rescued_sat"] += 1
            elif r_l == "unsat":
                r, primary_is_lee = "unsat", True
                ACKERMANN_STATS["lee_rescued_unsat"] += 1

        first = CLOCK.ms - start

        # 3. Strict 2-solver independent verification whenever primary returned `unsat`.
        if r == "unsat":
            rem = int(max(min(limit, CORE_MS), limit - CLOCK.ms + start))
            if primary_is_lee:
                r = self._verify_lee_unsat(ts, exact, rem, lee_ack, skip_orig_bz=bz_ran_full)
            else:
                r = self._second(ts, exact, rem)
            if r == "unsat" and lee_suspected_lie_sat:
                raise Disagreement("pare-bv-sat says sat (invalid model), Bitwuzla+Z3 say unsat")

        self.asked[key] = r, limit
        if text and r != "unknown":
            self._keep(text, ts, exact, limit, r, first, CLOCK.ms - start - first)
        return r

    def _text(self, ts, exact):
        """The question as it is looked up, or None if it is not."""
        if not _shared():
            return None
        try:
            return smtlib(ts, exact, True)
        except Unsupported:  # whoever asks will hear about it
            return None

    def _keep(self, text, ts, exact, limit, r, bz_ms, z3_ms):
        """For the next one who asks the same. A `sat` ends a proof attempt without Z3 being asked, but only what both say is kept. So it is asked now, and that
        costs the one who asked nothing. It gets the values that Bitwuzla found: if the facts can hold with those, they can hold, and there is little left to search."""
        note = [limit]
        if r == "sat":
            values = self.values(ts)
            note.append([values[t.val] for t in _in_order(ts) if t.op == "sym"])
            with CLOCK.apart():
                second = self.ask(InZ3, ts, exact, EASY_MS, False, values)
            if second != "sat":
                if second == "unsat":
                    print("solvers: Bitwuzla says sat, Z3 says unsat. The question counts as open and is not kept", file=sys.stderr)
                return
        smt_cache.put_many([(text, r, r, bz_ms, z3_ms, note)], MODE, _how())

    def _second_z3(self, ts, exact, limit, few=None, some=None):
        """Classic Z3 independent verification (with optional Bitwuzla core minimization)."""
        ACKERMANN_STATS["z3_fallback"] += 1
        if some is None:
            some = ts if few is None else [ts[i] for i in few]
        r = _agree(self.ask(InZ3, some, exact, min(limit, EASY_MS)))
        if r == "unknown" and limit > EASY_MS:
            if few is None and InBitwuzla in self.solvers:
                to, facts = self._terms(InBitwuzla, ts, exact)
                core = to.core(facts, min(limit, CORE_MS), weight(ts))
                some = [ts[i] for i in core] if core is not None else ts
            for blast, most in ((False, min(limit, CORE_MS)), (True, limit)):
                r = r if r != "unknown" else _agree(self.ask(InZ3, some, exact, most, blast))
        return r

    def _verify_lee_unsat(self, ts, exact, limit, ack, skip_orig_bz=False):
        """Independently verify a `pare-bv-sat` `unsat` verdict with Bitwuzla (or Z3 fallback)."""
        vmode = _ackermann_verify_mode()
        b = "unknown"
        if vmode == "ack" and ack is not None:
            b = _run_bitwuzla(ack.smt2, limit)
            if b == "sat":
                raise Disagreement("pare-bv-sat(Ack) says unsat, Bitwuzla(Ack) says sat")
            if b == "unsat":
                return "unsat"
            if not skip_orig_bz:
                b = self.ask(InBitwuzla, ts, exact, limit, True, fresh_only=True)
                if b == "sat":
                    raise Disagreement("pare-bv-sat(Ack) says unsat, Bitwuzla says sat")
                if b == "unsat":
                    return "unsat"
        else:
            if not skip_orig_bz:
                b = self.ask(InBitwuzla, ts, exact, limit, True, fresh_only=True)
                if b == "sat":
                    raise Disagreement("pare-bv-sat(Ack) says unsat, Bitwuzla says sat")
                if b == "unsat":
                    return "unsat"
            if vmode == "auto" and ack is not None and (ack.num_selects or ack.num_uf_calls):
                b = _run_bitwuzla(ack.smt2, limit)
                if b == "sat":
                    raise Disagreement("pare-bv-sat(Ack) says unsat, Bitwuzla(Ack) says sat")
                if b == "unsat":
                    return "unsat"
        return self._second_z3(ts, exact, limit)

    def _second(self, ts, exact, limit):
        """Independent second verifier for what InBitwuzla refuted (`unsat`).

        When `_ackermann_enabled()` is on, verifies `some` via `pare-bv-sat` on pure-`QF_BV`
        `Ack(some)` FIRST (eliminating slow Z3 on bounded-memory and pure-BV queries with zero
        trust placed in the Ackermannizer, since Bitwuzla already refuted the original QF_AUFBV
        formula), falling back seamlessly to `InZ3` on bailout or `unknown`.
        """
        few = self.solvers[InBitwuzla][0].few if InBitwuzla in self.solvers else None
        some = ts if few is None else [ts[i] for i in few]
        if _ackermann_enabled() and InZ3.check is _ORIG_INZ3_CHECK:
            ack = ackermann.ackermannize_terms(some, exact_tables=exact, own_numbers=True)
            if ack is not None:
                ACKERMANN_STATS["ack_lowered"] += 1
                r_lee, _ = _run_lee_text(ack.smt2, limit, want_model=False)
                if r_lee == "sat":
                    raise Disagreement("Bitwuzla says unsat, pare-bv-sat(Ack) says sat")
                if r_lee == "unsat":
                    ACKERMANN_STATS["lee_second_unsat"] += 1
                    return "unsat"
            else:
                ACKERMANN_STATS["ack_bailed"] += 1
        return self._second_z3(ts, exact, limit, few, some)

    def example(self, ts, exact):
        """Symbol name -> value for which all of these are 1, right after `refute` said sat. None if the answer is not only
        about symbols: what memory contains has no name, and an unknown table is not the real one."""
        if any(t.uses("select") or t.uses("lut") and not exact for t in ts) or self.given is None and InBitwuzla not in self.solvers:
            return None
        return self.values(ts)

    def values(self, ts):
        """The same for any question. With other memory or another table, they need not be an example."""
        if self.given is not None:
            return {t.val: self.given[t.val] for t in closure(ts) if t.op == "sym" and t.val in self.given}
        to, done = self.solvers[InBitwuzla]
        out = {}
        for t in closure(ts):
            if t.op == "sym":
                out[t.val] = to.value(done[t.id, False])
        return out


_ORIG_INZ3_CHECK = InZ3.check
_OURS = [(space, name, x) for space in (vars(sys.modules[__name__]), *map(vars, (Session, InBitwuzla, InZ3, Kept, Clock, Price, Again)))
         for name, x in space.items() if callable(x) or isinstance(x, staticmethod)]  # see `_untouched`

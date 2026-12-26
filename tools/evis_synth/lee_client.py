"""Persistent `pare-bv-sat --serve` client and independent dual-solver verifier.

Provides:
- `LeeClient`: persistent NDJSON client for `pare-bv-sat --serve --threads 1`
  supporting `solve_smt2`, `session_open`, `session_exec`, `session_batch`,
  and `session_close`.
- `solve_bitwuzla`: independent Bitwuzla SMT-LIB2 solver with wall-clock timing
  and model extraction.
- `solve_z3`: independent Z3 SMT-LIB2 solver with wall-clock timing and model
  extraction.
- `dual_verify_smt2`: strict dual-quorum verification (`pare-bv-sat` + Bitwuzla,
  and optional Z3) that raises `SoundnessError` on any verdict disagreement.
"""

from __future__ import annotations

import atexit
import ctypes
from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import re
import resource
import select
import shutil
import signal
import subprocess
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import bitwuzla as bz
import z3


class SoundnessError(RuntimeError):
    """Raised immediately if two independent solvers disagree (sat vs unsat)."""


@dataclass
class SolverReply:
    status: str  # "sat", "unsat", "unknown", "error"
    elapsed_ms: float
    model: Dict[str, int] = field(default_factory=dict)
    raw: Dict[str, Any] = field(default_factory=dict)


@dataclass
class DualVerifyResult:
    status: str  # "unsat", "sat", "unknown"
    lee_status: str
    bz_status: str
    z3_status: Optional[str]
    lee_ms: float
    bz_ms: float
    z3_ms: Optional[float]
    smt2_sha256: str
    model: Dict[str, int] = field(default_factory=dict)

    @property
    def dual_unsat(self) -> bool:
        others = [s for s in (self.bz_status, self.z3_status) if s is not None]
        if any(s == "sat" for s in others) or self.lee_status == "sat":
            return False
        # Strict 2-of-N independent quorum: pare-bv-sat UNSAT + at least one independent solver (Bitwuzla or Z3) UNSAT
        return self.lee_status == "unsat" and any(s == "unsat" for s in others)

    @property
    def dual_sat(self) -> bool:
        others = [s for s in (self.bz_status, self.z3_status) if s is not None]
        if any(s == "unsat" for s in others) or self.lee_status == "unsat":
            return False
        return self.lee_status == "sat" and any(s == "sat" for s in others)


def find_pare_bv_sat() -> str:
    env_bin = (os.environ.get("EVIS_PARE_BV_SAT") or "").strip()
    if env_bin and Path(env_bin).is_file():
        return env_bin
    for cand in (
        Path.home() / ".cache/evis-solvers/pare-bv-sat/bin/pare-bv-sat",
        Path("/tmp/pare-bv-sat/target/release/pare-bv-sat"),
    ):
        if cand.is_file() and os.access(cand, os.X_OK):
            return str(cand)
    found = shutil.which("pare-bv-sat")
    if found:
        return found
    raise FileNotFoundError("pare-bv-sat binary not found")


def _child_preexec() -> None:
    try:
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    except Exception:
        pass
    try:
        libc = ctypes.CDLL(None)
        libc.prctl(4, 0, 0, 0, 0)  # PR_SET_DUMPABLE = 0
        libc.prctl(1, signal.SIGKILL, 0, 0, 0)  # PR_SET_PDEATHSIG = SIGKILL
    except Exception:
        pass
    if os.getppid() == 1:
        os._exit(0)


def _parse_lee_model(raw_model: Any) -> Dict[str, int]:
    if not isinstance(raw_model, dict):
        return {}
    out: Dict[str, int] = {}
    for k, v in raw_model.items():
        name = k.strip("|")
        if isinstance(v, bool):
            out[name] = 1 if v else 0
        elif isinstance(v, int):
            out[name] = v
        elif isinstance(v, str):
            if v.startswith("0x") or v.startswith("0X"):
                out[name] = int(v, 16)
            elif v.startswith("#x"):
                out[name] = int(v[2:], 16)
            elif v.startswith("#b"):
                out[name] = int(v[2:], 2)
            elif v.isdigit():
                out[name] = int(v)
    return out


class LeeClient:
    """Persistent NDJSON client to `pare-bv-sat --serve --threads 1`."""

    def __init__(self, binary: Optional[str] = None, threads: int = 1):
        self.binary = binary or find_pare_bv_sat()
        self.threads = int(threads)
        self.proc: Optional[subprocess.Popen] = None
        self._buf = bytearray()
        self._registered = False

    def __enter__(self) -> "LeeClient":
        self._ensure()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _ensure(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            return
        self.close()
        self.proc = subprocess.Popen(
            [self.binary, "--serve", "--threads", str(self.threads)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
            preexec_fn=_child_preexec,
        )
        os.set_blocking(self.proc.stdin.fileno(), False)
        os.set_blocking(self.proc.stdout.fileno(), False)
        os.set_blocking(self.proc.stderr.fileno(), False)
        self._buf = bytearray()
        if not self._registered:
            atexit.register(self.close)
            self._registered = True

    def close(self) -> None:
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
            self._buf = bytearray()

    def request(self, obj: Dict[str, Any], deadline_s: float = 30.0) -> Dict[str, Any]:
        self._ensure()
        assert self.proc is not None
        payload = memoryview((json.dumps(obj, separators=(",", ":")) + "\n").encode("utf-8"))
        sent = 0
        deadline = time.monotonic() + deadline_s
        in_fd = self.proc.stdin.fileno()
        out_fd = self.proc.stdout.fileno()
        err_fd = self.proc.stderr.fileno()
        poll = select.poll()
        poll.register(in_fd, select.POLLOUT)
        poll.register(out_fd, select.POLLIN)
        poll.register(err_fd, select.POLLIN)

        while True:
            nl = self._buf.find(b"\n")
            if nl >= 0:
                line = bytes(self._buf[:nl])
                del self._buf[: nl + 1]
                return json.loads(line.decode("utf-8", "replace"))
            left = deadline - time.monotonic()
            if left <= 0:
                self.close()
                return {"ok": False, "error": "client_timeout"}
            for fd, ev in poll.poll(min(left, 0.2) * 1000.0):
                if fd == in_fd and (ev & select.POLLOUT):
                    try:
                        n = os.write(in_fd, payload[sent : sent + 65536])
                        sent += n
                        if sent >= len(payload):
                            poll.unregister(in_fd)
                    except BlockingIOError:
                        pass
                    except OSError as exc:
                        self.close()
                        return {"ok": False, "error": f"write_error: {exc}"}
                elif fd == out_fd and (ev & (select.POLLIN | select.POLLHUP)):
                    try:
                        chunk = os.read(out_fd, 65536)
                    except BlockingIOError:
                        chunk = b""
                    if not chunk:
                        self.close()
                        return {"ok": False, "error": "eof"}
                    self._buf.extend(chunk)
                elif fd == err_fd and (ev & select.POLLIN):
                    try:
                        os.read(err_fd, 65536)
                    except BlockingIOError:
                        pass

    def ping(self) -> Dict[str, Any]:
        return self.request({"cmd": "ping"}, deadline_s=5.0)

    def solve_smt2(
        self,
        smt2: str,
        timeout_ms: int = 5000,
        produce_model: bool = True,
        fraig: bool = True,
    ) -> SolverReply:
        t0 = time.monotonic()
        resp = self.request(
            {
                "cmd": "solve_smt2",
                "smt2": smt2,
                "timeout_ms": max(1, int(timeout_ms)),
                "produce_model": bool(produce_model),
                "fraig": bool(fraig),
                "emit_cuts": False,
                "max_threads": self.threads,
            },
            deadline_s=max(5.0, timeout_ms / 1000.0 + 3.0),
        )
        wall_ms = (time.monotonic() - t0) * 1000.0
        if not resp.get("ok"):
            return SolverReply("error", wall_ms, {}, resp)
        status = str(resp.get("status", "unknown"))
        model = _parse_lee_model(resp.get("model")) if status == "sat" else {}
        return SolverReply(status, float(resp.get("elapsed_ms", wall_ms)), model, resp)

    def session_open(self, base_smt2: str = "") -> Tuple[int, float, Dict[str, Any]]:
        t0 = time.monotonic()
        resp = self.request({"cmd": "session_open", "smt2": base_smt2}, deadline_s=15.0)
        if not resp.get("ok"):
            raise RuntimeError(f"session_open failed: {resp}")
        return int(resp["session_id"]), float(resp.get("elapsed_ms", (time.monotonic() - t0) * 1000.0)), resp

    def session_exec(
        self,
        session_id: int,
        smt2: str,
        timeout_ms: int = 5000,
        produce_model: bool = True,
    ) -> SolverReply:
        t0 = time.monotonic()
        resp = self.request(
            {
                "cmd": "session_exec",
                "session_id": int(session_id),
                "smt2": smt2,
                "timeout_ms": max(1, int(timeout_ms)),
                "produce_model": bool(produce_model),
            },
            deadline_s=max(5.0, timeout_ms / 1000.0 + 3.0),
        )
        wall_ms = (time.monotonic() - t0) * 1000.0
        if not resp.get("ok"):
            return SolverReply("error", wall_ms, {}, resp)
        results = resp.get("results") or []
        if not results:
            return SolverReply("ok", float(resp.get("elapsed_ms", wall_ms)), {}, resp)
        last = results[-1]
        status = str(last.get("status", "unknown"))
        model = _parse_lee_model(last.get("model")) if status == "sat" else {}
        return SolverReply(status, float(resp.get("elapsed_ms", wall_ms)), model, resp)

    def session_batch(
        self,
        session_id: int,
        queries: Sequence[str],
        timeout_ms: int = 5000,
        produce_model: bool = False,
    ) -> Tuple[List[SolverReply], float]:
        t0 = time.monotonic()
        resp = self.request(
            {
                "cmd": "session_batch",
                "session_id": int(session_id),
                "queries": list(queries),
                "timeout_ms": max(1, int(timeout_ms)),
                "produce_model": bool(produce_model),
            },
            deadline_s=max(10.0, len(queries) * (timeout_ms / 1000.0) + 5.0),
        )
        wall_ms = (time.monotonic() - t0) * 1000.0
        if not resp.get("ok"):
            raise RuntimeError(f"session_batch failed: {resp}")
        out: List[SolverReply] = []
        for item in resp.get("results", []):
            st = str(item.get("status", "unknown"))
            m = _parse_lee_model(item.get("model")) if st == "sat" else {}
            out.append(SolverReply(st, float(item.get("elapsed_ms", 0.0)), m, item))
        return out, float(resp.get("elapsed_ms", wall_ms))

    def session_close(self, session_id: int) -> None:
        self.request({"cmd": "session_close", "session_id": int(session_id)}, deadline_s=5.0)


def solve_bitwuzla(
    smt2: str,
    timeout_ms: int = 10000,
    produce_model: bool = True,
    sat_solver: Optional[str] = None,
) -> SolverReply:
    """Solve an SMT-LIB2 string with Bitwuzla (supports QF_BV and QF_AUFBV)."""
    t0 = time.monotonic()
    opts = bz.Options()
    opts.set(bz.Option.TIME_LIMIT_PER, max(1, int(timeout_ms)))
    if produce_model:
        opts.set(bz.Option.PRODUCE_MODELS, True)
    if sat_solver:
        try:
            opts.set(bz.Option.SAT_SOLVER, sat_solver)
        except Exception:
            pass
    tm = bz.TermManager()
    parser = bz.Parser(tm, opts, "smt2")
    # Strip trailing (check-sat) so we drive check_sat explicitly and extract model cleanly
    cleaned = re.sub(r"\(\s*check-sat\s*\)\s*$", "", smt2.strip())
    end = time.monotonic() + timeout_ms / 1000.0
    timed_out = False

    def over() -> bool:
        nonlocal timed_out
        if time.monotonic() > end:
            timed_out = True
        return timed_out

    parser.configure_terminator(over)
    try:
        parser.parse(cleaned, True, False)
    except Exception as exc:
        if timed_out:
            return SolverReply("unknown", (time.monotonic() - t0) * 1000.0, {}, {"reason": "parse_timeout"})
        return SolverReply("error", (time.monotonic() - t0) * 1000.0, {}, {"error": str(exc)})
    if timed_out:
        return SolverReply("unknown", (time.monotonic() - t0) * 1000.0)
    parser.configure_terminator(lambda: False)
    solver = parser.bitwuzla()
    res = solver.check_sat()
    status = {bz.Result.SAT: "sat", bz.Result.UNSAT: "unsat"}.get(res, "unknown")
    model: Dict[str, int] = {}
    if status == "sat" and produce_model:
        for t in parser.get_declared_funs():
            s = t.sort()
            sym = t.symbol().strip("|")
            if s.is_bv():
                model[sym] = int(solver.get_value(t).value(10))
            elif s.is_bool():
                model[sym] = 1 if solver.get_value(t).value() else 0
    return SolverReply(status, (time.monotonic() - t0) * 1000.0, model)


def solve_z3(
    smt2: str,
    timeout_ms: int = 10000,
    produce_model: bool = True,
) -> SolverReply:
    """Solve an SMT-LIB2 string with Z3 (supports QF_BV and QF_AUFBV)."""
    t0 = time.monotonic()
    m = re.match(r"\s*\(set-logic\s+([A-Za-z0-9_]+)\)", smt2)
    logic = m.group(1) if m else None
    ctx = z3.Context()
    solver = z3.SolverFor(logic, ctx=ctx) if logic in ("QF_BV", "QF_ABV", "QF_UFBV", "QF_AUFBV") else z3.Solver(ctx=ctx)
    solver.set(timeout=max(1, int(timeout_ms)))
    try:
        solver.from_string(smt2)
    except z3.Z3Exception as exc:
        if "timeout" in str(exc).lower() or "canceled" in str(exc).lower():
            return SolverReply("unknown", (time.monotonic() - t0) * 1000.0)
        return SolverReply("error", (time.monotonic() - t0) * 1000.0, {}, {"error": str(exc)})
    res = solver.check()
    status = str(res)
    model: Dict[str, int] = {}
    if status == "sat" and produce_model:
        zm = solver.model()
        for d in zm.decls():
            if d.arity() == 0:
                val = zm[d]
                if z3.is_bv_value(val):
                    model[d.name()] = val.as_long()
                elif z3.is_true(val):
                    model[d.name()] = 1
                elif z3.is_false(val):
                    model[d.name()] = 0
    return SolverReply(status, (time.monotonic() - t0) * 1000.0, model)


def dual_verify_smt2(
    smt2: str,
    lee: Optional[LeeClient] = None,
    timeout_ms: int = 10000,
    include_z3: bool = False,
    produce_model: bool = True,
) -> DualVerifyResult:
    """Verify a pure-QF_BV SMT-LIB2 query with BOTH `pare-bv-sat` AND `Bitwuzla` (+ optional Z3).

    Raises `SoundnessError` on any sat/unsat disagreement between solvers.
    """
    sha = hashlib.sha256(smt2.encode("utf-8")).hexdigest()
    own_lee = lee is None
    client = lee or LeeClient()
    try:
        l_rep = client.solve_smt2(smt2, timeout_ms=timeout_ms, produce_model=produce_model, fraig=True)
    finally:
        if own_lee:
            client.close()
    b_sat = "kissat" if smt2.count("(bvxor ") >= 32 else None
    b_rep = solve_bitwuzla(smt2, timeout_ms=timeout_ms, produce_model=produce_model, sat_solver=b_sat)
    need_z3 = include_z3 or b_rep.status not in ("sat", "unsat")
    z_rep = solve_z3(smt2, timeout_ms=timeout_ms, produce_model=produce_model) if need_z3 else None

    decided = {r for r in (l_rep.status, b_rep.status, z_rep.status if z_rep else None) if r in ("sat", "unsat")}
    if len(decided) > 1:
        raise SoundnessError(
            f"SOUNDNESS ALARM ({sha[:12]}): lee={l_rep.status}, bitwuzla={b_rep.status}, "
            f"z3={z_rep.status if z_rep else None}"
        )

    peers = [r for r in (b_rep.status, z_rep.status if z_rep else None) if r is not None]
    if l_rep.status == "unsat" and any(p == "unsat" for p in peers):
        status = "unsat"
    elif l_rep.status == "sat" and any(p == "sat" for p in peers):
        status = "sat"
    else:
        status = "unknown"

    model = l_rep.model or b_rep.model or (z_rep.model if z_rep else {})
    return DualVerifyResult(
        status=status,
        lee_status=l_rep.status,
        bz_status=b_rep.status,
        z3_status=z_rep.status if z_rep else None,
        lee_ms=l_rep.elapsed_ms,
        bz_ms=b_rep.elapsed_ms,
        z3_ms=z_rep.elapsed_ms if z_rep else None,
        smt2_sha256=sha,
        model=model,
    )

#!/usr/bin/env python3
"""Wave 5: Lee-SAT (`pare-bv-sat`) production 2-of-N dual-quorum integration & soundness tests.

    python3 -B tools/evis_slot.py --slots 2 -- python3 -B tools/test_evis_lee_sat.py

Covers:
  1. Durable binary discovery (`~/.cache/evis-solvers/pare-bv-sat/bin/pare-bv-sat`), `EVIS_PARE_BV_SAT`,
     `EVIS_LEE_SAT=0|1|auto`, `--threads 1` enforcement (no thread oversubscription), and `PR_SET_PDEATHSIG`
     zero-orphan / zero-zombie cleanup on close, timeout, and abrupt `SIGKILL`.
  2. Adversarial mutants (`bvxor->bvor`, flipped bits, off-by-one shift, dropped carry, signed-vs-unsigned,
     huge >100KB XOR mutant): `pare-bv-sat` MUST return `sat` and NEVER `unsat`.
  3. Lying-peer & fault-injection soundness:
       - Fake `pare-bv-sat` returning bogus `unsat` on a `sat` query -> fail closed (`proved=False`, disagreement).
       - Fake `pare-bv-sat` returning bogus `sat` + bogus model on an `unsat` query -> fail closed (disagreement).
       - Fake `pare-bv-sat` returning `unknown`, crashing (`exit 1`), or emitting garbage -> seamless fallback to
         `Bitwuzla + Z3/Yices2` without losing any valid proof.
       - Single `unsat` alone NEVER passes (strict 2-of-N independence).
  4. Mixed logics (`QF_FP`, `QF_ABV`, `QF_UFBV`, `QF_AUFBV`, `bvsmod`) cleanly bypass or fall back with zero errors.
  5. Deterministic cache fingerprints & `solver_versions()` (`EVIS_LEE_SAT=0` vs `1`/`auto` vs modified binary).
  6. Layer-1 (`pare_contract/solvers.py`) pure-BV XOR acceleration, deterministic `CLOCK` parity across
     `EVIS_SOLVER_SERIAL=0|1`, lying-peer disagreement alarm, and seamless Bitwuzla fallback.
"""
from __future__ import annotations

import json
import os
import signal
import stat
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

TOOLS = Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import z3 as z  # noqa: E402
from evis_cache import config as cache_config  # noqa: E402
from pare_contract import solver_pool as l1_pool, solvers as l1_solvers, verify as l1_verify  # noqa: E402
from pare_x86_core import solver  # noqa: E402
from pare_x86_core.solver import bv  # noqa: E402

YES = ("unsat", "unsat")
NO = ("sat", "sat")


def _descendant_pids(root_pid: int) -> set[int]:
    out: set[int] = set()
    stack = [root_pid]
    while stack:
        pid = stack.pop()
        task_dir = Path(f"/proc/{pid}/task")
        if not task_dir.exists():
            continue
        for t in task_dir.iterdir():
            try:
                kids = [int(x) for x in (t / "children").read_text().split() if x.isdigit()]
            except OSError:
                kids = []
            for k in kids:
                if k not in out:
                    out.add(k)
                    stack.append(k)
    return out


def _write_stub_lee(folder: Path, name: str, py_body: str) -> str:
    path = folder / name
    path.write_text(f"#!{sys.executable}\n{py_body}")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return str(path)


def _make_large_xor_qfbv(rounds: int = 900, broken: bool = False) -> str:
    lines = [
        "(set-logic QF_BV)",
        "(declare-fun |x| () (_ BitVec 64))",
        "(declare-fun |y| () (_ BitVec 64))",
        "(define-fun a0 () (_ BitVec 64) (bvxor |x| |y|))",
        "(define-fun b0 () (_ BitVec 64) (bvxor |y| |x|))",
    ]
    for i in range(1, rounds + 1):
        c = f"(_ bv{(0x9E3779B97F4A7C15 * i) & ((1 << 64) - 1)} 64)"
        sh = f"(_ bv{(i % 13) + 1} 64)"
        lines.append(f"(define-fun a{i} () (_ BitVec 64) (bvxor (bvshl a{i - 1} {sh}) (bvxor a{i - 1} {c})))")
        if broken and i == rounds // 2:
            c_bad = f"(_ bv{((0x9E3779B97F4A7C15 * i) ^ 1) & ((1 << 64) - 1)} 64)"
            lines.append(f"(define-fun b{i} () (_ BitVec 64) (bvxor (bvshl b{i - 1} {sh}) (bvxor b{i - 1} {c_bad})))")
        else:
            lines.append(f"(define-fun b{i} () (_ BitVec 64) (bvxor (bvshl b{i - 1} {sh}) (bvxor b{i - 1} {c})))")
    lines.append(f"(assert (distinct a{rounds} b{rounds}))")
    lines.append("(check-sat)")
    return "\n".join(lines) + "\n"


def _engine_family(solver_name: str) -> str:
    return solver_name.split(":", 1)[0]


class TestLeeSatDiscoveryAndLifecycle(unittest.TestCase):
    def setUp(self):
        solver.close_workers()

    def tearDown(self):
        solver.close_workers()

    def test_durable_binary_discovery_env_overrides_and_modes(self):
        lbin = solver.lee_sat_binary()
        self.assertIsNotNone(lbin, "expected installed pare-bv-sat in ~/.cache/evis-solvers/pare-bv-sat/bin/pare-bv-sat")
        self.assertTrue(os.access(lbin, os.X_OK))
        self.assertEqual(lbin, cache_config.lee_sat_binary())
        ver = solver.lee_sat_version()
        self.assertIsNotNone(ver)
        self.assertTrue(ver.startswith("pare-bv-sat "), ver)
        self.assertEqual(ver, cache_config.lee_sat_version())

        small_qfbv = "(set-logic QF_BV)\n(declare-const x (_ BitVec 32))\n(assert (distinct x x))\n(check-sat)\n"
        huge_qfbv = _make_large_xor_qfbv(rounds=900)
        bvmul_qfbv = (
            "(set-logic QF_BV)\n"
            "(declare-const a (_ BitVec 16))\n(declare-const b (_ BitVec 16))\n"
            "(define-fun m1 () (_ BitVec 16) (bvmul a (_ bv3 16)))\n"
            "(define-fun m2 () (_ BitVec 16) (bvmul b (_ bv5 16)))\n"
            "(define-fun m3 () (_ BitVec 16) (bvmul m1 (_ bv7 16)))\n"
            "(define-fun m4 () (_ BitVec 16) (bvmul m2 (_ bv11 16)))\n"
            "(assert (distinct (bvadd m3 m4) (bvadd (bvmul a (_ bv21 16)) (bvmul b (_ bv55 16)))))\n"
            "(check-sat)\n"
        )
        # Large >=50KB LUT/shuffle-like query (low XOR density, high ITE count like base32)
        large_lut_lines = ["(set-logic QF_BV)", "(declare-const x (_ BitVec 8))", "(define-fun a0 () (_ BitVec 8) x)"]
        for i in range(1, 1000):
            large_lut_lines.append(f"(define-fun a{i} () (_ BitVec 8) (ite (= a{i - 1} (_ bv{i & 255} 8)) (_ bv{(i * 7) & 255} 8) a{i - 1}))")
        large_lut_lines += ["(assert (distinct a999 a999))", "(check-sat)"]
        large_lut = "\n".join(large_lut_lines) + "\n"
        self.assertGreater(len(large_lut), 50_000)

        # EVIS_LEE_SAT=auto/1 activates true symmetric 2-of-4 Best-2 routing on pure QF_BV under EVIS_SECOND_SOLVER=auto
        ybin = solver.yices2_binary()
        for mode in ("auto", "1"):
            p_small = solver.route_query(small_qfbv, yices_bin=ybin, lee_bin=lbin, lee_mode=mode, second_mode="auto")
            self.assertTrue(p_small["use_lee"])
            self.assertEqual(p_small["bucket"], "small_plain")
            self.assertEqual(p_small["primary"], ("bz", "lee"))
            self.assertEqual(p_small["hedge_ms"][0], 120)
            if ybin:
                self.assertEqual(p_small["order"], ("bz", "lee", "yices", "z3"))

            med_xor = _make_large_xor_qfbv(rounds=80)
            p_sxor = solver.route_query(med_xor, yices_bin=ybin, lee_bin=lbin, lee_mode=mode, second_mode="auto")
            self.assertEqual(p_sxor["bucket"], "small_xor")
            self.assertEqual(p_sxor["primary"], ("bz", "lee"))
            if ybin:
                self.assertEqual(p_sxor["order"], ("bz", "lee", "z3", "yices"))

            p_mul = solver.route_query(bvmul_qfbv, yices_bin=ybin, lee_bin=lbin, lee_mode=mode, second_mode="auto")
            self.assertTrue(p_mul["use_lee"])
            self.assertEqual(p_mul["bucket"], "small_bvmul")
            if ybin:
                self.assertEqual(p_mul["primary"], ("yices", "z3"))
                self.assertEqual(p_mul["order"], ("yices", "z3", "lee", "bz"))

            p_huge = solver.route_query(huge_qfbv, yices_bin=ybin, lee_bin=lbin, lee_mode=mode, second_mode="auto")
            self.assertTrue(p_huge["use_lee"])
            self.assertEqual(p_huge["bucket"], "large_xor")
            if ybin:
                self.assertEqual(p_huge["primary"], ("lee", "yices"))
                self.assertEqual(p_huge["order"], ("lee", "yices", "bz", "z3"))

            p_lut = solver.route_query(large_lut, yices_bin=ybin, lee_bin=lbin, lee_mode=mode, second_mode="auto")
            self.assertTrue(p_lut["use_lee"])
            self.assertEqual(p_lut["bucket"], "large_plain")
            if ybin:
                self.assertEqual(p_lut["primary"], ("yices", "bz"))
                self.assertEqual(p_lut["order"], ("yices", "bz", "lee", "z3"))

        # EVIS_LEE_SAT=0 cleanly disables Lee-SAT while keeping symmetric 2-of-3 across {bz, yices, z3}!
        p_off = solver.route_query(small_qfbv, yices_bin=ybin, lee_bin=lbin, lee_mode="0", second_mode="auto")
        self.assertFalse(p_off["use_lee"])
        self.assertNotIn("lee", p_off["order"])
        if ybin:
            self.assertEqual(p_off["quorum_mode"], "symmetric_2of3")
            p_mul_off = solver.route_query(bvmul_qfbv, yices_bin=ybin, lee_bin=lbin, lee_mode="0", second_mode="auto")
            self.assertEqual(p_mul_off["primary"], ("yices", "z3"))
            self.assertEqual(p_mul_off["order"], ("yices", "z3", "bz"))

        # Explicit EVIS_SECOND_SOLVER overrides pin the requested pair
        p_pin_z3 = solver.route_query(bvmul_qfbv, yices_bin=ybin, lee_bin=lbin, lee_mode="1", second_mode="z3")
        self.assertEqual(p_pin_z3["order"], ("bz", "z3"))
        self.assertEqual(p_pin_z3["quorum_mode"], "pin_z3")
        p_pin_lee = solver.route_query(bvmul_qfbv, yices_bin=ybin, lee_bin=lbin, lee_mode="1", second_mode="lee")
        self.assertEqual(p_pin_lee["order"], ("bz", "lee", "z3"))
        self.assertEqual(p_pin_lee["pin_second"], "lee")
        if ybin:
            p_pin_y = solver.route_query(bvmul_qfbv, yices_bin=ybin, lee_bin=lbin, lee_mode="1", second_mode="yices2")
            self.assertEqual(p_pin_y["order"], ("bz", "yices", "z3"))
            self.assertEqual(p_pin_y["pin_second"], "yices")

        # Missing EVIS_PARE_BV_SAT falls back cleanly
        with mock.patch.dict(os.environ, {"EVIS_PARE_BV_SAT": "/nonexistent/pare-bv-sat", "EVIS_LEE_SAT": "1"}):
            self.assertIsNone(solver.lee_sat_binary())
            self.assertIsNone(solver.lee_sat_version())
            p_miss = solver.route_query(small_qfbv)
            self.assertFalse(p_miss["use_lee"])

    def test_threads_one_enforced_and_zero_orphans_on_close_timeout_and_sigkill(self):
        before = _descendant_pids(os.getpid())
        x, y = z.BitVecs("x y", 32)
        q_ok = solver.Printer().query(z.Not((x ^ y) + ((x & y) << 1) == x + y))

        with mock.patch.dict(os.environ, {"EVIS_NO_PROOF_CACHE": "1", "EVIS_LEE_SAT": "1", "EVIS_SECOND_SOLVER": "auto"}):
            solver.close_workers()
            r = solver._judge(q_ok, 15000)
            self.assertEqual(tuple(r["answers"]), YES, r)
            self.assertIn("pare-bv-sat", r["solvers"], r)
            self.assertEqual(len({_engine_family(s) for s in r["solvers"]}), 2, r)

            (worker,) = solver._WORKERS
            desc = _descendant_pids(worker.process.pid)
            lee_pids = []
            for pid in desc:
                try:
                    cmdline = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
                except OSError:
                    continue
                if cmdline and b"pare-bv-sat" in cmdline[0]:
                    lee_pids.append((pid, [a.decode("utf-8", "replace") for a in cmdline if a]))
            self.assertEqual(len(lee_pids), 1, f"expected 1 live pare-bv-sat child, got {lee_pids}")
            lpid, lcmd = lee_pids[0]
            self.assertIn("--serve", lcmd)
            self.assertIn("--threads", lcmd)
            self.assertEqual(lcmd[lcmd.index("--threads") + 1], "1", f"must enforce --threads 1: {lcmd}")
            # Verify single OS thread in pare-bv-sat (no thread oversubscription)
            threads_count = len(list(Path(f"/proc/{lpid}/task").iterdir()))
            self.assertEqual(threads_count, 1, f"pare-bv-sat spawned {threads_count} threads with --threads 1")

            # 1. Clean close_workers() leaves zero descendants
            solver.close_workers()
            until = time.monotonic() + 5.0
            while (_descendant_pids(os.getpid()) - before) and time.monotonic() < until:
                time.sleep(0.05)
            self.assertEqual(_descendant_pids(os.getpid()) - before, set())

            # 2. Timeout on genuinely hard 128-bit semiprime factoring query leaves zero orphans and worker stays usable
            a, b = z.BitVecs("a b", 64)
            wide = lambda v: z.ZeroExt(64, v)  # noqa: E731
            # 128-bit product of two large primes (cannot be refuted by intervals or solved in 150ms)
            p1, p2 = 0xFFFFFFFB, 0xFFFFFFF1
            q_hard = solver.Printer().query(
                z.And(wide(a) * wide(b) == bv((p1 * p2) ^ 2, 128), z.UGT(a, bv(0x10000000, 64)), z.UGT(b, bv(0x10000000, 64)))
            )
            r_to = solver._judge(q_hard, 150)
            self.assertNotEqual(tuple(r_to["answers"]), YES)
            self.assertEqual(tuple(solver._judge(q_ok, 15000)["answers"]), YES)

            # 3. Abrupt SIGKILL of supervisor immediately kills pare-bv-sat via PR_SET_PDEATHSIG
            (worker2,) = solver._WORKERS
            grandkids = _descendant_pids(worker2.process.pid)
            self.assertGreaterEqual(len(grandkids), 2)
            os.kill(worker2.process.pid, signal.SIGKILL)
            worker2.process.wait(timeout=5)
            worker2.close()
            until = time.monotonic() + 5.0
            still_alive = set()
            while time.monotonic() < until:
                still_alive = {p for p in grandkids if Path(f"/proc/{p}/stat").exists()}
                if not still_alive:
                    break
                time.sleep(0.05)
            self.assertEqual(still_alive, set(), f"orphan processes survived SIGKILL: {still_alive}")


class TestLeeSatAdversarialMutantsAndSoundness(unittest.TestCase):
    def setUp(self):
        solver.close_workers()

    def tearDown(self):
        solver.close_workers()

    def test_adversarial_mutants_always_sat_never_unsat(self):
        """Adversarial bit-vector mutants (bvxor->bvor, flipped bits, off-by-one shift, etc.) MUST be `sat`."""
        x, y, w = z.BitVecs("x y w", 32)
        valid = [
            ("add_xor_and", (x ^ y) + ((x & y) << 1) == x + y),
            ("blend_mux_xor", ((x & ~w) | (y & w)) == (x ^ (w & (x ^ y)))),
            ("rot_inv", z.LShR(x, 7) | (x << 25) == z.Concat(z.Extract(6, 0, x), z.Extract(31, 7, x))),
            ("sub_ident", (x - y) + y == x),
        ]
        mutants = [
            ("bvxor_to_bvor", (x | y) + ((x & y) << 1) == x + y),
            ("flipped_lsb", (x ^ y) == ((x ^ y) ^ bv(1, 32))),
            ("flipped_msb", (x ^ y) == ((x ^ y) ^ bv(1 << 31, 32))),
            ("off_by_one_shift", z.LShR(x, 4) == z.LShR(x, 3)),
            ("dropped_carry", (x ^ y) + (x & y) == x + y),
            ("signed_vs_unsigned", z.ULT(x, y) == (x < y)),
            ("blend_corrupted", ((x & ~w) | (y & w)) == (x ^ (w & (x | y)))),
        ]

        # Directly verify pare-bv-sat itself returns `sat` on every mutant and `unsat` on every identity!
        lbin = solver.lee_sat_binary()
        proc = subprocess.Popen(
            [lbin, "--serve", "--threads", "1"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        try:
            for name, claim in valid:
                q = solver.Printer().query(z.Not(claim))
                proc.stdin.write(json.dumps({"cmd": "solve_smt2", "smt2": q, "timeout_ms": 5000, "produce_model": True, "max_threads": 1}) + "\n")
                proc.stdin.flush()
                resp = json.loads(proc.stdout.readline())
                self.assertEqual(resp.get("status"), "unsat", (name, resp))
            for name, claim in mutants:
                q = solver.Printer().query(z.Not(claim))
                proc.stdin.write(json.dumps({"cmd": "solve_smt2", "smt2": q, "timeout_ms": 5000, "produce_model": True, "max_threads": 1}) + "\n")
                proc.stdin.flush()
                resp = json.loads(proc.stdout.readline())
                self.assertEqual(resp.get("status"), "sat", f"pare-bv-sat failed to catch mutant {name}: {resp}")
                self.assertIn("model", resp)
        finally:
            for s in (proc.stdin, proc.stdout, proc.stderr):
                if s:
                    s.close()
            proc.wait(timeout=5)

        # Verify through full 2-of-N production quorum in both parallel and serial modes!
        for serial in ("0", "1"):
            with mock.patch.dict(os.environ, {"EVIS_NO_PROOF_CACHE": "1", "EVIS_LEE_SAT": "1", "EVIS_SECOND_SOLVER": "auto", "EVIS_SOLVER_SERIAL": serial}):
                solver.close_workers()
                for name, claim in valid:
                    r = solver._judge(solver.Printer().query(z.Not(claim)), 15000)
                    self.assertEqual(tuple(r["answers"]), YES, (serial, name, r))
                    self.assertEqual(len({_engine_family(s) for s in r["solvers"]}), 2, r)
                for name, claim in mutants:
                    r = solver._judge(solver.Printer().query(z.Not(claim)), 15000)
                    self.assertEqual(tuple(r["answers"]), NO, (serial, name, r))

        # Huge >100KB XOR valid & adversarial mutant
        with mock.patch.dict(os.environ, {"EVIS_NO_PROOF_CACHE": "1", "EVIS_LEE_SAT": "1", "EVIS_SECOND_SOLVER": "auto"}):
            solver.close_workers()
            r_u = solver._judge(_make_large_xor_qfbv(rounds=900, broken=False), 20000)
            self.assertEqual(tuple(r_u["answers"]), YES, r_u)
            self.assertIn("pare-bv-sat", r_u["solvers"], r_u)
            self.assertEqual(len({_engine_family(s) for s in r_u["solvers"]}), 2, r_u)
            r_s = solver._judge(_make_large_xor_qfbv(rounds=900, broken=True), 20000)
            self.assertEqual(tuple(r_s["answers"]), NO, r_s)

    def test_lying_lee_sat_triggers_disagreement_and_fails_closed(self):
        """A buggy `pare-bv-sat` lying `unsat` on a `sat` query or `sat` on an `unsat` query MUST fail closed."""
        x = z.BitVec("x", 8)
        q_sat = solver.Printer().query(x == bv(7, 8))
        q_unsat = solver.Printer().query(z.And(x == bv(7, 8), x == bv(8, 8)))

        with tempfile.TemporaryDirectory() as td:
            # Lie #1: fake pare-bv-sat always returns `unsat` -> MUST fail on `sat` query!
            lie_unsat = _write_stub_lee(
                Path(td), "lee-lie-unsat",
                "import json, sys\n"
                "for line in sys.stdin:\n"
                "    if not line.strip(): continue\n"
                "    print(json.dumps({'ok': True, 'status': 'unsat', 'elapsed_ms': 0.1}), flush=True)\n",
            )
            with mock.patch.dict(os.environ, {"EVIS_NO_PROOF_CACHE": "1", "EVIS_LEE_SAT": "1", "EVIS_SECOND_SOLVER": "auto", "EVIS_PARE_BV_SAT": lie_unsat}):
                solver.close_workers()
                out = solver.decide([("bad_sat", q_sat)], jobs=1, budget_ms=10000)
                self.assertFalse(out["proved"])
                self.assertIn("bad_sat", out["failed"])
                self.assertEqual(set(out["failed"]["bad_sat"]), {"sat", "unsat"})

            # Lie #2: fake pare-bv-sat returns `sat` with a bogus model on an `unsat` query -> MUST fail closed!
            lie_sat = _write_stub_lee(
                Path(td), "lee-lie-sat",
                "import json, sys\n"
                "for line in sys.stdin:\n"
                "    if not line.strip(): continue\n"
                "    print(json.dumps({'ok': True, 'status': 'sat', 'elapsed_ms': 0.1, 'model': {'x': '0x07'}}), flush=True)\n",
            )
            with mock.patch.dict(os.environ, {"EVIS_NO_PROOF_CACHE": "1", "EVIS_LEE_SAT": "1", "EVIS_SECOND_SOLVER": "auto", "EVIS_PARE_BV_SAT": lie_sat}):
                solver.close_workers()
                out = solver.decide([("unsat_claim", q_unsat)], jobs=1, budget_ms=10000)
                self.assertFalse(out["proved"])
                self.assertIn("unsat_claim", out["failed"])
                self.assertEqual(set(out["failed"]["unsat_claim"]), {"sat", "unsat"})

            # Lie #3: single-solver `unsat` alone (pare-bv-sat says `unsat`, Bitwuzla & Peer time out) NEVER proves!
            a, b = z.BitVecs("a b", 64)
            wide = lambda v: z.ZeroExt(64, v)  # noqa: E731
            p1, p2 = 0xFFFFFFFB, 0xFFFFFFF1
            q_timeout = solver.Printer().query(
                z.And(wide(a) * wide(b) == bv((p1 * p2) ^ 2, 128), z.UGT(a, bv(0x10000000, 64)), z.UGT(b, bv(0x10000000, 64)))
            )
            with mock.patch.dict(os.environ, {"EVIS_NO_PROOF_CACHE": "1", "EVIS_LEE_SAT": "1", "EVIS_SECOND_SOLVER": "auto", "EVIS_PARE_BV_SAT": lie_unsat}):
                solver.close_workers()
                out = solver.decide([("single_unsat_only", q_timeout)], jobs=1, budget_ms=200)
                self.assertFalse(out["proved"])
                self.assertIn("single_unsat_only", out["failed"])
                self.assertNotEqual(out["failed"]["single_unsat_only"], YES)

    def test_crashing_or_unknown_lee_sat_falls_back_seamlessly_to_bitwuzla_and_peer(self):
        """If `pare-bv-sat` returns `unknown`, crashes, or outputs garbage, `{Bitwuzla, Z3/Yices2}` proves seamlessly."""
        x, y = z.BitVecs("x y", 16)
        q_unsat = solver.Printer().query(z.Not((x ^ y) + ((x & y) << 1) == x + y))
        q_sat = solver.Printer().query(z.Not((x ^ y) + (x & y) == x + y))

        with tempfile.TemporaryDirectory() as td:
            stubs = [
                ("unknown", "import json, sys\nfor line in sys.stdin:\n    print(json.dumps({'ok': True, 'status': 'unknown', 'elapsed_ms': 0.1}), flush=True)\n"),
                ("crash", "import sys\nsys.exit(42)\n"),
                ("garbage", "import sys\nfor line in sys.stdin:\n    print('NOT_JSON{{{', flush=True)\n"),
            ]
            for label, body in stubs:
                with self.subTest(stub=label):
                    stub_path = _write_stub_lee(Path(td), f"lee-{label}", body)
                    with mock.patch.dict(os.environ, {"EVIS_NO_PROOF_CACHE": "1", "EVIS_LEE_SAT": "1", "EVIS_SECOND_SOLVER": "auto", "EVIS_PARE_BV_SAT": stub_path}):
                        solver.close_workers()
                        r_u = solver._judge(q_unsat, 15000)
                        self.assertEqual(tuple(r_u["answers"]), YES, (label, r_u))
                        self.assertNotIn("pare-bv-sat", r_u["solvers"], (label, r_u))
                        self.assertEqual(len({_engine_family(s) for s in r_u["solvers"]}), 2, r_u)
                        r_s = solver._judge(q_sat, 15000)
                        self.assertEqual(tuple(r_s["answers"]), NO, (label, r_s))

    def test_mixed_logics_and_unsupported_ops_cleanly_bypass_lee_sat(self):
        """pare-bv-sat 942ac3d solves QF_ABV/QF_UFBV/QF_AUFBV & bvsmod with 2-solver quorum; QF_FP, array extensionality, and >64 sites bypass/fall back to {bz, z3}."""
        arr = z.Array("m", z.BitVecSort(8), z.BitVecSort(8))
        fn = z.Function("f", z.BitVecSort(16), z.BitVecSort(16))
        x, y = z.BitVecs("x y", 16)
        q_abv = solver.Printer().query(z.Select(z.Store(arr, bv(3, 8), bv(9, 8)), bv(3, 8)) != bv(9, 8))
        q_abv_sat = solver.Printer().query(z.Select(z.Store(arr, bv(3, 8), bv(9, 8)), bv(4, 8)) != bv(9, 8))
        q_ufbv = solver.Printer().query(z.And(x == y, fn(x) != fn(y)))
        q_ufbv_sat = solver.Printer().query(z.And(x != y, fn(x) != fn(y)))
        q_aufbv = "(set-logic QF_AUFBV)\n(declare-const m (Array (_ BitVec 8) (_ BitVec 8)))\n(declare-fun f ((_ BitVec 8)) (_ BitVec 8))\n(assert (distinct (f (select (store m #x01 #x02) #x01)) (f #x02)))\n(check-sat)\n"
        q_fp = "(set-logic QF_FP)\n(declare-const a Float32)\n(assert (fp.eq a a))\n(check-sat)\n"
        q_bvsmod = "(set-logic QF_BV)\n(declare-const x (_ BitVec 8))\n(assert (distinct (bvsmod x #x01) #x00))\n(check-sat)\n"
        q_bvsmod_sat = "(set-logic QF_BV)\n(declare-const x (_ BitVec 8))\n(assert (= (bvsmod x #x03) #x02))\n(check-sat)\n"
        q_arr_ext = (
            "(set-logic QF_ABV)\n"
            "(declare-const m1 (Array (_ BitVec 8) (_ BitVec 8)))\n"
            "(declare-const m2 (Array (_ BitVec 8) (_ BitVec 8)))\n"
            "(declare-const a (_ BitVec 8))\n"
            "(assert (= m1 m2))\n"
            "(assert (distinct (select m1 a) (select m2 a)))\n"
            "(check-sat)\n"
        )
        gt64_lines = ["(set-logic QF_ABV)", "(declare-const m (Array (_ BitVec 8) (_ BitVec 8)))"]
        for i in range(70):
            gt64_lines.append(f"(declare-const a{i} (_ BitVec 8))")
            gt64_lines.append(f"(assert (= (select m a{i}) #x00))")
        gt64_lines.append("(assert (distinct (select m a0) #x00))")
        gt64_lines.append("(check-sat)")
        q_gt64 = "\n".join(gt64_lines) + "\n"

        # Routing: QF_ABV / QF_UFBV / QF_AUFBV activate {lee, bz(abs=16)} primary with z3 hedged at 300ms; QF_FP stays strictly on {bz, z3}
        for text, expected_logic in ((q_abv, "QF_ABV"), (q_ufbv, "QF_UFBV"), (q_aufbv, "QF_AUFBV")):
            plan = solver.route_query(text, lee_mode="1", second_mode="auto")
            self.assertTrue(plan["use_lee"], (expected_logic, plan))
            self.assertEqual(plan["primary"], ("lee", "bz"), (expected_logic, plan))
            self.assertEqual(plan["hedges"], ("z3",), (expected_logic, plan))
            self.assertEqual(plan["hedge_ms"], (300,), (expected_logic, plan))
            self.assertEqual(plan["bz_abs_bv"], 16, (expected_logic, plan))
            self.assertEqual(plan["bz_sat"], "cadical", (expected_logic, plan))
            self.assertFalse(plan["use_fraig"], (expected_logic, plan))

        plan_fp = solver.route_query(q_fp, lee_mode="1", second_mode="auto")
        self.assertFalse(plan_fp["use_lee"], plan_fp)
        self.assertEqual(plan_fp["order"], ("bz", "z3"), plan_fp)

        # Smart fraig gating: False for small non-XOR non-bvmul queries, True for XOR-heavy / large / bvmul queries
        self.assertFalse(solver.route_query(q_bvsmod, lee_mode="1", second_mode="auto")["use_fraig"])
        self.assertTrue(solver.route_query(_make_large_xor_qfbv(rounds=80), lee_mode="1", second_mode="auto")["use_fraig"])
        self.assertTrue(solver.route_query(_make_large_xor_qfbv(rounds=900), lee_mode="1", second_mode="auto")["use_fraig"])

        with mock.patch.dict(os.environ, {"EVIS_NO_PROOF_CACHE": "1", "EVIS_LEE_SAT": "1", "EVIS_SECOND_SOLVER": "auto"}):
            solver.close_workers()
            # 1. Native 942ac3d support: QF_ABV, QF_UFBV, QF_AUFBV, and bvsmod solved with 2-solver verification including pare-bv-sat!
            for name, q, want in (
                ("QF_ABV_unsat", q_abv, YES),
                ("QF_ABV_sat", q_abv_sat, NO),
                ("QF_UFBV_unsat", q_ufbv, YES),
                ("QF_UFBV_sat", q_ufbv_sat, NO),
                ("QF_AUFBV_unsat", q_aufbv, YES),
                ("bvsmod_unsat", q_bvsmod, YES),
                ("bvsmod_sat", q_bvsmod_sat, NO),
            ):
                with self.subTest(name=name):
                    r = solver._judge(q, 15000)
                    self.assertEqual(tuple(r["answers"]), want, (name, r))
                    self.assertIn("pare-bv-sat", r["solvers"], (name, r))
                    self.assertEqual(len({_engine_family(s) for s in r["solvers"]}), 2, (name, r))

            # 2. Unsupported array extensionality (= m1 m2), >64 select sites, and QF_FP cleanly bypass/fall back to {bz, z3}!
            for name, q, want in (
                ("QF_FP_bypass", q_fp, NO),
                ("arr_ext_fallback", q_arr_ext, YES),
                ("gt64_sites_fallback", q_gt64, YES),
            ):
                with self.subTest(name=name):
                    r = solver._judge(q, 15000)
                    self.assertEqual(tuple(r["answers"]), want, (name, r))
                    self.assertNotIn("pare-bv-sat", r["solvers"], (name, r))
                    self.assertEqual({_engine_family(s) for s in r["solvers"]}, {"bitwuzla", "z3"}, (name, r))

        # 3. Lying pare-bv-sat on QF_UFBV/QF_ABV STILL triggers disagreement and fails closed!
        with tempfile.TemporaryDirectory() as td:
            lie_unsat = _write_stub_lee(
                Path(td), "lee-ufbv-lie-unsat",
                "import json, sys\n"
                "for line in sys.stdin:\n"
                "    if not line.strip(): continue\n"
                "    print(json.dumps({'ok': True, 'status': 'unsat', 'elapsed_ms': 0.1}), flush=True)\n",
            )
            with mock.patch.dict(os.environ, {"EVIS_NO_PROOF_CACHE": "1", "EVIS_LEE_SAT": "1", "EVIS_SECOND_SOLVER": "auto", "EVIS_PARE_BV_SAT": lie_unsat}):
                solver.close_workers()
                out = solver.decide([("ufbv_sat_lie", q_ufbv_sat)], jobs=1, budget_ms=10000)
                self.assertFalse(out["proved"])
                self.assertEqual(set(out["failed"]["ufbv_sat_lie"]), {"sat", "unsat"}, out)


class TestLeeSatCacheFingerprintsAndLayer1(unittest.TestCase):
    def setUp(self):
        solver.close_workers()

    def tearDown(self):
        solver.close_workers()

    def test_fingerprints_and_solver_versions_reflect_lee_sat_state(self):
        with mock.patch.dict(os.environ, {"EVIS_LEE_SAT": "0", "EVIS_SECOND_SOLVER": "auto"}):
            fp_off = cache_config.solver_fingerprint()
            sfp_off = solver._fingerprint(cache_config)
            sv_off = solver.solver_versions()
            l1_off = l1_solvers._how()
        with mock.patch.dict(os.environ, {"EVIS_LEE_SAT": "1", "EVIS_SECOND_SOLVER": "auto"}):
            fp_on = cache_config.solver_fingerprint()
            sfp_on = solver._fingerprint(cache_config)
            sv_on = solver.solver_versions()
            l1_on = l1_solvers._how()

        self.assertNotIn("pare_bv_sat", fp_off)
        self.assertNotIn("pare-bv-sat", sv_off)
        self.assertNotIn("lee_xor", l1_off)

        self.assertIn("pare_bv_sat", fp_on)
        self.assertIn("pare-bv-sat", sv_on)
        self.assertIn("lee_xor", l1_on)
        self.assertNotEqual(fp_off, fp_on)
        self.assertNotEqual(sfp_off, sfp_on)
        self.assertNotEqual(sv_off, sv_on)
        self.assertNotEqual(l1_off, l1_on)

        # Swapping binary path with different content changes binary sha256 fingerprint immediately
        with tempfile.TemporaryDirectory() as td:
            alt = _write_stub_lee(Path(td), "alt-lee", "pass\n")
            with mock.patch.dict(os.environ, {"EVIS_LEE_SAT": "1", "EVIS_SECOND_SOLVER": "auto", "EVIS_PARE_BV_SAT": alt}):
                fp_alt = cache_config.solver_fingerprint()
            self.assertNotEqual(fp_on, fp_alt)

    def _build_l1_xor_chain(self, broken: bool = False):
        b = l1_verify._new_builder()
        x = b.sym("x", 32)
        y = b.sym("y", 32)
        zero = b.const(32, 0)
        a = x
        c = x
        for i in range(20):
            bit = b.ext(y, i % 32, 1)
            poly = b.const(32, (0xEDB88320 ^ (0x1021 * i)) & 0xFFFFFFFF)
            a_shift = b.apply("lshr", 32, [a, b.const(32, 1)])
            a = b.apply("xor", 32, [a_shift, b.ite(bit, poly, zero)])
            c_shift = b.apply("lshr", 32, [c, b.const(32, 1)])
            mask_val = b.sext(bit, 32)
            p2 = b.const(32, ((0xEDB88320 ^ (0x1021 * i)) ^ ((1 << 31) if broken and i == 19 else 0)) & 0xFFFFFFFF)
            c = b.apply("xor", 32, [c_shift, b.apply("and", 32, [mask_val, p2])])
        diff = b.eq(b.eq(a, c), b.const(1, 0))
        return b, [diff]

    def test_layer1_xor_soundness_clock_parity_lying_peer_and_fallback(self):
        _, ts_ok = self._build_l1_xor_chain(broken=False)
        _, ts_bad = self._build_l1_xor_chain(broken=True)
        text_ok = l1_solvers.smtlib(ts_ok, True, own_numbers=True)
        text_bad = l1_solvers.smtlib(ts_bad, True, own_numbers=True)

        # 1. Exact verdicts & deterministic CLOCK parity across EVIS_SOLVER_SERIAL=0 and 1 with EVIS_LEE_SAT=1
        rows = []
        for serial in ("1", "0"):
            with mock.patch.dict(os.environ, {"EVIS_LEE_SAT": "1", "EVIS_SOLVER_SERIAL": serial, "EVIS_NO_PROOF_CACHE": "1"}):
                with l1_solvers.CLOCK.apart():
                    r_u = l1_solvers.refute(text_ok, 10000)
                    ms_u = round(l1_solvers.CLOCK.ms, 6)
                with l1_solvers.CLOCK.apart():
                    r_s = l1_solvers.refute(text_bad, 10000)
                    ms_s = round(l1_solvers.CLOCK.ms, 6)
                rows.append((r_u, ms_u, r_s, ms_s))
        self.assertEqual(rows[0], rows[1])
        self.assertEqual((rows[0][0], rows[0][2]), ("unsat", "sat"))

        # 2. Session.refute + example() work cleanly with Lee-SAT on pure-BV XOR
        with mock.patch.dict(os.environ, {"EVIS_LEE_SAT": "1", "EVIS_NO_PROOF_CACHE": "1"}):
            s_ok = l1_solvers.Session()
            self.assertEqual(s_ok.refute(ts_ok, True, 5000), "unsat")
            s_bad = l1_solvers.Session()
            self.assertEqual(s_bad.refute(ts_bad, True, 5000), "sat")
            ex = s_bad.example(ts_bad, True)
            self.assertIsNotNone(ex)
            self.assertIn("x", ex)
            self.assertIn("y", ex)

        # 3. Lying stub in Layer 1 raises RuntimeError / Disagreement!
        with tempfile.TemporaryDirectory() as td:
            lie_unsat = _write_stub_lee(
                Path(td), "l1-lie-unsat",
                "import json, sys\n"
                "for line in sys.stdin:\n"
                "    if not line.strip(): continue\n"
                "    print(json.dumps({'ok': True, 'status': 'unsat', 'aig_nodes': 10, 'fraig_sat_checks': 0}), flush=True)\n",
            )
            with mock.patch.dict(os.environ, {"EVIS_LEE_SAT": "1", "EVIS_PARE_BV_SAT": lie_unsat, "EVIS_NO_PROOF_CACHE": "1"}):
                with self.assertRaises((RuntimeError, l1_pool.Disagreement)):
                    l1_solvers.refute(text_bad, 10000)

            # 4. Crashing stub in Layer 1 falls back cleanly to Bitwuzla + Z3!
            crash_stub = _write_stub_lee(Path(td), "l1-crash", "import sys\nsys.exit(1)\n")
            with mock.patch.dict(os.environ, {"EVIS_LEE_SAT": "1", "EVIS_PARE_BV_SAT": crash_stub, "EVIS_NO_PROOF_CACHE": "1"}):
                self.assertEqual(l1_solvers.refute(text_ok, 10000), "unsat")
                self.assertEqual(l1_solvers.refute(text_bad, 10000), "sat")


class TestSymmetric2Of4AdaptiveQuorum(unittest.TestCase):
    def setUp(self):
        solver.close_workers()

    def tearDown(self):
        solver.close_workers()

    @staticmethod
    def _make_bvmul_query(broken: bool = False) -> str:
        # 6x bvmul small (<50KB) query modeled after YCbCr green-channel color conversion
        y, cb, cr = z.BitVecs("y cb cr", 16)
        lhs = (y * bv(256, 16) - cb * bv(88, 16) - cr * bv(183, 16)) + (y * bv(3, 16) + cb * bv(5, 16) + cr * bv(7, 16))
        rhs = y * bv(259, 16) - cb * bv(83, 16) - cr * bv(176, 16) + (bv(1, 16) if broken else bv(0, 16))
        return solver.Printer().query(lhs != rhs)

    @staticmethod
    def _make_large_lut_query(n_steps: int = 900, broken: bool = False) -> str:
        # >50KB low-XOR LUT/MUX query modeled after base32::decode_buf
        lines = ["(set-logic QF_BV)", "(declare-fun |x| () (_ BitVec 8))", "(define-fun a0 () (_ BitVec 8) |x|)", "(define-fun b0 () (_ BitVec 8) |x|)"]
        for i in range(1, n_steps + 1):
            c1 = f"(_ bv{i & 255} 8)"
            c2 = f"(_ bv{(i * 13 + 7) & 255} 8)"
            c2b = f"(_ bv{((i * 13 + 7) ^ (1 if broken and i == n_steps // 2 else 0)) & 255} 8)"
            lines.append(f"(define-fun a{i} () (_ BitVec 8) (ite (= a{i - 1} {c1}) {c2} a{i - 1}))")
            lines.append(f"(define-fun b{i} () (_ BitVec 8) (ite (= b{i - 1} {c1}) {c2b} b{i - 1}))")
        lines.append(f"(assert (distinct a{n_steps} b{n_steps}))")
        lines.append("(check-sat)")
        return "\n".join(lines) + "\n"

    def test_yices_z3_quorum_when_bitwuzla_and_lee_unknown_or_bypassed(self):
        """True symmetric 2-of-4: `{Yices2, Z3}` forms a valid quorum both on `small_bvmul` and when BOTH Bitwuzla & Lee return `unknown`."""
        if not solver.yices2_binary():
            self.skipTest("yices-smt2 not installed")

        # 1. Direct `small_bvmul` (>=4 bvmul): launches `{yices, z3}` primary (works under both EVIS_LEE_SAT=1 and 0!)
        q_mul_u = self._make_bvmul_query(broken=False)
        q_mul_s = self._make_bvmul_query(broken=True)
        for lee_flag in ("1", "0"):
            with mock.patch.dict(os.environ, {"EVIS_NO_PROOF_CACHE": "1", "EVIS_LEE_SAT": lee_flag, "EVIS_SECOND_SOLVER": "auto"}):
                solver.close_workers()
                ru = solver._judge(q_mul_u, 15000)
                self.assertEqual(tuple(ru["answers"]), YES, (lee_flag, ru))
                fu = {_engine_family(s) for s in ru["solvers"]}
                if lee_flag == "0":
                    self.assertEqual(fu, {"yices2", "z3"}, (lee_flag, ru))
                else:
                    self.assertEqual(len(fu), 2, (lee_flag, ru))
                    self.assertIn("yices2", fu, (lee_flag, ru))
                    self.assertTrue(fu <= {"yices2", "z3", "pare-bv-sat"}, (lee_flag, ru))
                rs = solver._judge(q_mul_s, 15000)
                self.assertEqual(tuple(rs["answers"]), NO, (lee_flag, rs))
                fs = {_engine_family(s) for s in rs["solvers"]}
                if lee_flag == "0":
                    self.assertEqual(fs, {"yices2", "z3"}, (lee_flag, rs))
                else:
                    self.assertEqual(len(fs), 2, (lee_flag, rs))
                    self.assertIn("yices2", fs, (lee_flag, rs))
                    self.assertTrue(fs <= {"yices2", "z3", "pare-bv-sat"}, (lee_flag, rs))

        # 2. Fault-injected small_plain where BOTH Bitwuzla and pare-bv-sat return `unknown` -> hedges `{z3, yices}` and proves!
        x, y = z.BitVecs("x y", 16)
        q_u = solver.Printer().query(z.Not((x ^ y) + ((x & y) << 1) == x + y))
        q_s = solver.Printer().query(z.Not((x ^ y) + (x & y) == x + y))
        fake_bz_unknown = r"""
import ctypes, json, os, resource, signal, sys
try: ctypes.CDLL(None).prctl(1, signal.SIGKILL, 0, 0, 0)
except Exception: pass
questions, replies = os.fdopen(os.dup(0), "rb"), os.fdopen(os.dup(1), "wb")
while True:
    hdr = questions.readline()
    if not hdr: break
    if hdr.startswith(b"R "):
        _, ml, ql = hdr.split()
        questions.read(int(ml)); questions.read(int(ql))
    else:
        questions.read(int(hdr) + 1)
    data = json.dumps({"ans": "unknown", "ms": 0.5, "model": None, "peak": 0, "solver": "bitwuzla:cadical"}).encode()
    replies.write(b"%d\n%s\n" % (len(data), data))
    replies.flush()
"""
        with tempfile.TemporaryDirectory() as td:
            lee_unk = _write_stub_lee(
                Path(td), "lee-unk",
                "import json, sys\nfor line in sys.stdin:\n    print(json.dumps({'ok': True, 'status': 'unknown', 'elapsed_ms': 0.1}), flush=True)\n",
            )
            patched_pw = solver._PARALLEL_WORKER.replace(
                "bz_sub = _Sub(_mod._BZ_CHILD)",
                f"bz_sub = _Sub({fake_bz_unknown!r})",
                1,
            )
            self.assertNotEqual(patched_pw, solver._PARALLEL_WORKER)
            with mock.patch.object(solver, "_PARALLEL_WORKER", patched_pw), mock.patch.dict(
                os.environ, {"EVIS_NO_PROOF_CACHE": "1", "EVIS_LEE_SAT": "1", "EVIS_SECOND_SOLVER": "auto", "EVIS_PARE_BV_SAT": lee_unk}
            ):
                solver.close_workers()
                ru = solver._judge(q_u, 15000)
                self.assertEqual(tuple(ru["answers"]), YES, ru)
                self.assertEqual({_engine_family(s) for s in ru["solvers"]}, {"yices2", "z3"}, ru)
                rs = solver._judge(q_s, 15000)
                self.assertEqual(tuple(rs["answers"]), NO, rs)
                self.assertEqual({_engine_family(s) for s in rs["solvers"]}, {"yices2", "z3"}, rs)

    def test_lee_yices_quorum_on_large_xor_and_when_bz_unknown(self):
        """`{pare-bv-sat, Yices2}` forms a symmetric 2-of-4 quorum on `large_xor` without waking Bitwuzla/Z3."""
        if not solver.yices2_binary():
            self.skipTest("yices-smt2 not installed")
        huge_u = _make_large_xor_qfbv(rounds=600, broken=False)
        huge_s = _make_large_xor_qfbv(rounds=600, broken=True)
        with mock.patch.dict(os.environ, {"EVIS_NO_PROOF_CACHE": "1", "EVIS_LEE_SAT": "1", "EVIS_SECOND_SOLVER": "auto"}):
            solver.close_workers()
            ru = solver._judge(huge_u, 20000)
            self.assertEqual(tuple(ru["answers"]), YES, ru)
            self.assertEqual({_engine_family(s) for s in ru["solvers"]}, {"pare-bv-sat", "yices2"}, ru)
            rs = solver._judge(huge_s, 20000)
            self.assertEqual(tuple(rs["answers"]), NO, rs)
            self.assertEqual({_engine_family(s) for s in rs["solvers"]}, {"pare-bv-sat", "yices2"}, rs)

    def test_four_way_disagreement_never_accepts_majority(self):
        """ANY disagreement between ANY 2 of the 4 solvers immediately fails closed (including lying Yices2 on `small_bvmul`)."""
        q_mul_u = self._make_bvmul_query(broken=False)
        q_mul_s = self._make_bvmul_query(broken=True)
        with tempfile.TemporaryDirectory() as td:
            y_lie_unsat = Path(td) / "yices-lie-unsat"
            y_lie_unsat.write_text(
                "#!/usr/bin/env bash\n"
                'if [[ "$1" == "--version" ]]; then echo "Yices 2.8.0"; exit 0; fi\n'
                'while IFS= read -r line; do if [[ "$line" == *"(check-sat)"* ]]; then echo "unsat"; fi; done\n'
            )
            y_lie_unsat.chmod(0o755)
            y_lie_sat = Path(td) / "yices-lie-sat"
            y_lie_sat.write_text(
                "#!/usr/bin/env bash\n"
                'if [[ "$1" == "--version" ]]; then echo "Yices 2.8.0"; exit 0; fi\n'
                'while IFS= read -r line; do\n'
                '  if [[ "$line" == *"(check-sat)"* ]]; then echo "sat"; fi\n'
                '  if [[ "$line" == *"(get-value"* ]]; then echo "((|y| (_ bv0 16)) (|cb| (_ bv0 16)) (|cr| (_ bv0 16)))"; fi\n'
                'done\n'
            )
            y_lie_sat.chmod(0o755)

            # Lying Yices2 says `unsat` on a `sat` bvmul query -> Z3 says `sat` -> MUST fail closed!
            with mock.patch.dict(os.environ, {"EVIS_NO_PROOF_CACHE": "1", "EVIS_LEE_SAT": "1", "EVIS_SECOND_SOLVER": "auto", "EVIS_YICES_BIN": str(y_lie_unsat)}):
                solver.close_workers()
                out = solver.decide([("mul_sat", q_mul_s)], jobs=1, budget_ms=10000)
                self.assertFalse(out["proved"])
                self.assertEqual(set(out["failed"]["mul_sat"]), {"sat", "unsat"}, out)

            # Lying Yices2 says `sat` + bogus model on an `unsat` bvmul query -> Z3 says `unsat` -> MUST fail closed!
            with mock.patch.dict(os.environ, {"EVIS_NO_PROOF_CACHE": "1", "EVIS_LEE_SAT": "1", "EVIS_SECOND_SOLVER": "auto", "EVIS_YICES_BIN": str(y_lie_sat)}):
                solver.close_workers()
                out = solver.decide([("mul_unsat", q_mul_u)], jobs=1, budget_ms=10000)
                self.assertFalse(out["proved"])
                self.assertEqual(set(out["failed"]["mul_unsat"]), {"sat", "unsat"}, out)

    def test_zero_kill_thrash_daemon_persistence_across_20_queries(self):
        """Best-2 launch keeps persistent solver daemons alive with ZERO SIGKILL respawns across 20 queries."""
        if not solver.yices2_binary():
            self.skipTest("yices-smt2 not installed")

        # 1. 20 small_plain queries -> {bz, lee} stay alive with identical PIDs; z3 & yices never spawned!
        with mock.patch.dict(os.environ, {"EVIS_NO_PROOF_CACHE": "1", "EVIS_LEE_SAT": "1", "EVIS_SECOND_SOLVER": "auto"}):
            solver.close_workers()
            x, y = z.BitVecs("x y", 32)
            for i in range(20):
                q = solver.Printer().query(z.Not(((x ^ y) + ((x & y) << 1) + bv(i, 32)) == (x + y + bv(i, 32))))
                r = solver._judge(q, 10000)
                self.assertEqual(tuple(r["answers"]), YES, (i, r))
                self.assertEqual({_engine_family(s) for s in r["solvers"]}, {"bitwuzla", "pare-bv-sat"}, (i, r))
                if i == 0:
                    (w,) = solver._WORKERS
                    pids_1 = _descendant_pids(w.process.pid)
                    self.assertEqual(len(pids_1), 2, f"expected exactly 2 persistent daemons (bz+lee), got {pids_1}")
            pids_20 = _descendant_pids(w.process.pid)
            self.assertEqual(pids_1, pids_20, f"daemons were killed/respawned! before={pids_1} after={pids_20}")

        # 2. 20 large_plain (>=50KB LUT) queries -> {yices, bz} stay alive with identical PIDs; lee & z3 never spawned!
        large_lut = self._make_large_lut_query(n_steps=900, broken=False)
        self.assertGreater(len(large_lut), 50_000)
        with mock.patch.dict(os.environ, {"EVIS_NO_PROOF_CACHE": "1", "EVIS_LEE_SAT": "1", "EVIS_SECOND_SOLVER": "auto"}):
            solver.close_workers()
            for i in range(20):
                r = solver._judge(large_lut, 15000)
                self.assertEqual(tuple(r["answers"]), YES, (i, r))
                self.assertEqual({_engine_family(s) for s in r["solvers"]}, {"bitwuzla", "yices2"}, (i, r))
                if i == 0:
                    (w,) = solver._WORKERS
                    pids_1 = _descendant_pids(w.process.pid)
                    self.assertEqual(len(pids_1), 2, f"expected exactly 2 persistent daemons (bz+yices), got {pids_1}")
            pids_20 = _descendant_pids(w.process.pid)
            self.assertEqual(pids_1, pids_20, f"large_plain daemons were killed/respawned! before={pids_1} after={pids_20}")

    def test_adaptive_bandit_promotes_winning_hedged_solver_in_batch(self):
        """When a primary solver repeatedly returns `unknown` in a batch, the bandit promotes the winning hedged solver."""
        x, y = z.BitVecs("x y", 16)
        with tempfile.TemporaryDirectory() as td:
            count_file = Path(td) / "lee_calls.txt"
            lee_unk = _write_stub_lee(
                Path(td), "lee-count-unk",
                "import json, sys\n"
                f"cf = {str(count_file)!r}\n"
                "for line in sys.stdin:\n"
                "    if not line.strip(): continue\n"
                "    with open(cf, 'a') as f: f.write('1\\n')\n"
                "    print(json.dumps({'ok': True, 'status': 'unknown', 'elapsed_ms': 0.1}), flush=True)\n",
            )
            with mock.patch.dict(os.environ, {"EVIS_NO_PROOF_CACHE": "1", "EVIS_LEE_SAT": "1", "EVIS_SECOND_SOLVER": "auto", "EVIS_PARE_BV_SAT": lee_unk}):
                solver.close_workers()
                for i in range(8):
                    q = solver.Printer().query(z.Not(((x ^ y) + ((x & y) << 1) + bv(i, 16)) == (x + y + bv(i, 16))))
                    r = solver._judge(q, 10000)
                    self.assertEqual(tuple(r["answers"]), YES, (i, r))
                calls = len(count_file.read_text().splitlines()) if count_file.exists() else 0
                # Failing primary `lee` should be demoted after 2 consecutive unknowns -> called only 2 times across 8 queries!
                self.assertEqual(calls, 2, f"expected bandit to demote failing lee after 2 queries, got {calls} calls")

    def test_explore_single_helper_never_touches_dual_unsat_cache(self):
        """`explore_single` runs 1 solver for CEGIS filtering and explicitly NEVER reads/writes `dual_unsat` `smt_cache`."""
        x, y = z.BitVecs("x y", 16)
        claim_ok = z.Not((x ^ y) + ((x & y) << 1) == x + y)
        claim_bad = z.Not((x ^ y) + (x & y) == x + y)
        q_ok = solver.Printer().query(claim_ok)
        q_bad = solver.Printer().query(claim_bad)
        arr = z.Array("m", z.BitVecSort(8), z.BitVecSort(8))
        q_abv = solver.Printer().query(z.Select(z.Store(arr, bv(2, 8), bv(5, 8)), bv(2, 8)) != bv(5, 8))

        with tempfile.TemporaryDirectory() as td:
            cache_dir = Path(td) / "proof_cache"
            key_path = Path(td) / "cache.key"
            env = {
                "EVIS_PROOF_CACHE": str(cache_dir),
                "EVIS_CACHE_KEY": str(key_path),
                "EVIS_NO_PROOF_CACHE": "0",
                "EVIS_FRESH_PROOFS": "0",
                "EVIS_LEE_SAT": "1",
                "EVIS_SECOND_SOLVER": "auto",
            }
            with mock.patch.dict(os.environ, env):
                solver.close_workers()
                solver._ANSWERED.clear()

                r_ok = solver.explore_single(claim_ok, budget_ms=5000)
                self.assertEqual(r_ok["status"], "unsat", r_ok)
                self.assertFalse(r_ok["verified"])
                self.assertEqual(r_ok["solver"], "pare-bv-sat")

                r_bad = solver.explore_single(q_bad, budget_ms=5000)
                self.assertEqual(r_bad["status"], "sat", r_bad)
                self.assertFalse(r_bad["verified"])
                self.assertIsInstance(r_bad["model"], dict)
                self.assertIn("x", r_bad["model"])
                self.assertIn("y", r_bad["model"])
                # Verify returned integer model actually satisfies the counterexample formula via Evaluator!
                ev = solver.Evaluator([claim_bad])
                self.assertEqual(ev.run(r_bad["model"]), [1])

                # Non-pure-BV automatically uses Bitwuzla solo
                r_abv = solver.explore_single(q_abv, budget_ms=5000)
                self.assertEqual(r_abv["status"], "unsat", r_abv)
                self.assertFalse(r_abv["verified"])
                self.assertTrue(r_abv["solver"].startswith("bitwuzla:"))

                # Explicit bitwuzla preference works cleanly
                r_bz = solver.explore_single(q_ok, budget_ms=5000, solver_preference="bitwuzla")
                self.assertEqual(r_bz["status"], "unsat", r_bz)
                self.assertTrue(r_bz["solver"].startswith("bitwuzla:"))

                # CRITICAL SOUNDNESS INVARIANT: `smt_cache` (`dual_unsat`) and `_ANSWERED` MUST remain 100% untouched!
                shared = solver.shared_cache("smt_cache")
                self.assertIsNotNone(shared)
                fp = solver._fingerprint(shared.config)
                cached = shared.get_many([q_ok, q_bad, q_abv], mode="dual_unsat", solver_fp=fp)
                self.assertEqual(cached, {}, f"explore_single polluted dual_unsat smt_cache: {cached}")
                self.assertEqual(solver._ANSWERED, {})

                # Now commit via strict 2-of-4 decide() -> verifies & populates dual_unsat cache cleanly!
                dec = solver.decide([("ok", q_ok)], jobs=1, budget_ms=10000)
                self.assertTrue(dec["proved"])
                cached_after = shared.get_many([q_ok], mode="dual_unsat", solver_fp=fp)
                self.assertEqual({k: tuple(v) for k, v in cached_after.items()}, {0: ("unsat", "unsat")})

    def test_explicit_overrides_z3_yices2_lee_and_lee_off(self):
        """Explicit `EVIS_LEE_SAT=0` and `EVIS_SECOND_SOLVER=z3|yices2|lee` overrides behave cleanly."""
        x, y = z.BitVecs("x y", 16)
        q_ok = solver.Printer().query(z.Not((x ^ y) + ((x & y) << 1) == x + y))
        has_y = bool(solver.yices2_binary())
        for env, expected_fams in (
            ({"EVIS_LEE_SAT": "0", "EVIS_SECOND_SOLVER": "auto"}, {"bitwuzla", "yices2"} if has_y else {"bitwuzla", "z3"}),
            ({"EVIS_LEE_SAT": "1", "EVIS_SECOND_SOLVER": "z3"}, {"bitwuzla", "z3"}),
            ({"EVIS_LEE_SAT": "1", "EVIS_SECOND_SOLVER": "lee"}, {"bitwuzla", "pare-bv-sat"}),
            ({"EVIS_LEE_SAT": "1", "EVIS_SECOND_SOLVER": "yices2"}, {"bitwuzla", "yices2"} if has_y else {"bitwuzla", "z3"}),
        ):
            with self.subTest(env=env):
                with mock.patch.dict(os.environ, {"EVIS_NO_PROOF_CACHE": "1", **env}):
                    solver.close_workers()
                    r = solver._judge(q_ok, 10000)
                    self.assertEqual(tuple(r["answers"]), YES, (env, r))
                    self.assertEqual({_engine_family(s) for s in r["solvers"]}, expected_fams, (env, r))


if __name__ == "__main__":
    unittest.main(verbosity=2)

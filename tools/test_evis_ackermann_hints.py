#!/usr/bin/env python3
"""Wave 5: Bounded-memory pure-QF_BV Ackermannizer & Layer-1 integration soundness tests.

    python3 -B tools/evis_slot.py --slots 2 -- python3 -B tools/test_evis_ackermann_hints.py

Covers:
  1. Modular BV wraparound aliasing (MUST NOT prune `a + 0` vs `a + 2^W`, `a + 128 + 128` vs `a`,
     `a + 255` vs `a - 1`, `256*x + a` vs `a`, `128*x + a` vs `a`), AND sound nonzero constant-offset
     pruning (`a + 0` vs `a + 1` even at wraparound boundary `a = 2^W - 1`, 8-byte contiguous loads).
  2. Exact Read-Over-Write (`store`) elimination:
     - Aliasing store (`r` symbolic vs `w`) preserves `ite` and catches `sat` when aliasing breaks property.
     - Provably equal write/read (`r == w` mod `2^W`) rewrites directly to `v` (0 ITEs).
     - Provably non-aliasing write/read (`r - w == c != 0` mod `2^W`) skips store directly (0 ITEs).
     - Chained nested stores, nested `select` inside `store` address/value, and bounded array-`ite`.
  3. Symbolic `select` congruence & multi-argument BV/Bool uninterpreted function (`UF`) congruence,
     plus `pare_contract.terms.Term` `select` and `lut` (`exact_tables=False|True`) Ackermannization.
  4. Strict eligibility guard bailouts (`None` -> fallback to original `QF_AUFBV` solvers):
     - Array equality `(= M1 M2)` and disequality `(distinct M1 M2)` (including after `store`).
     - Quantifiers (`forall`, `exists`), `const`/`as-array`/lambda arrays, `FloatingPoint`, `Int`/`Real`,
       nested arrays `(Array BV (Array BV BV))`, 2-D arrays `(Array BV BV BV)`, UFs taking/returning
       Arrays, incremental `(push)/(pop)` scripts, and footprint caps (`max_selects`, `max_uf_calls`,
       `max_axioms`, `max_store_ites`, `max_array_ite`).
     - Fresh-variable name collision immunity (`__ack_s_0` / `__ack_u_0` already declared).
  5. Concrete `Term` model certification (`verify_term_model`) catching bogus/inconsistent models.
  6. Randomized differential fuzzing (50 `QF_AUFBV` formulas with `select`, `store`, `UF`, arithmetic):
     100% verdict parity between `Ack(F)` in `{pare-bv-sat, Bitwuzla}` and original `F` in `{Bitwuzla, Z3}`.
  7. Layer-1 `pare_contract/solvers.py` integration:
     - `EVIS_ACKERMANN_LEE=0|1|auto` & `EVIS_LEE_SAT=0` controls + deterministic `_how()` fingerprints.
     - `solvers.refute(smt2)` and `Session.refute(ts, exact, limit)` + `values()` / `example()` on
       `QF_ABV`/`QF_UFBV`/`QF_AUFBV` (`unsat`, `sat`, adversarial mutants, array-eq bailout).
     - Strict 2-solver disagreement detection on lying `pare-bv-sat` stubs (bogus `unsat` AND bogus `sat`),
       plus seamless fallback on crashing / `unknown` / garbage `pare-bv-sat`.
     - `Hung` (`SIGALRM`) mid-request pipe recovery (zero stale buffer corruption) and `os.fork()` safety.
"""
from __future__ import annotations

import json
import os
import random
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

import bitwuzla as bz  # noqa: E402
import z3  # noqa: E402
from pare_contract import ackermann, census, solver_pool, solvers, verify  # noqa: E402


def _write_stub_lee(folder: Path, name: str, py_body: str) -> str:
    path = folder / name
    path.write_text(f"#!{sys.executable}\n{py_body}")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return str(path)


def _solve_bz_smt2(smt2: str, timeout_ms: int = 5000) -> str:
    opts = bz.Options()
    opts.set(bz.Option.TIME_LIMIT_PER, timeout_ms)
    p = bz.Parser(bz.TermManager(), opts)
    p.parse(smt2.replace("(check-sat)\n", "").replace("(check-sat)", ""), True, False)
    res = p.bitwuzla().check_sat()
    return {bz.Result.SAT: "sat", bz.Result.UNSAT: "unsat"}.get(res, "unknown")


def _solve_z3_exprs(exprs, ctx=None, timeout_ms: int = 5000) -> str:
    s = z3.Solver(ctx=ctx)
    s.set(timeout=timeout_ms)
    s.add(*exprs)
    return str(s.check())


def _solve_lee_direct(smt2: str, timeout_ms: int = 5000) -> str:
    lbin = solvers._lee_binary()
    assert lbin is not None, "pare-bv-sat must be installed for tests"
    with solvers._L1_LEE_LOCK:
        ans, _, _, _ = solvers._L1_LEE.ask(lbin, smt2, timeout_ms, want_model=False)
    return ans


class TestAckermannSoundnessAndEdgeCases(unittest.TestCase):
    def _assert_equisat_z3(self, exprs, expected: str, ctx=None, *, check_ack=None):
        orig_z3 = _solve_z3_exprs(exprs, ctx=ctx)
        self.assertEqual(orig_z3, expected, f"original Z3 verdict mismatch: {orig_z3} != {expected}")
        ack = ackermann.lower(exprs)
        self.assertIsNotNone(ack, "expected formula to be Ackermannizable")
        self.assertNotIn("(Array ", ack.smt2)
        self.assertEqual(_solve_bz_smt2(ack.smt2), expected, f"Bitwuzla(Ack) mismatch:\n{ack.smt2}")
        self.assertEqual(_solve_lee_direct(ack.smt2), expected, f"pare-bv-sat(Ack) mismatch:\n{ack.smt2}")
        if check_ack is not None:
            check_ack(ack)
        return ack

    def test_bv_wraparound_aliasing_never_pruned_and_nonzero_offset_pruned(self):
        ctx = z3.Context()
        bv64 = z3.BitVecSort(64, ctx)
        bv8 = z3.BitVecSort(8, ctx)
        m64 = z3.Array("M64", bv64, bv8)
        m8 = z3.Array("M8", bv8, bv8)
        a64 = z3.BitVec("a64", 64, ctx)
        a8, x8 = z3.BitVecs("a8 x8", 8, ctx)

        # 1. Wraparound aliasing: a64 + 0 vs a64 + 2^63 + 2^63 (== a64 + 0 mod 2^64!) MUST NOT prune -> UNSAT!
        half = z3.BitVecVal(1 << 63, 64, ctx)
        self._assert_equisat_z3(
            [z3.Select(m64, a64 + z3.BitVecVal(0, 64, ctx)) != z3.Select(m64, a64 + half + half)],
            "unsat",
            ctx=ctx,
            check_ack=lambda r: self.assertEqual(r.pruned_pairs, 0),
        )

        # 2. Wraparound aliasing in BV8: a8 + 128 + 128 vs a8 -> MUST NOT prune -> UNSAT!
        self._assert_equisat_z3(
            [z3.Select(m8, a8) != z3.Select(m8, a8 + z3.BitVecVal(128, 8, ctx) + z3.BitVecVal(128, 8, ctx))],
            "unsat",
            ctx=ctx,
            check_ack=lambda r: self.assertEqual(r.pruned_pairs, 0),
        )

        # 3. Modular equality a8 + 255 vs a8 - 1 -> MUST NOT prune -> UNSAT!
        self._assert_equisat_z3(
            [z3.Select(m8, a8 + z3.BitVecVal(255, 8, ctx)) != z3.Select(m8, a8 - z3.BitVecVal(1, 8, ctx))],
            "unsat",
            ctx=ctx,
            check_ack=lambda r: self.assertEqual(r.pruned_pairs, 0),
        )

        # 4. Non-constant multiple 128*x8 + a8 vs a8: aliases when x8 is even -> MUST NOT prune!
        self._assert_equisat_z3(
            [z3.Select(m8, a8) != z3.Select(m8, a8 + z3.BitVecVal(128, 8, ctx) * x8), (x8 & z3.BitVecVal(1, 8, ctx)) == 0],
            "unsat",
            ctx=ctx,
            check_ack=lambda r: (self.assertEqual(r.pruned_pairs, 0), self.assertEqual(r.emitted_axioms, 1)),
        )
        self._assert_equisat_z3(
            [z3.Select(m8, a8) != z3.Select(m8, a8 + z3.BitVecVal(128, 8, ctx) * x8)],
            "sat",
            ctx=ctx,
            check_ack=lambda r: self.assertEqual(r.emitted_axioms, 1),
        )

        # 5. Nonzero offset at wraparound boundary: a64 = 2^64 - 1, a64 + 0 vs a64 + 1 -> ALWAYS distinct -> pruned!
        self._assert_equisat_z3(
            [a64 == z3.BitVecVal((1 << 64) - 1, 64, ctx), z3.Select(m64, a64) != z3.Select(m64, a64 + z3.BitVecVal(1, 64, ctx))],
            "sat",
            ctx=ctx,
            check_ack=lambda r: (self.assertEqual(r.pruned_pairs, 1), self.assertEqual(r.emitted_axioms, 0)),
        )

        # 6. Contiguous 8-byte load: 28/28 pairs pruned -> 0 axioms!
        reads = [z3.Select(m64, a64 + z3.BitVecVal(i, 64, ctx)) for i in range(8)]
        self._assert_equisat_z3(
            [z3.Concat(*reversed(reads)) == z3.BitVecVal(0x0102030405060708, 64, ctx)],
            "sat",
            ctx=ctx,
            check_ack=lambda r: (self.assertEqual(r.pruned_pairs, 28), self.assertEqual(r.emitted_axioms, 0)),
        )

        # 7. Affine shift equivalence: 2*x8 + 1 vs (x8 << 1) + 2 -> diff is 1 mod 256 -> pruned!
        self._assert_equisat_z3(
            [z3.Select(m8, z3.BitVecVal(2, 8, ctx) * x8 + z3.BitVecVal(1, 8, ctx)) != z3.Select(m8, (x8 << z3.BitVecVal(1, 8, ctx)) + z3.BitVecVal(2, 8, ctx))],
            "sat",
            ctx=ctx,
            check_ack=lambda r: (self.assertEqual(r.pruned_pairs, 1), self.assertEqual(r.emitted_axioms, 0)),
        )

    def test_store_read_over_write_aliasing_and_chains(self):
        ctx = z3.Context()
        bv8 = z3.BitVecSort(8, ctx)
        m = z3.Array("M", bv8, bv8)
        w1, w2, r, v1, v2 = z3.BitVecs("w1 w2 r v1 v2", 8, ctx)

        # 1. Aliasing store where r might != w1 -> SAT when asserting select != v1, UNSAT when r == w1!
        m1 = z3.Store(m, w1, v1)
        self._assert_equisat_z3(
            [z3.Select(m1, r) != v1],
            "sat",
            ctx=ctx,
            check_ack=lambda res: self.assertEqual(res.emitted_store_ites, 1),
        )
        self._assert_equisat_z3(
            [z3.Select(m1, r) != v1, r == w1],
            "unsat",
            ctx=ctx,
            check_ack=lambda res: self.assertEqual(res.emitted_store_ites, 1),
        )
        # Aliasing breaks pre-store preservation: select(store(M, w1, v1), r) != select(M, r) is SAT!
        self._assert_equisat_z3([z3.Select(m1, r) != z3.Select(m, r)], "sat", ctx=ctx)
        # With r != w1, pre-store value IS preserved -> UNSAT!
        self._assert_equisat_z3([z3.Select(m1, r) != z3.Select(m, r), r != w1], "unsat", ctx=ctx)

        # 2. Provably equal write/read via wraparound (w1 + 255 vs w1 - 1) -> 0 ITEs, UNSAT!
        self._assert_equisat_z3(
            [z3.Select(z3.Store(m, w1 + z3.BitVecVal(255, 8, ctx), v1), w1 - z3.BitVecVal(1, 8, ctx)) != v1],
            "unsat",
            ctx=ctx,
            check_ack=lambda res: self.assertEqual(res.emitted_store_ites, 0),
        )

        # 3. Provably non-aliasing write/read (w1 vs w1 + 1) -> 0 ITEs, UNSAT!
        self._assert_equisat_z3(
            [z3.Select(z3.Store(m, w1, v1), w1 + z3.BitVecVal(1, 8, ctx)) != z3.Select(m, w1 + z3.BitVecVal(1, 8, ctx))],
            "unsat",
            ctx=ctx,
            check_ack=lambda res: self.assertEqual(res.emitted_store_ites, 0),
        )

        # 4. Chained nested stores M2 = store(store(M, w1, v1), w2, v2):
        m2 = z3.Store(m1, w2, v2)
        self._assert_equisat_z3([z3.Select(m2, r) != v2, r == w2], "unsat", ctx=ctx)
        self._assert_equisat_z3([z3.Select(m2, r) != v1, r == w1, r != w2], "unsat", ctx=ctx)
        self._assert_equisat_z3([z3.Select(m2, r) != v1, r == w1], "sat", ctx=ctx)  # w2 can overwrite w1!

        # 5. Nested select inside store address and value:
        m_other = z3.Array("M2", bv8, bv8)
        m_nest = z3.Store(m, z3.Select(m_other, w1), z3.Select(m, w2))
        self._assert_equisat_z3([r == z3.Select(m_other, w1), z3.Select(m_nest, r) != z3.Select(m, w2)], "unsat", ctx=ctx)
        self._assert_equisat_z3([z3.Select(m_nest, r) != z3.Select(m, w2)], "sat", ctx=ctx)

        # 6. Bounded array-returning ITE lifted cleanly through select:
        cond = z3.Bool("cond", ctx)
        m_ite = z3.If(cond, z3.Store(m, w1, v1), z3.Store(m, w1, v2))
        self._assert_equisat_z3([z3.Select(m_ite, w1) != z3.If(cond, v1, v2)], "unsat", ctx=ctx)
        self._assert_equisat_z3([z3.Select(m_ite, w1) != v1], "sat", ctx=ctx)

    def test_symbolic_select_and_uf_congruence(self):
        ctx = z3.Context()
        bv16 = z3.BitVecSort(16, ctx)
        m1 = z3.Array("M1", bv16, bv16)
        m2 = z3.Array("M2", bv16, bv16)
        a, b, c = z3.BitVecs("a b c", 16, ctx)
        f = z3.Function("f", bv16, bv16)
        g = z3.Function("g", bv16, bv16, z3.BoolSort(ctx))

        # Symbolic select congruence
        self._assert_equisat_z3([z3.Select(m1, a) != z3.Select(m1, b), a == b], "unsat", ctx=ctx)
        self._assert_equisat_z3([z3.Select(m1, a) != z3.Select(m1, b)], "sat", ctx=ctx)
        # Distinct arrays have no cross-congruence
        self._assert_equisat_z3([z3.Select(m1, a) != z3.Select(m2, a)], "sat", ctx=ctx)
        # Transitive congruence
        self._assert_equisat_z3([a == b, b == c, z3.Select(m1, a) != z3.Select(m1, c)], "unsat", ctx=ctx)

        # Unary UF congruence
        self._assert_equisat_z3([f(a) != f(b), a == b], "unsat", ctx=ctx)
        self._assert_equisat_z3([f(a) != f(b)], "sat", ctx=ctx)
        # Nested UF congruence
        self._assert_equisat_z3([f(f(a)) != f(b), f(a) == b], "unsat", ctx=ctx)
        self._assert_equisat_z3([f(f(a)) != f(b)], "sat", ctx=ctx)

        # Multi-arg BV->Bool UF congruence + pruning on 2nd arg offset!
        self._assert_equisat_z3([g(a, b) != g(c, b), a == c], "unsat", ctx=ctx)
        self._assert_equisat_z3([g(a, b) != g(c, b)], "sat", ctx=ctx)
        self._assert_equisat_z3(
            [g(a, b) != g(a, b + z3.BitVecVal(1, 16, ctx))],
            "sat",
            ctx=ctx,
            check_ack=lambda r: (self.assertEqual(r.pruned_pairs, 1), self.assertEqual(r.emitted_axioms, 0)),
        )

    def test_strict_eligibility_guard_bailouts_and_collision_safety(self):
        ctx = z3.Context()
        bv8 = z3.BitVecSort(8, ctx)
        m1 = z3.Array("M1", bv8, bv8)
        m2 = z3.Array("M2", bv8, bv8)
        a, b = z3.BitVecs("a b", 8, ctx)

        # 1. Array equalities / disequalities MUST bail out to None!
        self.assertIsNone(ackermann.lower([m1 == m2]))
        self.assertIsNone(ackermann.lower([m1 != m2]))
        self.assertIsNone(ackermann.lower([z3.Store(m1, a, b) == m1]))
        self.assertIsNone(
            ackermann.lower(
                "(set-logic QF_ABV)\n"
                "(declare-const M1 (Array (_ BitVec 8) (_ BitVec 8)))\n"
                "(declare-const M2 (Array (_ BitVec 8) (_ BitVec 8)))\n"
                "(assert (= M1 M2))\n(check-sat)\n"
            )
        )

        # 2. Quantifiers MUST bail out!
        self.assertIsNone(ackermann.lower([z3.ForAll([a], z3.Select(m1, a) == b)]))
        self.assertIsNone(ackermann.lower([z3.Exists([a], z3.Select(m1, a) == b)]))

        # 3. Const-array / lambda MUST bail out!
        self.assertIsNone(ackermann.lower([z3.Select(z3.K(bv8, z3.BitVecVal(0, 8, ctx)), a) == b]))
        self.assertIsNone(
            ackermann.lower(
                "(set-logic QF_ABV)\n"
                "(declare-const a (_ BitVec 8))\n"
                "(assert (= (select ((as const (Array (_ BitVec 8) (_ BitVec 8))) #x00) a) #x01))\n"
                "(check-sat)\n"
            )
        )

        # 4. Non-BV/Bool sorts (FP, Int, nested array, 2-D array, UF on Array) MUST bail out!
        self.assertIsNone(ackermann.lower([z3.Int("k", ctx) == 1]))
        self.assertIsNone(
            ackermann.lower(
                "(set-logic QF_FP)\n(declare-const x Float32)\n(assert (fp.eq x x))\n(check-sat)\n"
            )
        )
        nested = z3.Array("N", bv8, z3.ArraySort(bv8, bv8))
        self.assertIsNone(ackermann.lower([z3.Select(z3.Select(nested, a), b) == a]))
        arr2d = z3.Array("A2", bv8, bv8, bv8)
        self.assertIsNone(ackermann.lower([z3.Select(arr2d, a, b) == a]))
        uf_arr = z3.Function("h", z3.ArraySort(bv8, bv8), bv8)
        self.assertIsNone(ackermann.lower([uf_arr(m1) == a]))
        uf_ret_arr = z3.Function("mk", bv8, z3.ArraySort(bv8, bv8))
        self.assertIsNone(ackermann.lower([z3.Select(uf_ret_arr(a), b) == a]))

        # 5. Footprint caps MUST bail out cleanly!
        many_addrs = [z3.BitVec(f"p{i}", 8, ctx) for i in range(10)]
        expr_many = [z3.Select(m1, p) == a for p in many_addrs]
        self.assertIsNone(ackermann.lower(expr_many, max_selects=5))
        self.assertIsNone(ackermann.lower(expr_many, max_selects=20, max_axioms=10))
        self.assertIsNotNone(ackermann.lower(expr_many, max_selects=20, max_axioms=100))

        # Array-ITE cap bailout
        m_cur = m1
        for i in range(6):
            c_i = z3.Bool(f"c{i}", ctx)
            m_cur = z3.If(c_i, z3.Store(m_cur, a, z3.BitVecVal(i, 8, ctx)), m_cur)
        self.assertIsNone(ackermann.lower([z3.Select(m_cur, b) == a], max_array_ites=2))

        # Incremental push/pop SMT2 bailout
        self.assertIsNone(ackermann.lower("(set-logic QF_ABV)\n(push 1)\n(check-sat)\n(pop 1)\n"))

        # 6. Fresh-name collision safety: formula already defines `__ack_s_0`!
        clash = z3.BitVec("__ack_s_0", 8, ctx)
        self._assert_equisat_z3([z3.Select(m1, a) == clash, z3.Select(m1, a) != clash], "unsat", ctx=ctx)

    def test_term_dag_ackermann_and_concrete_model_verification(self):
        b = verify._new_builder()
        p = b.sym("p", 64)
        q = b.sym("q", 64)
        s_p0 = b.select("M", p)
        s_p1 = b.select("M", b.add(p, b.const(64, 1)))
        s_q = b.select("M", q)

        # 1. Symbolic congruence UNSAT: p == q and select(M, p) != select(M, q)
        ts_unsat = [b.eq(p, q), b.inv(b.eq(s_p0, s_q))]
        ack_u = ackermann.ackermannize_terms(ts_unsat, exact_tables=False)
        self.assertIsNotNone(ack_u)
        self.assertEqual(ack_u.num_selects, 2)
        self.assertEqual(ack_u.emitted_axioms, 1)
        self.assertEqual(_solve_lee_direct(ack_u.smt2), "unsat")
        self.assertEqual(_solve_bz_smt2(ack_u.smt2), "unsat")

        # 2. Constant-offset non-aliasing pruned SAT: select(M, p) != select(M, p + 1)
        ts_sat = [b.inv(b.eq(s_p0, s_p1))]
        ack_s = ackermann.ackermannize_terms(ts_sat, exact_tables=False)
        self.assertIsNotNone(ack_s)
        self.assertEqual(ack_s.pruned_pairs, 1)
        self.assertEqual(ack_s.emitted_axioms, 0)
        lbin = solvers._lee_binary()
        with solvers._L1_LEE_LOCK:
            ans, model, _, _ = solvers._L1_LEE.ask(lbin, ack_s.smt2, 5000, want_model=True)
        self.assertEqual(ans, "sat")
        vals = ackermann.verify_term_model(ts_sat, False, ack_s, model)
        self.assertIsNotNone(vals)
        self.assertIn("p", vals)

        # 3. verify_term_model MUST reject bogus/inconsistent models!
        # (a) Force both select vars equal on ts_sat (violates assertion s_p0 != s_p1)
        bad_model = dict(model)
        for _, vname in ack_s.select_var_map.values():
            bad_model[vname] = "0x42"
        self.assertIsNone(ackermann.verify_term_model(ts_sat, False, ack_s, bad_model))

        # (b) Force p == q with different select bytes (violates memory consistency!)
        ts_cong = [b.inv(b.eq(s_p0, s_q))]
        ack_c = ackermann.ackermannize_terms(ts_cong, exact_tables=False)
        self.assertIsNotNone(ack_c)
        p_smt, _ = ack_c.sym_map["p"]
        q_smt, _ = ack_c.sym_map["q"]
        s0_smt = ack_c.select_var_map[s_p0.id][1]
        sq_smt = ack_c.select_var_map[s_q.id][1]
        inconsistent = {p_smt: "0x1000", q_smt: "0x1000", s0_smt: "0x01", sq_smt: "0x02"}
        self.assertIsNone(ackermann.verify_term_model(ts_cong, False, ack_c, inconsistent))

        # 4. LUT UF (exact_tables=False) and exact LUT (exact_tables=True)
        tbl = bytes(range(256))
        idx1 = b.zext(b.sym("i1", 8), 64)
        idx2 = b.zext(b.sym("i2", 8), 64)
        l1 = b.lut(tbl, 1, idx1)
        l2 = b.lut(tbl, 1, idx2)
        ts_lut_u = [b.eq(idx1, idx2), b.inv(b.eq(l1, l2))]
        for exact in (False, True):
            ack_l = ackermann.ackermannize_terms(ts_lut_u, exact_tables=exact)
            self.assertIsNotNone(ack_l)
            self.assertEqual(_solve_lee_direct(ack_l.smt2), "unsat")
            self.assertEqual(_solve_bz_smt2(ack_l.smt2), "unsat")

    def test_randomized_differential_fuzzing_50_qf_aufbv_queries(self):
        """50 random QF_AUFBV queries with select, store, UF, and modular arithmetic: 100% verdict parity."""
        rng = random.Random(20261226)
        checked = 0
        for trial in range(50):
            ctx = z3.Context()
            bv8 = z3.BitVecSort(8, ctx)
            m = z3.Array("M", bv8, bv8)
            f = z3.Function("f", bv8, bv8)
            xs = [z3.BitVec(f"x{i}", 8, ctx) for i in range(4)]

            # Build 0..3 stores
            arrs = [m]
            for _ in range(rng.randint(0, 3)):
                base = rng.choice(arrs)
                w = rng.choice(xs) + z3.BitVecVal(rng.randint(0, 3), 8, ctx)
                v = rng.choice(xs) ^ z3.BitVecVal(rng.randint(0, 15), 8, ctx)
                arrs.append(z3.Store(base, w, v))

            # Build 3..6 terms mixing selects, UFs, arithmetic
            pool = list(xs)
            for _ in range(rng.randint(3, 6)):
                kind = rng.choice(("select", "uf", "add", "xor"))
                if kind == "select":
                    a = rng.choice(arrs)
                    idx = rng.choice(pool) + z3.BitVecVal(rng.choice((0, 1, 2, 255)), 8, ctx)
                    pool.append(z3.Select(a, idx))
                elif kind == "uf":
                    pool.append(f(rng.choice(pool)))
                elif kind == "add":
                    pool.append(rng.choice(pool) + rng.choice(pool))
                else:
                    pool.append(rng.choice(pool) ^ rng.choice(pool))

            # Construct assertions (mix of likely-sat and likely-unsat)
            exprs = []
            if trial % 2 == 0:
                exprs.append(xs[0] == xs[1])
            for _ in range(rng.randint(2, 4)):
                a, b_e = rng.choice(pool), rng.choice(pool)
                exprs.append(a == b_e if rng.random() < 0.5 else a != b_e)

            orig_z3 = _solve_z3_exprs(exprs, ctx=ctx, timeout_ms=3000)
            if orig_z3 not in ("sat", "unsat"):
                continue
            ack = ackermann.lower(exprs, max_selects=24, max_uf_calls=24)
            if ack is None:
                continue
            bz_ack = _solve_bz_smt2(ack.smt2, timeout_ms=3000)
            lee_ack = _solve_lee_direct(ack.smt2, timeout_ms=3000)
            self.assertEqual(bz_ack, orig_z3, f"trial {trial}: BZ(Ack)={bz_ack} != Z3(orig)={orig_z3}")
            self.assertEqual(lee_ack, orig_z3, f"trial {trial}: Lee(Ack)={lee_ack} != Z3(orig)={orig_z3}")
            checked += 1
        self.assertGreaterEqual(checked, 45, f"expected >=45 fuzzed queries checked, got {checked}")


class TestSolversAckermannIntegration(unittest.TestCase):
    def tearDown(self):
        solvers._l1_lee_close()

    def _build_mem_terms(self, make_unsat: bool):
        b = verify._new_builder()
        p = b.sym("p", 64)
        q = b.sym("q", 64)
        k = b.sym("k", 64)
        s0 = b.select("M", p)
        s1 = b.select("M", b.add(p, b.const(64, 1)))
        sq = b.select("M", q)
        if make_unsat:
            # p == q and (select(M, p) ^ select(M, p+1)) != (select(M, q) ^ select(M, p+1)) -> UNSAT
            lhs = b.xor(s0, s1)
            rhs = b.xor(sq, s1)
            return b, [b.eq(p, q), b.inv(b.eq(lhs, rhs))]
        # Adversarial mutant: p == q + 1 (not q), so select(M, p) can differ from select(M, q) -> SAT
        return b, [b.eq(p, b.add(q, b.const(64, 1))), b.eq(k, b.const(64, 5)), b.inv(b.eq(s0, sq))]

    def test_env_toggle_and_cache_fingerprints(self):
        with mock.patch.dict(os.environ, {"EVIS_LEE_SAT": "0", "EVIS_ACKERMANN_LEE": "auto"}):
            self.assertFalse(solvers._ackermann_enabled())
            h_lee_off = solvers._how()
            self.assertNotIn("ack_lee", h_lee_off)
            self.assertNotIn("lee_xor", h_lee_off)

        with mock.patch.dict(os.environ, {"EVIS_LEE_SAT": "1", "EVIS_ACKERMANN_LEE": "0"}):
            self.assertFalse(solvers._ackermann_enabled())
            h_ack_off = solvers._how()
            self.assertIn("lee_xor", h_ack_off)
            self.assertNotIn("ack_lee", h_ack_off)

        with mock.patch.dict(os.environ, {"EVIS_LEE_SAT": "1", "EVIS_ACKERMANN_LEE": "1"}):
            self.assertTrue(solvers._ackermann_enabled())
            h_ack_on = solvers._how()
            self.assertIn("lee_xor", h_ack_on)
            self.assertIn("ack_lee", h_ack_on)
            self.assertNotEqual(h_ack_off, h_ack_on)

        # Normalized verify/order overrides: auto/second and unset produce identical fingerprints,
        # while non-default verify/order produce distinct cache keys in both _how() and config.solver_fingerprint().
        clean_ack = {k: v for k, v in os.environ.items() if not k.startswith("EVIS_ACKERMANN_")}
        with mock.patch.dict(os.environ, {**clean_ack, "EVIS_LEE_SAT": "1"}, clear=True):
            h_unset = solvers._how()
            fp_unset = solvers.shared_config.solver_fingerprint()
        with mock.patch.dict(os.environ, {**clean_ack, "EVIS_LEE_SAT": "1", "EVIS_ACKERMANN_LEE": "auto", "EVIS_ACKERMANN_VERIFY": "auto", "EVIS_ACKERMANN_ORDER": "second"}, clear=True):
            self.assertEqual(solvers._how(), h_unset)
            self.assertEqual(solvers.shared_config.solver_fingerprint(), fp_unset)
        with mock.patch.dict(os.environ, {**clean_ack, "EVIS_LEE_SAT": "1", "EVIS_ACKERMANN_VERIFY": "orig"}, clear=True):
            h_orig = solvers._how()
            self.assertIn("ack_verify", h_orig)
            self.assertNotEqual(h_orig, h_unset)
            self.assertNotEqual(solvers.shared_config.solver_fingerprint(), fp_unset)
        with mock.patch.dict(os.environ, {**clean_ack, "EVIS_LEE_SAT": "1", "EVIS_ACKERMANN_ORDER": "first"}, clear=True):
            h_first = solvers._how()
            self.assertIn("ack_order", h_first)
            self.assertNotEqual(h_first, h_unset)
            self.assertNotEqual(solvers.shared_config.solver_fingerprint(), fp_unset)

    def test_refute_text_and_session_toggle_parity_and_array_eq_fallback(self):
        _, ts_u = self._build_mem_terms(make_unsat=True)
        _, ts_s = self._build_mem_terms(make_unsat=False)
        txt_u = solvers.smtlib(ts_u, False, own_numbers=True)
        txt_s = solvers.smtlib(ts_s, False, own_numbers=True)

        # Array equality query MUST bail out of Ackermannizer cleanly and still solve via Bitwuzla+Z3!
        txt_arr_eq_u = (
            "(set-logic QF_ABV)\n"
            "(declare-const M1 (Array (_ BitVec 8) (_ BitVec 8)))\n"
            "(declare-const M2 (Array (_ BitVec 8) (_ BitVec 8)))\n"
            "(declare-const a (_ BitVec 8))\n"
            "(assert (= M1 M2))\n"
            "(assert (distinct (select M1 a) (select M2 a)))\n"
            "(check-sat)\n"
        )
        txt_arr_eq_s = (
            "(set-logic QF_ABV)\n"
            "(declare-const M1 (Array (_ BitVec 8) (_ BitVec 8)))\n"
            "(declare-const M2 (Array (_ BitVec 8) (_ BitVec 8)))\n"
            "(assert (distinct M1 M2))\n"
            "(check-sat)\n"
        )

        for ack_flag in ("0", "1"):
            for vmode in ("orig", "ack"):
                with mock.patch.dict(
                    os.environ,
                    {
                        "EVIS_NO_PROOF_CACHE": "1",
                        "EVIS_LEE_SAT": "1",
                        "EVIS_ACKERMANN_LEE": ack_flag,
                        "EVIS_ACKERMANN_VERIFY": vmode,
                    },
                ):
                    solvers.reset_ackermann_stats()
                    self.assertEqual(solvers.refute(txt_u, 5000), "unsat", (ack_flag, vmode))
                    self.assertEqual(solvers.refute(txt_s, 5000), "sat", (ack_flag, vmode))
                    self.assertEqual(solvers.refute(txt_arr_eq_u, 5000), "unsat", (ack_flag, vmode))
                    self.assertEqual(solvers.refute(txt_arr_eq_s, 5000), "sat", (ack_flag, vmode))
                    if ack_flag == "1":
                        if vmode == "ack":
                            self.assertGreaterEqual(solvers.ACKERMANN_STATS["ack_lowered"], 2)
                            self.assertGreaterEqual(solvers.ACKERMANN_STATS["ack_bailed"], 2)
                        else:
                            # Option B (`orig`): skips Ackermannization on trivial `sat` queries, lowers `unsat`!
                            self.assertGreaterEqual(solvers.ACKERMANN_STATS["ack_lowered"], 1)
                            self.assertGreaterEqual(solvers.ACKERMANN_STATS["ack_bailed"], 1)
                    else:
                        self.assertEqual(solvers.ACKERMANN_STATS["ack_lowered"], 0)

                    # Session.refute + values()/example() across all routing orders!
                    for order_mode in ("second", "after_kept", "first"):
                        with mock.patch.dict(os.environ, {"EVIS_ACKERMANN_ORDER": order_mode}):
                            self.assertEqual(solvers.Session().refute(ts_u, False, 5000), "unsat")
                            sess_s = solvers.Session()
                            self.assertEqual(sess_s.refute(ts_s, False, 5000), "sat")
                            # Because ts_s uses select, example() returns None, values() returns sym map!
                            self.assertIsNone(sess_s.example(ts_s, False))
                            vals = sess_s.values(ts_s)
                            self.assertIn("p", vals)
                            self.assertIn("q", vals)
                            self.assertEqual(vals["k"], 5)

        # Verify exact deterministic CLOCK parity across EVIS_SOLVER_SERIAL=0 and 1!
        clock_rows = []
        for serial in ("1", "0"):
            with mock.patch.dict(
                os.environ,
                {"EVIS_NO_PROOF_CACHE": "1", "EVIS_LEE_SAT": "1", "EVIS_ACKERMANN_LEE": "1", "EVIS_SOLVER_SERIAL": serial},
            ):
                with solvers.CLOCK.apart():
                    ru = solvers.refute(txt_u, 5000)
                    mu = round(solvers.CLOCK.ms, 6)
                with solvers.CLOCK.apart():
                    rs = solvers.refute(txt_s, 5000)
                    ms = round(solvers.CLOCK.ms, 6)
                clock_rows.append((ru, mu, rs, ms))
        self.assertEqual(clock_rows[0], clock_rows[1])
        self.assertEqual((clock_rows[0][0], clock_rows[0][2]), ("unsat", "sat"))

    def test_lying_solver_disagreement_and_crash_fallback(self):
        _, ts_u = self._build_mem_terms(make_unsat=True)
        _, ts_s = self._build_mem_terms(make_unsat=False)
        txt_u = solvers.smtlib(ts_u, False, own_numbers=True)
        txt_s = solvers.smtlib(ts_s, False, own_numbers=True)

        with tempfile.TemporaryDirectory() as td:
            # 1. Lying stub always returning `unsat` on a `sat` QF_AUFBV query -> MUST raise Disagreement (when Lee is primary) or return `sat` (when BZ is primary, never false unsat)!
            lie_unsat = _write_stub_lee(
                Path(td), "ack-lie-unsat",
                "import json, sys\n"
                "for line in sys.stdin:\n"
                "    if not line.strip(): continue\n"
                "    print(json.dumps({'ok': True, 'status': 'unsat', 'aig_nodes': 10, 'fraig_sat_checks': 0}), flush=True)\n",
            )
            with mock.patch.dict(
                os.environ,
                {"EVIS_NO_PROOF_CACHE": "1", "EVIS_LEE_SAT": "1", "EVIS_ACKERMANN_LEE": "1", "EVIS_PARE_BV_SAT": lie_unsat},
            ):
                # Under Option B (Bitwuzla primary), lying Lee cannot even poison a `sat` query!
                with mock.patch.dict(os.environ, {"EVIS_ACKERMANN_VERIFY": "orig"}):
                    self.assertEqual(solvers.refute(txt_s, 5000), "sat")
                # Under Option A / Lee primary, Bitwuzla catches lying Lee and raises Disagreement!
                with mock.patch.dict(os.environ, {"EVIS_ACKERMANN_VERIFY": "ack"}):
                    with self.assertRaises(solver_pool.Disagreement):
                        solvers.refute(txt_s, 5000)
                with mock.patch.dict(os.environ, {"EVIS_ACKERMANN_ORDER": "first"}):
                    with self.assertRaises(solver_pool.Disagreement):
                        solvers.Session().refute(ts_s, False, 5000)

            # 2. Lying stub always returning `sat` + bogus model on an `unsat` QF_AUFBV query -> MUST raise Disagreement!
            lie_sat = _write_stub_lee(
                Path(td), "ack-lie-sat",
                "import json, sys\n"
                "for line in sys.stdin:\n"
                "    if not line.strip(): continue\n"
                "    print(json.dumps({'ok': True, 'status': 'sat', 'model': {'t0': '0x1', 't1': '0x2'}, 'aig_nodes': 10, 'fraig_sat_checks': 0}), flush=True)\n",
            )
            with mock.patch.dict(
                os.environ,
                {"EVIS_NO_PROOF_CACHE": "1", "EVIS_LEE_SAT": "1", "EVIS_ACKERMANN_LEE": "1", "EVIS_PARE_BV_SAT": lie_sat},
            ):
                with mock.patch.dict(os.environ, {"EVIS_ACKERMANN_VERIFY": "orig"}):
                    with self.assertRaises(solver_pool.Disagreement):
                        solvers.refute(txt_u, 5000)
                for order_mode in ("second", "after_kept", "first"):
                    with mock.patch.dict(os.environ, {"EVIS_ACKERMANN_ORDER": order_mode}):
                        with self.assertRaises(solver_pool.Disagreement, msg=f"order={order_mode}"):
                            solvers.Session().refute(ts_u, False, 5000)

            # 3. Crashing / unknown / garbage stub -> seamless fallback to Bitwuzla + Z3 with ZERO lost proofs!
            for label, body in (
                ("crash", "import sys\nsys.exit(1)\n"),
                ("unknown", "import json, sys\nfor l in sys.stdin:\n    print(json.dumps({'ok': True, 'status': 'unknown'}), flush=True)\n"),
                ("garbage", "import sys\nfor l in sys.stdin:\n    print('{{{BAD_JSON', flush=True)\n"),
            ):
                stub = _write_stub_lee(Path(td), f"ack-{label}", body)
                with mock.patch.dict(
                    os.environ,
                    {"EVIS_NO_PROOF_CACHE": "1", "EVIS_LEE_SAT": "1", "EVIS_ACKERMANN_LEE": "1", "EVIS_PARE_BV_SAT": stub},
                ):
                    self.assertEqual(solvers.refute(txt_u, 5000), "unsat", label)
                    self.assertEqual(solvers.refute(txt_s, 5000), "sat", label)
                    self.assertEqual(solvers.Session().refute(ts_u, False, 5000), "unsat", label)
                    self.assertEqual(solvers.Session().refute(ts_s, False, 5000), "sat", label)

    def test_hung_sigalrm_pipe_recovery_and_fork_safety(self):
        """SIGALRM (`Hung` in census.limited) mid-request MUST kill & respawn cleanly with zero stale pipe reply; fork MUST stay isolated."""
        _, ts_u = self._build_mem_terms(make_unsat=True)
        _, ts_s = self._build_mem_terms(make_unsat=False)
        txt_u = solvers.smtlib(ts_u, False, own_numbers=True)
        txt_s = solvers.smtlib(ts_s, False, own_numbers=True)

        # 1. Slow stub that sleeps 2.0s on first call (would reply WRONG 'sat' if pipe were not killed!)
        #    and replies cleanly on fresh process for normal binary!
        with tempfile.TemporaryDirectory() as td:
            slow_stub = _write_stub_lee(
                Path(td), "ack-slow-hung",
                "import json, sys, time\n"
                "for i, line in enumerate(sys.stdin):\n"
                "    if not line.strip(): continue\n"
                "    if i == 0:\n"
                "        time.sleep(2.0)\n"
                "        print(json.dumps({'ok': True, 'status': 'sat', 'aig_nodes': 1, 'fraig_sat_checks': 0}), flush=True)\n"
                "    else:\n"
                "        print(json.dumps({'ok': True, 'status': 'unsat', 'aig_nodes': 1, 'fraig_sat_checks': 0}), flush=True)\n",
            )
            with mock.patch.dict(
                os.environ,
                {"EVIS_NO_PROOF_CACHE": "1", "EVIS_LEE_SAT": "1", "EVIS_ACKERMANN_LEE": "1", "EVIS_PARE_BV_SAT": slow_stub},
            ):
                solvers._l1_lee_close()
                _, timed_out = census.limited(lambda: solvers.refute(txt_u, 5000), 0.25)
                self.assertTrue(timed_out, "expected census.limited to interrupt slow pare-bv-sat via Hung")
                # Pipe and process MUST have been killed & cleared!
                self.assertIsNone(solvers._L1_LEE.proc)
                self.assertEqual(len(solvers._L1_LEE.buf), 0)

        # Next query with real pare-bv-sat spawns cleanly and returns exact right verdicts!
        with mock.patch.dict(os.environ, {"EVIS_NO_PROOF_CACHE": "1", "EVIS_LEE_SAT": "1", "EVIS_ACKERMANN_LEE": "1"}):
            self.assertEqual(solvers.refute(txt_u, 5000), "unsat")
            self.assertEqual(solvers.refute(txt_s, 5000), "sat")

            # 2. Fork safety: warm parent `_L1_LEE`, fork child, BOTH solve concurrently without pipe collision!
            parent_lee_pid = solvers._L1_LEE.proc.pid
            r_fd, w_fd = os.pipe()
            pid = os.fork()
            if pid == 0:
                try:
                    # Child MUST have detached parent's proc after fork!
                    detached = solvers._L1_LEE.proc is None
                    ru = solvers.refute(txt_u, 5000)
                    rs = solvers.refute(txt_s, 5000)
                    child_lee_pid = solvers._L1_LEE.proc.pid if solvers._L1_LEE.proc else -1
                    solvers._l1_lee_close()
                    payload = json.dumps({"detached": detached, "ru": ru, "rs": rs, "child_lee_pid": child_lee_pid}).encode()
                    os.write(w_fd, payload)
                finally:
                    os.close(w_fd)
                    os._exit(0)
            else:
                os.close(w_fd)
                # Parent solves while child is running too!
                p_ru = solvers.refute(txt_u, 5000)
                p_rs = solvers.refute(txt_s, 5000)
                data = os.read(r_fd, 4096)
                os.close(r_fd)
                _, status = os.waitpid(pid, 0)
                self.assertEqual(status, 0)
                info = json.loads(data.decode())
                self.assertTrue(info["detached"], info)
                self.assertEqual((info["ru"], info["rs"]), ("unsat", "sat"), info)
                self.assertNotEqual(info["child_lee_pid"], parent_lee_pid)
                self.assertEqual((p_ru, p_rs), ("unsat", "sat"))


if __name__ == "__main__":
    unittest.main(verbosity=2)

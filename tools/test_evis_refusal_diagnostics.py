#!/usr/bin/env python3
"""Refusals travel alongside vector candidates, including when there are no candidates at all."""
import contextlib
import dataclasses
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from evis_cache import artifact_cache, config
from evis_cli import driver
from evis_opt import _context, arbiter, plan, plan_schema, vec
from pare_opt_x86_ext import coldexit_planner, dynout_planner, kernels, planner, reduce_planner, strided_planner, walker_planner
from pare_x86_core import solver

EARLY, LATE = _context.EARLY, _context.LINKED
IR, TURN, PROOF = "a" * 64, "b" * 64, "4" * 64
DIGESTS = "1" * 64, "2" * 64


def loop(function="hot", header=2, **more):
    return dict(function=function, header=header, turn=TURN, steps=24, forks=0, vectorized=False, source="a.rs:7") | more


def turn(stride=1):
    """A byte store with or without gaps. The two real planners can refuse it before needing any machine code."""
    text = dict(nodes=[dict(op="const", w=64, a=[], c=[0]), dict(op="const", w=8, a=[], c=[5])],
                streams=[dict(root=0, stride=stride, lo=0, hi=1, reads=False, writes=True)], outs=[dict(stream=0, elements=[[0, 1]])],
                tables=[], blocks=[], slots=[], kept=[], stop=[])
    return dict(text=json.dumps(text), copy=False, blocks=["cannot lower"])


def accepted():
    entry = dict(function="won", header=2, kind="lanes", lanes=16, region="won#L2", turn=TURN, ir=IR, proof=PROOF)
    evidence = {PROOF: dict(steps=24, cost=1.0, proofs=[], source="a.rs:7")}
    return [entry], evidence, [dict(loop("won"), why="", lanes=16)]


class Case(unittest.TestCase):
    def setUp(self):
        self.d = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.contracts, self.survey = self.d / "contracts", self.d / "survey"
        self.contracts.mkdir()
        self.survey.mkdir()
        env = {k: v for k, v in os.environ.items() if not k.startswith(("EVIS_", "PARE_"))}
        env.update(EVIS_ENGINES="vec", EVIS_PROOF_CACHE=str(self.d / "cache"), EVIS_CACHE_KEY=str(self.d / "key"),
                   EVIS_PLUGIN=str(self.d / "plugin.so"), EVIS_DYNOUT_COPIES="1")
        self.enterContext(mock.patch.dict(os.environ, env, clear=True))
        self.addCleanup(arbiter.pending_log.reset, arbiter.pending_log.set(None))

    def survey_file(self, folder, *loops, hook=EARLY, module="mod", turns=None, ir=IR):
        path = self.survey / folder / f"{module}.json"
        path.parent.mkdir(exist_ok=True, parents=True)
        data = dict(kernels=kernels.digest(), module=module, hook=hook, functions={x["function"]: ir for x in loops},
                    loops=loops, turns=turns if turns is not None else {TURN: dict(blocks=[])})
        path.write_text(json.dumps(data))
        path.with_suffix(".ll").write_text("")
        return path

    def result(self):
        return arbiter.arbitrate(driver.wanted(driver.candidates(self.contracts, self.survey, 2)))


class Refusals(Case):
    def test_real_ordinary_and_strided_only_refusals(self):
        self.survey_file("vec", loop("dense", vectorized=True), loop("gaps", turn="s", vectorized=True), hook=LATE,
                         turns={TURN: turn(), "s": turn(3)})
        # plan.make writes the companion even for a valid empty plan.
        Path(os.environ["EVIS_PLUGIN"]).touch()
        out = self.d / "evis_plan.json"
        self.enterContext(mock.patch.object(driver.Libevis, "digests", return_value=DIGESTS))
        made, result = plan.make(self.contracts, self.survey, out, 2)
        self.assertFalse(plan_schema.entries_of(made))
        self.assertEqual(result.decisions, ())
        side = json.loads(arbiter.companion(out).read_text())
        self.assertEqual((side["counts"], side["arbiter_decisions"], side["evidence"]), ({}, [], {}))
        self.assertEqual(side["planner_refusals"], [
            dict(family=family, hook=LATE, module="mod", function=name, header=2, source="a.rs:7", width=None,
                 stage="llvm_vectorized", reason="LLVM vectorizes this loop itself", origin="planner")
            for name, family in (("dense", "ordinary"), ("gaps", "strided"))])
        with mock.patch.object(planner, "make", side_effect=AssertionError), mock.patch.object(strided_planner, "make", side_effect=AssertionError):
            self.assertEqual(self.result().planner_refusals, result.planner_refusals)

    def test_every_family_cold_warm_and_disabled_cache(self):
        self.survey_file("vec", loop("plain"), loop("sparse", turn="s"), turns={TURN: turn(), "s": turn(5)})
        self.survey_file("reduce", loop("sum", reductions=[{"op": "add"}]), hook=LATE)
        self.survey_file("vec/walker", loop("walk"), turns={TURN: dict(blocks=[dict(lanes=4)])})
        self.survey_file("vec/coldexit", loop("cold"))
        self.survey_file("vec/dynout", loop("copy", mode="copy"))
        cases = [(planner, "ordinary", "plain", "not decided in 8 s", "timeout"),
                 (strided_planner, "strided", "sparse", "not proved: block equivalence", "proof_failed"),
                 (reduce_planner, "reduction", "sum", "no block: cannot lower", "no_block"),
                 (walker_planner, "walker", "walk", "not cheaper", "price_rejected"),
                 (coldexit_planner, "coldexit", "cold", "undef or poison: load", "wd01_vetoed"),
                 (dynout_planner, "dynout", "copy", "LLVM vectorizes this loop itself", "llvm_vectorized")]
        mocks = []
        for p, _, name, why, _ in cases:
            row = dict(loop(name, turn="s" if name == "sparse" else TURN), why=why, lanes=8)
            mocks.append(self.enterContext(mock.patch.object(p, "make", return_value=([], {}, [row]))))
        cold = self.result()
        self.assertFalse(cold.decisions)
        self.assertEqual(len(cold.planner_refusals), len(cases))
        self.assertEqual({r["family"]: r for r in cold.planner_refusals}, {
            family: dict(family=family, hook=LATE if name == "sum" else EARLY, module="mod", function=name,
                         header=2, width=8, source="a.rs:7", stage=stage, reason=why, origin="planner")
            for _, family, name, why, stage in cases})
        self.assertEqual(self.result().planner_refusals, cold.planner_refusals)
        self.assertEqual([m.call_count for m in mocks], [1] * 6)
        with _context.environment(EVIS_NO_PROOF_CACHE=1):
            self.assertEqual(self.result().planner_refusals, cold.planner_refusals)
        self.assertEqual([m.call_count for m in mocks], [2] * 6)

    def test_two_hooks_and_identical_turns(self):
        for module, hook in (("a", EARLY), ("b", LATE), ("c", LATE)):
            self.survey_file("vec", loop(), hook=hook, module=module)
        rows = [dict(loop(), why=why) for why in ("no single contract", "not cheaper", "not proved: order")]
        # The full driver intentionally drops the early hook after fat LTO. Exercise both at the engine boundary.
        with mock.patch.object(planner, "make", return_value=([], {}, rows)) as make:
            for _ in range(2):
                self.assertEqual([(r["module"], r["hook"], r["stage"]) for r in arbiter.arbitrate(vec.candidates(self.contracts, self.survey)).planner_refusals],
                                 [("a", EARLY, "no_contract"), ("b", LATE, "price_rejected"), ("c", LATE, "proof_failed")])
            self.assertEqual(make.call_count, 1)

    def test_vetoes_and_disabled_modes_do_not_call_a_planner(self):
        self.survey_file("vec", loop(), turns={TURN: dict(blocks=[{}])})
        self.survey_file("vec/walker", loop("empty"))
        self.survey_file("vec/dynout", loop("off", mode="compact"))
        at = ("hot", EARLY, 2)
        ctx = dataclasses.replace(_context.load(self.contracts), undefined=frozenset([at]), routes={at: []})
        with mock.patch.object(_context, "load", return_value=ctx):
            for p in (planner, walker_planner, dynout_planner):
                self.enterContext(mock.patch.object(p, "make", side_effect=AssertionError))
            result = self.result()
        self.assertEqual([(r["function"], r["stage"]) for r in result.planner_refusals], [("hot", "wd01_vetoed"), ("empty", "no_block")])
        self.assertIsNone(ctx.diagnostics)

    def test_failure_kinds(self):
        for why, stage in (("not cheaper: 16 turns at once are a call or have a branch", "no_block"),
                           ("not proved: block proof exceeded 45s", "timeout"), ("a promise about a value that may be undefined", "wd01_vetoed"),
                           ("only moves or fills, in few steps", "price_rejected"), ("not proved: order", "proof_failed"),
                           ("steady_state: 1.2x", "price_rejected"), ("not decided in 12 s", "timeout"),
                           ("the plugin: volatile", "plugin_refused"), ("unfamiliar", "planner_refused")):
            with self.subTest(why=why):
                self.assertEqual(vec.refusal_stage({"why": why}), stage)
        self.assertEqual(vec.refusal_stage(dict(why="not proved: block", proofs=[dict(proved=False, timeout=True)])), "timeout")
        self.assertEqual(vec.refusal_stage(dict(why="unmentioned memory", turn_proof=None)), "proof_failed")

    def test_refuted_vs_timeout_classification(self):
        refuted_rows = [
            dict(why="not proved: block proof exceeded 45s", proofs=[dict(proved=False, timeout=True, bitwuzla_status="unknown", z3_status="sat")]),
            dict(why="not proved: block", proofs=[dict(proved=False, bitwuzla_status="sat", z3_status="unknown")]),
            dict(why="not proved: block", proofs=[dict(proved=False, bitwuzla_status="sat", z3_status="sat")]),
            dict(why="not proved: block", proofs=[dict(proved=False, bitwuzla_status="unsat", z3_status="sat")]),
            dict(why="not proved: block", proofs=[dict(proved=False, timeout=True, why="proof exceeded 45s"), dict(proved=False, bitwuzla="unknown", z3="sat")]),
            dict(why="not proved: block", proofs=[dict(proved=False, answers=["unknown", "sat"])]),
            dict(why="not proved: block", proofs=[dict(proved=False, failed={"q": ["unknown", "sat"]})]),
            dict(why="not proved: block (bitwuzla=unknown, z3=sat)"),
            dict(why="not proved: block proof exceeded 45s; z3 returned sat."),
            dict(why="not proved: block", details=dict(counterexample=dict(x=1)), timeout=True),
            dict(why="not proved: turn", turn_proof=dict(bitwuzla_status="unknown", z3_status="sat")),
        ]
        for row in refuted_rows:
            with self.subTest(expected="refuted", row=row):
                self.assertEqual(vec.refusal_stage(row), "refuted")

        timeout_rows = [
            dict(why="not decided in 8 s"),
            dict(why="not proved: block proof exceeded 45s", proofs=[dict(proved=False, timeout=True)]),
            dict(why="not proved: block", proofs=[dict(proved=False, bitwuzla_status="unknown", z3_status="unknown")]),
            dict(why="not proved: block", proofs=[dict(proved=False, bitwuzla_status="unsat", z3_status="unknown")]),
            dict(why="not proved: block", proofs=[dict(proved=False, bitwuzla_status="unknown", z3_status="unsat")]),
            dict(why="not proved: block (bitwuzla=unknown, z3=unknown)"),
            dict(why="not proved: block ('unknown', 'unsat')"),
            dict(why="not proved: block", proofs=[dict(proved=True, z3_status="sat"), dict(proved=False, timeout=True)]),
        ]
        for row in timeout_rows:
            with self.subTest(expected="timeout", row=row):
                self.assertEqual(vec.refusal_stage(row), "timeout")

        non_sat_rows = [
            (dict(why="not proved: block llvm.uadd.sat.i8"), "proof_failed"),
            (dict(why="not proved: block uadd_sat"), "proof_failed"),
            (dict(why="not proved: block usub.sat"), "proof_failed"),
            (dict(why="not proved: block unsat"), "proof_failed"),
            (dict(why="not proved: block not refuted, no counterexample"), "proof_failed"),
            (dict(why="not proved: block saturating add"), "proof_failed"),
            (dict(why="unknown callee foo"), "planner_refused"),
        ]
        for row, expected in non_sat_rows:
            with self.subTest(expected=expected, row=row):
                self.assertEqual(vec.refusal_stage(row), expected)

    def test_refuted_and_timeout_cold_warm_negative_cache(self):
        self.survey_file("vec/walker", loop("refuted_w"), loop("timed_w"),
                         turns={TURN: dict(blocks=[dict(lanes=8)])})
        self.survey_file("vec/coldexit", loop("refuted_c"), loop("timed_c"))
        w_rows = [
            dict(loop("refuted_w"), lanes=8, why="not proved: block proof exceeded 45s",
                 proofs=[dict(name="block", proved=False, timeout=True, bitwuzla_status="unknown", z3_status="sat", why="proof exceeded 45s")]),
            dict(loop("timed_w"), lanes=8, why="not proved: block proof exceeded 45s",
                 proofs=[dict(name="block", proved=False, timeout=True, bitwuzla_status="unknown", z3_status="unknown", why="proof exceeded 45s")]),
        ]
        c_rows = [
            dict(loop("refuted_c"), lanes=4, why="not proved: order ['own bytes 0']",
                 proofs=[dict(name="order coldexit", proved=False, bitwuzla_status="sat", z3_status="sat", why="['own bytes 0']")]),
            dict(loop("timed_c"), lanes=4, why="not proved: block ['q0']",
                 proofs=[dict(name="block", proved=False, bitwuzla_status="unknown", z3_status="unsat", why="['q0']")]),
        ]
        with mock.patch.object(walker_planner, "make", return_value=([], {}, w_rows)) as wm, \
                mock.patch.object(coldexit_planner, "make", return_value=([], {}, c_rows)) as cm:
            cold = self.result()
            warm = self.result()
            self.assertEqual((wm.call_count, cm.call_count), (1, 1))
        self.assertEqual(cold.planner_refusals, warm.planner_refusals)
        self.assertEqual({r["function"]: r["stage"] for r in cold.planner_refusals}, {
            "refuted_w": "refuted", "timed_w": "timeout", "refuted_c": "refuted", "timed_c": "timeout"})
        self.assertEqual({tuple(sorted(r)) for r in cold.planner_refusals}, {
            ("family", "function", "header", "hook", "module", "origin", "reason", "source", "stage", "width")})

    def test_remembered_preserves_solver_verdicts_without_touching_proved_rows(self):
        from pare_opt_x86_ext import coldexit_proofs, machine
        out = self.d / "proofs_out"
        with mock.patch.object(machine, "OUT", out):
            calls = []
            def ask(bz, z3_st, verified):
                calls.append((bz, z3_st, verified))
                details = {"queries": 3} if verified else {"queries": 3, "failed": ["q0"]}
                return solver.DualSmtResult("p", bz, z3_st, verified, 120.0, details)

            refuted_cold = coldexit_proofs._remembered("p_ref", ["s1"], lambda: ask("unknown", "sat", False))
            refuted_warm = coldexit_proofs._remembered("p_ref", ["s1"], lambda: self.fail("should hit negative cache"))
            self.assertEqual(refuted_cold, refuted_warm)
            self.assertEqual((refuted_cold["bitwuzla_status"], refuted_cold["z3_status"]), ("unknown", "sat"))
            self.assertEqual(vec.refusal_stage(dict(why="not proved: p_ref proof exceeded 45s", proofs=[{**refuted_warm, "timeout": True}])), "refuted")

            timeout_cold = coldexit_proofs._remembered("p_to", ["s2"], lambda: ask("unknown", "unknown", False))
            timeout_warm = coldexit_proofs._remembered("p_to", ["s2"], lambda: self.fail("should hit negative cache"))
            self.assertEqual(timeout_cold, timeout_warm)
            self.assertEqual((timeout_cold["bitwuzla_status"], timeout_cold["z3_status"]), ("unknown", "unknown"))
            self.assertEqual(vec.refusal_stage(dict(why="not proved: p_to ['q0']", proofs=[timeout_warm])), "timeout")

            ok_cold = coldexit_proofs._remembered("p_ok", ["s3"], lambda: ask("unsat", "unsat", True))
            ok_warm = coldexit_proofs._remembered("p_ok", ["s3"], lambda: self.fail("should hit positive cache"))
            self.assertEqual(ok_cold, ok_warm)
            self.assertNotIn("bitwuzla_status", ok_cold)
            self.assertNotIn("z3_status", ok_cold)
            self.assertEqual(len(calls), 3)

    def test_real_reduction_and_surveyed_planner_rows_without_turn(self):
        # turns.selected emits a refusal without a turn id when the survey lost its text.
        self.survey_file("reduce", loop("sum", reductions=[{"op": "add"}]))
        self.survey_file("vec/coldexit", loop("cold"))
        self.survey_file("vec/dynout", loop("copy", mode="copy"))
        result = self.result()
        self.assertEqual([(r["family"], r["function"], r["reason"]) for r in result.planner_refusals],
                         [(f, n, "the survey has no text for this turn") for f, n in
                          (("reduction", "sum"), ("coldexit", "cold"), ("dynout", "copy"))])

    def test_real_walker_refuses_a_turn_of_another_version(self):
        block = dict(name="block", lanes=4, fold="", units=[])
        self.survey_file("vec/walker", loop("walk"), turns={TURN: dict(text="{}", blocks=[block])})
        row, = self.result().planner_refusals
        self.assertEqual((row["family"], row["function"], row["stage"]), ("walker", "walk", "planner_refused"))
        self.assertIn("a turn of another version", row["reason"])

    def test_driver_isolates_errors_and_does_not_cache_them(self):
        self.survey_file("vec", loop())
        self.survey_file("vec/coldexit", loop("cold"))
        Path(os.environ["EVIS_PLUGIN"]).touch()
        back = driver.Libevis()
        with mock.patch.object(planner, "make", side_effect=TypeError("bad call")) as bad, contextlib.redirect_stderr(io.StringIO()) as err:
            for _ in range(2):
                result = arbiter.arbitrate(back.candidates(self.d))
                self.assertEqual([r["family"] for r in result.planner_refusals], ["coldexit"])
            self.assertEqual(bad.call_count, 2)
            with self.assertRaisesRegex(TypeError, "bad call"):
                driver.candidates(self.contracts, self.survey)
        self.assertIn("[evis ERROR]", err.getvalue())
        self.assertEqual([e["planner"] for e in back.broken], ["evis_opt.vec.lanes"])

    def test_no_stale_diagnostics_in_the_next_plan(self):
        self.survey_file("vec", loop("first", vectorized=True), turns={TURN: turn()})
        first = self.result()
        self.assertTrue(first.planner_refusals)
        self.assertFalse(arbiter.arbitrate([]).planner_refusals)
        vec.candidates(self.contracts, self.survey)  # abandoned before arbitration
        with _context.environment(EVIS_ENGINES="hints"):
            self.assertFalse(self.result().planner_refusals)
        dest = self.d / "first.json"
        arbiter.write(dest, first, *DIGESTS)
        self.assertEqual(json.loads(arbiter.companion(dest).read_text())["planner_refusals"], list(first.planner_refusals))


class Cache(Case):
    def test_negative_payload_mixed_hit_and_legacy_sentinel(self):
        a, b, old = [(name, EARLY, 1) for name in ("a", "b", "old")]
        question = lambda n: ["input", list(n)]  # noqa: E731
        artifact_cache.put("test", question(old), {"__evis_none__": True})
        reason = dict(family="ordinary", hook=EARLY, module="m", function="a", header=1, source="", stage="timeout", width=8, reason="not decided in 1 s")
        rows = {}

        def work(missing):
            self.assertEqual(missing, [a, b])
            rows[a] = [reason]
            rows[b] = [dict(reason, function="b", width=16)]
            return {b: ["won on retry"]}

        def ask(fn, diagnostics):
            return _context.remembered("test", lambda: "input", [a, old, b, a], fn, cache_missing=True, refusals=diagnostics)
        cold = ask(work, rows)
        self.assertEqual(cold, {b: ["won on retry"]})
        self.assertEqual(artifact_cache.get("test", question(a)), {"__evis_none__": True, "refusals": [reason]})
        warm = {}
        self.assertEqual(ask(self.fail, warm), cold)
        self.assertEqual(warm, rows)
        self.assertNotIn(old, warm)
        self.assertEqual(ask(self.fail, None), cold)

    def test_diagnostics_cannot_prevent_reuse_of_an_accepted_answer(self):
        at = ("won", EARLY, 2)
        rows = {at: [dict(reason="ambiguous literal <ir 0>")]}
        got = _context.remembered("test", lambda: "input", [at], lambda _: {at: [1]}, refusals=rows)
        self.assertEqual(got, {at: [1]})
        self.assertEqual(_context.remembered("test", lambda: "input", [at], self.fail), got)

    def test_wall64_count_fingerprints_and_worker_count(self):
        at = ("hot", EARLY, 2)
        asked = []

        def build(flavour, ir, jobs):
            self.survey = self.d / flavour
            self.survey_file("vec", loop(), ir=ir)
            ctx = _context.load(self.contracts)
            rows = {}

            def work(missing):
                asked.extend(missing)
                rows[at] = [dict(reason="proof for " + ir)]
                return {}
            with mock.patch.object(solver, "default_jobs", return_value=jobs), _context.environment(EVIS_WORKERS=jobs, PARE_JOBS=jobs):
                about = _context.depends(ctx, self.survey / "vec")
                found = _context.remembered("test", lambda: about, [at], work, cache_missing=True, refusals=rows)
                self.assertEqual(found, {})
                self.assertEqual(rows[at], [dict(reason="proof for " + ir)])
                return about.of(at)[0]
        self.assertEqual(build("wall64", IR, 1), build("count", "d" * 64, 2))
        self.assertEqual(asked, [at])


class Plans(Case):
    def test_accepted_plan_matches_d738878_with_and_without_cache(self):
        self.survey_file("vec", loop("won"), loop("lost"))
        entries, evidence, rows = accepted()
        rows.append(dict(loop("lost"), lanes=4, why="not proved: order"))
        with mock.patch.object(planner, "make", return_value=(entries, evidence, rows)) as make:
            cold = self.result()
            warm = self.result()
            self.assertEqual(make.call_count, 1)
        reference = arbiter.arbitrate([cold.accepted[0].candidate])
        self.assertEqual(cold.decisions, warm.decisions)
        self.assertEqual(cold.decisions, reference.decisions)
        self.assertEqual([d.candidate.function for d in cold.accepted], ["won"])
        self.assertEqual(cold.planner_refusals, warm.planner_refusals)
        self.assertEqual([r["function"] for r in cold.planner_refusals], ["lost"])
        paths = [self.d / (n + ".json") for n in ("cold", "warm", "reference")]
        for path, result in zip(paths, (cold, warm, reference), strict=True):
            made = arbiter.write(path, result, *DIGESTS, b"k" * 32)
            # Measured on d738878 with these same entry and evidence fixtures.
            self.assertEqual(made["digests"]["plan_sha256"], "d5cc19f02165aede90bf8ccffa89572db35aff4cc3039482841097a88071654e")
            self.assertEqual(plan_schema.verify_plan(made), (True, []))
        self.assertEqual(len({p.read_bytes() for p in paths}), 1)
        a, b, c = [json.loads(arbiter.companion(p).read_text()) for p in paths]
        self.assertEqual(a, b)
        self.assertEqual(a.pop("planner_refusals"), list(cold.planner_refusals))
        self.assertFalse(c.pop("planner_refusals"))
        self.assertEqual(a, c)

    def test_gate_uses_survey_module_without_changing_the_proof(self):
        self.survey_file("vec", loop("won"))
        entries, evidence, rows = accepted()
        evidence[PROOF]["cost"] = 24
        with mock.patch.object(planner, "make", return_value=(entries, evidence, rows)) as make:
            for _ in range(2):
                result = self.result()
                self.assertEqual(result.count(), {"margin_rejected": 1})
                row, = result.planner_refusals
                self.assertEqual((row["origin"], row["module"], row["source"], row["stage"], row["width"]),
                                 ("arbiter", "mod", "a.rs:7", "price_rejected", 16))
                self.assertEqual(result.decisions[0].candidate.module, "")
                self.assertNotIn("module", result.decisions[0].candidate.evidence)
            self.assertEqual(make.call_count, 1)

    def test_arbiter_gate_diagnostics_preserve_every_verdict(self):
        self.survey_file("vec", loop("won"))
        with mock.patch.object(planner, "make", return_value=accepted()):
            good, = vec.candidates(self.contracts, self.survey)
        slow = dataclasses.replace(good, function="slow", cost=dataclasses.replace(good.cost, kernel_uops_per_turn=24))
        llvm = dataclasses.replace(good, function="llvm", loop=dataclasses.replace(good.loop, llvm_vectorized=True))
        result = arbiter.arbitrate([slow, good, llvm])
        self.assertEqual([d.verdict for d in result.decisions], ["margin_rejected", "accepted", "margin_rejected"])
        self.assertEqual([(r["function"], r["stage"]) for r in result.planner_refusals], [("slow", "price_rejected"), ("llvm", "llvm_vectorized")])
        self.assertEqual(arbiter.make_plan(result, *DIGESTS)[0], arbiter.make_plan(arbiter.arbitrate([good]), *DIGESTS)[0])

    def test_failed_width_retry_and_call_price_gate(self):
        self.survey_file("vec", loop("won"))
        contract = dict(kind="loop", contract_complete=True, effects=[],
                        metadata=dict(function="won", header_block=2, inlined_calls=[dict(callee="helper")]))
        ctx = dataclasses.replace(_context.load(self.contracts), regions=(contract,))
        calls = []

        def make(*args, force=None, **kwargs):
            calls.append(force)
            if force is None:
                return [], {}, [dict(loop("won"), why="not proved: block", lanes=16)]
            entries, evidence, rows = accepted()
            entries[0]["lanes"] = force
            facts = dict(contract="d" * 64)
            evidence[PROOF].update(turn_proof=facts)
            rows[0].update(lanes=force, cost=24 if force == 8 else 1, turn_proof=facts)
            return entries, evidence, rows

        with mock.patch.object(_context, "load", return_value=ctx), mock.patch.object(planner, "make", make), mock.patch.object(vec, "stacks", return_value={}):
            with mock.patch.object(_context, "depends", return_value="calls"):
                cold, warm = self.result(), self.result()
        self.assertEqual(calls, [None, 8, 4])
        self.assertEqual(cold.decisions, warm.decisions)
        self.assertEqual([d.candidate.params["lanes"] for d in cold.accepted], [4])
        self.assertEqual(cold.planner_refusals, warm.planner_refusals)
        self.assertEqual([(r["width"], r["stage"]) for r in cold.planner_refusals], [(16, "proof_failed"), (8, "price_rejected")])

    def test_refuted_alongside_accepted_preserves_plan_sha256_cold_and_warm(self):
        self.survey_file("vec", loop("won"), loop("cgmath_refuted"), loop("genuine_to"))
        entries, evidence, rows = accepted()
        rows.append(dict(loop("cgmath_refuted"), lanes=8, why="not proved: block proof exceeded 45s",
                         proofs=[dict(name="block", proved=False, timeout=True, bitwuzla_status="unknown", z3_status="sat", why="proof exceeded 45s")]))
        rows.append(dict(loop("genuine_to"), lanes=8, why="not proved: block proof exceeded 45s",
                         proofs=[dict(name="block", proved=False, timeout=True, bitwuzla_status="unknown", z3_status="unknown", why="proof exceeded 45s")]))
        with mock.patch.object(planner, "make", return_value=(entries, evidence, rows)) as make:
            cold = self.result()
            warm = self.result()
            self.assertEqual(make.call_count, 1)
        self.assertEqual(cold.decisions, warm.decisions)
        self.assertEqual(cold.planner_refusals, warm.planner_refusals)
        self.assertEqual({r["function"]: r["stage"] for r in cold.planner_refusals},
                         {"cgmath_refuted": "refuted", "genuine_to": "timeout"})
        for tag, res in (("cold_ref", cold), ("warm_ref", warm)):
            made = arbiter.write(self.d / f"{tag}.json", res, *DIGESTS, b"k" * 32)
            self.assertEqual(made["digests"]["plan_sha256"], "d5cc19f02165aede90bf8ccffa89572db35aff4cc3039482841097a88071654e")


if __name__ == "__main__":
    unittest.main(verbosity=2)

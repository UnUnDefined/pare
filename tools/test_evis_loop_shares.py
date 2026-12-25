#!/usr/bin/env python3
"""Open-only tests for the read-only Callgrind and refusal reports."""
from collections import Counter
import contextlib
import io
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock

from evis_bench import loop_shares as ls, refusal_report as rr


TRACE = """positions: instr line
events: Ir
summary: 100
ob=/tmp/workloads
fl=/src/lib.c
fn=hot
0x100 7 1
0x101 8 20
0x102 9 20
cfn=nested
calls=20 0x200 1
0x102 9 30
0x103 10 20
jcnd=19/20 0x101 8
0x103 10
0x104 11 1
fn=nested
0x200 1 30
ob=/lib/libc.so
fn=free
0x300 15 8
totals: 100
"""


def reason(fn="hot", header=2, **more):
    return dict(function=fn, header=header, family="ordinary", hook="optimizer_early", module="m", source="lib.c:8",
                stage="timeout", reason="Not decided in 3 s", origin="planner", width=8) | more


def invoke(main, *argv, status=0):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        assert main(list(map(str, argv))) == status
    return out.getvalue()


class Profile(unittest.TestCase):
    def test_totals_calls_and_observed_loop(self):
        profile = ls.profile(TRACE)
        self.assertEqual(profile["ir"], 100)
        self.assertEqual({f: x["ir"] for f, x in profile["functions"].items()}, {"hot": 62, "nested": 30, "free": 8})
        loop, = profile["loops"]
        self.assertEqual((loop["pc"], loop["ir"], loop["share"]), ("0x101", 60, .60))
        self.assertEqual(loop["sources"], ["/src/lib.c:10", "/src/lib.c:8"])
        doc = dict(workloads={"adler2": profile}, missing={})
        table = ls.markdown(doc, 1)
        self.assertIn("60.00%", table)
        self.assertIn("62.00%", table)
        self.assertNotIn("nested", table)
        self.assertIn(r"\|", ls.cell("a|b"))
        with self.assertRaises(ValueError):
            ls.profile(TRACE.replace("totals: 100", "totals: 99"))
        with self.assertRaises(ValueError):
            ls.profile("summary: 0")

    def test_natural_loops(self):
        def bodies(costs, jumps):
            return {head: body for head, _, body in ls.natural_loops(costs, jumps)}
        # Exclusive function Ir, inclusive loop bodies. The inner loop runs
        # five times per outer turn.
        self.assertEqual(bodies({1: 1, 2: 3, 3: 15, 4: 15, 5: 3, 6: 1}, {(4, 3): 12, (5, 2): 2}),
                         {2: {2, 3, 4, 5}, 3: {3, 4}})
        # A non-contiguous loop with a forward back edge.
        self.assertEqual(bodies({1: 1, 2: 3, 3: 1, 4: 3}, {(1, 4): 1, (4, 2): 3, (2, 4): 2}), {4: {2, 4}})
        self.assertEqual(bodies({1: 1, 2: 9, 3: 1}, {(2, 2): 8}), {2: {2}})
        self.assertEqual(bodies({1: 2, 2: 4, 3: 5}, {(1, 3): 1, (3, 2): 3}), {})  # two entries

    def test_ambiguous_source_is_not_a_site(self):
        for sites in ([reason(), reason(header=5)], [reason(), reason(module="other")], [reason(source="other.c:8")]):
            loops = ls.profile(TRACE)["loops"]
            ls.attach(loops, {"hot": sites})
            self.assertNotIn("site", loops[0])
        loops = ls.profile(TRACE)["loops"]
        loops.append(dict(loops[0], pc="0x300"))
        ls.attach(loops, {"hot": [reason()]})
        self.assertFalse(any("site" in x for x in loops))

    def test_roster(self):
        self.assertEqual(Counter(r["corpus"] for r in ls.catalog().values()), {"dev84": 84, "train_cc": 12, "val_fresh": 28})
        self.assertEqual({r["split"] for r in ls.catalog("dev84").values()}, set(ls.SPLITS))
        self.assertEqual(Counter(r["lang"] for r in ls.catalog().values()), {"rust": 101, "cpp": 6, "c": 17})
        for main in (ls.main, rr.main):
            for args in (["--only", "unknown"], ["--top", "0"], ["--corpus", "other"]):
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    main(args)


class Refusals(unittest.TestCase):
    def test_artifact_formats_flags_and_legacy_gate(self):
        stats = Counter()
        for answer in ({"__evis_none__": True}, {"__evis_found__": {"winner": 1}}):
            artifact = {"body": json.dumps({"value": dict(answer, refusals=[reason()])}), "mac": "unused"}
            x, = rr.unpack(artifact, stats)
            self.assertEqual((x["header"], x["origin"], x["stage"]), (2, "planner", "timeout"))
        self.assertEqual(list(rr.unpack({"__evis_none__": True}, stats)), [])
        self.assertEqual(stats["legacy_sentinels"], 1)
        self.assertEqual(list(rr.unpack({"planner_refusals": [None, {}, reason(header=False)]}, stats)), [])
        self.assertEqual(stats["invalid"], 3)
        bad = dict(function="hot", header=2, proof="proof", verdict="margin_rejected", plan_kind="vec_lanes",
                   gates=[dict(gate="steady_state", passed=False, says="1.4x"),
                          dict(gate="breakeven", passed=True, says="ok"),
                          dict(gate="llvm_vectorized", passed=False, says="already done")])
        old = dict(evidence={"proof": {"source": "lib.c:8"}}, arbiter_decisions=[bad, dict(bad, verdict="accepted")])
        self.assertEqual([(x["stage"], x["source"]) for x in rr.unpack(old, stats)],
                         [("price_rejected", "lib.c:8"), ("llvm_vectorized", "lib.c:8")])
        # A new sidecar already identifies the family of the vector candidate.
        new = dict(old, planner_refusals=[reason(origin="arbiter")])
        self.assertEqual(len(list(rr.unpack(new, stats))), 1)

    def test_four_workloads_retries_nested_and_weighting(self):
        roster = ls.catalog()
        rows, records = {}, []
        for i, name in enumerate(("adler2", "cjson_doc", "timsort_records", "roaring_setops")):
            r = roster[name]
            fn, ir = f"fn{i}", 100 * (i + 1)
            loops = [dict(function=fn, pc="0x10", site=reason(fn), ir=60, share=60 / ir),
                     dict(function=fn, pc="0x24", site=reason(fn, 4), ir=30, share=30 / ir)]
            rows[name] = dict(**r, ir=ir, functions=ls.functions({fn: ir}, ir), loops=loops)
            records.extend([reason(fn, reason=f"  NOT DECIDED in {i + 1}.0 s"), reason(fn, width=16), reason(fn, 4)])
        records += [reason("fn0", stage="no_block"), reason("fn1", family="walker")]
        stats = Counter()
        r = rr.report(roster, rows, rr.unpack(records, stats), stats, 2)
        self.assertEqual((r["matched_loops"], len(r["top_loops"]), len(r["groups"])), (8, 2, 2))
        self.assertEqual([x["share"] for x in r["top_loops"]], [.6, .3])
        self.assertEqual(len(r["top_loops"][0]["refusals"]), 2)
        g, = r["top_groups_at_least_four"]
        self.assertEqual((g["workloads"], g["languages"], g["family"]), (4, ["c", "cpp", "rust"], "ordinary"))
        self.assertAlmostEqual(g["sum_of_peaks"], .6 + .3 + .2 + .15)
        self.assertIn("4 ★", rr.markdown(r))
        self.assertIn("C++", rr.markdown(r))
        self.assertNotEqual(rr.normalize("no block for i32"), rr.normalize("no block for i64"))

    def test_scope_collisions_and_no_function_credit(self):
        roster = ls.catalog()
        rows = {n: dict(**roster[n], **ls.profile(TRACE)) for n in ("http", "cjson_doc")}
        stats = Counter()
        data = [reason(), reason(workload="http", source=""), reason(corpus="train_cc", module="other")]
        rows["cjson_doc"]["loops"][0]["site"] = reason()
        r = rr.report(roster, rows, rr.unpack(data, stats), stats, 10)
        self.assertEqual(stats["unmatched_records"], 1)
        self.assertEqual((r["groups"], r["top_loops"]), ([], []))
        self.assertEqual(len(r["function_context"]), 2)
        self.assertIn("whole function", rr.markdown(r))
        self.assertIn("No refusals", rr.markdown(r))


class Integration(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.dev, self.cc, self.fresh, self.proof = (self.home / n for n in ("dev", "cc", "fresh", "proof"))
        self.enterContext(mock.patch.dict(os.environ, EVIS_DEV_CACHE=str(self.dev), EVIS_TRAIN_CC_CACHE=str(self.cc),
                                          EVIS_VAL_FRESH_CACHE=str(self.fresh), EVIS_PROOF_CACHE=str(self.proof),
                                          EVIS_CACHE_KEY=str(self.home / "no-key")))
        self.ledger = self.put(self.fresh / "ledger.jsonl", {"existing": True})
        self.artifact = self.put(self.proof / "artifacts/evis-opt-vec/abcd/a.json",
                                 {"body": json.dumps({"value": {"__evis_none__": True, "refusals": [reason()]}})})
        self.put(self.proof / "smt/sentinel", {"existing": 1})
        # No subprocess (including any solver) is needed by any of these tests.
        self.enterContext(mock.patch("subprocess.Popen", side_effect=AssertionError("unexpected subprocess")))

    def put(self, path, obj):
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(json.dumps(obj))
        return path

    def snapshot(self):
        return {p: (p.stat().st_mtime_ns, p.read_bytes() if p.is_file() else None) for p in self.home.rglob("*")}

    def test_default_cache_only_and_missing(self):
        sha = "b" * 64
        self.put(self.dev / "plain/train/count-123/.ready", dict(sha256=sha))
        self.put(self.dev / f"callgrind/train/{sha}/adler2.json", dict(ir=100, result="ok", functions={"hot": 60, "cold": 40}))
        self.put(self.dev / "plans/a/.ready", {})
        self.put(self.dev / "plans/a/plan.proofs.json", dict(planner_refusals=[reason()]))
        before = self.snapshot()
        profile = json.loads(invoke(ls.main, "--cached-only", "--only", "adler2,hex", "--json", status=1))
        self.assertIn("hex", profile["missing"])
        self.assertEqual(profile["workloads"]["adler2"]["functions"]["hot"]["share"], .6)
        report = json.loads(invoke(rr.main, "--json", "--corpus", "all"))
        self.assertEqual(report["coverage"]["dev84"]["profiled"], 1)
        self.assertEqual(report["function_context"][0]["workload"], "adler2")
        self.assertEqual(report["diagnostics"]["files"], 1)
        self.assertEqual(report["top_loops"], [])
        self.assertIn("No refusals", invoke(rr.main, "--markdown", "--corpus", "train_cc"))
        self.assertEqual(before, self.snapshot())

    def test_both_commands_with_saved_survey_and_artifact(self):
        name, group = "cjson_doc", "train_cc"
        folder = self.cc / f"build/cc/{name}/pure-admit-123"
        program = self.put(folder / "workloads", {})
        self.put(folder / ".ready", {})
        self.put(folder / "about.json", dict(sha256=ls.vf.sha256(program)))
        (self.cc / "data").mkdir()
        keep = self.home / "keep"
        crate = keep / "evis-cJSON-abc"
        self.put(crate / "survey2/survey/vec/m.json", dict(module="m", loops=[reason()]))
        self.put(crate / "evis_plan.proofs.json", dict(planner_refusals=[reason(source="")]))
        logs = self.home / "refusals.jsonl"
        logs.write_text('{\n{"__evis_none__":true}\n' + json.dumps(reason(width=16)) + "\n")
        before = self.snapshot()
        runner = ls.train_cc.machinery()
        expected = ls.catalog(group)[name]["expected"]
        with mock.patch.object(ls.train_cc, "machinery", return_value=runner), mock.patch.object(runner, "callgrind", return_value=(TRACE, expected)) as run:
            raw = invoke(ls.main, "--corpus", group, "--only", name, "--keep", keep, "--json")
            self.assertIn("--collect-jumps=yes", run.call_args.args)
            self.assertEqual(run.call_args.args[0].folder, folder)
            self.assertEqual(runner.cache(), Path("/tmp"))
            run.return_value = TRACE, "wrong"
            self.assertIn("checksum mismatch", invoke(ls.main, "--only", name, status=1))
        loop, = json.loads(raw)["workloads"][name]["loops"]
        self.assertEqual(loop["site"]["header"], 2)
        with mock.patch("sys.stdin", io.StringIO(raw)):
            report = json.loads(invoke(rr.main, "--shares", "-", "--keep", keep, "--diagnostics", self.artifact,
                                       "--diagnostics", logs, "--json", "--top", 1))
        first, = report["top_loops"]
        self.assertEqual((first["workload"], first["ir"], first["share"]), (name, 60, .60))
        self.assertEqual((report["diagnostics"]["legacy_sentinels"], report["diagnostics"]["invalid"]), (1, 1))
        self.assertEqual(report["diagnostics"]["records"], 3)
        with mock.patch("sys.stdin", io.StringIO(raw)):
            self.assertIn("60.00%", invoke(rr.main, "--shares", "-", "--keep", keep, "--markdown"))
        self.assertEqual(self.snapshot(), before)

    def test_val_fresh_checksum_and_stdin(self):
        row = ls.catalog()["roaring_setops"]
        folder = self.fresh / "build/rust/pure-admit-abc"
        program = self.put(folder / "workloads", {})
        self.put(folder / ".ready", {})
        self.put(folder / "about.json", dict(sha256=ls.vf.sha256(program)))
        data = self.fresh / "data" / ls.vf.digest(ls.vf.read_manifest(ls.vf.MANIFEST)["data"])[:12]
        data.mkdir(parents=True)
        before = self.snapshot()
        with mock.patch.object(ls, "callgrind", return_value=(TRACE, row["expected"])):
            p = ls.collect({"roaring_setops": row})
        self.assertTrue(p["workloads"]["roaring_setops"]["checksum_checked"])
        with mock.patch("sys.stdin", io.StringIO(json.dumps(p))):
            result = json.loads(invoke(rr.main, "--corpus", "val_fresh", "--shares", "-", "--diagnostics", self.artifact, "--json"))
        self.assertEqual(result["coverage"]["val_fresh"]["matched"], 1)
        p["workloads"]["roaring_setops"]["loops"][0]["ir"] = 90
        with mock.patch("sys.stdin", io.StringIO(json.dumps(p))), self.assertRaises(ValueError):
            rr.load_shares(Path("-"), ls.catalog())
        self.assertEqual(self.snapshot(), before)


class RealCache(unittest.TestCase):
    @unittest.skipUnless(shutil.which("valgrind"), "Callgrind unavailable")
    def test_adler2_if_installed(self):
        row = ls.catalog()["adler2"]
        try:
            cache = ls.cached("adler2", row)
        except ValueError:
            self.skipTest("no cached adler2")
        measured = ls.measure("adler2", row)
        self.assertEqual((measured["ir"], measured["result"]), (cache["ir"], cache["result"]))
        self.assertTrue(measured["loops"])


if __name__ == "__main__":
    unittest.main(verbosity=2)

#!/usr/bin/env python3
"""P19 infrastructure tests. All workloads, gate state and caches are private fixtures."""
import dataclasses
import json
import multiprocessing
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

import evis_slot  # noqa: E402
import test_evis_e2_adapters as e2  # noqa: E402
import test_evis_slot as slots  # noqa: E402
from evis_bench import dev84, val_fresh as vf  # noqa: E402
from evis_cli import driver  # noqa: E402
from evis_opt import _context, arbiter, plan, seq  # noqa: E402
from pare_opt_x86 import bitbuf_planner, kernels  # noqa: E402


class Bitbuf(e2.Case):
    def setUp(self):
        super().setUp()
        os.environ.pop("EVIS_NO_PROOF_CACHE")
        self.asked = []
        self.enterContext(mock.patch.object(bitbuf_planner, "make", self.make))

    def make(self, contracts, survey, workers, only):
        # Stand in only for the expensive search. Exercise the actual adapter,
        # signed cache, target guard, hook join and fingerprint substitution.
        out = []
        for hook, module, name, ir, row in bitbuf_planner.surveyed(survey):
            if only(name):
                self.asked.append(name)
                if row["offset"] >= 0:
                    c = e2.cand("evis_seq", "bitbuf_refill", name, 1, params=dict(loads=[1], form="lsb", goal=32, offset=row["offset"], kernel="k", min=4))
                    out.append(dataclasses.replace(c, ir_fingerprint=ir))
        return out, {}, []

    def build(self, feature, offsets=(0, 1), changed=False, digest=None):
        functions = {"f": feature * 64, "g": "9" * 64}
        self.put("seq", functions=functions, hook=e2.EARLY, kernels=digest or kernels.evis_digest(), cpu=feature, unrelated=42)
        regions = [e2.reads(f, 1, most=72 if changed and f == "f" else 64) for f in functions]
        for r in regions:
            r["metadata"]["target"] = {"features_attribute": feature}
        self.write(*regions, name="a")
        e2.write_lines(self.survey / "bitbuf.jsonl", [
            dict(module="m", function=f, ir=ir, header=1, offset=offset, why="")
            for (f, ir), offset in zip(functions.items(), offsets)
        ])
        self.asked.clear()
        return seq.bitbufs(_context.load(self.contracts), self.survey, 1)

    def test_target_hit_and_only_changed_function_misses(self):
        first = self.build("c")
        self.assertEqual(self.asked, ["f", "g"])
        second = self.build("d")
        self.assertEqual(self.asked, [])
        self.assertEqual(second, [dataclasses.replace(first[0], ir_fingerprint="d" * 64), first[1]])
        third = self.build("d", (2, 1))
        self.assertEqual((self.asked, third[0].params["offset"]), (["f"], 2))
        self.build("d", (2, 1), changed=True)
        self.assertEqual(self.asked, ["f"])

    def test_negative_hit_and_warm_digest_check(self):
        self.assertEqual(len(self.build("c", (-1, 1))), 1)
        self.assertEqual(len(self.build("d", (-1, 1))), 1)
        self.assertEqual(self.asked, [])
        self.assertEqual(len(self.build("d")), 2)
        self.assertEqual(self.asked, ["f"])
        with self.assertRaisesRegex(SystemExit, "another plugin"):
            self.build("d", digest="invalid")

    def test_target_reader_disables_sharing(self):
        with mock.patch.object(_context, "blind_to_target", return_value=False):
            self.build("c")
            self.build("d")
            self.assertEqual(self.asked, ["f", "g"])


class Allocation(unittest.TestCase):
    def test_split_order_and_budget(self):
        self.assertEqual(dev84.PLANNING, {"train": 700, "val": 555, "val2": 390})
        weights = sorted(dev84.PLANNING.values(), reverse=True)
        self.assertEqual(dev84.shares(3, 6, weights), [3, 2, 1])
        self.assertEqual(dev84.shares(0, 6), [])
        for workers in range(1, 65):
            for jobs in range(1, 7):
                parts = dev84.shares(jobs, workers, sorted((weights * 2)[:jobs], reverse=True))
                self.assertEqual(sum(parts), workers)
                self.assertTrue(1 <= len(parts) <= jobs and min(parts) >= 1)
                self.assertEqual(parts, sorted(parts, reverse=True))

    def test_crew_reserves_other_starts_and_reclaims_finished_chains(self):
        crew = dev84.Crew(6, [700, 555, 390])
        self.assertEqual([crew.take(i) for i in (2, 0, 1)], [1, 3, 2])
        crew.give(1)
        self.assertEqual(crew.take(0, 3), 4)
        crew.give(2)
        self.assertEqual(crew.take(0, 4), 6)
        crew.give(6)
        self.assertEqual(crew.free, 6)


class Scheduling(e2.Case):
    def setUp(self):
        super().setUp()
        os.environ["EVIS_PLUGIN"] = str(self.plugin())
        self.write(e2.reads("f", 1), e2.hashes())
        self.put("seq", hook=e2.EARLY, functions={"f": e2.IR, "mix": e2.IR}, tables={})
        from pare_opt_hints import planner
        record = dict(schema=planner.RECORD, module="m", function="h", hook=e2.EARLY, fingerprint=e2.IR, blocks=e2.Hints.BLOCKS, loops=[])
        e2.write_lines(self.survey / "hints/record-1.jsonl", [record])
        self.enterContext(mock.patch.object(_context.PlanContext, "functions", return_value={"h"}))
        answer = {"functions": [dict(e2.Hints.F, function="h")], "summary": {"not_used": {}}}
        self.enterContext(mock.patch.object(planner, "plan", return_value=answer))

    def test_plan_and_evidence_identical(self):
        from pare_opt_x86 import planner

        def run(n):
            path = self.d / f"{n}.json"
            with mock.patch.object(planner, "make", e2.Planner(e2.crc_entry())):
                made, result = plan.make(self.contracts, self.survey, path, n)
            self.assertEqual([c.candidate.function for c in result.accepted], ["f", "h", "mix"])
            self.assertEqual(made["stage1_hints"][0]["function"], "h")
            return path.read_bytes(), path.with_suffix(".proofs.json").read_bytes()

        serial = run(1)
        for _ in range(3):
            self.assertEqual(run(2), serial)

    def test_overlap_order_budget_and_diagnostics(self):
        barrier = multiprocessing.get_context("fork").Barrier(2, timeout=5)
        parent = os.getpid()

        def ask(name, contracts, survey, workers, broken):
            self.assertEqual(int(os.environ["EVIS_WORKERS"]), workers)
            if name == "evis_opt.hints":
                self.assertEqual((workers, os.getpid()), (1, parent))
                barrier.wait()
            elif name == "evis_opt.vec":
                self.assertNotEqual(os.getpid(), parent)
                self.assertEqual(workers, 1)
                arbiter.pending_log.set(arbiter.PlannerLog(refusals=["vec"]))
                barrier.wait()
            else:
                arbiter.pending_log.get().refusals.append("seq")
            return [name]

        before = dict(os.environ)
        with mock.patch.object(driver, "_ask", ask):
            self.assertEqual(plan.candidates(self.contracts, self.survey, 2), list(driver.ENGINES))
        self.assertEqual(dict(os.environ), before)
        self.assertEqual(arbiter.pending_log.get().refusals, ["vec", "seq"])
        arbiter.pending_log.set(None)

    def test_reclaim_after_hints_and_respect_engine_selection(self):
        # Force the child to observe completed hints before it starts seq.
        ctx = multiprocessing.get_context("fork")
        done = ctx.Event()

        def ask(name, contracts, survey, workers, broken):
            if name == "evis_opt.vec":
                self.assertTrue(done.wait(5))
            return [(name, workers)]

        with mock.patch.object(driver, "_ask", ask), mock.patch.object(type(ctx), "Event", return_value=done):
            result = plan.candidates(self.contracts, self.survey, 2)
            self.assertEqual(result[1:], [("evis_opt.seq", 2), ("evis_opt.hints", 1)])
            with mock.patch.dict(os.environ, EVIS_ENGINES="hints"):
                self.assertEqual(plan.candidates(self.contracts, self.survey, 2), [("evis_opt.hints", 2)])

    def test_errors_from_either_lane_fail_closed(self):
        for broken in ("evis_opt.hints", "evis_opt.vec"):
            def ask(name, *args):
                if name == broken:
                    raise ValueError(name)
                return ["x" * 200000]  # exercise draining a full pipe on error

            with mock.patch.object(driver, "_ask", ask), self.assertRaisesRegex(ValueError, broken):
                plan.make(self.contracts, self.survey, self.d / "bad.json", 2)
            self.assertFalse((self.d / "bad.json").exists())


class Backfill(slots.Gate):
    def test_exclusive_drain_with_legacy_locks(self):
        os.environ["EVIS_SLOT_V1_DIR"] = str(self.dir / "legacy")
        holder = self.hold("--slots", 2)
        alone = self.queue("--exclusive", "--tag", "timing", *self.note("exclusive", 0.1))
        self.age("timing", 600)
        fast = self.hold("--fast", "--slots", 2)
        self.assertEqual(evis_slot.status()["active_normal_slots"], 4)
        later = self.queue("--fast", "--slots", 2, *self.note("later"))
        holder.terminate()
        holder.wait(5)
        # Two slots are free but only fast work remains. No chain of fast
        # arrivals can extend the reservation.
        self.until(lambda: evis_slot.status()["active_normal_slots"] == 2)
        time.sleep(0.35)
        self.assertEqual((self.logged(), evis_slot.status()["queue_depth"]), ([], 2))
        fast.terminate()
        fast.wait(5)
        self.assertEqual((alone.wait(5), later.wait(5), self.logged()), (0, 0, ["exclusive", "later"]))

    def test_limits_and_legacy_fifo(self):
        for args in (("--slots", 3), ("--exclusive",), ("--fast-lane",), ("--timeout", 46)):
            self.assertEqual(self.run_gate("--fast", *args, "--", "true").returncode, 2)
        self.assertEqual(self.run_gate("--fast", "--timeout", 0.1, "--", "sleep", 5).returncode, 124)
        holder = self.hold("--slots", 2)
        alone = self.queue("--exclusive", *self.note("exclusive"))
        regular = self.queue("--slots", 1, *self.note("normal"))
        small = self.run_gate("--fast", "--slots", 2, "--", "printenv", "EVIS_WORKERS")
        self.assertEqual((small.returncode, small.stdout, self.logged()), (0, "2\n", []))
        holder.terminate()
        self.assertEqual((alone.wait(5), regular.wait(5), self.logged()), (0, 0, ["exclusive", "normal"]))


class Fresh(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.wrap = self.root / "evis.sh"
        self.wrap.write_text(vf.EVIS)
        self.wrap.chmod(0o755)
        self.stub = self.root / "evis"
        self.stub.write_text("""#!/bin/bash
echo "$EVIS_WORKERS" > "$TEST_LOG"
if [[ -n ${WAIT_FOR-} ]]; then
  while [[ ! -e $WAIT_FOR ]]; do sleep 0.01; done
fi
exit "${FAIL-0}"
""")
        self.stub.chmod(0o755)
        self.env = dict(PATH=os.environ["PATH"], VF_WORKERS="6", VF_EVIS_IS=str(self.stub))
        self.active = self.root / ".active-crates"

    def launch(self, name, **env):
        log = self.root / name
        p = subprocess.Popen([self.wrap, "/bin/echo", "--crate-name", name, "kept flags"],
                             env={**self.env, "TEST_LOG": str(log), **env}, text=True, stdout=subprocess.PIPE)

        def stop():
            if p.poll() is None:
                if "WAIT_FOR" in env:
                    Path(env["WAIT_FOR"]).touch()
                p.wait(5)
            p.stdout.close()

        self.addCleanup(stop)
        if "WAIT_FOR" in env:
            deadline = time.monotonic() + 5
            while not log.exists() or not log.stat().st_size:
                self.assertIsNone(p.poll())
                self.assertLess(time.monotonic(), deadline)
                time.sleep(0.01)
        else:
            self.assertEqual(p.wait(5), int(env.get("FAIL", 0)))
        return p, log.read_text().strip() if log.exists() else None

    def test_active_crates_and_failed_exit(self):
        a, first = self.launch("first", WAIT_FOR=str(self.root / "end-a"))
        b, second = self.launch("second", WAIT_FOR=str(self.root / "end-b"))
        _, third = self.launch("third", FAIL="17")
        self.assertEqual((first, second, third), ("6", "3", "2"))
        self.assertEqual(len(list(self.active.glob("*.active"))), 2)
        for p, flag in ((a, "end-a"), (b, "end-b")):
            (self.root / flag).touch()
            self.assertEqual(p.wait(5), 0)
        self.assertEqual(list(self.active.glob("*.active")), [])
        crash = self.root / "crash"
        crash.write_text('#!/bin/bash\nkill -KILL "$PPID"\n')
        crash.chmod(0o755)
        killed = subprocess.run([self.wrap, "rustc", "--crate-name", "killed"], env={**self.env, "VF_EVIS_IS": str(crash)}, timeout=5)
        self.assertEqual(killed.returncode, -9)
        self.assertEqual(len(list(self.active.glob("*.active"))), 1)
        self.assertEqual(self.launch("tail")[1], "6")
        self.assertEqual(self.launch("small", VF_WORKERS="1")[1], "1")
        self.assertEqual(list(self.active.glob("*.active")), [])

    def test_only_drives_both_languages(self):
        manifest = {"workloads": {
            "foo_work": dict(lang="rust", library="foo-lib", own=["foo-lib", "foo-extra"]),
            "other": dict(lang="rust", library="other", own=["other"]),
            "bar": dict(lang="c", sources=["a.c", "b.c"]),
            "rest": dict(lang="cpp", sources=["rest.cpp"]),
        }}
        args = vf.arguments(["--run-evis", "--only", "foo,bar"])
        rows = vf.workloads(manifest, args.lang, args.only.split(","))
        selected = vf.rust_owners(rows)
        self.assertEqual(selected, ("foo_extra", "foo_lib", "workloads_fresh"))
        with mock.patch.object(vf, "rust_program") as rust, mock.patch.object(vf, "cc_programs", return_value={("bar", "wall"): object()}) as cc:
            vf.programs(rows, ("wall",), "plugin", 1, only_crates=selected)
            rust.assert_called_once_with("wall", "plugin", 1, only_crates=selected)
            self.assertEqual(cc.call_args.args[0], {"bar": manifest["workloads"]["bar"]})

        self.env["EVIS_ONLY_CRATES"] = ",".join(selected)
        for name in selected:
            self.assertEqual(self.launch(name)[1], "6")
        self.assertEqual(self.launch("renamed", CARGO_PKG_NAME="foo-lib")[1], "6")
        for name in ("foo", "foo_lib_extra", "other"):
            p, log = self.launch(name)
            self.assertIsNone(log)
            self.assertEqual(p.stdout.read().strip(), f"--crate-name {name} kept flags")
        self.env.pop("EVIS_ONLY_CRATES")
        self.assertEqual(self.launch("unfiltered")[1], "6")

    def test_only_on_the_evis_arm_of_score(self):
        class Built(Exception):
            pass

        plugin = self.root / "plugin"
        plugin.touch()
        args = vf.arguments(["--run-evis", "--plugin", str(plugin), "--only", "foo"])
        rows = {"foo": dict(lang="rust", library="foo-lib", own=["core-lib"])}
        build = mock.Mock(side_effect=[{}, Built])
        with mock.patch.dict(os.environ, EVIS_VAL_FRESH_CACHE=str(self.root / "cache")), \
                mock.patch.object(driver, "verify_plugin_digests"), mock.patch("builtins.print"), self.assertRaises(Built):
            vf.score(args, {"workloads": rows}, rows, build)
        plain, evis = build.call_args_list
        self.assertNotIn("only_crates", plain.kwargs)
        self.assertEqual(evis.kwargs["only_crates"], ("core_lib", "foo_lib", "workloads_fresh"))

    def test_wrapper_environment_and_distinct_cache_keys(self):
        package = self.root / "rust"
        package.mkdir()
        plugin = self.root / "plugin"
        plugin.touch()
        builds = []

        def cargo(command, cwd, env):
            builds.append(env.get("EVIS_ONLY_CRATES"))
            self.assertEqual(Path(env["VF_EVIS"]).read_text(), vf.EVIS)
            self.assertEqual(env["VF_WORKERS"], "2")
            made = Path(env["CARGO_TARGET_DIR"]) / vf.TRIPLE / "release"
            made.mkdir(parents=True)
            (made / "workloads_fresh").touch()
            keep = Path(env["VF_KEEP"]) / "1"
            keep.mkdir(parents=True)
            (keep / "args").touch()
            return subprocess.CompletedProcess(command, 0, stderr="")

        with mock.patch.dict(os.environ, EVIS_VAL_FRESH_CACHE=str(self.root / "cache"), EVIS_ONLY_CRATES="leaked"), \
                mock.patch.multiple(vf, run=cargo, versions=lambda: {}, evis_key=lambda p: "plugin"):
            for only in ((), ("foo", "bar"), ("bar", "foo"), ("bar",), ()):
                vf.rust_program("count", plugin, 2, package, only_crates=only)
        self.assertEqual(builds, [None, "bar,foo,workloads_fresh", "bar,workloads_fresh"])


class Diagnostics(unittest.TestCase):
    def test_normalize_real_driver_lock_without_hiding_refusals(self):
        with tempfile.TemporaryDirectory() as d:
            binary = Path(d) / "fixture"
            binary.write_bytes(b"fixture")
            slot = dict(module="m", function="f", header=0)
            detail = dict(slot, schema="pare.vec_prefix.v1", applied=True, why=[])
            lowered = dict(slot, kind="seq_vec_prefix", region="r", action="lowered", why="")
            skipped = dict(lowered, action="skipped", why=[])
            keep = [dict(skipped, why=["no match"]), dict(skipped, region="other"),
                    dict(skipped, kind="seq_scan"), dict(slot, header=1, why=[]),
                    dict(slot, module="other", why=[]), dict(slot, function="g", why=[])]
            e2.write_lines(Path(d) / "apply.jsonl", [detail, lowered, skipped, *keep])
            backend = mock.Mock(plugins=[], broken=[])
            backend.name = "test"
            with mock.patch.object(driver, "binary_kind", return_value="object"):
                before = driver.write_lock(binary, backend, {"kept": True}, driver.Libevis.log(backend, Path(d)))
            self.assertEqual(len(before["skipped"]), len(keep) + 2)
            self.assertEqual(vf.locks(Path(d)), {"fixture": 1})
            path = driver.lock_path(binary)
            self.assertEqual(json.loads(path.read_text()), {**before, "skipped": keep})
            stamp = path.stat().st_mtime_ns
            vf.locks(Path(d))
            self.assertEqual(path.stat().st_mtime_ns, stamp)


if __name__ == "__main__":
    unittest.main()

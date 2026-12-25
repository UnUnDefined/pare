#!/usr/bin/env python3
"""Tests of tools/pare_thinlto: python3 -B tools/test_pare_thinlto.py [Class ...]. Needs rustc and Cargo, no network. A few builds of a tiny program, no benchmark."""
import json
import math
import os
import random
import shutil
import statistics
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from pare_thinlto import adaptive_layout as al, builds, hooks, layout_study as study, thinlto_harness as harness  # noqa: E402

POST = "OptimizerEarly ThinLTOPostLink"


class Hooks(unittest.TestCase):
    """What rustc and LLVM do under each kind of LTO, on two small crates. If a new toolchain changes one of these, the report is out of date."""
    seen = {}

    @classmethod
    def of(cls, mode, *extra):
        if (mode, *extra) not in cls.seen:
            cls.seen[mode, *extra] = hooks.observe(mode, extra)
        return cls.seen[mode, *extra]

    def whole(self, row, caller):
        return all(x == "whole" for x in row["contracts"][caller])

    def test_without_lto_every_call_leaves(self):
        r = self.of("off")
        self.assertIn("OptimizerEarly None", r["hooks"])
        for caller in hooks.CALLERS:
            self.assertFalse(self.whole(r, caller), caller)

    def test_thin_runs_the_plugins_after_the_link_only(self):
        r = self.of("thin100")
        self.assertGreater(r["hooks"][POST]["modules"], 2)  # std is compiled as well
        self.assertGreater(r["x86 survey"]["functions"], 0)
        self.assertEqual(r["survey hooks"], ["optimizer_early"])
        self.assertTrue(r["survey matches loops"])
        self.assertEqual(r["hint records"], r["hooks"][POST]["defined"])  # once per function, although the hook before the link runs too
        self.assertEqual(r["written twice"], 0)

    def test_no_copy_of_another_crate_reaches_a_plugin(self):
        for mode in ("thin100", "thin300"):
            r = self.of(mode)
            self.assertGreater(r["hooks"]["EarlySimplification ThinLTOPostLink"]["available_externally"], 0)  # they were there
            for hook in (POST, "VectorizerStart", "OptimizerLast ThinLTOPostLink"):
                self.assertEqual(r["hooks"][hook]["available_externally"], 0, (mode, hook))
            self.assertEqual(r["copies skipped by the contract plugin"], 0)

    def test_thin_opens_what_llvm_inlines_and_nothing_else(self):
        r = self.of("thin100")
        self.assertTrue(self.whole(r, "call_small"))
        for caller in ("call_copied_only", "call_copied_only_again", "call_medium", "call_large"):
            self.assertFalse(self.whole(r, caller), caller)

    def test_a_higher_import_limit_copies_more_and_opens_nothing_here(self):
        low, high = self.of("thin100"), self.of("thin300")
        copies = lambda r: r["hooks"]["EarlySimplification ThinLTOPostLink"]["available_externally"]  # noqa: E731
        self.assertGreater(copies(high), copies(low))
        self.assertFalse(self.whole(high, "call_medium"))  # LLVM's inliner has a limit of its own

    def test_100_is_the_default_limit(self):
        self.assertEqual(self.of("thin")["hooks"], self.of("thin100")["hooks"])

    def test_fat_lto_surveys_loops_at_vectorizer_start(self):
        r = self.of("fat")
        self.assertNotIn("OptimizerEarly FullLTOPostLink", r["hooks"])
        self.assertTrue(all(self.whole(r, c) for c in hooks.CALLERS))
        self.assertGreater(r["x86 survey"]["functions"], 0)
        self.assertEqual(r["survey hooks"], ["vectorizer_start"])
        self.assertTrue(r["survey matches loops"])
        self.assertGreater(r["hint records"], 0)  # B2-T3 closed Fat-LTO hints via VectorizerStart

    def test_modules_compiled_at_once_write_the_same_as_one_by_one(self):
        """rustc optimizes the modules of a program in threads of one process, if it gets more than one job."""
        two = hooks.observe("thin100", jobs=2)
        self.assertEqual(two["written"], self.of("thin100")["written"])
        self.assertEqual(two["written twice"], 0)

    def test_same_output_everywhere(self):
        self.assertEqual(len({self.of(m)["output"] for m in ("off", "thin", "thin100", "thin300", "fat")}), 1)


class Builds(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(prefix="builds-", dir=builds.OUT))
        self.addCleanup(shutil.rmtree, self.dir)
        self.src = hooks.fixture(self.dir / "src")

    def program(self, name, *options):
        builds.build(self.src, "off", self.dir / name, (*hooks.FLAGS, *options))
        return builds.program(self.dir / name, "caller")

    def starts(self, program):
        return study.addresses(program)

    def test_relink_orders_and_alignment(self):
        self.program("A"), self.program("B", *study.FLAGS["B"])
        a, b = (al.Orders(self.dir / x, "t" + x, self.dir / "orders", "caller", ()) for x in "AB")
        out = lambda p: subprocess.run([p], capture_output=True, text=True, check=True).stdout  # noqa: E731
        self.assertEqual(len({out(p) for p in (a(1), a(2), b(1), b(2))}), 1)
        self.assertEqual(a(1).read_bytes(), builds.relink(self.dir / "A", "caller", self.dir / "again", "-Wl,--shuffle-sections=.text*=1").read_bytes())  # a seed is an order
        order = lambda p: [f for f, _ in sorted(self.starts(p).items(), key=lambda x: x[1]) if f in hooks.CALLERS or "helper" in f]  # noqa: E731
        self.assertNotEqual(self.starts(a(1)), self.starts(a(2)))
        self.assertEqual(order(a(3)), order(b(3)))  # the same names, so the same order: arms can be compared seed by seed
        for seed in (1, 2, 3):
            self.assertTrue(all(self.starts(b(seed))[f] % 64 == 0 for f in hooks.CALLERS))
        self.assertTrue(any(self.starts(a(seed))[f] % 64 for seed in (1, 2, 3) for f in hooks.CALLERS))

    def test_options_go_to_the_target_only_and_leave_no_trace_in_names(self):
        names = lambda p: {n for n in self.starts(p) if "helper" in n}  # noqa: E731
        self.assertEqual(names(self.program("A")), names(self.program("C", *study.FLAGS["C"])))

    def test_plugins_for_named_packages_only(self):
        def recorded(only):
            folder = self.dir / f"record of {only}"
            folder.mkdir()
            builds.build(self.src, "off", self.dir / "D", (*hooks.FLAGS, *builds.load("evis")), PARE_HINTS_RECORD=folder, PARE_THINLTO_ONLY=only)
            return {x for f in folder.iterdir() for x in f.read_text().splitlines()}
        helper, caller = recorded("helper"), recorded("caller")
        self.assertTrue(helper and caller and not helper & caller)
        self.assertEqual(recorded("helper caller"), helper | caller)

    def test_a_failing_build_is_an_error(self):
        with self.assertRaises(SystemExit):
            builds.build(self.src, "off", self.dir / "bad", ("-Cllvm-args=-no-such-option",))


class Stopping(unittest.TestCase):
    """The stopping rule against programs that do not exist, whose true ratio is known. A third of their runs are on a slow core, as on the real machine."""

    @staticmethod
    def world(ratio, layout, noise, seed):
        rng, places = random.Random(seed), {}

        def run(program, key):
            arm, order = program
            place = places.setdefault(program, rng.gauss(0, layout))
            return 1e6 * (ratio if arm == "b" else 1) * (1 + place) * (1 + abs(rng.gauss(0, noise))) * (rng.uniform(1.4, 1.7) if rng.random() < 0.33 else 1)
        return {a: (lambda s, a=a: (a, s)) for a in "ab"}, run

    def test_calm_programs_stop_early_and_wild_ones_do_not(self):
        calm = al.compare(*self.world(1.0, 0.001, 0.005, 1), target=0.008)
        wild = al.compare(*self.world(1.0, 0.04, 0.005, 1), target=0.008)
        self.assertTrue(calm["converged"])
        self.assertLessEqual(calm["orders"], 12)
        self.assertFalse(wild["converged"])  # and it says so
        self.assertEqual(wild["orders"], 64)

    def test_rounds_are_not_saved_where_orders_run_out(self):
        noisy = al.compare(*self.world(1.0, 0.001, 0.15, 3), target=0.004, most=16)
        self.assertEqual((noisy["converged"], noisy["rounds_later"]), (False, 15))
        layout = al.compare(*self.world(1.0, 0.012, 0.004, 3), target=0.02, most=64)
        self.assertTrue(layout["converged"])

    def test_arms_with_different_bases(self):
        linkers, run = self.world(0.9, 0.001, 0.005, 2)
        r = al.compare({**linkers, "c": lambda s: ("b", s)}, run, against={"b": "a", "c": "b"})
        self.assertEqual(list(r["ratio"]), ["b", "c"])
        self.assertAlmostEqual(r["ratio"]["b"]["mean"], 0.9, delta=0.01)
        self.assertAlmostEqual(r["ratio"]["c"]["mean"], 1.0, delta=0.01)  # the same program as its base

    def test_the_interval_holds_what_it_promises(self):
        hits, runs = 0, 400
        for i in range(runs):
            r = al.compare(*self.world(0.97, 0.012, 0.01, i), target=0.008)["ratio"]["b"]
            hits += abs(r["mean"] - 0.97) <= r["half_width"]
        self.assertGreaterEqual(hits / runs, 0.92)  # 95% if nobody looked in between

    def test_what_a_difference_costs(self):
        self.assertEqual([al.orders_needed(x, 0.01) for x in (0.015, 0.043)], [9, 72])
        self.assertEqual(al.best_rounds(0.01, 0.0, 1, 1, 9), 9)
        self.assertEqual(al.best_rounds(0.001, 0.05, 1, 1, 9), 5)
        self.assertGreater(al.best_rounds(0.02, 0.01, 9, 1, 9), al.best_rounds(0.03, 0.01, 4, 1, 99) - 1)
        self.assertEqual(al.best_rounds(0.03, 0.01, 4, 1, 99), 6)

    def test_low_does_not_see_the_slow_core(self):
        fast, slow = [100, 101, 102, 103, 104, 105, 106], [150, 155, 160]
        self.assertEqual(al.low(fast + slow), 102)
        self.assertEqual(al.low([150] * 7 + [100, 101, 102]), 102)  # and still not if most runs were there

    def test_interval_is_students(self):
        mean, half = al.interval([1.0, 2.0, 3.0, 4.0, 5.0])
        self.assertAlmostEqual(mean, 3)
        self.assertAlmostEqual(half, 2.776 * statistics.stdev([1, 2, 3, 4, 5]) / math.sqrt(5))
        self.assertEqual(al.t95(11), al.T95[10])  # between two rows of the table: the wider one

    def test_a_disturbed_run_is_repeated(self):
        clock, said = al.Clock("x", "."), [(500, False), (900, False), (300, True)]
        clock.once = lambda program, length: ((1000, said[0][0]), said.pop(0)[1])
        self.assertEqual(clock("p"), 300)
        self.assertEqual((clock.runs, clock.repeated, clock.kept_disturbed), (3, 2, 0))

    def test_the_quietest_processor_is_not_the_busy_one(self):
        cpu = min(os.sched_getaffinity(0))
        p = subprocess.Popen(["taskset", "-c", str(cpu), sys.executable, "-c", "while True: pass"])
        try:
            self.assertNotIn(al.quietest(0.5), (cpu, cpu ^ 1))
        finally:
            p.kill()
            p.wait()

    def test_wrong_results_stop_everything(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "p"
            p.write_text("#!/bin/sh\necho w 7\necho 456 $REPS >&2\n")
            p.chmod(0o755)
            self.assertEqual(al.Clock("w", d, "7", reps=123)(p), 123)
            self.assertEqual(al.Clock("w", d, "7", reps=123).both(p), (456, 123))
            self.assertEqual(al.Clock("w", d, "7").settle(p, seconds=1e-6).reps, 200)  # it says 2 ns
            with self.assertRaises(SystemExit):
                al.Clock("w", d, "8")(p)


class Statistics(unittest.TestCase):
    def test_noise_is_not_taken_for_layout(self):
        rng = random.Random(3)
        noise = [[1e6 * (1 + rng.gauss(0, 0.02)) for _ in range(11)] for _ in range(32)]
        real = [[1e6 * (1 + place) * (1 + rng.gauss(0, 0.02)) for _ in range(11)] for place in (rng.gauss(0, 0.04) for _ in range(32))]
        a, b = study.spread(noise), study.spread(real)
        self.assertGreater(a["sd"], 0.4)
        self.assertLess(a["repeatable"], 0.4)
        self.assertGreater(b["repeatable"], 2.5)

    def test_against(self):
        rng = random.Random(4)
        a = [[1e6 * (1 + x)] * 3 for x in (rng.gauss(0, 0.04) for _ in range(32))]
        b = [[0.9e6 * (1 + x)] * 3 for x in (rng.gauss(0, 0.01) for _ in range(32))]
        r = study.against(a, b, rng)
        self.assertTrue(r["time_95"][0] < 0.9 < r["time_95"][1])
        self.assertLess(r["spread_95"][1], 0.5)

    def test_place_explains_what_it_should(self):
        rng = random.Random(5)
        phase = [rng.randrange(4) for _ in range(32)]
        due = [1 + 0.05 * p + rng.gauss(0, 0.005) for p in phase]
        by_chance = [1 + rng.gauss(0, 0.05) for _ in phase]
        self.assertGreater(study.explained(phase, due), 0.9)
        self.assertLess(study.chance(phase, due, rng, 500), 0.01)
        self.assertGreater(study.chance(phase, by_chance, rng, 500), 0.02)


class Blockers(unittest.TestCase):
    def test_crate_of(self):
        for name, crate in (("<semver::Version>::parse", "semver"), ("<semver::identifier::Identifier as core::ops::drop::Drop>::drop", "semver"), ("<alloc::raw_vec::RawVec<json::parser::StackBlock>>::grow_one", "alloc"),
                            ("<&str as url::Host>::parse", "url"), ("<alloc::vec::Vec<u8> as bytes::Buf>::get", "bytes"), ("core::str::converts::from_utf8", "core"), ("<u8 as core::fmt::Display>::fmt", "core"),
                            ("<dyn Fn() -> core::fmt::Error as foo::Bar>::x", "foo"), ("memcpy", "c"), ("xml[0123abcd]::reader::lexer::f", "xml")):
            self.assertEqual(harness.crate_of(name), crate, name)

    def test_library_code(self):
        yes = lambda name, module="http.1-cgu.0": harness.library_code(name, module, {"http", "json"})  # noqa: E731
        self.assertEqual([yes(x) for x in ("<http::uri::Uri>::from_shared", "http::uri::tests::f", "header_map::smoke", "core::ptr::drop_glue::<http::Uri>", "json::test_support::f", "http::latest::f")], [True, False, False, False, False, True])
        self.assertFalse(yes("<http::uri::Uri>::from_shared", "std.9-cgu.0"))

    def test_kinds(self):
        kind = lambda detail: harness.kind_of("external_call", detail, {})  # noqa: E731
        self.assertEqual([kind(x) for x in ("__rustc::__rust_alloc", "_RNvCsiwXPDrQxTLA_7___rustc14___rust_dealloc", "free", "core::fmt::write", "memcpy", "<csv_core::reader::Reader>::read_field")],
                         ["allocator", "allocator", "allocator", "std", "libc", "other crate"])
        self.assertEqual(harness.kind_of("inline_asm", "", {}), "black_box")
        self.assertEqual(harness.kind_of("unsupported_call", "invoke with a handler <claxon::frame::Block>::new", {}), "structure")

    def test_a_chain_of_calls_is_followed_to_its_end(self):
        """work_x calls middle, which is in the same crate and calls out. The place is blocked by the other crate, not by `middle`."""
        region = lambda f, kind, why, complete=False: {"schema": "s", "kind": kind, "contract_complete": complete, "unaccounted": [{"reason": r, "detail": d} for r, d in why],  # noqa: E731
                                                       "metadata": {"module": "m", "function": f, "region_id": f"{f}#{kind}"}}
        with tempfile.TemporaryDirectory(dir=builds.OUT) as d:
            old, harness.BASE = harness.BASE, Path(d)
            try:
                w = harness.where("off")
                (w / "contracts").mkdir(parents=True)
                lines = [region("work_x", "loop", [("incomplete_callee", "middle: external_call"), ("inline_asm", "")]), region("middle", "function", [("external_call", "other::f")]), region("alone", "function", [("external_call", "other::g")]),
                         region("other::g", "function", [], True)]
                (w / "contracts/c.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
                cell = lambda f, kind, n: ["region", False, f, [f"m|{f}#{kind}"], [], False, n]  # noqa: E731
                profile = {"regions": {f"m|{x['metadata']['region_id']}": {"state": "declined", "contract": x} for x in lines},
                           "workloads": {"x": {"cells": [cell("work_x", "loop", 30), cell("alone", "function", 50), ["precompiled std", None, "?", [], [], False, 20]]}}}
                got = harness.blockers("off", profile)["x"]
            finally:
                harness.BASE = old
        self.assertEqual(got["touched"], {"other crate": 80.0, "black_box": 30.0})
        self.assertEqual(got["alone"], {"other crate": 50.0})
        self.assertEqual(got["crates"], {"other::g": 50.0, "other::f": 30.0})
        self.assertEqual(got["callee"], {"whole": 50.0})

    def test_a_callee_that_was_visited_too_late_is_no_obstacle_of_the_code(self):
        """Fat LTO: `inner` is described as incomplete while its caller is looked at, and completely when its own turn comes."""
        region = lambda f, why, complete: {"schema": "s", "kind": "function", "contract_complete": complete, "unaccounted": [{"reason": r, "detail": d} for r, d in why], "metadata": {"module": "m", "function": f, "region_id": f"{f}#fn"}}  # noqa: E731
        with tempfile.TemporaryDirectory(dir=builds.OUT) as d:
            old, harness.BASE = harness.BASE, Path(d)
            try:
                w = harness.where("fat")
                (w / "contracts").mkdir(parents=True)
                lines = [region("work_x", [("incomplete_callee", "inner: incomplete_child_loop")], False), region("inner", [], True)]
                (w / "contracts/c.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
                profile = {"regions": {f"m|{x['metadata']['region_id']}": {"state": "declined", "contract": x} for x in lines[:1]}, "workloads": {"x": {"cells": [["region", False, "work_x", ["m|work_x#fn"], [], False, 10]]}}}
                got = harness.blockers("fat", profile)["x"]
            finally:
                harness.BASE = old
        self.assertEqual(got["alone"], {"visited too early": 100.0})


if __name__ == "__main__":
    unittest.main(verbosity=2)

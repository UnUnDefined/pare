#!/usr/bin/env python3
"""Real evis-cc cache reuse and the two C/C++ benchmark queues. No benchmark scores or ledger."""
import collections
import json
import os
import runpy
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))

from evis_bench import train_cc as tc, val_fresh as vf  # noqa: E402
from evis_cli import cc, driver  # noqa: E402

SOURCE = """#include <stddef.h>
#include <stdint.h>
struct view { uint8_t *at; size_t len; };
void scale_view(struct view *dst, const struct view *src) {
    for (size_t i = 0; i < dst->len; i++) dst->at[i] = (uint8_t)(dst->at[i] + 3 * src->at[i]);
}
"""


def observe():
    """Run the actual entry point in a fresh process. Count checks even when they bypass smt_cache."""
    from evis_cache import artifact_cache, smt_cache

    checks = collections.Counter()

    def record(frame, event, arg):
        if event == "call":
            module, name = frame.f_globals.get("__name__"), frame.f_code.co_name
            if module == "pare_contract.solvers" and name in ("check", "check_sat", "_run_both"):
                checks["dual"] += 1
            if module == "z3.z3core" and name.startswith("Z3_solver_check"):
                checks["z3"] += 1

    sys.argv = sys.argv[2:]
    sys.setprofile(record)
    try:
        runpy.run_path(sys.argv[0], run_name="__main__")
    finally:
        sys.setprofile(None)
        print(json.dumps({"artifact": vars_for_stats(artifact_cache.stats()), "smt": vars_for_stats(smt_cache.stats()), "checks": checks}))


def vars_for_stats(stats):
    return [stats.hits, stats.misses, stats.stored]


def modules(work):
    """Include every contract and survey module, including the clang_guard module digest."""
    seen = collections.Counter()
    for path in work.glob("*/*/**/*.json*"):
        stage, kind, *parts = path.relative_to(work).parts
        if kind not in ("contracts", "survey"):
            continue
        lines = path.read_text().splitlines() if path.suffix == ".jsonl" else [path.read_text()]
        for row in map(json.loads, lines):
            record = row.get("metadata", {}) if kind == "contracts" else row
            if "module" in record:
                seen[stage, kind, tuple(parts[:-1]), record["module"]] += 1
    return seen


class Cache(unittest.TestCase):
    def test_c_cache_and_object(self):
        self.check_compiler("input.c", "evis-cc")

    def test_cpp_cache_and_object(self):
        self.check_compiler("input.cpp", "evis-c++")

    def check_compiler(self, filename, compiler):
        from evis_test_plugin import evis
        plugin = evis()
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        source = root / filename
        source.write_text(SOURCE)
        snapshots, stats, objects = [], [], []
        for name in ("cold", "repeat", "no-keep"):
            out = root / name
            out.mkdir()
            env = {k: v for k, v in os.environ.items() if not k.startswith(("EVIS_", "PARE_")) or k.startswith("EVIS_SLOT_")}
            env.update(EVIS_PLUGIN=os.path.relpath(plugin, out), EVIS_BACKEND="libevis", EVIS_STRICT="1", EVIS_WORKERS="1",
                       EVIS_PROOF_CACHE=str(root / "cache"), EVIS_CACHE_KEY=str(root / "key"), PYTHONDONTWRITEBYTECODE="1")
            if name != "no-keep":
                env["EVIS_KEEP"] = "keep"
            command = [sys.executable, "-B", Path(__file__).resolve(), "--observe", ROOT / "bin" / compiler,
                       "-O3", "-mavx2", "-mbmi", "-mbmi2", "-fPIC", "-c", source, "-o", "test.o"]
            result = subprocess.run(command, cwd=out, env=env, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            stats.append(json.loads(result.stdout.splitlines()[-1]))
            obj = out / "test.o"
            lock, bad = driver.audit(obj)
            self.assertFalse(bad)
            self.assertIsNotNone(lock)
            self.assertTrue(lock["applied"])
            self.assertIn("guarded", [x["action"] for x in lock["applied"]])
            objects.append(obj.read_bytes())
            if name == "no-keep":
                self.assertFalse((out / "keep").exists())
                continue
            work, = (out / "keep").iterdir()
            self.assertEqual((work / "raw.ll").read_text().splitlines()[:2], [f"; ModuleID = '{source}'", f'source_filename = "{source}"'])
            self.assertEqual(objects[-1], (work / "won.o").read_bytes())
            self.assertTrue((work / "won.bc").stat().st_size)
            self.assertIn(".pare.fast.", (work / "won.ll").read_text())
            self.assertEqual(lock["plan"], json.loads((work / "evis_plan.json").read_text()))
            snapshots.append(modules(work))

        self.assertEqual(snapshots[0], snapshots[1])
        self.assertEqual({m for _, kind, _, m in snapshots[0] if kind == "contracts"}, {"raw.ll"})
        self.assertIn(("survey", "survey", ("hints",), "raw.ll"), snapshots[0])
        self.assertTrue(any(parts == ("vec",) for _, _, parts, _ in snapshots[0]))
        self.assertEqual(len(set(objects)), 1)
        cold, *warm = stats
        self.assertGreater(cold["artifact"][2], 0)
        self.assertGreater(cold["checks"]["dual"], 0)
        for repeat in warm:
            self.assertGreater(repeat["artifact"][0], 0)
            self.assertEqual(repeat["artifact"][1:], [0, 0])
            self.assertEqual(repeat["smt"], [0, 0, 0])
            self.assertEqual(repeat["checks"], {})
        print("cache [hits, misses, stores], cold / repeat / no keep:", stats, flush=True)

    def test_replay_rejects_changed_draft(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        replay = root / "replay"
        for folder, name in ((root / "draft/survey", "raw.ll"), (replay, str(root / "raw.ll"))):
            (folder / "clang_guard").mkdir(parents=True)
            (folder / "clang_guard/x.json").write_text(json.dumps({"module": "id", "name": name, "loops": []}))
        (root / "draft.ll").write_text("; ModuleID = 'raw.ll'\noriginal\n")
        (replay / "draft.ll").write_text("; ModuleID = 'absolute'\nchanged\n")
        with self.assertRaises(driver.Failed):
            cc.replay_guards(root, replay, [])


class Queues(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.plugin = self.root / "libevis.so"
        self.plugin.touch()
        self.enterContext(mock.patch.dict(os.environ, {"EVIS_TRAIN_CC_CACHE": str(self.root), "EVIS_VAL_FRESH_CACHE": str(self.root)}))
        self.enterContext(mock.patch.object(tc, "SOURCES", self.root))
        row = {"name": "test", "include": ["inc"], "flags": [], "sources": [], "sha256": "abc"}
        self.rows = {name: dict(row, harness=[name + ".c"]) for name in ("small", "wrap")}
        self.rows["small"]["include"] = []
        self.home = self.root / tc.vendor(row)
        (self.home / "inc").mkdir(parents=True)
        (self.root / "small.c").write_text(" " * 1000)
        (self.root / "wrap.c").write_text('#include "impl.h"\n')
        (self.home / "inc/impl.h").write_text('#include <data.hpp>\n')
        (self.home / "inc/data.hpp").write_text('#include "impl.h"\n' + " " * 2000)
        self.enterContext(mock.patch.object(vf, "archive", return_value=self.home))
        self.enterContext(mock.patch.object(vf, "cc_entry", side_effect=lambda name, row, flavour, *_: f"build/cc/{name}/evis-{flavour}-new"))

    def history(self, name, flavour, seconds, arm="evis"):
        path = self.root / f"build/cc/{name}/{arm}-{flavour}-old"
        path.mkdir(parents=True)
        (path / "about.json").write_text(json.dumps({"seconds": seconds}))
        (path / ".ready").touch()

    def order(self, timed, first):
        calls = []

        def compile(args, cwd, **kw):
            calls.append((cwd.parent.name, cwd.name.split("-")[1]))
            return subprocess.CompletedProcess(args, 0, stderr="")

        def build(name, row, flavour, plugin, each):
            calls.append((name, flavour))
            return name + flavour

        other = "small" if first == "wrap" else "wrap"
        expected = [(n, f) for f in ("count", timed) for n in (first, other)]
        with mock.patch.object(tc, "program", side_effect=build):
            result = tc.programs(self.rows, (timed, "count"), self.plugin, 1)
        self.assertEqual(calls, expected)
        self.assertEqual(result, {(n, f): n + f for n, f in expected})
        calls.clear()
        with mock.patch.object(vf, "run", side_effect=compile), mock.patch.object(vf.Program, "link"), mock.patch.object(vf, "finish"):
            vf.cc_programs(self.rows, (timed, "count"), self.plugin, 1, self.root)
        self.assertEqual(calls, expected)

    def test_transitive_header_weight(self):
        self.history("small", "count", 99, "pure")
        self.history("small", "wall", "invalid")
        self.order("wall", "wrap")

    def test_recent_build_seconds_override_bytes(self):
        for flavour in ("count", "wall"):
            self.history("small", flavour, 81.9)
            self.history("wrap", flavour, 4.2)
        self.order("wall", "small")

    def test_no_race_or_global_barrier(self):
        for flavour in ("count", "wall64"):
            self.history("wrap", flavour, 81.9)
            self.history("small", flavour, 4.2)
        other_wall, finished = threading.Event(), set()

        def build(name, row, flavour, plugin, each):
            if flavour == "count":
                if name == "wrap":
                    self.assertTrue(other_wall.wait(5), "independent wall work was blocked")
                finished.add(name)
            else:
                self.assertIn(name, finished, "wall raced its count")
                if name == "small":
                    other_wall.set()
            return name + flavour

        with mock.patch.object(tc, "program", side_effect=build):
            result = tc.programs(self.rows, ("wall64", "count"), self.plugin, 2)
        self.assertEqual(result, {(n, f): n + f for n in self.rows for f in ("count", "wall64")})

    def test_same_source_waits_even_with_spare_workers(self):
        started, wall, finished = threading.Event(), threading.Event(), threading.Event()

        def compile(args, cwd, **kw):
            if "count" in cwd.name:
                started.set()
                self.assertFalse(wall.wait(0.15))
                finished.set()
            else:
                self.assertTrue(started.wait(2))
                wall.set()
                self.assertTrue(finished.is_set())
            return subprocess.CompletedProcess(args, 0, stderr="")

        with mock.patch.object(vf, "run", side_effect=compile), mock.patch.object(vf.Program, "link"), mock.patch.object(vf, "finish"):
            vf.cc_programs({"wrap": self.rows["wrap"]}, ("wall", "count"), self.plugin, 2, self.root)
        self.assertTrue(wall.is_set())


if __name__ == "__main__":
    if sys.argv[1:2] == ["--observe"]:
        observe()
    else:
        unittest.main()

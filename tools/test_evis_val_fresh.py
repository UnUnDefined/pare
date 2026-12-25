#!/usr/bin/env python3
"""Tests of Val-Fresh: its manifest, its plain programs, and the runner.

    ~/work/pare-ood/pare_slot.py --slots 2 -- python3 -B tools/test_evis_val_fresh.py [-v] [name of a test]

About a minute if the plain programs are in ~/.cache/evis-val-fresh, and ten if they have to be built.

VAL-FRESH IS BLIND. evis never sees one of its workloads here: `Plain` has only rustc and clang, and what `Flags` asks evis_cli.cc is how it reads a command
line. `Plumbing` runs evis on a loop that stands in this file, in a cache of its own, so the ledger of the split knows nothing of it.
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import tomllib
import unittest
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from unittest import mock

TOOLS = Path(__file__).resolve().parent
sys.path[:0] = [str(TOOLS)]
from evis_bench import val_fresh as vf  # noqa: E402
from evis_cli import cc  # noqa: E402

WORKERS = int(os.environ.get("EVIS_WORKERS") or 1)
MANIFEST = vf.read_manifest(vf.MANIFEST)
ROWS = MANIFEST["workloads"]
DOMAINS = {"Columnar / Bitmaps / Indexing", "Stencils / PDE / Physics", "Graph / Combinatorial", "Sorting / Partitioning", "Regex / Fuzzy Match", "ML / Numerical Stats", "Bytecode VM / Parser", "ECC / Lattice / Bignum",
           "Audio / DSP", "Packet / Networking", "Image / Codec (C)"}
FLAVOURS = ("wall", "wall64", "count")  # what --run-evis builds


class Manifest(unittest.TestCase):
    def test_schema(self):
        self.assertEqual(MANIFEST["schema"], "evis.val_fresh.v1")
        for name, w in ROWS.items():
            with self.subTest(name):
                self.assertRegex(name, r"^[a-z0-9]+(_[a-z0-9]+)+$")
                self.assertIn(w["lang"], ("rust", "c", "cpp"))
                self.assertIn(w["domain"], DOMAINS)
                self.assertRegex(w["sha256"], "^[0-9a-f]{64}$")
                self.assertRegex(w["expected_checksum"], "^[0-9a-f]{16}$")
                self.assertGreater(len(w["workload"]), 20)
                self.assertIsInstance(w["plain_ir"], int)
                self.assertTrue(w["flags"])
                self.assertEqual(vf.verdict(w), [])
                self.assertAlmostEqual(sum(w["ir_by"].values()), 100, delta=0.1)
                self.assertAlmostEqual(w["ir_by"]["own"], w["own_crate_ir_pct"], delta=0.02)
                if w["lang"] != "rust":
                    self.assertTrue(w["url"].startswith("https://"))
                    self.assertTrue(w["commit"] is None or re.fullmatch("[0-9a-f]{40}", w["commit"]))
                    self.assertTrue(w["commit"] or w["version"] in w["url"], "neither a commit nor a release")

    def test_split(self):
        counts = {d: sum(w["domain"] == d for w in ROWS.values()) for d in DOMAINS}
        self.assertTrue(25 <= len(ROWS) <= 28, len(ROWS))
        self.assertGreaterEqual(sum(w["lang"] != "rust" for w in ROWS.values()) / len(ROWS), 0.32)
        self.assertTrue(all(1 <= n <= 3 for n in counts.values()), counts)
        self.assertEqual(len({w["library"] for w in ROWS.values()}), len(ROWS), "a library is there twice")

    def test_no_plain_hashes(self):
        plain = re.compile(r"hash|crc|adler|sha[0-9]|md[45]|blake|xxh|sip|murmur|fnv|wyh|checksum|digest", re.I)
        for name, w in ROWS.items():
            self.assertIsNone(plain.search(f"{name} {w['library']} {w['domain']}"), name)

    def test_no_overlap_with_dev84(self):
        """corpus_tiers.json has the names of the workloads: the library, and sometimes what is done with it."""
        flat = lambda x: re.sub("[^a-z0-9]+", "_", x.lower())  # noqa: E731
        known = {flat(n) for n in json.loads((vf.HERE / "corpus_tiers.json").read_text(encoding="utf-8"))["workloads"]}
        self.assertEqual(len(known), 84)
        for name, w in ROWS.items():
            for x in {flat(w["library"]), flat(name), *map(flat, w.get("own", ()))}:
                self.assertEqual([k for k in known if k == x or k.startswith(x + "_") or x.startswith(k + "_")], [], name)

    def test_rust_pins(self):
        cargo, lock = (tomllib.loads((vf.SOURCES / "rust" / f).read_text()) for f in ("Cargo.toml", "Cargo.lock"))
        for name, x in cargo["dependencies"].items():
            self.assertTrue((x if type(x) is str else x["version"]).startswith("="), name)
        self.assertEqual({k: cargo["profile"]["release"][k] for k in ("opt-level", "lto", "codegen-units")}, {"opt-level": 3, "lto": False, "codegen-units": 1})
        locked = {(p["name"], p["version"]): p.get("checksum") for p in lock["package"]}
        for name, w in ROWS.items():
            if w["lang"] == "rust":
                self.assertEqual(locked.get((w["library"], w["version"])), w["sha256"], name)

    def test_flags_are_those_of_the_builds(self):
        for name, w in ROWS.items():
            if w["lang"] == "rust":
                self.assertEqual(w["flags"], ["-Copt-level=3", "-Ccodegen-units=1", *(x for x in vf.RUST["wall"] if x != "--cap-lints=allow")], name)
            else:
                self.assertEqual(MANIFEST["base_flags"][w["lang"]], list(vf.CC["wall"]))
        slow = re.compile(r"-m?no-|-O[01sz]|force-soft|force-scalar|_DISABLE|NO_(SIMD|SSE|AVX)", re.I)
        self.assertEqual([f for w in ROWS.values() for f in w["flags"] if slow.search(f)], [], "a baseline that is slower than what users get")

    def test_frozen(self):
        self.assertEqual(MANIFEST["frozen"]["harness_sha256"], vf.harness_files())

    def test_a_changed_harness_is_refused(self):
        with mock.patch.object(vf, "harness_files", dict), self.assertRaisesRegex(SystemExit, "not what the manifest was frozen with"):
            vf.main(["--plain-only"])

    def test_a_part_cannot_be_frozen(self):
        for more in (["--only", "x"], ["--lang", "cc"]):
            with mock.patch("sys.stderr"), self.assertRaises(SystemExit):
                vf.arguments(["--plain-only", "--freeze", *more])


class Flags(unittest.TestCase):
    def test_evis_cc_knows_every_command(self):
        """With one unknown option evis-cc leaves the file to clang and says nothing, and the score would be that of plain code."""
        files = 0
        for name, w in ROWS.items():
            if w["lang"] == "rust":
                continue
            for flavour in FLAVOURS:
                for cxx, args, out in vf.cc_commands(name, w, flavour, Path("/tmp/x")):
                    found, why = cc.job(args, cxx)
                    self.assertIsNone(why, f"{name}: {args}")
                    self.assertEqual((found[1], found[3]), (out, "3"))
                    self.assertTrue(found[0].is_file(), found[0])
                    files += 1
        self.assertGreater(files, 3 * 11)


class Plain(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.inputs = vf.data(MANIFEST)
        cls.built = vf.programs(ROWS, FLAVOURS, workers=WORKERS)

    def test_results(self):
        jobs = [(n, f, reps) for n, f in self.built for reps in ((1, 1, 3) if f == "wall" else (1,))]
        with ThreadPoolExecutor(WORKERS) as pool:
            said = list(pool.map(lambda j: vf.result(self.built[j[0], j[1]].folder / "workloads", j[0], self.inputs, j[2]), jobs))
        self.assertEqual(len(jobs), 5 * len(ROWS))
        self.assertEqual([(*j, x) for j, x in zip(jobs, said) if x != ROWS[j[0]]["expected_checksum"]], [])

    def test_order_of_functions(self):
        """The clock compares programs whose functions lie in random orders. Every program can be linked that way, and still computes the same."""
        some = {self.built[n, "wall64"].folder: n for n in ROWS}

        def check(item):
            with tempfile.TemporaryDirectory(dir=vf.cache()) as d:
                p = vf.Program(item[0])
                a, b = p.link(Path(d, "a"), 1), p.link(Path(d, "b"), 2)
                return item[1], a.read_bytes() != b.read_bytes(), vf.result(a, item[1], self.inputs), vf.result(b, item[1], self.inputs)
        with ThreadPoolExecutor(WORKERS) as pool:
            for name, differ, a, b in pool.map(check, some.items()):
                self.assertTrue(differ, name)
                self.assertEqual({a, b}, {ROWS[name]["expected_checksum"]}, name)
        self.assertEqual(len(some), 1 + sum(w["lang"] != "rust" for w in ROWS.values()))


class Shares(unittest.TestCase):
    TEXT = """version: 1
positions: instr line
events: Ir

ob=(1) /x/workloads
fl=(1) /home/a/.cargo/registry/src/index-1/some-lib-1.2.3/src/lib.rs
fn=(1) hot
0x10 10 40
fi=(2) /rustc/abc/library/core/src/slice/iter.rs
0x14 20 10
0x18 20 7
fe=(1)
cob=(2) /usr/lib/libc.so.6
cfi=(3) ???
cfn=(2) malloc
calls=1 0x100
0x1c 11 15
fl=(4) src/main.rs
fn=(3) work_x
0x20 5 5
0x24 5 6
0x28 5 12

ob=(2)
fl=(3)
fn=(2)
0x100 0 10
cfn=(4) _int_malloc
calls=1 0x200
0x104 0 5
fn=(4)
0x200 0 5
fn=(5) memcpy
0x300 0 5
totals: 100
"""
    LIB, ITER, HARNESS = "/home/a/.cargo/registry/src/index-1/some-lib-1.2.3/src/lib.rs", "/rustc/abc/library/core/src/slice/iter.rs", "/x/src/main.rs"
    FILES = {
        0x10: [LIB],
        0x14: [ITER, LIB],
        0x18: [HARNESS, ITER, LIB],  # a closure of the harness, called by std, called by the library
        0x20: [HARNESS],
        0x24: [ITER, HARNESS],
        0x28: [ITER, ITER, LIB, HARNESS],  # the library's function was inlined into the harness, and std into that
    }

    def test_who_gets_what(self):
        asked = []

        def files(addresses):
            asked.extend(addresses)
            return self.FILES
        row = {"lang": "rust", "own": ["some-lib"]}
        s = vf.shares(self.TEXT, vf.owner(row), files)
        self.assertEqual(sorted(asked), sorted(self.FILES))
        self.assertEqual((s["ir"], s["own"], s["alloc"]), (100, 0.62, 0.15))
        self.assertEqual(s["by"], {"own": 62.0, "system libraries": 20.0, "harness": 18.0})
        self.assertEqual(vf.shares(self.TEXT, vf.owner({**row, "own": ["some"]}), files)["by"]["other crates"], 62.0)

    # `operator new` in libstdc++ reaches malloc through a jump without a name, and something else reaches memcpy in the same way.
    CXX = """version: 1
positions: instr line
events: Ir

ob=(1) /x/workloads
fl=(1) /lib/a.cpp
fn=(1) work_x
0x10 1 40
cob=(2) /usr/lib/libstdc++.so.6
cfi=(2) ???
cfn=(2) _Znwm
calls=1 0x200
0x14 1 30

ob=(2)
fl=(2)
fn=(2)
0x200 0 8
cfn=(3) 0x00000000000a1230
calls=1 0x300
0x204 0 22
fn=(3)
0x300 0 2
cob=(3) /usr/lib/libc.so.6
cfn=(4) malloc
calls=1 0x400
0x304 0 20
ob=(3)
fn=(4)
0x400 0 20
ob=(2)
fn=(5) 0x00000000000a1240
0x500 0 1
cob=(3)
cfn=(6) memcpy
calls=1 0x600
0x504 0 29
ob=(3)
fn=(6)
0x600 0 29
totals: 100
"""

    def test_malloc_of_cxx_counts_once(self):
        share = lambda text: vf.shares(text, lambda path: path == "/lib/a.cpp", lambda at: {0x10: ["/lib/a.cpp"]})  # noqa: E731
        self.assertEqual(share(self.CXX)["alloc"], 0.50, "the 20 of malloc are there twice, so this test would notice it")
        text = vf.stubs_named(self.CXX)
        named = share(text)
        self.assertEqual((named["alloc"], named["own"], named["ir"], named["by"]), (0.30, 0.40, 100, {"system libraries": 60.0, "own": 40.0}))
        self.assertIn("cfn=(3) malloc", text)
        self.assertIn("fn=(5) 0x00000000000a1240", text, "the way to memcpy is not the allocator's")
        self.assertEqual(vf.stubs_named(text), text)
        self.assertEqual(vf.stubs_named(self.TEXT), self.TEXT, "nothing changes for Rust and C")

    def test_plain_only_counts_it_once(self):
        """The whole way of --plain-only, with a made-up Callgrind and clock"""
        said, row = "0123456789abcdef", {"lang": "cpp", "expected_checksum": "0123456789abcdef"}
        program = argparse.Namespace(folder=Path("/x"))
        args = argparse.Namespace(workers=1, cpu=0, freeze=False)
        with mock.patch.multiple(vf, programs=lambda *a, **k: {("toy", f): program for f in ("wall", "admit")}, data=lambda m: "", callgrind=lambda *a: (self.CXX, said), result=lambda *a, **k: said, versions=dict,
                                 owner=lambda row: lambda path: path == "/lib/a.cpp", stacks=lambda program, at: {0x10: ["/lib/a.cpp"]}), \
                mock.patch.object(vf.al, "Clock", lambda *a, **k: mock.Mock(return_value=1e6)), mock.patch("builtins.print"):
            r = vf.plain(args, {}, {"toy": row})
        self.assertEqual((r["workloads"]["toy"]["alloc_ir_pct"], r["workloads"]["toy"]["own_crate_ir_pct"], r["workloads"]["toy"]["plain_ir"]), (30.0, 40.0, 100))

    def test_inline_stacks_of_a_program(self):
        """The same from a real program: `twice` is inlined into `main`, and comes from another file."""
        with tempfile.TemporaryDirectory() as d:
            Path(d, "twice.h").write_text("static inline __attribute__((always_inline)) int twice(int x) {\n    return x * 37 + 5;\n}\n")
            Path(d, "main.c").write_text('#include "twice.h"\nint main(int n, char **v) {\n    return twice(n);\n}\n')
            subprocess.run([vf.CLANG / "clang", "-O2", *(x for x in vf.CC["admit"] if x.startswith("-g")), "main.c", "-o", "main"], cwd=d, check=True)
            at = [int(x.split()[0], 16) for x in subprocess.run(["nm", "main"], cwd=d, capture_output=True, text=True, check=True).stdout.splitlines() if x.endswith(" T main")]
            found = [[Path(f).name for f in x] for x in vf.stacks(Path(d, "main"), range(at[0], at[0] + 8)).values()]
            self.assertIn(["twice.h", "main.c"], found)

    def test_verdict(self):
        good = {"own_crate_ir_pct": 50.0, "alloc_ir_pct": 20.0, "plain_ms": 0.1}
        self.assertEqual(vf.verdict(good), [])
        for k, x in (("own_crate_ir_pct", 49.99), ("alloc_ir_pct", 20.01), ("plain_ms", 0.09), ("plain_ms", 20.1)):
            self.assertEqual(len(vf.verdict({**good, k: x})), 1)


class Workers(unittest.TestCase):
    def test_split(self):
        self.assertEqual({n: vf.split(n) for n in (1, 2, 3, 4, 6, 8, 12)}, {1: (1, 1), 2: (1, 2), 3: (1, 2), 4: (2, 2), 6: (3, 2), 8: (4, 2), 12: (6, 2)}, "cargo: nobody knows what is still to come")
        self.assertEqual([vf.split(6, n) for n in (1, 2, 4, 6, 100)], [(1, 6), (2, 3), (4, 1), (6, 1), (6, 1)], "so many files")
        self.assertEqual((vf.split(0), vf.split(0, 0)), ((1, 1), (1, 1)))

    def test_never_too_many(self):
        for workers in range(1, 33):
            for jobs in (None, *range(1, 40)):
                at_once, each = vf.split(workers, jobs)
                self.assertGreaterEqual(min(at_once, each), 1)
                self.assertLessEqual(at_once * each, workers)
                self.assertLessEqual(at_once, jobs or workers)

    def test_rust_and_cc_lanes(self):
        rows = {"a": {"lang": "rust"}, "b": {"lang": "rust"}, "c": {"lang": "cpp"}}
        flavours = ("count", "wall")
        for workers, cc_first in ((2, False), (5, True), (6, False), (6, True), (9, True)):
            with self.subTest(workers=workers, cc_first=cc_first):
                both = threading.Barrier(2, timeout=5)
                done, wall = threading.Event(), threading.Event()
                budgets = []

                class Lane(ThreadPoolExecutor):
                    def submit(self, *args, **kwargs):
                        future = super().submit(*args, **kwargs)
                        future.add_done_callback(lambda _: done.set())
                        return future

                def cc_lane(cc_rows, fs, plugin, budget):
                    self.assertEqual((list(cc_rows), fs, plugin), (["c"], flavours, "so"))
                    self.assertEqual(budget, max(1, workers // 3))
                    both.wait()
                    if not cc_first:
                        self.assertTrue(wall.wait(5))
                    return {("c", f): object() for f in fs}

                def rust(flavour, plugin, budget):
                    budgets.append((flavour, budget))
                    if flavour == "count":
                        both.wait()
                        if cc_first:
                            self.assertTrue(done.wait(5))
                    else:
                        wall.set()
                    return object()

                with mock.patch.multiple(vf, ThreadPoolExecutor=Lane, rust_program=rust, cc_programs=cc_lane):
                    made = vf.programs(rows, flavours, "so", workers)
                rust_w = workers - max(1, workers // 3)
                self.assertEqual(budgets, [("count", rust_w), ("wall", workers if cc_first else rust_w)])
                self.assertEqual(list(made), [(n, f) for f in flavours for n in rows])
                self.assertIs(made["a", "count"], made["b", "count"])

    def test_one_lane(self):
        rust, cc = {"r": {"lang": "rust"}}, {"c": {"lang": "c"}}
        for rows, workers in ((rust, 6), (cc, 6), (rust | cc, 1)):
            seen = []

            def cargo(f, plugin, w):
                seen.append(("rust", w))

            def files(rows, flavours, plugin, w):
                seen.append(("cc", w))
                return {("c", "count"): None}

            with mock.patch.multiple(vf, rust_program=cargo, cc_programs=files, ThreadPoolExecutor=mock.Mock(side_effect=AssertionError)):
                vf.programs(rows, ("count",), workers=workers)
            self.assertEqual(seen, [("rust" if n == "r" else "cc", workers) for n in rows])


class Compilation(unittest.TestCase):
    """Real cache entries and link manifests, with compilers replaced by recorders."""

    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for name, size in (("tiny.c", 1), ("mid.cpp", 20), ("large.c", 100)):
            (self.home / name).write_bytes(b"x" * size)
        base = dict(flags=[], include=[], harness=[], sha256="abc")
        self.rows = {"a": dict(base, lang="c", sources=["tiny.c", "large.c"]), "b": dict(base, lang="cpp", sources=["mid.cpp"])}
        self.events = []
        self.enterContext(mock.patch.multiple(vf, cache=lambda: self.home / "cache", archive=lambda row: self.home,
                                              versions=dict, evis_key=str, run=self.compile))
        self.enterContext(mock.patch.object(vf.Program, "link", self.link))

    def compile(self, args, cwd, env):
        self.events.append((Path(args[-3]).name, cwd.name.split("-")[1], int(env["EVIS_WORKERS"])))
        Path(args[-1]).touch()
        return argparse.Namespace(stderr="evis: made a file")

    def link(self, out):
        self.events.append(("link", out.parent.parent.name, out.parent.name.split("-")[1]))
        out.touch()

    def test_flat_lpt_and_cache(self):
        args = self.rows, ("wall", "count"), "so"
        made = vf.cc_programs(*args, 1, self.home)
        self.assertEqual(self.events, [
            ("large.c", "count", 1), ("large.c", "wall", 1),
            ("mid.cpp", "count", 1), ("link", "b", "count"),
            ("mid.cpp", "wall", 1), ("link", "b", "wall"),
            ("tiny.c", "count", 1), ("link", "a", "count"),
            ("tiny.c", "wall", 1), ("link", "a", "wall")])
        keep = made["a", "wall"].folder / "keep/args"
        self.assertEqual(keep.read_text().splitlines()[1:3], ["@KEEP@/00-tiny.o", "@KEEP@/01-large.o"])
        self.assertEqual(len(made["a", "wall"].about()["said"]), 2)
        self.events.clear()
        (made["b", "wall"].folder / ".ready").unlink()
        again = vf.cc_programs(*args, 6, self.home)
        self.assertEqual(self.events, [("mid.cpp", "wall", 6), ("link", "b", "wall")])
        for k, p in made.items():
            self.assertEqual(p.folder, again[k].folder)
            self.assertTrue((p.folder / ".ready").exists())

    def test_one_pool_across_workloads_and_flavours(self):
        # All three files of each flavour must be running together, even though no single program has six files.
        together = threading.Barrier(6, timeout=5)

        def compile(*args, **kwargs):
            result = self.compile(*args, **kwargs)
            together.wait()
            return result

        with mock.patch.object(vf, "run", compile), mock.patch.object(vf, "ThreadPoolExecutor", wraps=ThreadPoolExecutor) as pool:
            vf.programs(self.rows, ("count", "wall"), "so", 6)
        pool.assert_called_once_with(6)
        self.assertEqual([e[2] for e in self.events[:6]], [1] * 6)
        self.assertEqual(sum(e[0] == "link" for e in self.events), 4)

    def test_workers_as_the_queue_drains(self):
        # Finish each task immediately so every drop in the number of outstanding files is observable.
        class Immediate(ThreadPoolExecutor):
            def submit(self, fn, *args):
                future = Future()
                future.set_result(fn(*args))
                return future

        with mock.patch.object(vf, "ThreadPoolExecutor", Immediate):
            vf.cc_programs(self.rows | {"c": self.rows["b"]}, ("count", "wall"), "so", 6, self.home)
        self.assertEqual([e[2] for e in self.events if e[0] != "link"], [1, 1, 1, 1, 1, 2, 3, 6])

    def test_compile_failure_is_retried(self):
        with mock.patch.object(vf, "run", side_effect=vf.Failed("bad source")) as run, self.assertRaisesRegex(vf.Failed, "bad source"):
            vf.cc_programs(self.rows, ("count", "wall"), "so", 2, self.home)
        self.assertLessEqual(run.call_count, 2)
        self.assertFalse(list((self.home / "cache/build").rglob(".ready")))
        vf.cc_program("a", self.rows["a"], "count", "so", 6, self.home)
        self.assertCountEqual(self.events, [("large.c", "count", 3), ("tiny.c", "count", 3), ("link", "a", "count")])

    def test_train_cc_small_selection_shares_the_budget(self):
        from evis_bench import train_cc as tc
        both = threading.Barrier(2, timeout=5)
        pools, active, lock = [], 0, threading.Lock()
        run = tc.vf.CCPool.run

        def together(pool, tasks):
            pools.append(pool)
            both.wait()
            run(pool, tasks)

        def compile(args, cwd, env):
            nonlocal active
            self.assertEqual(env["EVIS_DISCOVERY_MODE"], "compile")
            each = int(env["EVIS_WORKERS"])
            with lock:
                active += each
                self.assertLessEqual(active, 4)
            try:
                return self.compile(args, cwd, env)
            finally:
                with lock:
                    active -= each

        with mock.patch.multiple(tc.vf, cache=vf.cache, archive=vf.archive, versions=dict, evis_key=str, run=compile), \
                mock.patch.object(tc.vf.Program, "link", self.link), mock.patch.object(tc.vf.CCPool, "run", together):
            tc.programs(self.rows, ("wall",), "so", 4)
        self.assertIs(pools[0], pools[1])
        self.assertEqual((active, len(self.events), tc.vf._cc_pools), (0, 5, {}))


class Orders(unittest.TestCase):
    def test_parallel_prelink_once_per_folder_and_seed(self):
        home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        rows, calls, both = ("r1", "r2"), [], threading.Barrier(2, timeout=5)
        for side in ("old", "new"):
            (home / side / "orders").mkdir(parents=True)
        (home / "old/orders/00001").write_bytes(b"cached")
        old, new = ({(n, "wall"): vf.Program(home / side) for n in rows} for side in ("old", "new"))

        def link(p, out, seed, threads=1):
            calls.append((p.folder.name, seed, threads))
            if seed in (2, 3) and p.folder.name == "old":
                both.wait()
            if seed == 24 and p.folder.name == "new":
                raise vf.Failed("bad layout")
            out.touch()
            return out

        with mock.patch.object(vf.Program, "link", link):
            linkers = vf.prelink(rows, old, new, "wall", 24, 2, home)
        self.assertCountEqual(calls, [(side, seed, 1) for side in ("old", "new") for seed in range(1, 25) if (side, seed) != ("old", 1)])
        for n in rows:
            self.assertEqual(linkers[n]["old"](1).read_bytes(), b"cached")
            self.assertEqual(linkers[n]["new"](23), home / f"new-{n}-00023")
            with self.assertRaisesRegex(vf.Failed, "bad layout"):
                linkers[n]["new"](24)
        self.assertTrue(linkers["r1"]["old"](24).samefile(linkers["r2"]["old"](24)))


LOOP = """void blend(unsigned char *restrict out, const unsigned char *restrict a, const unsigned char *restrict b, unsigned long n) {
    for (unsigned long i = 0; i < n; i++) {
        unsigned char x = a[i] ^ b[i];
        out[i] = (unsigned char)((x & 0x55) + (a[i] >> 1));
    }
}
"""
HARNESS = """#include "vf.h"
void blend(unsigned char *restrict, const unsigned char *restrict, const unsigned char *restrict, unsigned long);
static unsigned char a[60000], b[60000], out[60000];
static void setup(const char *x) { (void)x; for (int i = 0; i < 60000; i++) a[i] = (unsigned char)vf_next(), b[i] = (unsigned char)vf_next(); }
static void prepare(void) { memset(out, 0, sizeof out); }
VF_WORK void work_toy_blend(void) { for (int i = 0; i < 20; i++) blend(out, a, b, 60000 - (unsigned long)i); }
static uint64_t digest(void) { return vf_bytes(0, out, sizeof out); }
VF_MAIN(toy_blend)
"""
TOY = """use std::hint::black_box;
#[unsafe(no_mangle)]
#[inline(never)]
pub fn work_toy_sum(x: &[u32]) -> u32 { x.iter().fold(0, |a, b| a.wrapping_mul(31) ^ b) }
fn main() {
    let x: Vec<u32> = (0..100_000).collect();
    let start = std::time::Instant::now();
    let sum = work_toy_sum(black_box(&x));
    let ns = start.elapsed().as_nanos();
    println!("toy_sum {sum:016x}");
    eprintln!("{ns} {ns}");
}
"""
STUB = """#!/bin/bash
# What `evis rustc ARGS` does around the plugin: the program is compiled once more, in a folder of its own, and gets a lock
"$@" || exit
[[ " $* " == *" --crate-name workloads_fresh "* ]] || exit 0
work=$(mktemp -d --tmpdir evis-workloads_fresh-XXXXXXXX) && mkdir "$work/out"
last= args=()
for a in "$@"; do
  [ "$last" = --out-dir ] && home=$a && a=$work/out
  last=$a args+=("$a")
done
"${args[@]}" || exit
for f in "$work"/out/*; do
  [[ $f == *.d ]] && continue
  cp "$f" "$home/" && echo '{"applied": [{}]}' > "$home/$(basename "$f").evis-lock.json"
done
rm -r "$work"
"""


class Plumbing(unittest.TestCase):
    """--run-evis on programs that are in this file"""

    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(prefix="evis-val-fresh-test-"))
        self.addCleanup(shutil.rmtree, self.dir)
        self.sources = self.dir / "sources"
        self.sources.mkdir()
        shutil.copyfile(vf.SOURCES / "cc/vf.h", self.sources / "vf.h")
        (self.sources / "toy_blend.c").write_text(HARNESS)
        (self.dir / "toy-1").mkdir()
        (self.dir / "toy-1/blend.c").write_text(LOOP)
        with tarfile.open(self.dir / "toy.tar.gz", "w:gz") as t:
            t.add(self.dir / "toy-1", "toy-1")
        patch = mock.patch.dict(os.environ, {"EVIS_VAL_FRESH_CACHE": str(self.dir / "cache")})
        before = vf.looks()
        patch.start()
        self.addCleanup(lambda: self.assertEqual(vf.looks(), before, "this test is in the ledger of the split"))
        self.addCleanup(patch.stop)
        self.row = {"lang": "c", "domain": "toy", "library": "toy", "name": "toy", "url": (self.dir / "toy.tar.gz").as_uri(), "sha256": vf.sha256(self.dir / "toy.tar.gz"), "flags": ["-w"], "include": ["."], "sources": ["blend.c"],
                    "harness": ["toy_blend.c"]}
        self.args = argparse.Namespace(mode="dev", lang="all", only="", plugin=None, workers=WORKERS, cpu=None)

    def expected(self, rows, build):
        for (n, _), p in build(rows, ("wall",)).items():
            rows[n]["expected_checksum"] = vf.result(p.folder / "workloads", n, "")
        return {"workloads": rows, "data": []}

    def test_evis_cc_dry_run(self):
        """With EVIS_BACKEND=off evis-cc reads the command, runs clang, and is done."""
        (cxx, args, out), = vf.cc_commands("toy_blend", {**self.row, "harness": []}, "wall", self.dir, self.sources)
        out.parent.mkdir()
        self.assertEqual(cc.job(args, cxx)[1], None)
        made = []
        for compiler in (vf.CLANG / "clang", vf.evis("evis-cc")):
            r = subprocess.run([compiler, *args], env=vf.environment(EVIS_BACKEND="off", EVIS_PYTHON=sys.executable), capture_output=True, text=True)
            self.assertEqual((r.returncode, r.stderr), (0, ""))
            made.append(hashlib.sha256(out.read_bytes()).hexdigest())
            out.unlink()
        self.assertEqual(*made)

    def test_report(self):
        """Counts, clock, means and exit codes, with plain programs in both arms"""
        plugin = self.dir / "libevis.so"
        plugin.write_bytes(b"not a plugin")
        self.args.plugin = plugin
        build = lambda rows, flavours, plugin=None, workers=1: {(n, f): vf.cc_program("toy_blend", w, f, None, workers, self.sources) for n, w in rows.items() for f in flavours}  # noqa: E731
        rows = {"toy_blend": self.row}
        manifest = self.expected(rows, build)
        with mock.patch("builtins.print"):
            r = vf.score(self.args, manifest, rows, build)
            again = vf.score(self.args, manifest, rows, build)
            rows["toy_blend"]["expected_checksum"] = "0" * 16
            bad = vf.score(self.args, manifest, rows, build)
        self.assertEqual((r["wrong"], r["looks_before"], again["looks_before"]), ([], 0, 1))
        self.assertTrue(any("changed nothing" in x for x in r["errors"]))
        self.assertEqual(r["means"]["overall"]["instructions"]["x"], 1.0)
        self.assertAlmostEqual(r["means"]["cc"]["time"]["x"], 1.0, delta=0.2)
        self.assertNotIn("rust", r["means"])
        self.assertTrue(any("(count)" in x for x in bad["wrong"]) and any("(time)" in x for x in bad["wrong"]), bad["wrong"])
        r["means"]["rust"] = r["means"]["cc"]
        text = vf.markdown(r)
        for title in ("Overall OOD Geomean", "Rust OOD Geomean", "C/C++ OOD Geomean", "Per-Domain Breakdown", "**ERROR:**"):
            self.assertIn(title, text)

    def test_rust_programs_that_evis_linked_twice(self):
        package, stub = self.dir / "package", self.dir / "evis"
        (package / "src").mkdir(parents=True)
        (package / "src/main.rs").write_text(TOY)
        (package / "Cargo.toml").write_text('[package]\nname = "workloads_fresh"\nversion = "0.1.0"\nedition = "2024"\n\n[workspace]\n[profile.release]\ncodegen-units = 1\n')
        (package / "Cargo.lock").write_text('version = 4\n\n[[package]]\nname = "workloads_fresh"\nversion = "0.1.0"\n')
        stub.write_text(STUB)
        stub.chmod(0o755)
        plugin = self.dir / "libevis.so"
        plugin.write_bytes(b"not a plugin")
        with mock.patch.object(vf, "evis", lambda name="evis": stub):
            old, new = (vf.rust_program("wall64", p, WORKERS, package) for p in (None, plugin))
        self.assertEqual((old.about()["changed"], sum(new.about()["changed"].values())), ({}, 1))
        self.assertTrue((new.folder / "links/1").is_dir(), "the first program")
        self.assertFalse((new.folder / "links/2").exists(), "the second one is what is kept")
        self.assertEqual(len({vf.result(x, "toy_sum", "") for x in (old.folder / "workloads", new.folder / "workloads", old.ordered(3), new.ordered(3))}), 1)

    def test_workers_of_crates(self):
        """Cargo gives each dependency two provers, and the program, which comes last and alone, has all six. How many there are changes nothing else."""
        package, stub, log = self.dir / "package", self.dir / "evis", self.dir / "log"
        for name, more in (("one", ""), ("two", ""), ("workloads_fresh", 'one = { path = "one" }\ntwo = { path = "two" }\n')):
            home = package if more else package / name
            (home / "src").mkdir(parents=True, exist_ok=True)
            (home / "Cargo.toml").write_text(f'[package]\nname = "{name}"\nversion = "0.1.0"\nedition = "2024"\n\n[dependencies]\n{more}' + ("\n[workspace]\n" if more else ""))
            (home / "src" / ("main.rs" if more else "lib.rs")).write_text(TOY if more else "pub fn f() {}\n")
        (package / "Cargo.lock").write_text('version = 4\n\n[[package]]\nname = "one"\nversion = "0.1.0"\n\n[[package]]\nname = "two"\nversion = "0.1.0"\n\n'
                                            '[[package]]\nname = "workloads_fresh"\nversion = "0.1.0"\ndependencies = [\n "one",\n "two",\n]\n')
        stub.write_text('#!/bin/bash\nlast=\nfor a in "$@"; do [ "$last" = --crate-name ] && echo "$a $EVIS_WORKERS" >> "$VF_TEST_LOG"; last=$a; done\nexec "$@"\n')
        stub.chmod(0o755)
        plugin, seen, made = self.dir / "libevis.so", {}, {}
        plugin.write_bytes(b"not a plugin")
        for workers in (6, 1):
            log.unlink(missing_ok=True)
            with mock.patch.object(vf, "evis", lambda name="evis": stub), mock.patch.dict(os.environ, {"EVIS_VAL_FRESH_CACHE": str(self.dir / f"cache-{workers}"), "VF_TEST_LOG": str(log)}):
                p = vf.rust_program("wall64", plugin, workers, package)
            seen[workers] = sorted(x for x in log.read_text().split("\n")[:-1] if not x.startswith("___ "))  # with that name Cargo asks rustc about itself
            made[workers] = p.folder.name, p.about()["sha256"]
        self.assertEqual(seen[1], ["one 1", "two 1", "workloads_fresh 1"])
        by_crate = dict(x.split() for x in seen[6])
        self.assertEqual(set(by_crate), {"one", "two", "workloads_fresh"})
        self.assertEqual(int(by_crate["workloads_fresh"]), 6)
        self.assertEqual(sorted(int(by_crate[k]) for k in ("one", "two")), [3, 6])
        self.assertEqual(made[6][0], made[1][0], "the workers are not in the key")

    def test_workers_of_files(self):
        """Two files and six workers: both at once, with three provers each. The object files are the same as with one worker."""
        stub, log, plugin = self.dir / "evis-cc", self.dir / "log", self.dir / "libevis.so"
        stub.write_text(f'#!/bin/bash\necho "$EVIS_WORKERS" >> "$VF_TEST_LOG"\nexec {vf.CLANG / "clang"} "$@"\n')
        stub.chmod(0o755)
        plugin.write_bytes(b"not a plugin")
        seen, made = {}, {}
        for workers in (6, 1):
            log.unlink(missing_ok=True)
            with mock.patch.object(vf, "evis", lambda name="evis": stub), mock.patch.dict(os.environ, {"EVIS_VAL_FRESH_CACHE": str(self.dir / f"cache-{workers}"), "VF_TEST_LOG": str(log)}):
                p = vf.cc_program("toy_blend", self.row, "wall", plugin, workers, self.sources)
            seen[workers], made[workers] = log.read_text().split(), (p.folder.name, p.about()["sha256"])
        self.assertEqual(seen, {6: ["3", "3"], 1: ["1", "1"]})
        self.assertEqual(made[6], made[1])

    def test_a_program_that_evis_left_alone_is_counted_once(self):
        """Then both arms are the same program, and both threads ask for its number at the same time."""
        p, asked, both = vf.cc_program("toy_blend", self.row, "count", None, 1, self.sources), [], threading.Barrier(2)

        def callgrind(program, name, inputs):
            asked.append(name)
            time.sleep(0.2)
            return "summary: 123\n", "abc"

        def ask(_):
            both.wait(20)
            return vf.counted(p, "toy_blend", "")
        with mock.patch.object(vf, "callgrind", callgrind), ThreadPoolExecutor(2) as pool:
            self.assertEqual(list(pool.map(ask, range(2))), [{"ir": 123, "result": "abc"}] * 2)
        self.assertEqual(asked, ["toy_blend"])

    def test_the_clock_of_the_final_mode_is_alone(self):
        """Six workers build and count. When the clock starts all of them are gone, it is on processor 0, and there is one workload after the other."""
        plugin = self.dir / "libevis.so"
        plugin.write_bytes(b"not a plugin")
        build = lambda rows, flavours, plugin=None, workers=1: {(n, f): vf.cc_program("toy_blend", self.row, f, None, workers, self.sources) for n in rows for f in flavours}  # noqa: E731
        rows = {"toy_blend": dict(self.row)}
        manifest, before, seen, real = self.expected(rows, build), threading.active_count(), [], vf.compare

        def calm(patience):
            self.assertEqual(threading.active_count(), before)
            self.assertEqual(len(list(vf.cache().glob("run-*/*"))), 4)
            self.assertEqual(len(list(vf.cache().glob("build/cc/*/*/orders/*"))), 2)  # both arms share one program
            self.enterContext(mock.patch.object(vf.Program, "ordered", side_effect=AssertionError("link during timing")))
            self.enterContext(mock.patch.object(os, "link", side_effect=AssertionError("hard link during timing")))
            seen.append("calm")
            return 1.0

        def compare(mode, linkers, clock):
            seen.append((mode, clock.cpu, threading.active_count() - before))
            out = real(mode, linkers, clock)
            seen.append("done")
            return out
        self.args.plugin, self.args.mode, self.args.workers = plugin, "final", 6
        with mock.patch("builtins.print"), mock.patch.object(vf, "compare", compare), mock.patch.object(vf.builds, "calm", calm), mock.patch.dict(vf.FINAL, {"orders": 2, "rounds": 2, "seconds": 0.001}):
            r = vf.score(self.args, manifest, rows, build)
        self.assertEqual((r["wrong"], r["machine"]["cpu"]), ([], 0))
        self.assertEqual(seen, ["calm", ("final", "0", 0), "done"])

    @unittest.skipUnless(vf.plugin_path().is_file(), "target/evis/libevis.so is not built")
    def test_the_real_plugin_on_a_loop_of_ten_lines(self):
        build = lambda rows, flavours, plugin=None, workers=1: {(n, f): vf.cc_program("toy_blend", w, f, plugin, workers, self.sources) for n, w in rows.items() for f in flavours}  # noqa: E731
        rows = {"toy_blend": self.row}
        manifest = self.expected(rows, build)
        with mock.patch("builtins.print"):
            r = vf.score(self.args, manifest, rows, build)
        self.assertEqual((r["wrong"], [x for x in r["said"] if "refused" in x]), ([], []))
        self.assertTrue(all("changed nothing" in x for x in r["errors"]), r["errors"])  # whether there is a kernel for this loop is up to the plugin
        self.assertIn("time", r["workloads"]["toy_blend"])
        print(f"\n  libevis.so on the loop in this file: {sum(r['changed'].values())} changes, messages: {r['said']}", file=sys.stderr)


if __name__ == "__main__":
    unittest.main()

#!/usr/bin/env python3
"""Tests of tools/evis_bench/dev84.py, dev84_cache.py and tools/evis_test.py.

    python3 -B tools/test_evis_dev84.py [Class.test ...]

The first run on a machine also fills the shared cache with the plain builds of Train, which takes some minutes. With EVIS_TEST_TIER=fast
the end-to-end run (`Scorecard`) is left out, unless the plain builds it needs are there already.
"""
import json
import math
import multiprocessing
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import uuid
from pathlib import Path
from unittest import mock

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))

import evis_test  # noqa: E402
from evis_bench import dev84, dev84_cache as dc  # noqa: E402

WORK = ROOT / "target/evis-dev84/test"
FAST = os.environ.get("EVIS_TEST_TIER") == "fast"
WORKERS = max(1, min(2, int(os.environ.get("EVIS_WORKERS") or 1)))
OURS = [TOOLS / "evis_bench/__init__.py", TOOLS / "evis_bench/dev84.py", TOOLS / "evis_bench/dev84_cache.py", TOOLS / "evis_test.py", Path(__file__)]
BLIND = re.compile("|".join(("val" + "[3-9]", "seal" + "ed")), re.I)  # put together, so that this file does not match itself


def folder():
    WORK.mkdir(parents=True, exist_ok=True)
    return tempfile.TemporaryDirectory(dir=WORK)


def tree(path):
    """{file: hash of what is in it, and its time}"""
    return {str(f.relative_to(path)): (dc.sha256(f), f.stat().st_mtime_ns) for f in sorted(path.rglob("*")) if f.is_file() and not f.is_symlink()}


class Catalog(unittest.TestCase):
    def test_84_workloads_of_three_splits(self):
        c = dc.catalog()
        self.assertEqual({s: sum(w.split == s for w in c.values()) for s in dc.SPLITS}, {"train": 25, "val": 28, "val2": 31})
        self.assertEqual(len(c), 84)
        self.assertEqual({w.split for w in c.values()}, {"train", "val", "val2"})
        self.assertTrue(all(w.result.isdigit() for w in c.values()))

    def test_the_catalog_is_what_the_two_manifests_say(self):
        said = {}
        for f in ("manifest.json", "val2_manifest.json"):
            said.update(json.loads((TOOLS / "pare_bench" / f).read_text(encoding="utf-8"))["workloads"])
        self.assertEqual({n: (w["split"], w["crate"], w["result"]) for n, w in said.items()}, {w.name: (w.split, w.crate, w.result) for w in dc.catalog().values()})

    def test_another_number_of_workloads_is_refused(self):
        corpus = dc._bench()[0]
        dc.catalog.cache_clear()
        try:
            with mock.patch.dict(corpus.WORKLOADS, {"more": {"split": "train", "crate": "hex", "result": "1"}}), self.assertRaises(SystemExit):
                dc.catalog()
            with mock.patch.dict(corpus.CRATES, {"more": {"split": "elsewhere"}}), self.assertRaises(SystemExit):
                dc.catalog()
        finally:
            dc.catalog.cache_clear()
        self.assertEqual(len(dc.catalog()), 84)

    def test_no_blind_split_is_named(self):
        for f in OURS:
            self.assertIsNone(BLIND.search(f.read_text(encoding="utf-8")), f)

    def test_no_file_of_a_blind_split_is_opened(self):
        """A process that loads the catalog, all programs and all keys, with a hook on every file and folder it opens."""
        code = f"""
import sys
seen = []
sys.addaudithook(lambda e, a: seen.append(str(a[0])) if e in ("open", "os.listdir", "os.scandir") and a else None)
sys.path.insert(0, {str(TOOLS)!r})
from evis_bench import dev84, dev84_cache as dc
for s in dc.SPLITS:
    dc.program(s), dc.sources_key(s), dc.plain_key(s, "wall64")
dev84.choose(list(dc.SPLITS), profile="smoke15")
print("\\n".join(seen))
"""
        out = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, check=True).stdout.splitlines()
        self.assertTrue(any(x.endswith("val2_manifest.json") for x in out))
        self.assertEqual([x for x in out if BLIND.search(x)], [])
        self.assertEqual([x for x in out if Path(x) == ROOT.parent], [], "the folder of all checkouts is not to be listed")

    def test_smoke15(self):
        w = dev84.choose(list(dc.SPLITS), profile="smoke15")
        self.assertEqual(len(w), 15)
        self.assertEqual({x.split for x in w}, set(dc.SPLITS))
        self.assertEqual(set(dev84.SMOKE15), {"checksums", "codecs", "pixels", "parsers", "hashes", "float and DSP", "controls"})

    def test_names_may_be_short_but_not_unclear(self):
        self.assertEqual([w.name for w in dev84.choose(["train"], ["base32", "adler"])], ["adler2", "base32"])
        self.assertEqual([w.name for w in dev84.choose(list(dc.SPLITS), ["hex"])], ["hex"])
        for bad in ("qoi", "nosuch"):
            with self.assertRaises(SystemExit):
                dev84.choose(["train"], [bad])
        with self.assertRaises(SystemExit):
            dev84.choose(["elsewhere"])
        with self.assertRaises(SystemExit):
            dev84.choose(["val"], ["base32"])  # is in Train

    def test_closure(self):
        needs = {"base32": [], "semver": [], "postcard": ["cobs", "serde_core"], "cobs": [], "serde_core": [], "serde": ["serde_core"]}
        self.assertEqual(dc.closure("train", ["base32"], needs), {"workloads", "base32"})
        self.assertEqual(dc.closure("train", ["base32", "postcard"], needs), {"workloads", "base32", "postcard", "cobs", "serde_core", "serde"})

    def test_dependencies_are_those_that_are_on(self):
        with dc.Cache() as c:
            needs = c.dependencies("train")
            self.assertIn("base32", needs["workloads"])
            self.assertEqual(needs["semver"], [], "serde is optional there, and off")
            for s in dc.SPLITS:
                names, needs = [w.name for w in dc.workloads(s)], c.dependencies(s)
                self.assertLessEqual(set(needs["workloads"]) - {"serde"}, dc.closure(s, names, needs))

    def test_the_clock_of_every_program_repeats(self):
        for s in dc.SPLITS:
            self.assertIn("rest[rest.len() / 2]", dc.program(s)["src/main.rs"])
            self.assertIn('"REPS"', dc.program(s)["src/main.rs"])

    def test_workloads_that_keep_something_do_not_repeat(self):
        """Who gets a `&mut` may find there what the run before left. These six write over it. A new one has to be looked at."""
        overwrite, keep = {"base32", "hex", "postcard", "bzip2_compress", "bzip2_decompress", "ruzstd"}, set()
        for s in ("train", "val"):
            text = dc.program(s)["src/main.rs"]
            calls = re.findall(r"timed!\(work_(\w+)\((.*)", text)
            self.assertGreater(len(calls), 20)
            keep |= {name for name, rest in calls if "&mut" in rest.split(";")[0]}
        self.assertEqual(keep - overwrite, dev84.ONE_RUN)


class Keys(unittest.TestCase):
    def plugin(self, d, text="code", extract="E1", lower="L1", name="libevis.so"):
        so = Path(d) / name
        so.write_text(text)
        for kind, value in (("extract_key", extract), ("lower_key", lower)):
            f = Path(f"{so}.{kind}")
            f.unlink(missing_ok=True)
            if value:
                f.write_text(value + "\n")
        return so

    def keys(self, so):
        return dc.extract_key("train", "count", so), dc.lower_key("train", "count", so), dc.arm_key("train", "count", dc.Arm((str(so),)))

    def test_contracts_do_not_depend_on_the_lowering_part(self):
        with folder() as d:
            contracts, lowered, arm = self.keys(self.plugin(d))
            after = self.keys(self.plugin(d, text="other code", lower="L2"))
            self.assertEqual(after[0], contracts)
            self.assertNotEqual(after[1], lowered)
            self.assertNotEqual(after[2], arm)
            after = self.keys(self.plugin(d, text="third code", extract="E2"))
            self.assertNotEqual(after[0], contracts)
            self.assertNotEqual(after[2], arm)

    def test_without_the_files_the_bytes_of_the_plugin_count(self):
        with folder() as d:
            before = self.keys(self.plugin(d, extract=None, lower=None, name="libpare_contract.so"))
            self.assertEqual(self.keys(self.plugin(d, extract=None, lower=None, name="libpare_contract.so")), before)
            after = self.keys(self.plugin(d, text="x", extract=None, lower=None, name="libpare_contract.so"))
            self.assertTrue(all(a != b for a, b in zip(before, after)))

    def test_another_rustc_changes_everything_that_is_compiled(self):
        with folder() as d:
            so = self.plugin(d)
            before, plain, sources = self.keys(so), dc.plain_key("val", "wall64"), dc.sources_key("val")
            with mock.patch.object(dc, "rustc_version", lambda: "rustc 9.9.9"):
                self.assertTrue(all(a != b for a, b in zip(before, self.keys(so))))
                self.assertNotEqual(dc.plain_key("val", "wall64"), plain)
                self.assertEqual(dc.sources_key("val"), sources)
            self.assertEqual(dc.plain_key("val", "wall64"), plain)

    def test_plain_depends_on_everything_it_is_made_from(self):
        plain = {(s, f): dc.plain_key(s, f) for s in dc.SPLITS for f in dc.FLAVOURS}
        self.assertEqual(len(set(plain.values())), 9)
        for name, value in (("processor", lambda: "another"), ("linker_version", lambda: "another"), ("WRAP", "another"), ("LINK", "another"), ("SCHEMA", 0), ("sources_key", lambda s: "another")):
            with mock.patch.object(dc, name, value):
                self.assertNotEqual(dc.plain_key("train", "count"), plain["train", "count"], name)

    def test_an_arm_depends_on_the_plan_and_not_on_its_name(self):
        with folder() as d:
            so, a, b = self.plugin(d), Path(d) / "a.json", Path(d) / "b.json"
            a.write_text("{}"), b.write_text("{}")
            key = lambda p, **k: dc.arm_key("train", "count", dc.Arm((str(so),), (str(p),), **k))  # noqa: E731
            self.assertEqual(key(a), key(b))
            self.assertNotEqual(key(a), key(a, only=frozenset(["hex"])))
            self.assertNotEqual(key(a), key(a, flags=("-Copt-level=2",)))
            self.assertNotEqual(key(a), key(a, env=(("X", "1"),)))
            self.assertNotEqual(key(a, env=(("X", str(b)),)), (b.write_text("[]"), key(a, env=(("X", str(b)),)))[1], "a file named in the environment counts with what is in it")
            self.assertNotEqual(key(a), key(b))
            (Path(d) / "train-count.json").write_text("{}")
            self.assertEqual(key(a), key(Path(d) / "{split}-{flavour}.json"))


def make_one(root, name, seconds, counter):
    """In a process or a thread of its own."""
    with dc.Cache(root) as c:
        def make(part):
            with counter.get_lock():
                counter.value += 1
            time.sleep(seconds)
            (part / "x").write_text("done")
        return (c.entry(name, make) / "x").read_text()


def die_while_making(root, name):
    with dc.Cache(root) as c:
        c.entry(name, lambda part: ((part / "x").write_text("half"), os._exit(9)))


class Entries(unittest.TestCase):
    def test_four_threads_make_it_once(self):
        with folder() as d:
            n, got = multiprocessing.Value("i", 0), []
            all_ = [threading.Thread(target=lambda: got.append(make_one(d, "a/b", 0.3, n))) for _ in range(4)]
            [t.start() for t in all_], [t.join(30) for t in all_]
            self.assertEqual((got, n.value), (["done"] * 4, 1))

    def test_four_processes_make_it_once_and_do_not_wait_for_each_other_afterwards(self):
        fork = multiprocessing.get_context("fork")
        with folder() as d:
            n, start = fork.Value("i", 0), time.monotonic()
            all_ = [fork.Process(target=make_one, args=(d, "a/b", 0.5, n)) for _ in range(4)]
            [p.start() for p in all_], [p.join(30) for p in all_]
            self.assertEqual([p.exitcode for p in all_], [0] * 4)
            self.assertEqual(n.value, 1)
            self.assertLess(time.monotonic() - start, 4)

    def test_one_thread_with_the_same_cache_object(self):
        with folder() as d, dc.Cache(d) as c:
            made, got = [], []
            all_ = [threading.Thread(target=lambda: got.append(c.entry("a", lambda p: (made.append(1), time.sleep(0.2), None)[2]))) for _ in range(4)]
            [t.start() for t in all_], [t.join(30) for t in all_]
            self.assertEqual((len(made), len(got)), (1, 4))

    def test_a_maker_that_dies_leaves_nothing_behind(self):
        fork = multiprocessing.get_context("fork")
        with folder() as d:
            p = fork.Process(target=die_while_making, args=(d, "a/b"))
            p.start(), p.join(30)
            self.assertEqual(p.exitcode, 9)
            self.assertFalse((Path(d) / "a/b").exists())
            self.assertEqual(make_one(d, "a/b", 0, fork.Value("i", 0)), "done")
            self.assertEqual([x.name for x in (Path(d) / "a").iterdir()], ["b"])

    def test_a_maker_that_fails_says_so_and_the_next_one_tries_again(self):
        with folder() as d, dc.Cache(d) as c:
            with self.assertRaises(ZeroDivisionError):
                c.entry("a", lambda p: 1 / 0)
            self.assertEqual(list((Path(d)).glob("a*")), [])
            self.assertTrue(c.entry("a", lambda p: None).exists())

    def test_a_damaged_entry_is_made_again(self):
        with folder() as d:
            make = lambda p: ((p / "x").write_text("good"), {})[1]  # noqa: E731
            good = lambda f: (f / "x").read_text() == "good"  # noqa: E731
            with dc.Cache(d) as c:
                (c.entry("a", make, good) / "x").write_text("bad")
            with dc.Cache(d) as c:
                self.assertEqual((c.entry("a", make, good) / "x").read_text(), "good")
                self.assertEqual(c.log[-1][1], "made")

    def test_places(self):
        with folder() as d:
            with mock.patch.dict(os.environ, {"EVIS_DEV_CACHE": f"{d}/here"}):
                os.environ.pop("EVIS_NO_DEV_CACHE", None)
                self.assertEqual(dc.Cache().root, Path(d) / "here")
                with mock.patch.dict(os.environ, {"EVIS_NO_DEV_CACHE": "1"}):
                    c = dc.Cache()
                    self.assertNotEqual(c.root, Path(d) / "here")
                    self.assertTrue(c.root.exists())
                    c.close()
                    self.assertFalse(c.root.exists())

    def test_prune_keeps_the_newest_and_what_is_in_use(self):
        with folder() as d, dc.Cache(d) as user, dc.Cache(d) as c:
            for i in range(5):
                (user if i == 0 else c).entry(f"arms/train/count-{i}", lambda p: None)
                os.utime(Path(d) / f"arms/train/count-{i}/.ready", (i + 1, i + 1))
            c.close()
            with dc.Cache(d) as other:
                self.assertEqual(sorted(other.prune(arms=2)), ["arms/train/count-1", "arms/train/count-2"])
            self.assertEqual(sorted(x.name for x in (Path(d) / "arms/train").iterdir()), ["count-0", "count-3", "count-4"])


class Seeding(unittest.TestCase):
    """A package with a build script, a macro and two libraries, as small as it gets."""

    FILES = {
        "Cargo.toml": '[package]\nname = "workloads"\nversion = "0.1.0"\nedition = "2021"\n[dependencies]\nleft = { path = "left" }\nright = { path = "right" }\nmac = { path = "mac" }\n[profile.release]\ncodegen-units = 1\n[workspace]\n',
        "src/main.rs": "#[inline(never)]\nfn work_tiny(n: u64) -> u64 { left::f(n) + right::g(3) + mac::seven!() }\nfn main() { println!(\"tiny {}\", work_tiny(std::hint::black_box(1))); }\n",
        "left/Cargo.toml": '[package]\nname = "left"\nversion = "0.1.0"\nedition = "2021"\n',
        "left/build.rs": 'fn main() { std::fs::write(std::path::Path::new(&std::env::var("OUT_DIR").unwrap()).join("x.rs"), "pub const X: u64 = 5;").unwrap(); println!("cargo:rerun-if-changed=build.rs"); }\n',
        "left/src/lib.rs": 'include!(concat!(env!("OUT_DIR"), "/x.rs"));\n#[inline(never)]\npub fn f(a: u64) -> u64 { a * X }\n',
        "right/Cargo.toml": '[package]\nname = "right"\nversion = "0.1.0"\nedition = "2021"\n',
        "right/src/lib.rs": "#[inline(never)]\npub fn g(a: u64) -> u64 { a + 1 }\n",
        "mac/Cargo.toml": '[package]\nname = "mac"\nversion = "0.1.0"\nedition = "2021"\n[lib]\nproc-macro = true\n',
        "mac/src/lib.rs": 'extern crate proc_macro;\n#[proc_macro]\npub fn seven(_: proc_macro::TokenStream) -> proc_macro::TokenStream { "7".parse().unwrap() }\n',
    }

    @classmethod
    def setUpClass(cls):
        cls.d = folder()
        cls.root = Path(cls.d.name)
        cls.package = cls.root / "package"
        for name, text in cls.FILES.items():
            f = cls.package / name
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(text)
            os.utime(f, (1_000_000_000, 1_000_000_000))
        subprocess.run(["cargo", "generate-lockfile", "--offline"], cwd=cls.package, check=True, capture_output=True)
        cls.cache = dc.Cache(cls.root / "cache")
        cls.tools = cls.cache.tools()
        said, _ = cls.build(cls.root / "first")
        assert {"left", "right", "mac", "workloads"} == cls.compiled(said), said

    @classmethod
    def tearDownClass(cls):
        cls.cache.close()
        cls.d.cleanup()

    @classmethod
    def build(cls, target, more=(), only=None):
        return dc.cargo(cls.package, target, cls.tools, dc.FLAVOURS["wall64"], more, only)

    @staticmethod
    def compiled(said):
        return set(re.findall(r"^\s+Compiling (\S+)", said, re.M))

    def rustc_ran(self, target):
        """The crates for the target that rustc compiled in this folder: their files are newer than the seed."""
        def compiled(folder):
            return {n: max(f.stat().st_mtime_ns for f in unit.rglob("*") if f.is_file()) for n, unit, notes in dc.units(folder / dc.TRIPLE / "release") if not any(notes.glob("run-build-script*"))}
        first = max(compiled(self.root / "first").values())
        return {n for n, at in compiled(target).items() if at > first}

    def run_it(self, target):
        return subprocess.run([target / dc.TRIPLE / "release/workloads"], capture_output=True, text=True, check=True).stdout

    def test_only_the_named_packages_and_what_uses_them(self):
        before, target = tree(self.root / "first"), self.root / "one"
        seconds = dc.seed_cargo_target(self.root / "first", target, {"left"})
        self.assertLess(seconds, 5)
        said, _ = self.build(target, ["-Copt-level=1"], {"left"})
        self.assertEqual(self.rustc_ran(target), {"left", "workloads"}, said)
        self.assertEqual(self.run_it(target), "tiny 16\n")
        self.assertEqual(tree(self.root / "first"), before, "a build wrote through a hard link into its seed")

    def test_the_libraries_are_the_same_files_and_the_notes_are_not(self):
        target = self.root / "two"
        dc.seed_cargo_target(self.root / "first", target, set())
        pairs = [(f, self.root / "first" / f.relative_to(target)) for f in target.rglob("*") if f.is_file()]
        libraries = [(a, b) for a, b in pairs if a.suffix == ".rlib"]
        self.assertTrue(libraries)
        self.assertTrue(all(a.samefile(b) for a, b in libraries))
        notes = [(a, b) for a, b in pairs if ".fingerprint" in a.parts or a.suffix == ".d"]
        self.assertTrue(notes)
        self.assertFalse(any(a.samefile(b) for a, b in notes))
        said, _ = self.build(target)
        self.assertEqual(self.compiled(said), set(), "nothing was named, so nothing has to be compiled")

    def test_all_packages_but_not_the_macro(self):
        before, target = tree(self.root / "first"), self.root / "three"
        dc.seed_cargo_target(self.root / "first", target)
        said, _ = self.build(target, ["-Copt-level=1"])
        self.assertEqual(self.rustc_ran(target), {"left", "right", "workloads"}, said)
        self.assertNotIn("mac", self.compiled(said))
        self.assertEqual(self.run_it(target), "tiny 16\n")
        self.assertEqual(tree(self.root / "first"), before)

    def test_the_same_build_gives_the_same_program_wherever_it_is_made(self):
        target = self.root / "a-folder-with-a-longer-name"
        self.build(target)
        self.assertEqual(dc.sha256(target / dc.TRIPLE / "release/workloads"), dc.sha256(self.root / "first" / dc.TRIPLE / "release/workloads"))

    def test_a_package_that_is_not_there_is_an_error(self):
        with self.assertRaises(SystemExit):
            dc.seed_cargo_target(self.root / "first", self.root / "five", {"nosuch"})

    def test_a_folder_that_exists_is_not_touched(self):
        with self.assertRaises(FileExistsError):
            dc.seed_cargo_target(self.root / "first", self.root / "first")

    def test_link_again(self):
        """In another order, from the files that were kept, after the target folder is gone."""
        entry, target = self.root / "entry", self.root / "four"
        dc.cargo(self.package, target, self.tools, dc.FLAVOURS["wall64"], keep=entry / "relink")
        shutil.rmtree(target)
        self.assertIn("@KEEP@", (entry / "relink/args").read_text())
        for seed in (1, 2):
            program, seconds = self.cache.relink(entry, seed)
            self.assertLess(seconds, 5)
            self.assertEqual(subprocess.run([program], capture_output=True, text=True, check=True).stdout, "tiny 16\n")
        if dc.LLD.exists():
            self.assertIn("LLD", subprocess.run(["readelf", "-p", ".comment", program], capture_output=True, text=True).stdout)
        self.assertLess(self.cache.relink(entry, 1)[1], 0.05)


    def test_callgrind_counts_a_program_once(self):
        entry, target = self.root / "counted", self.root / "six"
        dc.cargo(self.package, target, self.tools, dc.FLAVOURS["count"], keep=entry / "relink")
        os.link(target / dc.TRIPLE / "release/workloads", entry / "workloads")
        (entry / ".ready").write_text(json.dumps({"sha256": dc.sha256(entry / "workloads")}))
        row, known = self.cache.counted("train", entry, "tiny")
        self.assertFalse(known)
        self.assertEqual((row["result"], row["ir"]), ("16", sum(row["functions"].values())))
        self.assertEqual(sum("work_tiny" in f for f in row["functions"]), 1)
        self.assertEqual(self.cache.counted("train", entry, "tiny"), (row, True))
        self.assertIn("tiny", self.cache.durations())
        with mock.patch.object(dc, "valgrind_version", lambda: "valgrind-9"):
            again, known = self.cache.counted("train", entry, "tiny")
        self.assertFalse(known, "another Valgrind has to count again")
        self.assertEqual(again["ir"], row["ir"])


class Numbers(unittest.TestCase):
    def test_by_function(self):
        text = "events: Ir\nfn=(1) work_x\n0 5\n+3 7\ncfn=(2) inner\ncalls=1 0\n0 100\nfn=(2)\n4 100\nfn=(1)\n* 1\nsummary: 113\n"
        self.assertEqual(dc.by_function(text), {"inner": 100, "work_x": 13})

    def test_when_the_clock_stops(self):
        self.assertFalse(dev84.stop([1.0, 1.0, 1.0], 4, 0.015))
        self.assertTrue(dev84.stop([1.0, 1.001, 0.999, 1.0], 4, 0.015))  # narrow
        self.assertTrue(dev84.stop([0.5, 0.52, 0.48, 0.55], 4, 0.015))  # not narrow, but clear
        self.assertFalse(dev84.stop([0.95, 1.05, 1.0, 1.1], 4, 0.015))
        self.assertFalse(dev84.stop([1.0] * 23, 24, 0.0))

    def simulated(self, factor, noise, seed=1, **more):
        rng, c = random.Random(seed), {**dev84.CLOCK["dev"], **more}
        run = lambda program, key: program[1] * rng.gauss(1, noise / 4)  # noqa: E731
        return dev84.compare({"old": lambda s: ("old", 1e6 * rng.gauss(1, noise)), "new": lambda s: ("new", 1e6 * factor * rng.gauss(1, noise))}, run, **c)

    def test_compare(self):
        r = self.simulated(0.5, 0.01)
        self.assertEqual(r["orders"], 4)
        self.assertTrue(r["clear"])
        self.assertAlmostEqual(r["ratio"], 0.5, delta=0.03)
        self.assertEqual(self.simulated(1.0, 0.1)["orders"], 6)
        self.assertEqual(self.simulated(1.0, 0.0001, **{k: dev84.CLOCK["final"][k] for k in ("least", "most", "target")})["orders"], 24)

    def test_no_difference_is_rarely_called_one(self):
        wrong = sum(self.simulated(1.0, 0.02, seed)["clear"] for seed in range(400))
        self.assertLess(wrong, 0.12 * 400)  # 5% on paper, and a little more because it looks more than once

    def results(self, **row):
        w = {"split": "train", "crate": "hex", "prev_ir": 2000, "new_ir": 1000, "same_result": True, "recorded_result": True, "time": {"prev_ns": 4e6, "new_ns": 2e6, "ratio": 0.5, "half_width": 0.01}, **row}
        return {"about": {"mode": "dev", "profile": None, "plugins": [], "flags": "", "env": []}, "machine": None, "phases": {"build": {"seconds": 1.0, "made": 2}}, "notes": [], "wrong": [],
                "means": {"all": {"workloads": 1, "instructions": 2.0, "time": 2.0, "changed": 1, "faster": 1, "slower": 0}}, "workloads": {"hex": w}}

    def test_table(self):
        text = dev84.markdown(self.results())
        self.assertIn("| hex | train | 2,000 -> 1,000 (x2.000) | 4.000 -> 2.000 (x2.000) | +-0.040 faster | same |", text)
        r = self.results()
        r["wrong"] = ["hex: computes 1 and not 2 (count)"]
        self.assertIn("| WRONG |", dev84.markdown(r))
        self.assertIn("same program", dev84.markdown(self.results(time={"same_program": True, "ratio": 1.0, "half_width": 0.0})))


class Wrong(unittest.TestCase):
    """What if the other build computes something else?"""

    def rows(self, new):
        w = dc.catalog()["hex"]
        row = lambda result: {"ir": 10, "result": result, "stdout_sha256": result, "functions": {}, "seconds": 1.0}  # noqa: E731
        cache = mock.Mock(log=[], durations=dict, counted=lambda split, entry, name: (row(entry), True))
        run = dev84.Run(cache, dev84.arguments(["--steps", "count"]), [w])
        run.entries["train", "count"] = {"old": w.result, "new": new or w.result}
        run.count()
        return run

    def test_a_wrong_result_is_reported(self):
        self.assertEqual(self.rows(None).wrong, [])
        run = self.rows("123")
        self.assertFalse(run.rows["hex"]["same_result"])
        self.assertEqual(len(run.wrong), 1)
        self.assertIn("computes 123", run.wrong[0])


class Scorecard(unittest.TestCase):
    """The whole way with real programs. An environment variable with a new value makes the change one that is not in the cache."""

    def go(self, out, *more):
        start = time.monotonic()
        r = subprocess.run([sys.executable, "-B", TOOLS / "evis_bench/dev84.py", "--only", "base32,adler", "--mode", "dev", "--steps", "build,count,time,report", "--workers", str(WORKERS), "--out", out, *more],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout[-3000:] + r.stderr[-3000:])
        return json.loads(Path(out).read_text()), time.monotonic() - start, r.stdout

    @unittest.skipIf(FAST, "builds eight programs, that is for the full tier")
    def test_cold_and_warm(self):
        corpus = dc._bench()[0]
        with folder() as d:
            change = ["--flags=-Cllvm-args=-unroll-threshold=30", "--env", f"EVIS_DEV84_TEST={uuid.uuid4().hex}"]  # less unrolling than LLVM does at -O3
            cold, first, _ = self.go(f"{d}/cold.json", *change)
            warm, second, said = self.go(f"{d}/warm.json", *change)
            self.assertEqual(set(cold["workloads"]), {"adler2", "base32"})
            for r in (cold, warm):
                self.assertEqual(r["wrong"], [])
                for n, w in r["workloads"].items():
                    self.assertTrue(w["same_result"] and w["recorded_result"], n)
                    self.assertEqual(w["result"], dc.catalog()[n].result)
                    self.assertGreaterEqual(w["time"].get("orders", 4), 4)
                    self.assertTrue(math.isfinite(w["time"]["ratio"]))
            self.assertGreaterEqual(cold["phases"]["build"]["made"], 2)  # two flavours
            self.assertEqual(warm["phases"]["build"]["made"], 0)
            self.assertEqual(warm["phases"]["callgrind"]["counted"], 0)
            self.assertLess(warm["phases"]["build"]["seconds"], cold["phases"]["build"]["seconds"] / 3)
            self.assertEqual({n: (w["prev_ir"], w["new_ir"]) for n, w in cold["workloads"].items()}, {n: (w["prev_ir"], w["new_ir"]) for n, w in warm["workloads"].items()})
            if "relink" in cold["phases"]:
                self.assertLess(cold["phases"]["relink"]["per_order"], 1.0)
            self.assertIn("| base32 | train |", said)
            print(f"\n  cold {first:.1f} s: {json.dumps(cold['phases'])}\n  warm {second:.1f} s: {json.dumps(warm['phases'])}", file=sys.stderr)
        for w in ("adler2", "base32"):
            repo = corpus.ROOT / corpus.CRATES[dc.catalog()[w].crate]["dir"]
            self.assertEqual(subprocess.run(["git", "--no-optional-locks", "-C", repo, "status", "--porcelain"], capture_output=True, text=True, check=True).stdout, "")

    def test_bad_arguments(self):
        for bad in (["--steps", "nosuch"], ["--workers", "0"], ["--env", "X"], ["--plugin", "/nosuch.so"]):
            with self.assertRaises(SystemExit), open(os.devnull, "w") as null, mock.patch.object(sys, "stderr", null):
                dev84.arguments(bad)
        for steps, order, both in (("count", ["build", "count"], False), ("report,time,build", ["build", "time", "report"], True), ("plan,survey,count", ["survey", "plan", "build", "count"], False), ("survey", ["survey"], True)):
            a = dev84.arguments(["--steps", steps])
            self.assertEqual((a.steps, a.build_all), (order, both))
        with mock.patch.dict(os.environ, {"EVIS_WORKERS": "3"}):
            self.assertEqual(dev84.arguments([]).workers, 3)


class Runner(unittest.TestCase):
    """evis_test.py, with small suites made for it."""

    GOOD = "import os, unittest\nclass A(unittest.TestCase):\n    def test_a(self):\n        self.assertEqual((os.environ['EVIS_TEST_TIER'], os.environ['EVIS_WORKERS']), {expected!r})\nif __name__ == '__main__':\n    unittest.main()\n"

    def go(self, d, files, *argv, **env):
        d = Path(d)
        for old in d.glob("test_*.py"):
            old.unlink()
        for name, text in files.items():
            (d / name).write_text(text)
        code = f"import sys; from pathlib import Path; sys.path.insert(0, {str(TOOLS)!r}); import evis_test as e; e.TOOLS = Path({str(d)!r}); e.ROOT = e.TOOLS; e.suites.__defaults__ = ((), e.TOOLS); sys.exit(e.main(sys.argv[1:]))"
        r = subprocess.run([sys.executable, "-B", "-c", code, *argv], capture_output=True, text=True, env={**os.environ, "EVIS_TEST_HISTORY": str(d / "history.json"), **env})
        found = list(d.glob("target/evis-test/*/results.json"))
        return r, {x["suite"]: x for x in json.loads(max(found, key=lambda f: f.stat().st_mtime_ns).read_text())["suites"]} if found else {}

    def test_tier_workers_and_history(self):
        with folder() as d:
            files = {"test_evis_a.py": self.GOOD.format(expected=("fast", "2")), "test_pare_b.py": self.GOOD.format(expected=("fast", "2")), "test_other.py": "raise SystemExit(1)"}
            r, rows = self.go(d, files, "--fast", "--workers", "2")
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertEqual({s: (x["status"], x["tests"]) for s, x in rows.items()}, {"test_evis_a": ("ok", 1), "test_pare_b": ("ok", 1)})
            self.assertIn("2 of 2 suites passed", r.stdout)
            r, rows = self.go(d, files, "--fast", "--workers", "4", "--jobs", "2")
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertIsNotNone(rows["test_evis_a"]["before"])

    def test_what_is_not_a_success(self):
        with folder() as d:
            files = {"test_evis_bad.py": "import unittest\nclass A(unittest.TestCase):\n    def test_a(self):\n        self.fail('no')\nunittest.main()\n",
                     "test_evis_crash.py": "import os, signal\nos.kill(os.getpid(), signal.SIGSEGV)\n",
                     "test_evis_none.py": "import unittest\nprint('Ran 0 tests in 0.0s')\n",
                     "test_evis_slow.py": "import subprocess, time\nsubprocess.Popen(['sleep', '77.125'])\ntime.sleep(60)\n"}
            r, rows = self.go(d, files, "--full", "--timeout", "2")
            self.assertEqual(r.returncode, 1)
            self.assertEqual({s: x["status"] for s, x in rows.items()}, {"test_evis_bad": "FAILED (1)", "test_evis_crash": "FAILED (-11)", "test_evis_none": "NO TESTS", "test_evis_slow": "STOPPED after 2 s"})
            self.assertEqual(json.loads((Path(d) / "history.json").read_text()), {"full": {}})
            time.sleep(0.2)
            self.assertNotIn("sleep 77.125", subprocess.run(["ps", "-eo", "args"], capture_output=True, text=True).stdout, "what a stopped suite started has to go too")

    def test_slower_than_last_time(self):
        with folder() as d, mock.patch.dict(os.environ, {"EVIS_TEST_HISTORY": f"{d}/h.json"}):
            row = lambda s: [{"suite": "a", "seconds": s, "status": "ok", "tests": 1, "skipped": 0, "note": ""}]  # noqa: E731
            self.assertFalse(evis_test.compare(row(10.0), "fast")[0]["slower"])
            self.assertFalse(evis_test.compare(row(11.0), "full")[0]["slower"])
            again = evis_test.compare(row(20.0), "fast")
            self.assertTrue(again[0]["slower"])
            self.assertIn("10.0 -> (x2.00)", evis_test.leaderboard(again, "fast", 20.0))
            self.assertIn("SLOWER", evis_test.leaderboard(again, "fast", 20.0))
            self.assertIsNone(evis_test.compare([{**row(1.0)[0], "note": "only A"}], "fast")[0]["before"], "a part of a suite is not faster than all of it")

    def test_fresh_has_an_empty_proof_cache(self):
        text = "import os, pathlib\np = pathlib.Path(os.environ['EVIS_PROOF_CACHE'])\nassert os.environ.get('EVIS_FRESH') == '1' and p.is_dir() and not list(p.iterdir()), p\n"
        with folder() as d:
            self.assertEqual(self.go(d, {"test_evis_a.py": text}, "--fresh")[0].returncode, 0)
            text = "import os\nassert os.environ['EVIS_PROOF_CACHE'] == '/some/where' and 'EVIS_FRESH' not in os.environ\n"
            self.assertEqual(self.go(d, {"test_evis_a.py": text}, EVIS_PROOF_CACHE="/some/where")[0].returncode, 0)

    def test_every_real_suite_is_found(self):
        found = evis_test.suites()
        self.assertIn("test_evis_dev84", found)
        self.assertEqual(set(found), {f.stem for p in ("test_evis_*.py", "test_pare_*.py") for f in TOOLS.glob(p)})
        with self.assertRaises(SystemExit):
            evis_test.suites(["nosuch"])
        with self.assertRaises(SystemExit):
            evis_test.suites(["test_pare"])

    def test_the_classes_of_the_fast_tier_exist(self):
        found = evis_test.suites()
        for suite, names in evis_test.FAST.items():
            if suite in found and not evis_test.reads_tier(found[suite]):
                self.assertLessEqual(set(names or ()), set(evis_test.classes(found[suite])), suite)

    def test_a_suite_of_the_full_tier_is_named_and_left_out(self):
        with folder() as d, mock.patch.dict(evis_test.FAST, {"test_evis_long": None, "test_evis_part": ("A",)}):
            plain, own = Path(d) / "a.py", Path(d) / "b.py"
            plain.write_text("import unittest\nclass A(unittest.TestCase):\n    def test_a(self): pass\n")
            own.write_text("import os\nos.environ['EVIS_TEST_TIER']\n")
            self.assertEqual(evis_test.selection("test_evis_long", plain, "fast"), (None, "full tier only"))
            self.assertEqual(evis_test.selection("test_evis_long", plain, "full"), ((), ""))
            self.assertEqual(evis_test.selection("test_evis_long", own, "fast"), ((), "own tier"), "a suite that knows the tiers decides for itself")
            self.assertEqual(evis_test.selection("test_evis_part", plain, "fast"), (("A",), "only A"))
            self.assertEqual(evis_test.selection("test_evis_new", plain, "fast"), ((), ""), "a new suite runs until somebody says otherwise")
        listed = subprocess.run([sys.executable, "-B", TOOLS / "evis_test.py", "--fast", "--list"], capture_output=True, text=True).stdout
        self.assertEqual(len(listed.splitlines()), len(evis_test.suites()))

    def test_by_class(self):
        text = "import unittest\nclass Part:\n    def test_p(self): pass\nclass Odd(Exception): pass\nclass A(unittest.TestCase):\n    def test_a(self): pass\nclass B(Part, unittest.TestCase): pass\nunittest.main()\n"
        with folder() as d:
            r, rows = self.go(d, {"test_evis_a.py": text}, "--by-class")
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertEqual({s: x["tests"] for s, x in rows.items()}, {"test_evis_a.A": 1, "test_evis_a.B": 1})


class Shards(Runner):
    """A suite that takes long runs as one process for each class. Nothing may get lost on the way."""

    # Every test writes down its name and when it ran. `Later` gets its tests while the file is loaded, as `Model` of test_pare_opt_x86_ext_isa.py does.
    LONG = """import os, time, unittest
def note(t, start):
    with open(os.environ["I_RAN"], "a") as f:
        f.write(f"{t.id().split('.', 1)[1]} {os.getpid()} {start} {time.time()}\\n")
class Case(unittest.TestCase):
    def setUp(self):
        self.addCleanup(note, self, time.time())
        time.sleep(float(os.environ.get("NAP", 0)))
class Mixin:
    def test_mixed(self): pass
class Mixed(Mixin, Case): pass
class First(Case):
    def test_a(self): pass
    def test_b(self): pass
class Later(Case): pass
for i in range(3):
    setattr(Later, f"test_{i}", lambda self: None)
@unittest.skip("not here")
class Skipped(Case):
    def test_s(self): pass
class NotHere(Case):
    @classmethod
    def setUpClass(cls): raise unittest.SkipTest("nor here")
    def test_n(self): pass
class Empty(Case): pass
class Odd(Exception):
    def test_odd(self): raise SystemExit("this is no test")
"""
    MAIN = "if __name__ == '__main__':\n    unittest.main()\n"
    SMALL = "import unittest\nclass A(unittest.TestCase):\n    def test_a(self): pass\n" + MAIN

    def shard(self, d, files, *argv, seconds=100.0, nap="0"):
        """(what evis_test.py said, its rows, [(test, process, from, to)])"""
        (Path(d) / "history.json").write_text(json.dumps({"fast": {"test_evis_long": seconds}}))
        (Path(d) / "ran").unlink(missing_ok=True)
        r, rows = self.go(d, files, "--fast", "--workers", "3", *argv, I_RAN=f"{d}/ran", NAP=nap)
        ran = [x.split() for x in (Path(d) / "ran").read_text().splitlines()] if (Path(d) / "ran").exists() else []
        return r, rows, [(n, p, float(a), float(b)) for n, p, a, b in ran]

    def test_the_same_tests_run(self):
        with folder() as d:
            files = {"test_evis_long.py": self.LONG + self.MAIN, "test_evis_small.py": self.SMALL}
            r, rows, whole = self.shard(d, files, "--jobs", "3", "--no-shard", nap="0.4")
            self.assertEqual((r.returncode, set(rows)), (0, {"test_evis_long", "test_evis_small"}), r.stdout + r.stderr)
            r, parts, apart = self.shard(d, files, "--jobs", "3", nap="0.4")
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertEqual(sorted(n for n, *_ in whole), sorted(["Mixed.test_mixed", "First.test_a", "First.test_b", "Later.test_0", "Later.test_1", "Later.test_2"]))
            self.assertEqual(sorted(n for n, *_ in apart), sorted(n for n, *_ in whole))
            self.assertEqual(set(parts), {"test_evis_small", *(f"test_evis_long.{c}" for c in ("Mixed", "First", "Later", "Skipped", "NotHere"))})
            mine = {s: x for s, x in parts.items() if "." in s}
            self.assertEqual(sum(x["tests"] for x in mine.values()), rows["test_evis_long"]["tests"])
            self.assertEqual({x["status"] for x in mine.values()}, {"ok"}, "a class that is skipped is no failure, as it is none in one piece")
            # and that it is good for something
            self.assertEqual((len({p for _, p, *_ in whole}), len({p for _, p, *_ in apart})), (1, 3))
            self.assertGreater(max(sum(a <= t < b for _, _, a, b in apart) for _, _, t, _ in apart), 1, "classes ran side by side")
            self.assertLess(max(b for *_, b in apart) - min(a for _, _, a, _ in apart), max(b for *_, b in whole) - min(a for _, _, a, _ in whole))
            self.assertIn("test_evis_long in 5 shards: 7 tests", r.stdout)
            self.assertIn("2 of 2 suites passed", r.stdout)
            kept = json.loads((Path(d) / "history.json").read_text())["fast"]
            self.assertEqual((set(kept), kept["test_evis_long"]), ({"test_evis_long", *parts}, 100.0), "each shard has its own time, and the time of the whole is not touched")

    def test_when_a_suite_stays_whole(self):
        long = {"test_evis_long.py": self.LONG + self.MAIN}
        with folder() as d:
            for what, files, argv, seconds in (("one job", long, ("--jobs", "1"), 100.0), ("a quick one", long, ("--jobs", "3"), 60.0), ("asked for", long, ("--jobs", "auto", "--no-shard"), 100.0),
                                               ("one class", {"test_evis_long.py": self.SMALL}, ("--jobs", "3"), 100.0),
                                               ("its own way to load", {"test_evis_long.py": self.LONG + "def load_tests(loader, tests, pattern): return tests\n" + self.MAIN}, ("--jobs", "3"), 100.0),
                                               ("one folder for all", {"test_evis_long.py": "from pathlib import Path\nROOT = Path()\nWORK = ROOT / 'target/one'\n" + self.LONG + self.MAIN}, ("--jobs", "3"), 100.0),
                                               ("no guard around main", {"test_evis_long.py": self.LONG + "unittest.main()\n"}, ("--jobs", "3"), 100.0)):
                with self.subTest(what):
                    r, rows, _ = self.shard(d, files, *argv, seconds=seconds)
                    self.assertEqual((r.returncode, set(rows)), (0, {"test_evis_long"}), r.stdout + r.stderr)
                    self.assertEqual("stays in one piece" in r.stdout, what not in ("one job", "a quick one", "asked for"), r.stdout)

    def test_auto_counts_the_shards(self):
        with folder() as d:
            _, rows, _ = self.shard(d, {"test_evis_long.py": self.LONG + self.MAIN}, "--jobs", "auto")
            self.assertEqual(len(rows), 5, "one suite is reason enough for more than one job")

    def test_a_shard_that_fails(self):
        with folder() as d:
            r, rows, _ = self.shard(d, {"test_evis_long.py": self.LONG.replace("def test_b(self): pass", "def test_b(self): self.fail('no')") + self.MAIN}, "--jobs", "3")
            self.assertEqual((r.returncode, {s for s, x in rows.items() if x["status"] != "ok"}), (1, {"test_evis_long.First"}))
            self.assertIn("0 of 1 suites passed", r.stdout)

    def test_lost_tests_are_a_failure(self):
        """The file loads five tests for `First`, and its main runs fewer."""
        with folder() as d:
            text = self.LONG + "if __name__ == '__main__':\n    del First.test_b\n    unittest.main()\n"
            r, rows, _ = self.shard(d, {"test_evis_long.py": text}, "--jobs", "3")
            self.assertEqual((r.returncode, rows["test_evis_long.First"]["status"]), (1, "LOST TESTS (1 of 2)"), r.stdout)

    def test_all_shards_skipped(self):
        rows = [{"suite": f"s.{c}", "seconds": 1.0, "status": "NO TESTS", "tests": 0, "skipped": 1} for c in "AB"]
        rows = [evis_test.count_shard(r, ("s", c, 2, {})) for r, c in zip(rows, "AB")]
        self.assertEqual({r["status"] for r in rows}, {"ok"})
        evis_test.put_together(rows)
        self.assertEqual({r["status"] for r in rows}, {"NO TESTS"}, "in one piece that would not have passed either")

    def test_what_shards_share_is_made_first(self):
        """If that fails, the suite stays whole. Each shard gets the folder that FOLDERS says."""
        with folder() as d:
            path = Path(d) / "test_evis_long.py"
            path.write_text(self.LONG + self.MAIN)
            c, before = ("test_evis_long", path, (), "own tier"), {"test_evis_long own tier": 99.0}
            for first, whole in (("open('made', 'a').write('x')", False), ("raise SystemExit(1)", True)):
                with mock.patch.dict(evis_test.FOLDERS, {"test_evis_long": ({"PLACE": "target/x-{}"}, first)}), mock.patch.object(evis_test, "ROOT", Path(d)):
                    out, shards, why = evis_test.apart([c], before, {**os.environ, "I_RAN": f"{d}/ran"}, 2)
                self.assertEqual((out == [c], bool(why), not shards), (whole,) * 3)
                if not whole:
                    self.assertEqual({n: s[3] for n, s in shards.items()}, {f"test_evis_long.{k}": {"PLACE": f"target/x-{k}"} for k in ("Mixed", "First", "Later", "Skipped", "NotHere")})
                    self.assertEqual({x[2:] for x in out}, {((k,), "own tier") for k in ("Mixed", "First", "Later", "Skipped", "NotHere")})
            self.assertEqual((Path(d) / "made").read_text(), "x", "once")


for _name in [n for n in dir(Runner) if n.startswith("test_")]:
    setattr(Shards, _name, None)  # it only takes `go` from there


if __name__ == "__main__":
    unittest.main(verbosity=2)

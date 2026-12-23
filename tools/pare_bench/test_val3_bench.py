#!/usr/bin/env python3
"""Self-test of the second blind benchmark. Needs a finished `val3_bench.py` run in target/pare-bench-val3/.

    python3 -B tools/pare_bench/test_val3_bench.py              everything, about a minute
    python3 -B tools/pare_bench/test_val3_bench.py Manifest     one class
"""
import collections
import copy
import json
import re
import subprocess
import sys
import tempfile
import unittest
import unittest.mock
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import val3_bench as val3  # noqa: E402

bench, corpus = val3.bench, val3.corpus
NAMES = list(val3.WORKLOADS)
BASELINE = val3.HERE / "val3_baseline.json"
WORKERS = 2  # not more on this processor
# Popular crates that could be in a sealed set. This list came with the task. It was not read from a sealed set, and nothing here looks at one.
AVOID = set("""regex memchr aho-corasick flate2 miniz_oxide zstd brotli snap sha2 md5 blake2 aes chacha20 ring rustls serde bincode png gif webp image nom pest winnow syn
chrono time rand rayon hashbrown indexmap bytes prost arrow polars encoding_rs unicode-segmentation fontdue lz4""".split())


def setUpModule():
    val3.isolate()
    val3.prepare()


def parallel(fn, jobs=NAMES):
    with ThreadPoolExecutor(WORKERS) as pool:
        return dict(zip(jobs, pool.map(fn, jobs)))


def profile(cache=[]):  # noqa: B006
    if not cache:
        cache.append(json.loads((val3.OUT / "val3/profile.json").read_text()))
    return cache[0]


class Manifest(unittest.TestCase):
    def test_pinned_clean_new_and_without_x86_code(self):
        """Commits, versions, licences, checkouts, flags, x86 code in what is linked, and no overlap with Train, Val-1 or Val-2 in repository, package or dependency."""
        self.assertEqual(val3.problems(), [])

    def test_every_paradigm(self):
        self.assertTrue(16 <= len(val3.CRATES) <= 20)
        some = collections.Counter(e["paradigm"] for e in val3.CRATES.values())
        for p, (least, most) in {"hash": (2, 3), "float": (3, 3), "compression": (3, 3), "parser": (3, 4), "text": (3, 3), "binary": (2, 3)}.items():
            self.assertTrue(least <= some[p] <= most, p)
        self.assertEqual({w["crate"] for w in val3.WORKLOADS.values()}, set(val3.CRATES), "a crate without a workload")

    def test_names_against_both_other_manifests(self):
        """The same question as in problems(), asked of the files themselves."""
        repo = lambda e: e["repo"].lower().removesuffix("/").removesuffix(".git")  # noqa: E731
        packages = lambda crates: {val3.norm(p["name"]) for e in crates.values() for p in e.get("packages", ())} | set(map(val3.norm, crates))  # noqa: E731
        splits = set()
        for file in ("manifest.json", "val2_manifest.json"):
            old = json.loads((val3.HERE / file).read_text(encoding="utf-8"))
            with self.subTest(file):
                self.assertEqual({repo(e) for e in old["crates"].values()} & {repo(e) for e in val3.CRATES.values()}, set())
                self.assertEqual(packages(old["crates"]) & (packages(val3.CRATES) | set(val3.locked())), set())
                self.assertEqual(set(old["workloads"]) & set(NAMES), set())
                self.assertEqual({w["result"] for w in old["workloads"].values()} & {w["result"] for w in val3.WORKLOADS.values()}, set())
            splits |= {e["split"] for e in old["crates"].values()}
        self.assertEqual(splits, {"train", "val", "val2"})
        self.assertEqual(packages(val3.CRATES) & set(map(val3.norm, AVOID)), set())

    def test_a_bad_entry_is_noticed(self):
        """problems() has to find what it is there to find: six crates with one mistake each, two of them against Val-2 and its lock file, and nothing about the others."""
        kept, lock, c = copy.deepcopy(val3.CRATES), val3.VAL2_LOCK, val3.CRATES
        theirs = next(iter(val3.VAL2.values()))["repo"]
        try:
            c["adpcm"]["commit"] = "0" * 40
            c["yasna"]["hand_x86"] = True
            c["arcode"]["repo"] = "https://github.com/dtolnay/itoa"
            c["tl"]["repo"] = theirs
            c["bendy"]["version"] = "9.9.9"
            c["bs58"]["split"] = "val"
            val3.VAL2_LOCK = {**lock, "jotdown": {}}
            corpus.CRATES.update(c)
            found = val3.problems()
        finally:
            val3.VAL2_LOCK = lock
            val3.CRATES.clear()
            val3.CRATES.update(kept)
            corpus.CRATES.clear()
            corpus.CRATES.update({**val3.EARLIER, **kept})
        for message in ("adpcm: not at the pinned commit", "yasna: hand_x86 is True", "arcode: https://github.com/dtolnay/itoa is in both splits", f"tl: {theirs.lower()} is in both splits",
                        "bendy: Cargo.toml says", "bs58: bad entry", "jotdown: jotdown is a dependency of Val-2 (lock file)"):
            self.assertTrue(any(message in x for x in found), message)
        self.assertEqual([x for x in found if not any(n in x for n in ("adpcm", "yasna", "arcode", "tl:", "bendy", "bs58", "jotdown"))], [])

    def test_dependencies_have_no_x86_code_either(self):
        """problems() asks this too. Here: that it really looked at something, and that the search finds x86 code where there is some."""
        found, missing = val3.linked_x86()
        self.assertEqual((found, missing), ([], []))
        self.assertGreater(sum("source" in p for p in val3.locked().values()), 10)
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "a.rs").write_text("use core::arch::x86_64::*;\n")
            self.assertEqual(corpus.hand_x86(Path(d)), ["a.rs"])


class Workloads(unittest.TestCase):
    def test_same_result_twice_and_as_recorded(self):
        """Three rounds in one process and one in another. A round with another digest stops the program."""
        def result(name, rounds):
            r = subprocess.run([bench.binary("val3"), name, val3.OUT / "val3/src", str(rounds)], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr[-400:])
            self.assertEqual(len(r.stderr.split()), rounds)
            return r.stdout.split()
        first, second = parallel(lambda n: result(n, 3)), parallel(lambda n: result(n, 1))
        for name in NAMES:
            with self.subTest(name):
                self.assertEqual(first[name], [name, val3.WORKLOADS[name]["result"]])
                self.assertEqual(first[name], second[name])
        self.assertEqual(len({r[1] for r in first.values()}), len(NAMES), "two workloads with the same result")

    def test_the_digest_sees_one_bit(self):
        """The digest itself: each of 320 flipped bits gives a number of its own, as bytes and as words."""
        body = val3.RUST[val3.RUST.index("struct Digest"):val3.RUST.index("// -- hashes")]
        program = val3.OUT / "source/digest.rs"
        program.write_text("fn main() { let mut seen = std::collections::HashSet::new(); let base = [7u8; 40];\n"
                           "for bit in 0..=320 { let mut b = base; if bit < 320 { b[bit / 8] ^= 1 << (bit % 8); }\n"
                           "let mut d = Digest(0xcbf29ce484222325); d.bytes(&b); assert!(seen.insert(d.0));\n"
                           "let mut d = Digest(0xcbf29ce484222325); b.chunks(8).for_each(|c| d.number(u64::from_le_bytes(c.try_into().unwrap()))); assert!(seen.insert(d.0)); } }\n" + body)
        subprocess.run(["rustc", "--edition=2021", "-o", program.with_suffix(""), program], check=True, capture_output=True)
        subprocess.run([program.with_suffix("")], check=True, capture_output=True)

    def test_real_work(self):
        """At least 0.2 ms and a million instructions, at most 20 ms."""
        for name, p in profile()["workloads"].items():
            with self.subTest(name):
                self.assertTrue(0.2 <= p["ms"] <= 20, p["ms"])
                self.assertGreater(sum(c[-1] for c in p["cells"]), 1_000_000)

    def test_no_threads(self):
        """What another thread does is not in the counts."""
        def clones(name):
            r = subprocess.run(["valgrind", "--tool=none", "--trace-syscalls=yes", bench.binary("val3"), name, val3.OUT / "val3/src"], capture_output=True, text=True, errors="replace", check=True)
            self.assertIn("sys_write", r.stdout + r.stderr)
            return (r.stdout + r.stderr).count("sys_clone")
        self.assertEqual({j: n for j, n in parallel(clones).items() if n}, {})

    def test_one_entry_point_each(self):
        """Callgrind starts and stops counting at every function that matches. A second match would stop it halfway."""
        names = [n for _, _, some in bench.symbols(bench.binary("val3")) for n in some]
        for w in NAMES:
            self.assertEqual(sum(f"work_{w}" in n for n in names), 1, w)


class Coverage(unittest.TestCase):
    def test_same_counts_as_in_the_profile_and_no_libm(self):
        """The C library's sine or logarithm could be another one tomorrow, and so could every digest that depends on it."""
        got = parallel(lambda n: bench.callgrind("val3", n))
        for name in NAMES:
            with self.subTest(name):
                (result, cost), p = got[name], profile()["workloads"][name]
                self.assertEqual((result, p["result"]), (val3.WORKLOADS[name]["result"],) * 2)
                own = sum(n for (where, _), n in cost.items() if where == str(bench.binary("val3")))
                self.assertEqual(own, sum(c[-1] for c in p["cells"]))
                self.assertEqual([where for where, _ in cost if where and "libm" in where], [])

    def test_every_instruction_has_one_place(self):
        p = profile()
        self.assertEqual(p["inputs"], bench.inputs("val3"), "the profile is older than the sources")
        self.assertEqual(set(p["workloads"]), set(NAMES))
        for w, r in bench.score(p, {})[0].items():
            with self.subTest(w):
                self.assertAlmostEqual(sum(r[s] for s in bench.PLACES), 100)
                self.assertEqual(sum(r[s] for s in (*bench.EXPLAINED, "explained", "shape", "other", "pieces+", "fast+")), 0, "something is known without a proof")
                self.assertGreater(sum(r[s] for s in bench.PLACES[:-1]), 1, "nothing was mapped to a region")

    def test_no_code_of_another_split_is_linked(self):
        self.assertEqual(profile()["mixed"], {})

    def test_mean_by_paradigm(self):
        scores = {w: {c: float(i) for c in bench.SHARES} for i, w in enumerate(NAMES)}
        got = val3.base.paradigms(scores)
        self.assertEqual(set(got), set(val3.PARADIGMS))
        self.assertEqual(sum(g["workloads"] for g in got.values()), len(NAMES))
        self.assertAlmostEqual(sum(g["workloads"] * g["whole"] for g in got.values()), sum(range(len(NAMES))))

    def test_other_splits_are_as_before(self):
        """Loading this benchmark changes no file and nothing that is said about Train, Val-1 and Val-2, in this process or for whoever imports val2_bench."""
        self.assertEqual([len(bench.workloads(s)) for s in ("train", "val", "val2")], [25, 28, 31])
        self.assertEqual(bench.workloads("val3"), NAMES)
        code = "import sys; sys.path.insert(0, sys.argv[1]); import val3_bench, val2_bench as v; print(v.SPLIT, len(v.WORKLOADS), v.OUT.name, v.FILE.name, val3_bench.base.SPLIT, 'val3' in v.RUST)"
        said = subprocess.run([sys.executable, "-B", "-c", code, val3.HERE], capture_output=True, text=True, check=True).stdout.split()
        self.assertEqual(said, ["val2", "31", "pare-bench-val2", "val2_manifest.json", "val3", "False"])
        mine = {"val3_manifest.json", "val3_bench.py", "test_val3_bench.py", "val3_baseline.json"}
        changed = {line.split()[-1].rsplit("/", 1)[-1] for line in corpus.git(bench.ROOT, "status", "--porcelain", "--untracked-files=all", "--", "tools", "src", "llvm-plugin").splitlines()}
        self.assertEqual(changed - mine, set())


class Clock(unittest.TestCase):
    def test_a_wrong_result_stops_it(self):
        program = (bench.binary("val3"), val3.OUT / "val3/src")
        self.assertEqual(len(val3.time_one(program, "ascon", 3)), 3)
        right = val3.WORKLOADS["ascon"]["result"]
        try:
            val3.WORKLOADS["ascon"]["result"] = str(int(right) ^ 1)
            with self.assertRaises(SystemExit):
                val3.time_one(program, "ascon", 2)
        finally:
            val3.WORKLOADS["ascon"]["result"] = right
        with self.assertRaises(SystemExit):
            val3.time_one(program, "no_such_workload", 2)


class Layer2(unittest.TestCase):
    """The two programs of layer 2 take this split. What they then build takes minutes, so it is not repeated here."""

    def setUp(self):
        from pare_opt_hints import bench_hints
        from pare_opt_x86 import bench_x86
        self.x86, self.hints, self.args = bench_x86, bench_hints, val3.argparse.Namespace(workers=2, rounds=5, steps=None)
        self.kept = {m: dict(vars(m)) for m in (bench_x86, bench_hints)}

    def tearDown(self):
        for m, names in self.kept.items():
            vars(m).update(names)

    def test_the_program_that_is_built(self):
        with tempfile.TemporaryDirectory() as d:
            w = self.x86.prepare("val3", Path(d))
            self.assertEqual((w / "bin/src/main.rs").read_text(encoding="utf-8"), val3.RUST)
            self.assertEqual((w / "bin/Cargo.lock").read_text().splitlines(), val3.MANIFEST["lock"])
            self.assertEqual({x.name for x in (w / "src").iterdir()}, set(val3.CRATES))

    def test_x86_command_line(self):
        """Its own main() runs, with everything that takes long replaced by a note of what was asked."""
        asked, rows = [], {n: {"plain": 2, "safe": 1, "all": 1, "result": "1", "same_result": True, "recorded_result": True} for n in NAMES}
        with tempfile.TemporaryDirectory() as d:
            self.x86.OUT = Path(d)
            (Path(d) / "val3").mkdir()
            self.x86.blind = lambda split: asked.append(split) or {"wall": {"proved": {}, "safe": {}, "all": {}}, "workloads": rows}
            self.x86.timing = lambda split, rounds, names=None, arms=(): asked.append((split, rounds, arms)) or {}
            self.assertFalse(val3.x86(self.args))
        self.assertEqual(asked, ["val3", ("val3", 5, ("safe", "all"))])
        self.assertEqual(self.x86.JOBS, 2)

    def test_hints_command_line(self):
        """The same for the other one, with each of its six commands."""
        asked = []
        for name in ("export", "build_arm", "make_plan", "check", "count", "clock", "save"):
            setattr(self.hints, name, lambda split, *a, _name=name, **k: asked.append((_name, split)))
        self.hints.stats = lambda work: {}
        with unittest.mock.patch.object(self.hints.build, "plugins"):
            self.assertFalse(val3.hints(self.args))
        self.assertEqual({split for _, split in asked}, {"val3"})
        self.assertEqual([n for n, _ in asked if n not in ("save", "build_arm")], ["export", "make_plan", "check", "count", "clock"])
        self.assertEqual(self.hints.WORKERS, 2)

    def test_an_unknown_split_is_still_refused(self):
        for m, argv in ((self.x86, ["--blind", "--split", "val4"]), (self.hints, ["record", "--split", "val4"])):
            r = subprocess.run([sys.executable, "-B", "-c", "import sys; sys.path[:0] = sys.argv[1:3]; import importlib, val3_bench as v; v.accept(importlib.import_module(sys.argv[3])).main(sys.argv[4:])",
                                val3.HERE, val3.HERE.parent, m.__name__, *argv], capture_output=True, text=True)
            self.assertEqual(r.returncode, 2, r.stderr[-300:])
            self.assertIn("invalid choice: 'val4'", r.stderr)
            self.assertIn("val3", re.search(r"choose from (.*)", r.stderr).group(1))


class Baseline(unittest.TestCase):
    def test_complete_and_blind(self):
        text = BASELINE.read_text(encoding="utf-8")
        b = json.loads(text)
        self.assertFalse(b["changed"], "the baseline was taken with changed tools")
        r = b["splits"]["val3"]
        self.assertEqual(set(r["workloads"]), set(NAMES))
        self.assertEqual(set(b["wallclock"]["arms"]["plain"]), set(NAMES))
        self.assertIsNone(b["wallclock"]["other"])
        for w, x in r["workloads"].items():
            self.assertAlmostEqual(sum(x[s] for s in bench.PLACES), 100, msg=w)
        for s in set(bench.SHARES) & set(r["mean"]):
            self.assertAlmostEqual(r["mean"][s], bench.statistics.mean(x[s] for x in r["workloads"].values()))
        self.assertNotIn('"left"', text)
        self.assertNotIn("::", text, "names of functions do not belong in here")


class Files(unittest.TestCase):
    def test_nothing_built_is_tracked(self):
        self.assertEqual(corpus.git(bench.ROOT, "ls-files", "target", "tools/pare_bench/__pycache__"), "")

    def test_checkouts_are_not_touched(self):
        self.assertEqual({c: corpus.dirty(c) for c in val3.CRATES if corpus.dirty(c)}, {})


if __name__ == "__main__":
    unittest.main(verbosity=2)

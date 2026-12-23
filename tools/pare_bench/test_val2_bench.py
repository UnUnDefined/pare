#!/usr/bin/env python3
"""Self-test of the blind benchmark. Needs a finished `val2_bench.py` run in target/pare-bench-val2/.

    python3 -B tools/pare_bench/test_val2_bench.py              everything, about half a minute
    python3 -B tools/pare_bench/test_val2_bench.py Manifest     one class
"""
import collections
import copy
import json
import subprocess
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import val2_bench as val2  # noqa: E402

bench, corpus = val2.bench, val2.corpus
NAMES = list(val2.WORKLOADS)
BASELINE = val2.HERE / "val2_baseline.json"
# Popular crates that could be in a sealed set. This list came with the task. It was not read from a sealed set, and nothing here looks at one.
AVOID = set("""regex memchr aho-corasick flate2 miniz_oxide zstd brotli snap sha2 md5 blake2 aes chacha20 ring rustls serde bincode png gif webp image nom pest winnow syn
chrono time rand rayon hashbrown indexmap bytes prost arrow polars encoding_rs unicode-segmentation fontdue lz4""".split())


def setUpModule():
    val2.isolate()
    val2.prepare()


def parallel(fn, jobs=NAMES):
    with ThreadPoolExecutor(3) as pool:
        return dict(zip(jobs, pool.map(fn, jobs)))


def profile(cache=[]):  # noqa: B006
    if not cache:
        cache.append(json.loads((val2.OUT / "val2/profile.json").read_text()))
    return cache[0]


class Manifest(unittest.TestCase):
    def test_pinned_clean_new_and_without_x86_code(self):
        """Commits, versions, licences, checkouts, flags, and no overlap with Train or Val-1 in repository, package or dependency."""
        self.assertEqual(val2.problems(), [])

    def test_every_paradigm(self):
        self.assertTrue(16 <= len(val2.CRATES) <= 20)
        some = collections.Counter(e["paradigm"] for e in val2.CRATES.values())
        for p, (least, most) in {"hash": (2, 3), "float": (3, 3), "compression": (2, 3), "parser": (3, 4), "text": (3, 3), "binary": (2, 3)}.items():
            self.assertTrue(least <= some[p] <= most, p)
        self.assertEqual({w["crate"] for w in val2.WORKLOADS.values()}, set(val2.CRATES), "a crate without a workload")

    def test_names_against_the_other_manifest(self):
        """The same question as in problems(), asked of the file itself."""
        old = json.loads((val2.HERE / "manifest.json").read_text())
        repo = lambda e: e["repo"].lower().removesuffix("/").removesuffix(".git")  # noqa: E731
        packages = lambda crates: {val2.norm(p["name"]) for e in crates.values() for p in e.get("packages", ())} | set(map(val2.norm, crates))  # noqa: E731
        self.assertEqual({repo(e) for e in old["crates"].values()} & {repo(e) for e in val2.CRATES.values()}, set())
        self.assertEqual(packages(old["crates"]) & packages(val2.CRATES), set())
        self.assertEqual(set(old["workloads"]) & set(NAMES), set())
        self.assertEqual(packages(val2.CRATES) & set(map(val2.norm, AVOID)), set())
        self.assertEqual({e["split"] for e in old["crates"].values()}, {"train", "val"})

    def test_a_bad_entry_is_noticed(self):
        """problems() has to find what it is there to find: five crates with one mistake each, and nothing about the others."""
        kept, c = copy.deepcopy(val2.CRATES), val2.CRATES
        try:
            c["pcx"]["commit"] = "0" * 40
            c["elf"]["hand_x86"] = True
            c["tsz"]["repo"] = "https://github.com/dtolnay/itoa"
            c["resp"]["version"] = "9.9.9"
            c["vbyte"]["split"] = "val"
            corpus.CRATES.update(c)
            found = val2.problems()
        finally:
            val2.CRATES.clear()
            val2.CRATES.update(kept)
            corpus.CRATES.clear()
            corpus.CRATES.update({**val2.EARLIER, **kept})
        for message in ("pcx: not at the pinned commit", "elf: hand_x86 is True", "is in both splits", "resp: Cargo.toml says", "vbyte: bad entry"):
            self.assertTrue(any(message in x for x in found), message)
        self.assertEqual([x for x in found if not any(n in x for n in ("pcx", "elf", "tsz", "resp", "vbyte", "itoa"))], [])

    def test_dependencies_have_no_x86_code_either(self):
        """What is linked besides the 19 crates, as far as Cargo keeps its source here."""
        roots = list((Path.home() / ".cargo/registry/src").glob("*"))
        looked = 0
        for p in val2.locked().values():
            for d in (r / f"{p['name']}-{p['version']}" for r in roots if "source" in p):
                if d.exists():
                    looked += 1
                    self.assertEqual(corpus.hand_x86(d), [], p["name"])
        self.assertGreater(looked, 10)


class Workloads(unittest.TestCase):
    def test_same_result_twice_and_as_recorded(self):
        """Three rounds in one process and one in another. A round with another digest stops the program."""
        def result(name, rounds):
            r = subprocess.run([bench.binary("val2"), name, val2.OUT / "val2/src", str(rounds)], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr[-400:])
            self.assertEqual(len(r.stderr.split()), rounds)
            return r.stdout.split()
        first, second = parallel(lambda n: result(n, 3)), parallel(lambda n: result(n, 1))
        for name in NAMES:
            with self.subTest(name):
                self.assertEqual(first[name], [name, val2.WORKLOADS[name]["result"]])
                self.assertEqual(first[name], second[name])
        self.assertEqual(len({r[1] for r in first.values()}), len(NAMES), "two workloads with the same result")

    def test_the_digest_sees_one_bit(self):
        """The digest itself: each of 320 flipped bits gives a number of its own, as bytes and as words."""
        body = val2.RUST[val2.RUST.index("struct Digest"):val2.RUST.index("// -- hashes")]
        program = val2.OUT / "source/digest.rs"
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
            r = subprocess.run(["valgrind", "--tool=none", "--trace-syscalls=yes", bench.binary("val2"), name, val2.OUT / "val2/src"], capture_output=True, text=True, errors="replace", check=True)
            self.assertIn("sys_write", r.stdout + r.stderr)
            return (r.stdout + r.stderr).count("sys_clone")
        self.assertEqual({j: n for j, n in parallel(clones).items() if n}, {})

    def test_one_entry_point_each(self):
        """Callgrind starts and stops counting at every function that matches. A second match would stop it halfway."""
        names = [n for _, _, some in bench.symbols(bench.binary("val2")) for n in some]
        for w in NAMES:
            self.assertEqual(sum(f"work_{w}" in n for n in names), 1, w)


class Coverage(unittest.TestCase):
    def test_same_counts_as_in_the_profile(self):
        got = parallel(lambda n: bench.callgrind("val2", n))
        for name in NAMES:
            with self.subTest(name):
                (result, cost), p = got[name], profile()["workloads"][name]
                self.assertEqual((result, p["result"]), (val2.WORKLOADS[name]["result"],) * 2)
                own = sum(n for (where, _), n in cost.items() if where == str(bench.binary("val2")))
                self.assertEqual(own, sum(c[-1] for c in p["cells"]))

    def test_every_instruction_has_one_place(self):
        p = profile()
        self.assertEqual(p["inputs"], bench.inputs("val2"), "the profile is older than the sources")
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
        got = val2.paradigms(scores)
        self.assertEqual(set(got), set(val2.PARADIGMS))
        self.assertEqual(sum(g["workloads"] for g in got.values()), len(NAMES))
        self.assertAlmostEqual(sum(g["workloads"] * g["whole"] for g in got.values()), sum(range(len(NAMES))))

    def test_other_splits_are_as_before(self):
        """Loading this benchmark changes no file and nothing that runtime_bench.py says about Train and Val-1."""
        self.assertEqual(len(bench.workloads("train")), 25)
        self.assertEqual(len(bench.workloads("val")), 28)
        self.assertEqual(bench.workloads("val2"), NAMES)
        changed = corpus.git(bench.ROOT, "status", "--porcelain", "--", *(f"tools/pare_bench/{f}" for f in ("manifest.json", "corpus.py", "runtime_bench.py", "test_bench.py", "train.rs", "val.rs", "train.lock", "val.lock")))
        self.assertEqual(changed, "")


class Clock(unittest.TestCase):
    def test_a_wrong_result_stops_it(self):
        program = (bench.binary("val2"), val2.OUT / "val2/src")
        self.assertEqual(len(val2.time_one(program, "sha2", 3)), 3)
        right = val2.WORKLOADS["sha2"]["result"]
        try:
            val2.WORKLOADS["sha2"]["result"] = str(int(right) ^ 1)
            with self.assertRaises(SystemExit):
                val2.time_one(program, "sha2", 2)
        finally:
            val2.WORKLOADS["sha2"]["result"] = right
        with self.assertRaises(SystemExit):
            val2.time_one(program, "no_such_workload", 2)


class Baseline(unittest.TestCase):
    def test_complete_and_blind(self):
        text = BASELINE.read_text()
        b = json.loads(text)
        self.assertFalse(b["changed"], "the baseline was taken with changed tools")
        r = b["splits"]["val2"]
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
        self.assertEqual({c: corpus.dirty(c) for c in val2.CRATES if corpus.dirty(c)}, {})


if __name__ == "__main__":
    unittest.main(verbosity=2)

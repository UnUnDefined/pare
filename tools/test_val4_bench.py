#!/usr/bin/env python3
"""Self-test of the blind benchmark Val-4. Uses the build of the last `val4_bench.py` run in target/pare-bench-val4/, and builds if there is none.

    pare_slot.py -- python3 -B tools/test_val4_bench.py              everything
    pare_slot.py -- python3 -B tools/test_val4_bench.py Manifest     one class. The classes do not depend on each other and may run at once

What fails is named by crate or workload. Whoever has to stay blind lets somebody else read that.
"""
import collections
import copy
import json
import math
import re
import statistics
import subprocess
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "pare_bench"))
import val4_bench as val4  # noqa: E402

bench, corpus = val4.bench, val4.corpus
NAMES, CRATES = list(val4.WORKLOADS), val4.CRATES
BASELINE = val4.HERE / "val4_baseline.json"
MEASURED_ON = "be2e14e"
# Popular crates that could be in a sealed set. The list is the one of test_val2_bench.py. It was not read from a sealed set, and nothing here looks at one.
AVOID = set("""regex memchr aho-corasick flate2 miniz_oxide zstd brotli snap sha2 md5 blake2 aes chacha20 ring rustls serde bincode png gif webp image nom pest winnow syn
chrono time rand rayon hashbrown indexmap bytes prost arrow polars encoding_rs unicode-segmentation fontdue lz4""".split())


def setUpModule():
    val4.isolate()


def program():
    if not bench.binary("val4").exists():
        bench.build("val4", 1)
    return bench.binary("val4"), val4.OUT / "val4/src"


def run(name, rounds):
    r = subprocess.run([program()[0], name, program()[1], str(rounds)], capture_output=True, text=True)
    return r.returncode, r.stdout.split(), [int(x) for x in r.stderr.split()] if not r.returncode else r.stderr[-400:]


class Manifest(unittest.TestCase):
    def test_nothing_is_wrong(self):
        """Commits, versions, licences, clean checkouts, x86 code in crates and dependencies, overlap with Train and Val-1 in repository,
        package or dependency, overlap with the names of Val-2 and Val-3."""
        self.assertEqual(val4.problems(), [])

    def test_no_overlap_with_118_crates(self):
        """The same question as in problems(), asked of the names alone, and of the lists themselves."""
        self.assertEqual({k: len(set(v)) for k, v in val4.TAKEN.items()}, {"Train and Val-1": 80, "Val-2": 19, "Val-3": 19})
        old = json.loads((val4.HERE / "manifest.json").read_text())
        self.assertEqual(set(val4.TAKEN["Train and Val-1"]), set(old["crates"]), "the list in val4_bench.py is not the corpus")
        taken = {val4.norm(n) for names in val4.TAKEN.values() for n in names}
        self.assertEqual(len(taken), 118)
        self.assertEqual({val4.norm(c) for c in CRATES} & taken, set())
        self.assertEqual({val4.norm(p["name"]) for p in val4.locked()} & (taken | val4.HELPERS), set(), "linked")
        repo = lambda e: e["repo"].lower().removesuffix("/").removesuffix(".git")  # noqa: E731
        self.assertEqual({repo(e) for e in CRATES.values()} & {repo(e) for e in old["crates"].values()}, set())
        self.assertEqual(set(NAMES) & set(old["workloads"]), set())
        self.assertEqual({val4.norm(c) for c in CRATES} & {val4.norm(a) for a in AVOID}, set())

    def test_no_x86_code_in_crates_and_dependencies(self):
        for c, e in CRATES.items():
            self.assertIs(e["hand_x86"], False)
            self.assertEqual(corpus.hand_x86(corpus.ROOT / e["dir"]), [], f"{c}: x86 code somewhere in the repository")
            folders = val4.linked(c)
            self.assertTrue(folders, c)
            for f in folders:
                self.assertEqual(val4.hand_x86(f), [], f"{c}: linked")
        sources = val4.dependencies()
        self.assertGreater(len(sources), 5)
        for name, folder in sources.items():
            self.assertIsNotNone(folder, f"{name}: no source to look at")
            self.assertEqual(val4.hand_x86(folder), [], name)

    def test_the_scan_finds_what_it_looks_for(self):
        for bad in ("use std::arch::x86_64::*;", "core::arch::asm!(\"nop\")", "asm!(\"cpuid\")", "global_asm! {", "#[cfg(target_feature = \"sse2\")]", "is_x86_feature_detected!(\"avx2\")", "_mm256_add_epi8(a, b)",
                    "__cpuid(1)", "use std::simd::u8x16;", "#![feature(portable_simd)]", "mod avx2;", "mod sse;"):
            self.assertTrue(val4.X86.search(bad), bad)
        for good in ("let asset = 1;", "assert!(x)", "classes", "fn passe() {}", "let mm = 3;"):
            self.assertFalse(val4.X86.search(good), good)

    def test_kinds_of_code(self):
        self.assertEqual(len(CRATES), 19)
        self.assertTrue(28 <= len(NAMES) <= 34, len(NAMES))
        some = collections.Counter(e["paradigm"] for e in CRATES.values())
        for p, (least, most) in {"text": (3, 4), "codec": (3, 4), "hash": (2, 3), "compression": (2, 3), "media": (4, 5), "structure": (2, 3)}.items():
            self.assertTrue(least <= some[p] <= most, p)
        of = collections.Counter(w["crate"] for w in val4.WORKLOADS.values())
        self.assertEqual(set(of), set(CRATES), "a crate without a workload")
        self.assertLessEqual(max(of.values()), 2)

    def test_a_bad_entry_is_noticed(self):
        """problems() has to find what it is there to find: one mistake each in six crates, and nothing about the others."""
        kept, broken = copy.deepcopy(CRATES), dict(zip(list(CRATES)[::3], ("commit", "hand_x86", "repo", "version", "split", "name")))
        try:
            for c, what in broken.items():
                e = CRATES[c]
                if what == "name":
                    e["repo"] = "https://github.com/someone/Tsz.git"
                else:
                    e[what] = {"commit": "0" * 40, "hand_x86": True, "repo": "https://github.com/dtolnay/itoa", "version": "9.9.9", "split": "val"}[what]
            corpus.CRATES.update(CRATES)
            found = val4.problems()
        finally:
            CRATES.clear()
            CRATES.update(kept)
            corpus.CRATES.clear()
            corpus.CRATES.update({**val4.EARLIER, **kept})
        for c, what in broken.items():
            message = {"commit": "not at the pinned commit", "hand_x86": "hand_x86 is True", "repo": "is in both splits", "version": "Cargo.toml says", "split": "bad entry", "name": "is a crate of Val-2"}[what]
            self.assertTrue(any(message in x for x in found), message)
        moved = next(c for c, what in broken.items() if what == "split")
        follow = [f"workload {w}: {moved} belongs to the other split" for w, x in val4.WORKLOADS.items() if x["crate"] == moved]  # and rightly so
        self.assertTrue(set(follow) <= set(found))
        others = [x for x in found if x.split(":")[0] not in broken and "itoa" not in x and "is in both splits" not in x and x not in follow]
        self.assertEqual(others, [])


class Workloads(unittest.TestCase):
    def test_same_result_twice_and_as_recorded(self):
        """Three rounds in one process and one in another. A round with another digest stops the program."""
        seen = {}
        for name in NAMES:
            with self.subTest(name):
                (a, first, times), (b, second, _) = run(name, 3), run(name, 1)
                self.assertEqual((a, b), (0, 0), times)
                self.assertEqual(len(times), 3)
                self.assertEqual(first, [name, val4.WORKLOADS[name]["result"]])
                self.assertEqual(first, second)
                seen[name] = first[1]
        self.assertEqual(len(set(seen.values())), len(NAMES), "two workloads with the same result")

    def test_the_digest_sees_one_bit(self):
        """The digest itself: each of 320 flipped bits gives a number of its own, as bytes and as words."""
        rust = val4.PROGRAM.read_text(encoding="utf-8")
        source = val4.OUT / "digest.rs"
        source.write_text("fn main() { let mut seen = std::collections::HashSet::new(); let base = [7u8; 40];\n"
                          "for bit in 0..=320 { let mut b = base; if bit < 320 { b[bit / 8] ^= 1 << (bit % 8); }\n"
                          "let mut d = Digest(0xcbf29ce484222325); d.bytes(&b); assert!(seen.insert(d.0));\n"
                          "let mut d = Digest(0xcbf29ce484222325); b.chunks(8).for_each(|c| d.number(u64::from_le_bytes(c.try_into().unwrap()))); assert!(seen.insert(d.0)); } }\n"
                          + rust[rust.index("struct Digest"):rust.index("// -- text, markup")])
        subprocess.run(["rustc", "--edition=2021", "-o", source.with_suffix(""), source], check=True, capture_output=True)
        subprocess.run([source.with_suffix("")], check=True, capture_output=True)

    def test_a_wrong_result_stops_the_clock(self):
        name = NAMES[len(NAMES) // 2]
        right = val4.WORKLOADS[name]["result"]
        self.assertEqual(len(val4.time_one(program(), name, 3)), 3)
        try:
            val4.WORKLOADS[name]["result"] = str(int(right) ^ 1)
            with self.assertRaises(SystemExit):
                val4.time_one(program(), name, 2)
        finally:
            val4.WORKLOADS[name]["result"] = right
        with self.assertRaises(SystemExit):
            val4.time_one(program(), "no_such_workload", 2)

    def test_one_entry_point_each(self):
        """Callgrind starts and stops counting at every function that matches. A second match would stop it halfway."""
        names = [n for _, _, some in bench.symbols(program()[0]) for n in some]
        for w in NAMES:
            self.assertEqual(sum(f"work_{w}" in n for n in names), 1, w)

    def test_no_threads_no_files_no_network_while_it_works(self):
        """No thread, no socket, and the last file is opened before the first round starts: its time is written after it, at the first `write` to stderr."""
        for name in NAMES:
            r = subprocess.run(["valgrind", "--tool=none", "--trace-syscalls=yes", program()[0], name, program()[1], "2"], capture_output=True, text=True, errors="replace", check=True)
            said = r.stdout + r.stderr
            with self.subTest(name):
                self.assertIn("sys_write", said)
                for call in ("sys_clone", "sys_socket", "sys_connect"):
                    self.assertNotIn(call, said)
                self.assertNotRegex(said[said.index("sys_write"):], r"sys_open")


class Profile(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.profile = json.loads((val4.OUT / "val4/profile.json").read_text())

    def test_real_work(self):
        """About 5 to 50 ms each. The clock of a busy machine is no exact thing, hence the margin."""
        for name, p in self.profile["workloads"].items():
            with self.subTest(name):
                self.assertTrue(2.5 <= p["ms"] <= 75, p["ms"])
                self.assertGreater(sum(c[-1] for c in p["cells"]), 10_000_000)

    def test_same_counts_as_in_the_profile(self):
        """Every fourth workload once more under Callgrind: the same instructions, to the last one."""
        for name in NAMES[::4]:
            with self.subTest(name):
                (result, cost), p = bench.callgrind("val4", name), self.profile["workloads"][name]
                self.assertEqual((result, p["result"]), (val4.WORKLOADS[name]["result"],) * 2)
                self.assertEqual(sum(n for (where, _), n in cost.items() if where == str(bench.binary("val4"))), sum(c[-1] for c in p["cells"]))

    def test_every_instruction_has_one_place(self):
        p = self.profile
        self.assertEqual(p["inputs"], bench.inputs("val4"), "the profile is older than the sources")
        self.assertEqual(set(p["workloads"]), set(NAMES))
        for w, r in bench.score(p, {})[0].items():
            with self.subTest(w):
                self.assertAlmostEqual(sum(r[s] for s in bench.PLACES), 100)
                self.assertEqual(sum(r[s] for s in (*bench.EXPLAINED, "explained", "shape", "other", "pieces+", "fast+")), 0, "something is known without a proof")
                self.assertGreater(sum(r[s] for s in bench.PLACES[:-1]), 1, "nothing was mapped to a region")

    def test_no_code_of_another_split_is_linked(self):
        self.assertEqual(self.profile["mixed"], {})


class Baseline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = BASELINE.read_text()
        cls.b = json.loads(cls.text)

    def test_measured_on_the_right_commit(self):
        for part in (self.b, self.b["layer2_x86"], self.b["layer2_hints"], self.b["wallclock"]):
            self.assertTrue(part["commit"].startswith(MEASURED_ON), part["commit"])
            self.assertFalse(part.get("changed", False), "taken with changed tools")

    def test_layer_1(self):
        r = self.b["splits"]["val4"]
        self.assertEqual(set(r["workloads"]), set(NAMES))
        for w, x in r["workloads"].items():
            self.assertAlmostEqual(sum(x[s] for s in bench.PLACES), 100, msg=w)
            self.assertAlmostEqual(sum(x[s] for s in bench.EXPLAINED), x["explained"], msg=w)
            self.assertLessEqual(x["firm"], x["explained"] + 1e-9)
            self.assertLessEqual(x["explained"], x["whole"] + 1e-9)
        for s in bench.SHARES:
            self.assertAlmostEqual(r["mean"][s], statistics.mean(x[s] for x in r["workloads"].values()))
        self.assertEqual(set(r["paradigms"]), set(val4.PARADIGMS))
        self.assertEqual(sum(p["workloads"] for p in r["paradigms"].values()), len(NAMES))
        for s in ("explained", "firm"):
            self.assertAlmostEqual(sum(p["workloads"] * p[s] for p in r["paradigms"].values()) / len(NAMES), r["mean"][s])

    def test_layer_2(self):
        kernels, hints = self.b["layer2_x86"], self.b["layer2_hints"]
        self.assertTrue(kernels["same_results"] and hints["same_results"])
        self.assertEqual((set(kernels["workloads"]), set(hints["workloads"])), (set(NAMES),) * 2)
        for arm in ("safe", "all"):
            self.assertAlmostEqual(kernels["arms"][arm]["instructions"], statistics.geometric_mean(x["plain"] / x[arm] for x in kernels["workloads"].values()))
        for arm in ("placebo", "hints"):
            self.assertAlmostEqual(hints["arms"][arm]["instructions"], statistics.geometric_mean(x["instructions"]["native"] / x["instructions"][arm] for x in hints["workloads"].values()))
        for x in (*kernels["arms"].values(), *hints["arms"].values()):
            self.assertTrue(math.isfinite(x["instructions"]) and 0.5 < x["instructions"] < 2, x)

    def test_clock(self):
        self.assertEqual(set(self.b["wallclock"]["arms"]["plain"]), set(NAMES))
        self.assertIsNone(self.b["wallclock"]["other"])

    def test_every_crate_passes_its_own_tests(self):
        self.assertEqual(set(self.b["own_tests"]), set(CRATES))
        for c, r in self.b["own_tests"].items():
            with self.subTest(c):
                self.assertEqual((r["exit"], r["failed"], r["commit"]), (0, 0, CRATES[c]["commit"]))
                self.assertGreater(r["passed"], 0)

    def test_names_no_function(self):
        self.assertNotIn('"left"', self.text)
        self.assertNotIn("::", self.text)
        self.assertNotRegex(self.text, r"_R[A-Z]")


class Files(unittest.TestCase):
    def test_checkouts_are_not_touched(self):
        self.assertEqual({c: corpus.dirty(c) for c in CRATES if corpus.dirty(c)}, {})
        for c, e in CRATES.items():
            self.assertEqual(corpus.git(corpus.ROOT / e["dir"], "rev-parse", "HEAD"), e["commit"])
            self.assertEqual(corpus.git(corpus.ROOT / e["dir"], "status", "--porcelain", "--ignored"), "", f"{c}: something was built or written there")

    def test_other_splits_are_as_before(self):
        """Loading this benchmark changes no file and nothing that runtime_bench.py says about Train and Val-1."""
        self.assertEqual((len(bench.workloads("train")), len(bench.workloads("val")), bench.workloads("val4")), (25, 28, NAMES))
        changed = corpus.git(bench.ROOT, "status", "--porcelain", "--", *(f"tools/pare_bench/{f}" for f in ("manifest.json", "corpus.py", "runtime_bench.py", "test_bench.py", "train.rs", "val.rs", "train.lock", "val.lock")),
                             "tools/pare_contract", "tools/pare_opt_x86", "tools/pare_opt_hints", "llvm-plugin")
        self.assertEqual(changed, "")

    def test_nothing_built_is_tracked(self):
        self.assertEqual(corpus.git(bench.ROOT, "ls-files", "target", "tools/pare_bench/__pycache__"), "")

    def test_the_report_keeps_the_line(self):
        """Above the dividing line there are means and kinds of code, no crate and no workload."""
        report = (bench.ROOT / "docs/wave_d10_blind_val4_report.md").read_text(encoding="utf-8")
        parts = report.split("BLINDNESS DIVIDING LINE")
        self.assertEqual(len(parts), 2)
        for name in (*CRATES, *NAMES):
            self.assertIsNone(re.search(rf"(?<![\w-]){re.escape(name)}(?![\w-])", parts[0], re.I), name)
            self.assertIn(name, parts[1])


if __name__ == "__main__":
    unittest.main(verbosity=2)

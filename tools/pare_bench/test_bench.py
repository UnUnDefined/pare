#!/usr/bin/env python3
"""Self-test of the benchmark. Needs a finished `runtime_bench.py --split both` in target/pare-bench-runtime/.

    python3 -B tools/pare_bench/test_bench.py              everything, about half a minute
    python3 -B tools/pare_bench/test_bench.py Profiles     one class
"""
import collections
import json
import subprocess
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import corpus  # noqa: E402
import runtime_bench as bench  # noqa: E402

ALL = [(w["split"], n) for n, w in corpus.WORKLOADS.items()]


def profile(split, cache={}):  # noqa: B006
    if split not in cache:
        cache[split] = json.loads((bench.OUT / split / "profile.json").read_text())
    return cache[split]


def parallel(fn, jobs):
    with ThreadPoolExecutor(4) as pool:
        return dict(zip(jobs, pool.map(lambda j: fn(*j), jobs)))


class Corpus(unittest.TestCase):
    def test_checkouts_flags_and_overlap(self):
        self.assertEqual(corpus.problems(), [])

    def test_enough_of_both(self):
        for split in corpus.SPLITS:
            self.assertGreaterEqual(len(bench.workloads(split)), 15)
            new = [c for c, e in corpus.CRATES.items() if e.get("new") and e["split"] == split]
            self.assertEqual(len(new), 8)
            self.assertFalse([c for c in new if corpus.CRATES[c]["hand_x86"]])
            self.assertEqual({corpus.WORKLOADS[w]["crate"] for w in bench.workloads(split)} & set(new), set(new), "a new crate without a workload")

    def test_x86_scan(self):
        for text, hit in (("use core::arch::x86_64::*;", True), ("unsafe { asm!(\"nop\") }", True), ("let x = _mm256_add_epi8(a, b);", True), ("use core::arch::aarch64::*;", False), ("// std::arch::x86_64", False)):
            self.assertEqual(bool(corpus.X86.search(corpus.re.sub(r"//.*", "", text))), hit, text)

    def test_no_code_of_the_other_split_is_executed(self):
        for split in corpus.SPLITS:
            self.assertEqual({p: x for p, x in profile(split)["mixed"].items() if x[2]}, {})


class Workloads(unittest.TestCase):
    def test_same_result_twice_and_as_recorded(self):
        first, second = parallel(bench.run, ALL), parallel(bench.run, ALL)
        for split, name in ALL:
            with self.subTest(name):
                result = first[split, name][0]
                self.assertNotEqual(int(result), 0)
                self.assertEqual(result, second[split, name][0])
                self.assertEqual(result, corpus.WORKLOADS[name]["result"])

    def test_no_threads(self):
        """What another thread does is not in the counts."""
        def clones(split, name):
            r = subprocess.run(["valgrind", "--tool=none", "--trace-syscalls=yes", bench.binary(split), name, bench.OUT / split / "src"], capture_output=True, text=True, errors="replace", check=True)
            self.assertIn("sys_write", r.stdout + r.stderr)
            return (r.stdout + r.stderr).count("sys_clone")
        self.assertEqual({j: n for j, n in parallel(clones, ALL).items() if n}, {})

    def test_one_entry_point_each(self):
        """Callgrind starts and stops counting at every function that matches. A second match would stop it halfway."""
        for split in corpus.SPLITS:
            names = [n for _, _, some in bench.symbols(bench.binary(split)) for n in some]
            for w in bench.workloads(split):
                self.assertEqual(sum(f"work_{w}" in n for n in names), 1, w)


class Callgrind(unittest.TestCase):
    def test_same_counts_as_in_the_profile(self):
        got = parallel(bench.callgrind, ALL)
        for split, name in ALL:
            with self.subTest(name):
                (result, cost), p = got[split, name], profile(split)["workloads"][name]
                self.assertEqual(result, p["result"], "another result under Valgrind")
                own = sum(n for (where, _), n in cost.items() if where == str(bench.binary(split)))
                self.assertGreater(own, 100_000)
                self.assertEqual(own, sum(c[-1] for c in p["cells"]))
                self.assertLess(abs(sum(cost.values()) - own - p["libc"]), 0.01 * sum(cost.values()))  # libc looks for its best memcpy at load time

    def test_reading_a_profile(self):
        text = "ob=/a\nfn=f\n0x10 3\n0x14 2\ncalls=1 0x40\n0x14 100\n0x18 1\nob=/libc\n0x10 7\n".splitlines()
        self.assertEqual(bench.costs(text), collections.Counter({("/a", 0x10): 3, ("/a", 0x14): 2, ("/a", 0x18): 1, ("/libc", 0x10): 7}))


class Profiles(unittest.TestCase):
    def test_every_instruction_has_one_place(self):
        for split in corpus.SPLITS:
            p = profile(split)
            self.assertEqual(p["inputs"], bench.inputs(split), "the profile is older than the sources")
            self.assertEqual(set(p["workloads"]), set(bench.workloads(split)))
            scores, left = bench.score(p, {})
            for w, r in scores.items():
                with self.subTest(w):
                    self.assertAlmostEqual(sum(r[s] for s in ("whole", "fast", "around", "declined", "none")), 100)
                    self.assertEqual(r["known"] + r["shape"] + r["other"] + r["fast+"], 0, "something is known without a proof")
                    unnamed = sum(c[-1] for c in p["workloads"][w]["cells"] if c[2] == "?")
                    self.assertLess(unnamed, 0.01 * r["outside_libc"])
                    self.assertGreater(sum(r[s] for s in ("whole", "fast", "around", "declined")), 1, "nothing was mapped to a region")

    def test_contracts_are_what_they_are_counted_as(self):
        for split in corpus.SPLITS:
            p = profile(split)
            for w in p["workloads"].values():
                for kind, _, _, keys, _, _ in w["cells"]:
                    self.assertEqual(bool(keys), kind in (bench.REGION, bench.AROUND))
                    self.assertLessEqual(set(keys), set(p["regions"]))
            for r in p["regions"].values():
                if r["state"] != "declined":
                    bench.schema.validate(r["contract"])
                self.assertEqual(r["state"], "declined" if not r["contract"]["contract_complete"] else "fast" if bench.schema.guarded(r["contract"]) else "whole")
                self.assertEqual(bool(r["contract"]["unaccounted"]), r["state"] == "declined")


class Scores(unittest.TestCase):
    def profile(self, cells, **states):
        regions = {k: {"state": s, "contract": {"unaccounted": [{"reason": "why", "detail": ""}] if s == "declined" else []}} for k, s in states.items()}
        return {"workloads": {"w": {"ms": 1, "libc": 50, "cells": cells}}, "regions": regions}

    def row(self, *says, sound=True):
        proofs = [{"says": s, "by": "x", "what": {"tier": tier, "property": "p"}} for s, tier in says]
        return {"sound": sound, "proofs": proofs}

    def test_columns(self):
        cells = [[bench.REGION, False, "f", ["a"], False, 40], [bench.REGION, True, "f", ["b"], True, 20], [bench.REGION, False, "f", ["c"], False, 10],
                 [bench.AROUND, False, "f", ["d"], False, 10], [bench.AROUND, False, "f", ["b"], False, 5], [bench.BETWEEN, None, "f", [], False, 5], [bench.STD, None, "f", [], False, 10]]
        p = self.profile(cells, a="whole", b="fast", c="declined", d="whole")
        r = bench.score(p, {"a": self.row(("Law", "identified")), "b": self.row(("Law", "identified"))})[0]["w"]
        self.assertEqual([r[s] for s in bench.SHARES], [40, 20, 10, 10, 20, 40, 0, 0, 20, 65, 40, 40, 20])
        self.assertEqual(r["instructions"], 150)

    def test_the_weaker_region_counts(self):
        both = [[bench.REGION, False, "f", ["a", "b"], False, 1]]
        known = self.row(("Law", "identified"))
        for a, b, rows, column in (("whole", "declined", {"a": known}, "declined"), ("whole", "fast", {"a": known, "b": known}, "fast"), ("whole", "whole", {"a": known, "b": self.row(("Law", "shape"))}, "shape"),
                                   ("whole", "whole", {"a": known, "b": self.row(("Cover", ""))}, "other"), ("whole", "whole", {"a": known, "b": known}, "known")):
            r = bench.score(self.profile(both, a=a, b=b), rows)[0]["w"]
            self.assertEqual(r[column], 100)
        for rows in ({}, {"a": known}, {"a": known, "b": self.row(("Law", "identified"), sound=False)}):  # not asked, or not proved
            r = bench.score(self.profile(both, a="whole", b="whole"), rows)[0]["w"]
            self.assertEqual((r["whole"], r["known"], r["shape"], r["other"]), (100, 0, 0, 0))

    def test_a_region_through_the_provers(self):
        """The interface to tools/pare_contract still works: small regions of both splits, with nothing taken from the disk."""
        for split in corpus.SPLITS:
            whole = {k: r for k, r in profile(split)["regions"].items() if r["state"] == "whole"}
            keys = sorted((k for k in whole if not whole[k]["near"]), key=lambda k: (len(json.dumps(whole[k]["contract"])), k))[:6]
            jobs = [(k, whole[k]["contract"], whole[k]["near"]) for k in keys]
            rows = dict(bench.census.in_processes(bench.prove_one, jobs, 4))
            self.assertEqual(set(rows), set(keys))
            self.assertTrue(all(bench.known(r) in bench.ORDER for r in rows.values()))
            self.assertTrue(any(r["sound"] for r in rows.values()))


class Files(unittest.TestCase):
    def test_nothing_built_is_tracked(self):
        tracked = subprocess.run(["git", "-C", bench.ROOT, "ls-files", "target", "tools/pare_bench/__pycache__"], capture_output=True, text=True, check=True).stdout
        self.assertEqual(tracked, "")


if __name__ == "__main__":
    unittest.main(verbosity=2)

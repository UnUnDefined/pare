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
                    self.assertAlmostEqual(sum(r[s] for s in bench.PLACES), 100)
                    self.assertEqual(sum(r[s] for s in ("known", "cases", "composed", "explained", "shape", "other", "pieces+", "fast+")), 0, "something is known without a proof")
                    unnamed = sum(c[-1] for c in p["workloads"][w]["cells"] if c[2] == "?")
                    self.assertLess(unnamed, 0.01 * r["outside_libc"])
                    self.assertGreater(sum(r[s] for s in bench.PLACES[:-1]), 1, "nothing was mapped to a region")

    def test_contracts_are_what_they_are_counted_as(self):
        for split in corpus.SPLITS:
            p = profile(split)
            for w in p["workloads"].values():
                for kind, _, _, keys, inside, _, _ in w["cells"]:
                    self.assertEqual(bool(keys), kind in (bench.REGION, bench.AROUND))
                    self.assertLessEqual({*keys, *inside}, set(p["regions"]))
                    self.assertEqual({p["regions"][k]["contract"]["kind"] == "straight_block" for k in keys} | {False}, {False})
                    self.assertEqual({p["regions"][k]["contract"]["kind"] == "straight_block" for k in inside} | {True}, {True})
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
        cells = [[bench.REGION, False, "f", ["a"], [], False, 40], [bench.REGION, True, "f", ["b"], [], True, 20], [bench.REGION, False, "f", ["c"], [], False, 10],
                 [bench.AROUND, False, "f", ["d"], [], False, 10], [bench.AROUND, False, "f", ["b"], [], False, 5], [bench.BETWEEN, None, "f", [], [], False, 5], [bench.STD, None, "f", [], [], False, 10]]
        p = self.profile(cells, a="whole", b="fast", c="declined", d="whole")
        r = bench.score(p, {"a": self.row(("Law", "identified")), "b": self.row(("Law", "identified"))})[0]["w"]
        self.assertEqual({s: r[s] for s in bench.SHARES if r[s]}, {"whole": 40, "fast": 20, "around": 10, "declined": 10, "none": 20, "known": 40, "explained": 40, "old kinds": 40, "firm": 40, "fast+": 20,
                                                                  "scalar": 65, "scalar whole": 40, "scalar known": 40, "scalar explained": 40, "simd": 20})
        self.assertEqual(r["instructions"], 150)

    def test_pieces_are_a_share_of_their_own(self):
        """A piece of a function counts where nothing else describes the code, and only if all pieces at that place are complete."""
        said = {"p": self.row(("PiecewiseLaw", "piecewise")), "a": self.row(("Law", "identified"))}
        for kind, keys, inside, column in ((bench.BETWEEN, [], ["p"], "pieces"), (bench.REGION, ["c"], ["p"], "pieces"), (bench.BETWEEN, [], ["p", "q"], "none"), (bench.REGION, ["c"], ["q"], "declined"),
                                           (bench.REGION, ["a"], ["p"], "whole"), (bench.AROUND, ["a"], ["p"], "around"), (bench.REGION, ["b"], ["p"], "fast"), (bench.STD, [], [], "none")):
            p = self.profile([[kind, False, "f", keys, inside, False, 7]], a="whole", b="fast", c="declined", p="whole", q="declined")
            r = bench.score(p, said)[0]["w"]
            self.assertEqual({s: r[s] for s in bench.PLACES if r[s]}, {column: 100}, (kind, keys, inside))
            self.assertEqual((r["pieces+"], r["explained"]), (100 * (column == "pieces"), 100 * (column == "whole")))

    def test_the_kinds_of_explanation(self):
        """Every kind of claim has a column of its own, and they add up to explained. That floating point is computed is no explanation."""
        cell = [[bench.REGION, False, "f", ["a"], [], False, 1]]
        outer = {"says": "CompositionalLaw", "by": "x", "what": {"tier": "composed", "outer": "identified", "property": "p"}}
        varlen = lambda n: {"sound": True, "proofs": [{"says": "VarlenLaw", "by": "x", "what": {"tier": "varlen", "branch_count": n, "property": "p"}}]}  # noqa: E731
        inside = lambda kind: {**outer, "claim": {"outer": {"claim": "Law", "states": []}, "parts": [[0, {"claim": "CompositionalLaw", "outer": {"claim": "Law"}, "parts": [[1, kind if type(kind) is dict else {"claim": kind}]]}]]}}  # noqa: E731
        turn = lambda n: {"claim": "VarlenLaw", "cases": [{"when": []}] * n}  # noqa: E731
        for row, column in ((self.row(("Law", "identified")), "known"), (self.row(("PiecewiseLaw", "piecewise")), "cases"), ({"sound": True, "proofs": [outer]}, "composed"),
                            ({"sound": True, "proofs": [inside("Law")]}, "composed"), ({"sound": True, "proofs": [inside("MixerLaw")]}, "composed"), ({"sound": True, "proofs": [inside(turn(2))]}, "composed"), ({"sound": True, "proofs": [inside(turn(1))]}, "composed"),
                            ({"sound": True, "proofs": [inside(turn(1)), inside("Law")]}, "composed"), ({"sound": True, "proofs": [inside(turn(1)), inside(turn(2))]}, "composed"), (self.row(("MixerLaw", "mixer")), "mixers"),
                            (varlen(2), "varlen"), (varlen(1), "one case"), (self.row(("FloatLaw", "identified")), "float law"), (self.row(("FloatNest", "composed"), ("FloatLaw", "shape")), "float law"),
                            ({**self.row(("FloatLaw", "shape")), "float": True}, "shape"), (self.row(("MixerLaw", "mixer"), ("Law", "shape")), "mixers"), (self.row(("MixerLaw", "mixer"), ("Law", "identified")), "known"),
                            ({**self.row(("FloatDeadGuard", "")), "float": True}, "float"),
                            (self.row(("Law", "shape")), "shape"), (self.row(("DeadGuard", "")), "other"), ({**self.row(("DeadGuard", "")), "float": True}, "float"), ({**self.row(), "float": True}, "float")):
            r = bench.score(self.profile(cell, a="whole"), {"a": row})[0]["w"]
            self.assertEqual({s: r[s] for s in (*bench.EXPLAINED, "shape", "other", "float") if r[s]}, {column: 100})
            self.assertEqual((r["explained"], r["scalar explained"]), (100 * (column in bench.EXPLAINED),) * 2)
            claims = [json.dumps(p) for p in row["proofs"]]
            old = column in ("known", "cases") or column == "composed" and any("MixerLaw" not in c and "VarlenLaw" not in c for c in claims)
            firm = column in bench.EXPLAINED[1:] and (column != "composed" or any(json.dumps(turn(1))[:-1] not in c for c in claims))
            self.assertEqual((r["old kinds"], r["firm"]), (100 * old, 100 * firm), row)
            self.assertEqual(r["kinds"]["whole"], {k: 100 * (k == column or k == "old kinds" and old or k == "firm" and firm) for k in (*bench.EXPLAINED, *bench.WITHOUT)})
            self.assertAlmostEqual(r["explained"], sum(r[k] for k in bench.EXPLAINED))

    def test_the_weaker_region_counts(self):
        both = [[bench.REGION, False, "f", ["a", "b"], [], False, 1]]
        known = self.row(("Law", "identified"))
        for a, b, rows, column in (("whole", "declined", {"a": known}, "declined"), ("whole", "fast", {"a": known, "b": known}, "fast"), ("whole", "whole", {"a": known, "b": self.row(("Law", "shape"))}, "shape"),
                                   ("whole", "whole", {"a": known, "b": self.row(("Cover", ""))}, "other"), ("whole", "whole", {"a": known, "b": known}, "known")):
            r = bench.score(self.profile(both, a=a, b=b), rows)[0]["w"]
            self.assertEqual(r[column], 100)
        for rows in ({}, {"a": known}, {"a": known, "b": self.row(("Law", "identified"), sound=False)}):  # not asked, or not proved
            r = bench.score(self.profile(both, a="whole", b="whole"), rows)[0]["w"]
            self.assertEqual((r["whole"], r["explained"], r["shape"], r["other"]), (100, 0, 0, 0))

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

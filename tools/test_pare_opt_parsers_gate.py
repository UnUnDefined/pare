#!/usr/bin/env python3
"""Tests of the gate of layer 2C: what a loop pays when there is nothing to skip, and what changes with the way to the gate.

    python3 -B tools/test_pare_opt_parsers_gate.py [Class ...]

    Free       instructions, counted by single steps: short inputs, long inputs without runs, runs that come again
    Edges      the same results as rustc's own code with 1 to 32 copies in front of the gate and with none, next to
               pages without access and with input and output on top of each other
    Plans      which loops get a gate; prefix-XOR only if asked for; numbers that make no sense do no harm
    Credit     a loop comes back after one turn for as long as that pays
    Processor  -Ctarget-cpu=x86-64-v3 gets the kernels, a processor without AVX2 does not

Classes can run at the same time if each has a folder of its own: PARE_PARSERS_WORK=target/some-name
"""
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
os.environ.setdefault("PARE_PARSERS_WORK", "target/pare-parsers-gate-test")
sys.path.insert(0, str(TOOLS))

import test_pare_opt_parsers as t  # noqa: E402
from evis_opt import arbiter  # noqa: E402
from evis_test_plugin import evis  # noqa: E402
from pare_opt_parsers import plan, prefix_xor, state_skip  # noqa: E402

IDLE = b"abcdefgh"


def setUpModule():
    t.setUpModule()


def steps(plain, other, name, *data):
    """[(instructions of rustc's code, of the lowered code)] for each input"""
    return [(t.steps(name, plain, bytes.fromhex(d)), t.steps(name, other, bytes.fromhex(d))) for d in data]


def count(name, *data, other=None, plain=None):
    """The same in a process of its own, for a loop of the test library, or of `other`."""
    b = t.built()
    code = f"import sys, json; sys.path.insert(0, {str(TOOLS)!r}); import test_pare_opt_parsers_gate as g; g.setUpModule(); print(json.dumps(g.steps(*sys.argv[1:])))"
    r = subprocess.run([sys.executable, "-B", "-c", code, str(plain or b["plain"]), str(other or b["lowered"]), name, *(d.hex() for d in data)], capture_output=True, text=True, timeout=300)
    if r.returncode:
        raise AssertionError(f"{name} ended with {r.returncode}: {r.stderr[-1500:]}")
    return json.loads(r.stdout)


def runs(**change):
    """The runs of the test library with another gate."""
    return [{**e, **change} for e in t.built()["runs"] if e["function"] in t.RUNS]


class Free(unittest.TestCase):
    def test_a_short_input_pays_per_call_and_not_per_byte(self):
        """An input that ends in the copies has no counter and no question on its way. What is left is a price per call and not
        per byte: the registers that a function with a kernel in it saves and restores."""
        for name in t.RUNS:
            more = [new - old for old, new in count(name, *(IDLE[:n] for n in range(8)))]
            with self.subTest(name, more=more):
                self.assertLessEqual(max(more), 12)
                self.assertLess(more[7] - more[1], 6)  # six bytes more: a counter or a question in each copy would be at least one each

    def test_an_input_just_behind_the_copies_pays_one_visit(self):
        for name in t.RUNS:
            more = [new - old for old, new in count(name, *((IDLE * 3)[:n] for n in (9, 14, 19, 24)))]
            with self.subTest(name, more=more):
                self.assertLess(max(more), 64)

    def test_a_long_input_without_runs_pays_once_without_credit(self):
        """Paid re-entry stops after a short run. Credit-based re-entry retries after a wait instead."""
        entries = [{k: v for k, v in e.items() if k not in ("first", "ask", "cap")} for e in runs(again=8)]
        # Otherwise LLVM unrolls plain dfa_skip four times and leaves the fallback scalar.
        # Match the loop bodies so this measures the cost of visiting the gate.
        options = ("-Cllvm-args=-unroll-count=1",)
        plain = t.rustc(t.WORK / "no-unroll", options=options)
        paid, said = t.lowered("paid", entries, options=options)
        self.assertEqual({name for name, rows in said.items() if any(a == "lowered" for a, _ in rows)}, set(t.RUNS))
        for name, text in (("five_states", b"ab<c>d"), ("dfa_skip", b'ab,cd,"e",')):
            short, long_ = (new - old for old, new in count(name, text * 10, text * 600, other=paid, plain=plain))
            with self.subTest(name, short=short, long=long_):
                self.assertLess(long_, 100)
                self.assertEqual(long_, short)  # it does not grow with the input

    def test_runs_that_come_again_are_found_again(self):
        for name, text in (("five_states", IDLE * 25 + b"<b>"), ("dfa_skip", IDLE * 25 + b",")):
            (old, new), = count(name, text * 25)
            with self.subTest(name, old=old, new=new):
                self.assertLess(new, 0.2 * old)

    def test_the_loop_has_no_counter(self):
        text = (t.ROOT / "llvm-plugin/evis/evis_seq_parsers.cpp").read_text()
        self.assertNotIn("pare.count", text)
        self.assertNotIn("EveryTurn=*/true", text)


class Edges(unittest.TestCase):
    def test_every_number_of_copies(self):
        b, total = t.built(), 0
        for peel, again in ((1, 1), (7, 3), (8, 0), (16, 8), (32, 32), (0, 8)):
            so, said = t.lowered(f"peel{peel}", runs(peel=peel, again=again, alone=16))
            self.assertEqual({a for s in said.values() for a, _ in s}, {"lowered"}, said)
            for name in t.RUNS:
                with self.subTest(name, peel=peel):
                    total += t.in_process("exact", name, b["plain"], so)
        print(f"{total} calls", end=" ", flush=True)
        self.assertGreater(total, 30000)

    def test_overlap_with_every_number_of_copies(self):
        b = t.built()
        for peel in (1, 7, 16, 0):
            so, _ = t.lowered(f"overlap{peel}", runs(peel=peel, alone=16))
            with self.subTest(peel=peel):
                self.assertGreater(t.in_process("exact_overlap", b["plain"], so), 1500)

    def test_blocks_with_another_number_of_copies(self):
        b = t.built()
        for peel in (1, 16, 0):
            so, said = t.lowered(f"blocks{peel}", [{**e, "peel": peel, "min": 1, "alone": 1, "long": 1} for e in b["bits"]])
            self.assertEqual({a for s in said.values() for a, _ in s}, {"lowered"}, said)
            for name in t.BITS:
                with self.subTest(name, peel=peel):
                    self.assertGreater(t.in_process("exact", name, b["plain"], so), 1000)


class Plans(unittest.TestCase):
    def test_prefix_xor_only_if_asked_for(self):
        contracts, found = t.built()["survey"]
        some = lambda c: c["metadata"]["function"] in ("commas_outside", "copy_until")  # noqa: E731
        kinds = lambda **k: {(e["function"], e["kind"]) for e in plan.make(contracts, found, only=some, **k)[0]}  # noqa: E731
        usual, asked = kinds(), kinds(blocks=True)
        self.assertNotIn("bits", {k for _, k in usual})
        self.assertIn(("commas_outside", "bits"), asked)
        self.assertIn(("copy_until", "run"), usual & asked)

    def test_which_sets_are_worth_a_gate(self):
        """The choice of the planner, on made-up candidates of one loop."""
        def cand(have, ways="", fold=True, tables=(), copies="", asks=()):
            return {"set": bytes(sum(1 << i for i in range(8) if 8 * b + i in have) for b in range(32)).hex(), "bytes": len(have), "ways": ways, "fold": fold, "tables": list(tables), "copies": copies, "asks": list(asks)}
        text, letters, high = set(range(256)) - {34, 92}, set(range(65, 91)) | set(range(97, 123)) | {45, 95}, set(range(128, 256))
        a, b, c = cand(text), cand(high), cand(letters)
        self.assertEqual(state_skip.members(a["set"]), text)
        self.assertEqual(state_skip.best([b, a]), [a])
        self.assertEqual(state_skip.best([c]), [c])  # it stops at a space, and nobody asks what a space is
        for x in ({}, {"copies": "3:0"}):
            self.assertEqual(state_skip.best([{**c, **x}, {**b, **x}]), [{**b, **x}])  # more bytes, whatever they are
            self.assertEqual(state_skip.best([{**c, **x}, {**b, **x, "ways": "1"}]), [{**b, **x, "ways": "1"}, {**c, **x}])  # another way through the turn: both
        low, digits = cand(set(range(128))), cand(set(range(256)) - set(range(48, 58)) - set(range(130, 248)))
        self.assertEqual((low["bytes"], digits["bytes"]), (128, 128))
        self.assertEqual(state_skip.best([digits, low]), [low])  # as many bytes, and a class that costs less
        flag = cand(high, asks=[[1, "eq", "1"]])  # idle as soon as one of them has been there
        self.assertEqual(state_skip.best([flag, c]), [c])
        self.assertEqual(state_skip.best([flag]), [flag])
        self.assertEqual(state_skip.best([b, c, a], [a]), [b])  # what was refused makes room for the next one
        self.assertEqual(state_skip.best([a], [a]), [])
        self.assertEqual([state_skip.best(x) for x in ([a, dict(a, loads="9:9")], [dict(a, loads="9:9"), a])], [[a], [dict(a, loads="9:9")]])  # the same in all of that: the first
        constant, state = cand(set(range(256)), "1", False, ["6:1"]), cand(set(range(256)), "0", True, ["9:0"])
        self.assertEqual(state_skip.best([a, constant]), [a])  # the simpler view has seen every entry of that table
        for useless in (b, c, cand({32, 9, 10})):  # also if that view leads to no gate: the table must not come back by the other door
            self.assertEqual([x for x in state_skip.best([useless, constant]) if x["tables"]], [])
        self.assertEqual(state_skip.best([constant]), [constant])
        self.assertEqual(state_skip.best([{**state, "fold": False}, state]), [state])
        self.assertEqual(state_skip.best([cand({32, 9, 10})]), [])  # too few bytes

    def test_a_refused_set_makes_room_for_the_next(self):
        """The survey says that this loop copies every byte but the quote. That is wrong, and it is the largest set. The proof refuses it, and the true one is planned."""
        contracts, found = t.built()["survey"]
        usual = [e for e in t.built()["runs"] if e["function"] == "copy_until"]
        real, claim = state_skip.places, sum(1 << b for b in range(256) if b != 34).to_bytes(32, "little").hex()

        def more(folder):
            out = real(folder)
            for _, loops, _ in out["copy_until"]:
                loops[:0] = [{**x, "set": claim, "bytes": 255} for x in loops]
            return out
        state_skip.places = more
        try:
            entries, _, refused = state_skip.make(contracts, found, only=lambda c: c["metadata"]["function"] == "copy_until")
        finally:
            state_skip.places = real
        self.assertEqual(entries, usual)
        self.assertGreaterEqual(sum(refused.values()), 1)

    def test_the_plan_says_how_many_turns_are_free(self):
        for e in runs():
            self.assertEqual((e["peel"], e["min"]), (8, 16), e["function"])
            self.assertIn((e["again"], e["ask"]), {(1, 8), (4, 4)})
            if e["function"] == "five_states":
                self.assertEqual((e["again"], e["ask"]), (4, 4))
            self.assertNotIn("pause", e)
        self.assertGreaterEqual(prefix_xor.TUNING["min"], 64)
        self.assertGreaterEqual(state_skip.TUNING["alone"], 32)

    def test_numbers_that_make_no_sense_do_no_harm(self):
        b = t.built()
        for i, change in enumerate(({"peel": -5}, {"peel": 10 ** 9}, {"again": -1}, {"again": 10 ** 9}, {"min": -(2 ** 60), "alone": -1}, {"min": 2 ** 62}, {"long": 0}, {"long": 2 ** 40})):
            so, said = t.lowered(f"odd{i}", runs(**change))
            actions = {a for s in said.values() for a, _ in s}
            with self.subTest(change):
                self.assertEqual(actions, {"skipped"} if "long" in change else {"lowered"}, said)
                for name in ("copy_until", "five_states"):
                    self.assertGreater(t.in_process("exact", name, b["plain"], so), 1000)


class Credit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """What libevis.so makes of the plan as it is, and of one with eight turns between two visits"""
        cls.usual = state_skip.TUNING
        cls.libs = {}
        for again in (cls.usual["again"], 8):
            cls.libs[again], said = t.lowered(f"credit{again}", runs(**{**cls.usual, "again": again}), plugins=(evis(),))
            assert {a for s in said.values() for a, _ in s} == {"lowered"}, said

    def test_who_gets_which_plan(self):
        self.assertEqual({k: self.usual[k] for k in ("again", "first", "ask", "cap")}, {"again": arbiter.AGAIN_MIN_BACKOFF, "first": 8, "ask": 8, "cap": 64})

    def test_runs_that_come_again_are_found_again(self):
        """Also where the first turn behind a stop leads to a state without a kernel, or to another stop. What eight turns find, one finds for about the same price at most"""
        for name, text in (("five_states", IDLE * 25 + b"<b>"), ("dfa_skip", IDLE * 25 + b","), ("dfa_skip", IDLE * 25 + b",x,")):
            (old, new), = count(name, text * 25, other=self.libs[1])
            (_, eight), = count(name, text * 25, other=self.libs[8])
            with self.subTest(name, text=text[-3:], old=old, new=new, eight=eight):
                self.assertLess(new, 0.2 * old)
                self.assertLess(new, 1.10 * eight)

    def test_long_non_kernel_run_still_fast_forwards(self):
        """A multi-state parser that spends a long run in a state without a kernel must still fast-forward when it returns to a kernel state."""
        cases = (
            ("single", b"<" + b"a" * 1000 + b">" + IDLE * 750, 0.40),
            ("alternating", (b"<" + b"a" * 500 + b">" + IDLE * 250) * 3, 0.50),
        )
        for again, lib in self.libs.items():
            for tag, text, bound in cases:
                (old, new), = count("five_states", text, other=lib)
                with self.subTest(again=again, tag=tag, old=old, new=new):
                    self.assertLess(new, bound * old)

    def test_the_same_results(self):
        for name in t.RUNS:
            with self.subTest(name):
                self.assertGreater(t.in_process("exact", name, t.built()["plain"], self.libs[1]), 1000)


class Processor(unittest.TestCase):
    def lowered(self, name, cpu, *features):
        """What the plugin says, and the library without and with the plan, for a processor that has only a name."""
        entries = [e for e in t.built()["runs"] if e["function"] in t.RUNS]
        options = tuple(f"-Ctarget-feature={x}" for x in features)
        _, found = t.survey(name, cpu=cpu, options=options)
        prints = t.fingerprints(found)
        so, said = t.lowered(name + "-lowered", [{**e, "ir": prints[e["function"]]} for e in entries], cpu=cpu, options=options)
        return t.rustc(t.WORK / (name + "-plain"), cpu=cpu, options=options), so, said

    def test_a_processor_that_is_only_named(self):
        plain, so, said = self.lowered("v3", "x86-64-v3")
        done = {f for f, s in said.items() if any(a == "lowered" for a, _ in s)}
        self.assertEqual(done, set(t.RUNS), said)
        for name in t.RUNS:
            with self.subTest(name):
                self.assertGreater(t.in_process("exact", name, plain, so), 1000)

    def test_a_feature_that_was_taken_away(self):
        for i, (cpu, features) in enumerate((("x86-64-v3", ["-avx2"]), ("x86-64-v3", ["-avx"]), ("x86-64-v3", ["-bmi2"]), ("x86-64-v2", []))):
            with self.subTest(cpu, features=features):
                _, _, said = self.lowered(f"less{i}", cpu, *features)
                self.assertEqual([s for s in said.values() if any(a == "lowered" for a, _ in s)], [])
                self.assertTrue(said)


if __name__ == "__main__":
    unittest.main(verbosity=2)

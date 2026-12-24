#!/usr/bin/env python3
"""Tests of tools/pare_opt_synth. The classes do not depend on each other, so parts can run side by side:

    /home/micah/work/pare-ood/pare_slot.py -- python3 -B tools/test_pare_opt_synth.py [Class ...]

Everything that is not an answer of a solver is compared with the table itself, for all 256 bytes.
"""
import ctypes
import dataclasses
import json
import random
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)  # PR_SET_DUMPABLE, 0

from pare_opt_synth import answer_book as A, bench, closed_form as C, codegen as G, functions as F, program as P, proofs as R, tier2_search as T  # noqa: E402

BOTH = (frozenset({"avx2", "gfni"}), frozenset({"avx2"}))
LIBRARY = F.D1 + F.TRAIN
KERNELS = LIBRARY + [F.F(f"copy while {name}", P.IDENTITY, legal, "checked") for name, legal in F.SETS.items()]  # every way to test for legal bytes
BY_NAME = {f.name: f for f in LIBRARY}
SAT = ("sat", "sat")


def naive(program, x):
    """A program on one byte, straight from the words of the manual."""
    r = [x]
    signed = lambda v: v - 256 if v > 127 else v  # noqa: E731
    for s in program:
        op = s[0]
        if op == "k":
            r.append(s[1])
        elif op == "srl4":
            r.append(r[s[1]] // 16)
        elif op == "shuf":
            r.append(0 if r[s[2]] >= 128 else s[1][r[s[2]] % 16])
        elif op in ("aff", "inv"):
            v = r[s[3]]
            if op == "inv" and v:
                v = next(b for b in range(1, 256) if P._times(v, b) == 1)
            rows = s[1].to_bytes(8, "little")
            r.append(sum((((rows[7 - i] & v).bit_count() + (s[2] >> i)) % 2) << i for i in range(8)))
        else:
            a, b = r[s[1]], r[s[2]]
            r.append({"xor": a ^ b, "and": a & b, "or": a | b, "add": (a + b) % 256, "sub": (a - b) % 256, "subs": max(a - b, 0), "adds": min(a + b, 255), "min": min(a, b), "max": max(a, b),
                      "eq": 255 if a == b else 0, "gt": 255 if signed(a) > signed(b) else 0}[op])
    return r[-1]


def random_program(rng, steps):
    out = []
    for i in range(steps):
        a = lambda: rng.randrange(i + 1)  # noqa: E731
        kind = rng.choice(("k", "op", "op", "op", "shuf", "aff", "inv", "srl4"))
        out.append(("k", rng.randrange(256)) if kind == "k" else (rng.choice(P.OPS), a(), a()) if kind == "op" else ("shuf", rng.randbytes(16), a()) if kind == "shuf"
                   else ("srl4", a()) if kind == "srl4" else (kind, rng.getrandbits(64), rng.randrange(256), a()))
    return tuple(out)


def of_rank(rank):
    """A table that is a xor of so many products of nibble tables, and nothing simpler."""
    rng, t = random.Random(rank), bytes(256)
    for _ in range(rank):
        a, b = rng.randbytes(16), rng.randbytes(16)
        t = bytes(y ^ a[x & 15] & b[x >> 4] for x, y in enumerate(t))
    return t


def patched(kernel, at, xor):
    """The same kernel with one byte of its machine code or its data changed."""
    code = bytearray(kernel.code_bytes)
    code[at] ^= xor
    return dataclasses.replace(kernel, code_bytes=bytes(code), symbol=f"{kernel.symbol}_{at}_{xor}")


class Programs(unittest.TestCase):
    def test_meaning(self):
        rng = random.Random(1)
        for _ in range(150):
            p = random_program(rng, rng.randrange(1, 9))
            self.assertEqual(P.run(p), bytes(naive(p, x) for x in range(256)), P.text(p))
            self.assertEqual(P.parse(P.text(p)), p)
            self.assertTrue(P.well_formed(p))

    def test_each_operation_on_all_pairs(self):
        for op in P.OPS:
            for k in range(0, 256, 5):
                self.assertEqual(P.run((("k", k), (op, 0, 1))), bytes(naive((("k", k), (op, 0, 1)), x) for x in range(256)), (op, k))
                self.assertEqual(P.run((("k", k), (op, 1, 0))), bytes(naive((("k", k), (op, 1, 0)), x) for x in range(256)), (op, k))

    def test_a_check_sees_one_wrong_byte(self):
        p = C.best(F.LOWER).program
        for x in range(256):
            wrong = bytes(y ^ (i == x) for i, y in enumerate(F.LOWER))
            self.assertFalse(P.check(p, wrong))
            self.assertTrue(P.check(p, wrong, P.ALL ^ 1 << x))  # and does not look at bytes that do not count

    def test_what_is_no_program(self):
        for bad in ((("add", 0, 2),), (("k", 256),), (("shuf", bytes(15), 0),), (("aff", 1 << 64, 0, 0),), (("nonsense", 0),), (("add", -1, 0),), (("srl4", 1),), (("xor", 0, "x"),)):
            self.assertFalse(P.well_formed(bad), bad)
            self.assertFalse(P.check(bad, P.IDENTITY) if bad[0][0] != "nonsense" else False)


class Tier1(unittest.TestCase):
    def test_known_functions(self):
        """As short as in report D1 or shorter, and right. Without gfni at most what the nibble tables need."""
        for f in F.D1:
            b = C.best(f.table, f.legal)
            self.assertTrue(P.check(b.program, f.table, f.legal))
            if f.want:
                self.assertLessEqual(b.cost, f.want, f.name)
            for b in C.candidates(f.table, f.legal, BOTH[1]):
                self.assertEqual(P.features(b.program), {"avx2"}, f.name)
        verdicts = [C.best(t).verdict for t in (F.SBOX, of_rank(3), of_rank(5), BY_NAME["random permutation"].table)]
        self.assertEqual(verdicts, ["accept", "accept", "bench", "scalar"])

    def test_every_step_is_used(self):
        """A to H each give the best body of some function."""
        first = {f.name: C.best(f.table, f.legal).step for f in LIBRARY}
        first["no gfni, times 3"] = C.best(BY_NAME["times 3"].table, features=BOTH[1]).step
        self.assertEqual(set(first.values()), set("ABCDEFGH"), first)

    def test_all_seven_steps_hold_what_they_promise(self):
        rng = random.Random(2)
        xor = F.table(lambda x: (x & 15) * 7 ^ (x >> 4) * 9)
        self.assertIn("D", {b.step for b in C.candidates(xor)})
        for op in ("xor", "add", "and", "or", "min", "max"):  # any pair of tables, for all six ways to combine them
            low, high = rng.randbytes(16), rng.randbytes(16)
            t = bytes(P.SCALAR[op](low[x & 15], high[x >> 4]) for x in range(256))
            self.assertLessEqual(C.best(t).cost, 5, op)
        for _ in range(30):  # any matrix, and any matrix after the inverse
            m, c = rng.getrandbits(64), rng.randrange(256)
            self.assertEqual(C.best(P.run((("aff", m, c, 0),))).cost, 1)
            self.assertEqual(C.best(P.run((("inv", m, c, 0),))).cost, 1)
            self.assertLessEqual(C.best(P.run((("aff", m, c, 0), ("add", 0, 1)))).cost, 2)
        for op, c in (("adds", 77), ("subs", 40), ("min", 200), ("max", 3), ("add", 9)):
            self.assertEqual(C.best(P.run((("k", c), (op, 0, 1)))).cost, 1, op)
        for rank in range(1, 9):  # G never needs more than 4 R + 2
            self.assertLessEqual(C.best(of_rank(rank), features=BOTH[1]).cost, 4 * rank + 2, rank)

    def test_a_default_value(self):
        """Step H: a map that gives one value for most bytes costs the short body, the test and one or two instructions."""
        for name, most in (("hex value, 255 if bad", 8), ("base32 value, 255 if bad", 8), ("base64 value, 255 if bad", 10), ("http HEADER_CHARS", 10), ("http HEADER_CHARS_H2", 6), ("fxread fix", 8)):
            b = C.best(BY_NAME[name].table)
            self.assertLessEqual(b.cost, most, name)
            self.assertEqual(b.step, "H", name)
        rng = random.Random(9)
        for i in range(40):  # any default, any set of other bytes
            t = bytearray([rng.randrange(256)] * 256)
            for x in rng.sample(range(256), rng.randrange(1, 60)):
                t[x] = (x + 77) & 255
            for fe in BOTH:
                self.assertLessEqual(C.best(bytes(t), features=fe).cost, 13, i)  # the test for any set takes 8, and one to make it a mask

    def test_random_programs_and_random_legal_bytes(self):
        rng = random.Random(3)
        for _ in range(150):
            t = P.run(random_program(rng, rng.randrange(1, 6)))
            legal = rng.choice((P.ALL, rng.getrandbits(256), F.bits(rng.sample(range(256), rng.randrange(1, 40))), rng.getrandbits(256) & rng.getrandbits(256)))
            for fe in BOTH:
                found = C.candidates(t, legal, fe)  # raises if one of them is wrong
                self.assertTrue(found or not legal)
                self.assertEqual([b.cost for b in found], sorted(b.cost for b in found))

    def test_illegal_bytes_do_not_count(self):
        """Whatever a table says about illegal bytes, the answer is the same. And it is worth a lot."""
        rng = random.Random(4)
        for name in ("hex value, checked", "base32 value, checked", "base64 value, checked"):
            f = BY_NAME[name]
            noise = bytes(y if f.legal >> x & 1 else rng.randrange(256) for x, y in enumerate(f.table))
            self.assertEqual(C.candidates(f.table, f.legal), C.candidates(noise, f.legal))
        saved = {n: (C.best(BY_NAME[f"{n} value, 255 if bad"].table).cost, C.best(BY_NAME[f"{n} value, checked"].table, BY_NAME[f"{n} value, checked"].legal).cost) for n in ("hex", "base32", "base64")}
        self.assertTrue(all(a >= 7 and b <= 3 for a, b in saved.values()), saved)

    def test_few_legal_bytes(self):
        self.assertEqual(C.candidates(F.LOWER, 0), [])
        self.assertLessEqual(C.best(F.LOWER, 1 << 65).cost, 1)
        self.assertLessEqual(C.best(F.SBOX, 1 << 65 | 1 << 200).cost, 2)

    def test_time(self):
        """Below half a millisecond for every function. The machine is shared, so a slow run is repeated."""
        for f in LIBRARY:
            for fe in BOTH:
                self.assertTrue(any(C.nanoseconds(f.table, f.legal, fe, 40) < 500_000 for _ in range(10)), f.name)

    def test_checkers(self):
        sets = {**F.SETS, "one byte": 1 << 77, "all but one": P.ALL ^ 1 << 9, "upper half": P.ALL ^ (1 << 128) - 1, "below 32": (1 << 32) - 1, "noise": random.Random(5).getrandbits(256)}
        cheapest = {}
        for name, legal in sets.items():
            for fe in BOTH:
                found = C.checkers(legal, fe)  # each one was compared with the set, for all bytes
                self.assertTrue(found, name)
                for reading, p in found:
                    r = [naive(p, x) for x in range(256)]
                    yes = {"ones": lambda y: y == 255, "zeros": lambda y: y == 0, "sign": lambda y: y < 128}[reading]
                    self.assertEqual([yes(y) for y in r], [bool(legal >> x & 1) for x in range(256)], (name, reading))
            cheapest[name] = P.cost(C.checkers(legal)[0][1])
        self.assertEqual((cheapest["ASCII"], cheapest["JSON white space"], cheapest["digits"], cheapest["base64"]), (0, 2, 2, 5), cheapest)
        self.assertLessEqual(max(cheapest.values()), 8)
        self.assertFalse(C.checkers(P.ALL) or C.checkers(0))

    def test_a_wrong_engine_is_caught(self):
        real = C.text_of
        try:
            for line in ("A 1 aff:0102040810204080:00:0", "E 2 k:20;add:0,1", "A 0"):
                C.text_of = lambda *_, line=line: line + "\n"
                with self.assertRaises(C.Wrong):
                    C.candidates(F.LOWER)
            C.text_of = lambda *_: "ones 1 k:20;gt:0,1\n"
            with self.assertRaises(C.Wrong):
                C.checkers(F.HEXDIGITS)
        finally:
            C.text_of = real


class Tier2(unittest.TestCase):
    def test_finds_what_tier_1_has_no_form_for(self):
        r = T.search(BY_NAME["times 3"].table)
        self.assertEqual(r.body.cost, 2)
        self.assertGreater(C.best(BY_NAME["times 3"].table, features=BOTH[1]).cost, 2)
        f = BY_NAME["base64 value, checked"]
        r = T.search(f.table, f.legal)
        self.assertLess(r.body.cost, C.best(f.table, f.legal, BOTH[1]).cost)

    def test_the_same_question_has_the_same_answer(self):
        for name in ("base32 char of 0..31", "UTF-8 length"):
            f = BY_NAME[name]
            a, b = T.search(f.table, f.legal), T.search(f.table, f.legal)
            self.assertEqual(a, b)
            self.assertTrue(a.complete and a.body.cost <= T.MOST)

    def test_limits(self):
        began = time.perf_counter()
        r = T.search(BY_NAME["random permutation"].table)
        self.assertIsNone(r.body)
        self.assertLess(time.perf_counter() - began, 3 * T.SECONDS)
        self.assertLess(r.tried, T.CANDIDATES * 1.1)
        self.assertFalse(T.search(BY_NAME["random permutation"].table, seconds=0.001).complete)


class Book(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.path = Path(self.folder.name) / "book.jsonl"

    def tearDown(self):
        self.folder.cleanup()

    def test_round_trip(self):
        book = A.Book(self.path)
        got = {f.name: A.solve(f.table, f.legal, book=book) for f in LIBRARY}
        again = A.Book(self.path)
        for f in LIBRARY:
            e = again.get(f.table, f.legal)
            self.assertIsNotNone(e, f.name)
            self.assertEqual(None if got[f.name] is None else got[f.name].program, e.program)
        self.assertIsNone(got["random permutation"])  # remembered as "nothing", not looked for again
        self.assertIsNone(again.get(F.LOWER, P.ALL, BOTH[1]))  # another processor is another question

    def test_key(self):
        rng, f = random.Random(6), BY_NAME["hex value, checked"]
        noise = bytes(y if f.legal >> x & 1 else rng.randrange(256) for x, y in enumerate(f.table))
        self.assertEqual(A.key(f.table, f.legal), A.key(noise, f.legal))
        other = {A.key(f.table), A.key(f.table, f.legal), A.key(f.table, f.legal ^ 1), A.key(f.table, f.legal, BOTH[1]), A.key(F.LOWER)}
        self.assertEqual(len(other), 5)
        with self.assertRaises(ValueError):
            A.key(F.LOWER, width=16)

    def test_nothing_in_it_is_believed(self):
        book = A.Book(self.path)
        A.solve(F.LOWER, book=book)
        r = json.loads(self.path.read_text())
        wrong = {**r, "program": r["program"].replace("k:20", "k:21")}
        self.assertNotEqual(wrong, r)
        self.path.write_text(json.dumps(wrong) + "\n" + '{"key": "torn\n' + "[1]\n" + json.dumps({**r, "key": "x", "program": "bogus:1"}) + "\n")
        book = A.Book(self.path)
        self.assertEqual(book.refused, 3)
        self.assertIsNone(book.get(F.LOWER))
        self.assertTrue(P.check(A.solve(F.LOWER, book=book).program, F.LOWER))  # asked again, and written down again
        self.assertIsNotNone(A.Book(self.path).get(F.LOWER))
        with self.assertRaises(C.Wrong):
            book.put(F.UPPER, P.ALL, C.FEATURES, A.Entry(C.best(F.LOWER).program))
        needs_gfni = A.Entry(C.best(BY_NAME["bit reverse"].table).program)
        book.rows[A.key(BY_NAME["bit reverse"].table, P.ALL, BOTH[1])] = needs_gfni
        self.assertIsNone(book.get(BY_NAME["bit reverse"].table, P.ALL, BOTH[1]))

    def test_nothing_found_is_good_for_one_version(self):
        t = BY_NAME["random permutation"].table
        book = A.Book(self.path)
        book.put(t, P.ALL, C.FEATURES, A.Entry(None, version="an older engine"))
        self.assertIsNone(book.get(t))
        A.solve(t, book=book)
        self.assertEqual(book.get(t), A.Entry(None, version=C.version()))
        self.assertIsNone(A.solve(t, book=book, search=True))
        self.assertEqual(book.get(t).version, C.version() + "+2")

    def test_a_line_cut_short_spoils_only_itself(self):
        book = A.Book(self.path)
        A.solve(F.LOWER, book=book)
        with open(self.path, "ab") as f:
            f.write(b'{"key": "somebody died her')
        A.solve(F.UPPER, book=book)
        again = A.Book(self.path)
        self.assertEqual((len(again.rows), again.refused), (2, 1))

    def test_offline_answers_replace_shorter_searches(self):
        book, t = A.Book(self.path), BY_NAME["times 3"].table
        self.assertGreater(A.solve(t, P.ALL, BOTH[1], book).cost, 2)
        self.assertEqual(A.solve(t, P.ALL, BOTH[1], book, search=True).cost, 2)
        self.assertEqual(A.solve(t, P.ALL, BOTH[1], A.Book(self.path)).cost, 2)

    def test_a_hit_takes_microseconds(self):
        book = A.Book(self.path)
        for f in LIBRARY:
            A.solve(f.table, f.legal, book=book)
        best = 1.0
        for _ in range(5):
            began = time.perf_counter()
            for f in LIBRARY:
                book.get(f.table, f.legal)
            best = min(best, (time.perf_counter() - began) / len(LIBRARY))
        self.assertLess(best, 200e-6)


class Census(unittest.TestCase):
    """The census says that maps are rare. So it has to find the ones that are there."""

    def test_controls(self):
        from pare_opt_synth import census
        from pare_x86_audit import binary_check
        binary_check.compile_text("synth_controls", (ROOT / "tools/pare_opt_synth/native/controls.rs").read_text())
        out = ROOT / "target/pare-opt-synth/controls.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        rows = census.look(binary_check.OUT / "text/synth_controls/contracts", out)
        self.assertEqual(set(census.prove(out)), {"proved"})
        found = {}
        for r in rows:
            found.setdefault(r["function"].split("::")[-1], set()).add(r["group"])
            if r["group"] in ("map", "checked"):
                want = {"map_lower": F.LOWER, "map_upper_in_place": F.UPPER, "map_table": F.hexval(), "checked_hex": A.clean(F.hexval(), F.HEXDIGITS), "checked_base32": A.clean(F.value(F.B32), F.bits(F.B32)),
                        "map_reverse_bits": BY_NAME["bit reverse"].table, "map_fix_in_place": BY_NAME["fxread fix"].table}.get(r["function"].split("::")[-1])
                self.assertTrue(want is None or bytes.fromhex(r["table"]) == want, r["function"])
        for name, groups in found.items():
            kind = name.split("_")[0]
            if kind == "no":
                self.assertFalse(groups & {"map", "checked"}, (name, groups))
            else:
                self.assertIn(kind, groups, (name, groups))
        self.assertGreaterEqual(len([n for n in found if n[:3] == "map"]), 4, found)
        self.assertGreaterEqual(len([n for n in found if n[:7] == "checked"]), 4, found)

    def test_train(self):
        """The functions in `functions.py` were written down from the source. The contracts say the same, and nothing else is a map."""
        from pare_opt_synth import census
        crates = ("http", "num-bigint", "calamine", "fxread", "tiny-skia", "clap")
        folders = [ROOT / f"target/pare-census/lib/{c}/contracts" for c in crates]
        missing = [c for c, f in zip(crates, folders) if not any(f.glob("*.jsonl"))]
        if missing:
            self.skipTest(f"first: tools/pare_contract/census.py coverage {' '.join(missing)}")
        with tempfile.TemporaryDirectory() as d:
            rows = [r for f in folders for r in census.look(f, Path(d) / "rows.json") if r["group"] in ("map", "checked")]
        found = {(bytes.fromhex(r["table"]), int(r["legal"], 16)) for r in rows}
        known = {(A.clean(f.table, f.legal), f.legal): f.name for f in F.TRAIN + [BY_NAME["ASCII upper case"], BY_NAME["DNA complement"]]}
        self.assertEqual({known.get(f, "a function that is not in the list") for f in found}, set(known.values()))


class Whole(unittest.TestCase):
    def test_from_a_contract_to_a_proved_kernel(self):
        """The loops of controls.rs: compiled by rustc, captured by the plugin, proved, and run next to guard pages."""
        from pare_opt_synth import capture, synthesize
        from pare_x86_audit import binary_check
        binary_check.compile_text("synth_whole", (ROOT / "tools/pare_opt_synth/native/controls.rs").read_text())
        made, left = {}, {}
        with tempfile.TemporaryDirectory() as d:
            book = A.Book(Path(d) / "book.jsonl")
            for f in sorted((binary_check.OUT / "text/synth_whole/contracts").glob("*.jsonl")):
                for line in Path(f).read_text(encoding="utf-8").splitlines():
                    c = json.loads(line)
                    if c.get("kind") != "loop" or not c["contract_complete"]:
                        continue
                    name, r = c["metadata"]["demangled"].split("::")[-1], synthesize.from_contract(c, book=book)
                    (made if r.kernel else left)[name] = r
            for name, r in made.items():
                self.assertTrue(r.proof and capture.ALL >= r.kernel.legal, name)
                self.assertEqual(bench.exact(r.kernel, range(0, 200)), [], name)
                self.assertTrue(name.startswith(r.kernel.kind), (name, r.kernel.kind))
            self.assertIn(made["map_lower"].proof, {e.proof for e in book.rows.values()})
        self.assertGreaterEqual(len(made), 8, {n: r.why for n, r in left.items()})
        self.assertFalse([n for n in made if n.startswith("no_")])

    def test_cost_gate(self):
        from pare_opt_synth import synthesize
        r = synthesize.from_table(BY_NAME["random permutation"].table)
        self.assertIsNone(r.kernel)
        self.assertIn("26", r.why)
        r = synthesize.from_table(of_rank(5))  # 22 instructions: the clock decides, and the reason says what it saw
        self.assertTrue(r.kernel is not None or "do not win" in r.why, r.why)
        self.assertEqual(r.body.verdict, "bench")


class Proofs(unittest.TestCase):
    def test_skeletons(self):
        for kind, v in R.skeletons().items():
            self.assertTrue(v.proved, (kind, v.answers[:5], v.why))
            self.assertGreater(v.queries, 100)

    def test_every_kernel(self):
        kernels = {(f.name, len(fe)): bench.make(f, fe) for f in KERNELS for fe in BOTH}
        self.assertEqual({k.checker[0] for k in kernels.values() if k.checker}, {"ones", "zeros", "sign"})
        got = R.prove(kernels.values())
        for name, k in kernels.items():
            self.assertTrue(got[k.symbol].proved, (name, got[k.symbol].why))
            self.assertEqual(got[k.symbol].queries, 3 if k.kind == "checked" else 1)

    def test_every_program(self):
        """forall x in D: program(x) == f(x), on the program itself, tier 2 included."""
        named = {f"{f.name} {len(fe)} {b.step}": lambda b=b, f=f: R.program_claims(b.program, f.table, f.legal) for f in LIBRARY for fe in BOTH for b in C.candidates(f.table, f.legal, fe)}
        for name in ("times 3", "UTF-8 length"):
            f = BY_NAME[name]
            named[f"{name} tier 2"] = lambda f=f: R.program_claims(T.search(f.table, f.legal).body.program, f.table, f.legal)
        got = R.decide(named)
        self.assertGreater(len(got), 100)
        self.assertEqual({n: v.why for n, v in got.items() if not v.proved}, {})

    def test_wrong_programs_are_refused(self):
        """One table entry, constant, matrix bit or operation is wrong: both solvers find a byte that shows it."""
        rng, named = random.Random(7), {}
        for f in LIBRARY:
            p = C.best(f.table, f.legal).program
            if not 0 < len(p) <= 40:
                continue
            for _ in range(40):
                q, i = list(p), rng.randrange(len(p))
                s = q[i]
                q[i] = (("k", s[1] ^ 1 << rng.randrange(8)) if s[0] == "k" else ("shuf", bytes(b ^ (j == rng.randrange(16)) for j, b in enumerate(s[1])), s[2]) if s[0] == "shuf"
                        else (s[0], s[1] ^ 1 << rng.randrange(64), *s[2:]) if s[0] in P.GFNI else (rng.choice([o for o in P.OPS if o != s[0]]), *s[1:]) if s[0] in P.OPS else s)
                if P.run(tuple(q)) != P.run(p) and not P.check(tuple(q), f.table, f.legal):  # some changes change nothing
                    named[f.name] = lambda q=tuple(q), f=f: R.program_claims(q, f.table, f.legal)
                    break
        got = R.decide(named)
        self.assertGreaterEqual(len(got), 30)
        self.assertEqual({n: v.answers for n, v in got.items() if [a[1:] for a in v.answers] != [SAT]}, {})

    def test_too_many_legal_bytes_are_refused(self):
        """The two instructions for hex digits are right behind a check, and wrong without one."""
        f = BY_NAME["hex value, checked"]
        p = C.best(f.table, f.legal).program
        got = R.decide({"checked": lambda: R.program_claims(p, f.table, f.legal), "unchecked": lambda: R.program_claims(p, F.hexval())})
        self.assertTrue(got["checked"].proved)
        self.assertEqual(got["unchecked"].answers, (("body", *SAT),))

    def test_wrong_machine_code_is_refused(self):
        """One bit of a constant of the body or of the test is wrong, in the bytes of the kernel and in all lanes alike."""
        k, bad = bench.make(BY_NAME["hex value, checked"]), {}
        for home in range(k.labels[".Lc0"], len(k.code_bytes), 32):
            c = k.code_bytes[home:home + 32]
            period = next(n for n in (1, 8, 16) if c == c[:n] * (32 // n))
            for at in range(period):
                m = k
                for copy in range(at, 32, period):
                    m = patched(m, home + copy, 1 << (at + home // 32) % 8)
                bad[home, at] = m
        got = R.decide({n: lambda m=m: R.kernel_claims(m) for n, m in bad.items()})
        refused = [v for v in got.values() if not v.proved]  # the others change an entry or a bit that no legal byte looks at
        self.assertGreater(len(refused), len(got) // 3)
        self.assertTrue(all(v.answers and a[1:] == SAT for v in refused for a in v.answers), refused)
        self.assertEqual({a[0] for v in refused for a in v.answers}, {"test", "body"})

    def test_lanes(self):
        """A constant that differs in one lane only: the code still has the right operations, but not in that lane."""
        k = bench.make(BY_NAME["ASCII lower case"])
        at = k.labels[".Lc0"] + 17
        v = R.decide({"x": lambda: R.kernel_claims(patched(k, at, 1))})["x"]
        self.assertIn("lane", v.why)

    def test_wrong_skeletons_are_refused(self):
        changes = {
            "overlap of 31 bytes": ("cmp rcx, 31", "cmp rcx, 30"), "no test for overlap": ("    jb .Lmore\n    cmp rdx, 40", "    cmp rdx, 40"), "one byte too far": ("lea r9, [rdx - 32]", "lea r9, [rdx - 31]"),
            "39 are enough": ("cmp rdx, 40", "cmp rdx, 39"), "the rest is forgotten": ("mov r9, rdx\n    jmp", "mov r9, rax\n    jmp"), "one byte is skipped": ("mov byte ptr [rsi + rax], cl\n    inc rax", "mov byte ptr [rsi + rax], cl\n    add rax, 2"),
            "stores in spite of a bad byte": ("    jne .Lleave\n", ""), "a bad byte is written": ("    je .Ldone\n", ""), "the wrong way round": ("jne .Lleave", "je .Lleave"),
        }
        base, named = R.template("checked"), {}
        for name, (old, new) in changes.items():
            self.assertEqual(base.asm.count(old), 1, name)
            asm = base.asm.replace(old, new)
            code, labels = G.elf.assemble("template", asm)
            k = dataclasses.replace(base, asm=asm, code_bytes=code, labels=labels)
            self.assertNotEqual(G.outline(k), G.outline(base), name)
            named[name] = lambda k=k: R.Skeleton(k).run()
        got = R.decide(named)
        for name, v in got.items():
            self.assertFalse(v.proved, name)
            self.assertIn(SAT, [a[1:] for a in v.answers], (name, v.why))
            self.assertTrue(all(a[1:] == SAT for a in v.answers), (name, v.answers))

    def test_code_outside_the_spots_and_tables_are_compared(self):
        f = BY_NAME["base32 value, checked"]
        k = bench.make(f)
        R.outline(k)
        flags = k.labels[".Ltable"] + 256
        for at, xor in ((k.labels[".Ltable"] + 65, 1), (flags + 64, 1), (flags + 65, 1), (k.labels[".Lscalar"] + 3, 1), (k.labels[".Lloop"] + 3, 8), (k.labels[".Lleave"], 1)):
            with self.assertRaises(Exception, msg=str(at)):
                R.outline(patched(k, at, xor))
        R.outline(patched(k, k.labels[".Ltable"] + 64, 1))  # what the table says about an illegal byte is never read


class Instructions(unittest.TestCase):
    def test_against_this_processor(self):
        kernels = [bench.make(f, fe) for f in KERNELS for fe in BOTH]
        kernels += [G.kernel("map", P.run(p), P.ALL, p) for p in ((("k", 7), ("sub", 1, 0)), (("k", 7), ("subs", 1, 0)), (("k", 7), ("adds", 0, 1)), (("srl4", 0), ("eq", 0, 1)), (("inv", 0x123456789ABCDEF, 9, 0), ("or", 0, 1)))]
        used = {R.X.MNEMONIC[i.mnemonic].lower() for k in kernels for i in G.decode(k).values()}
        wanted = {"vgf2p8affineqb", "vgf2p8affineinvqb", "vpshufb", "vpaddb", "vpsubb", "vpaddusb", "vpsubusb", "vpand", "vpor", "vpxor", "vpminub", "vpmaxub", "vpcmpgtb", "vpcmpeqb", "vpsrlw", "vpmovmskb", "vptest"}
        self.assertEqual(wanted - used, set())
        r = R.against_cpu(kernels)
        self.assertEqual(r["mismatches"], [])
        self.assertGreater(r["instructions"], 30)

    def test_a_wrong_formula_is_noticed(self):
        kernels = [bench.make(BY_NAME["add 40, saturate"])]
        M, old = R.M.VPADDUSB, R.X._EXEC[R.M.VPADDUSB]
        try:
            R.X._EXEC[M] = R.X._EXEC[R.M.VPADDB]
            self.assertTrue(R.against_cpu(kernels)["mismatches"])
        finally:
            R.X._EXEC[M] = old


class Hardware(unittest.TestCase):
    """The assembled kernels, executed."""

    def kernels(self, part):
        for i, f in enumerate(KERNELS):
            if i % 3 == part:
                for fe in BOTH:
                    yield f, bench.make(f, fe)

    def run_part(self, part):
        for f, k in self.kernels(part):
            self.assertEqual(bench.exact(k), [], f.name)  # lengths 0 to 4096, guard pages on both sides, overlaps, every illegal byte

    def test_part_0(self):
        self.run_part(0)

    def test_part_1(self):
        self.run_part(1)

    def test_part_2(self):
        self.run_part(2)

    def test_random_functions(self):
        rng = random.Random(8)
        for i in range(25):
            t = P.run(random_program(rng, rng.randrange(1, 7)))
            legal = P.ALL if i % 2 else F.bits(rng.sample(range(256), rng.randrange(3, 200)))
            f = F.F(f"random {i}", t, legal, "map" if i % 2 else "checked")
            self.assertEqual(bench.exact(bench.make(f, BOTH[i % 4 // 2]), range(0, 200)), [], f.name)

    def test_the_test_can_fail(self):
        """A kernel that writes one block too much, or that has one wrong constant, does not pass."""
        k = bench.make(BY_NAME["ASCII lower case"])
        self.assertTrue(bench.exact(patched(k, k.labels[".Lc0"] + 5, 0x40), range(0, 100)))
        c = bench.make(BY_NAME["hex value, checked"])
        self.assertTrue(bench.exact(patched(c, c.labels[".Ltable"] + 256 + 48, 1), range(0, 100)))

    def test_guard_pages_guard(self):
        from pare_x86_core import model_check
        asm = bench.make(BY_NAME["bit reverse"]).asm.replace("lea r9, [rdx - 32]", "lea r9, [rdx - 31]")
        snippet = ("from pare_x86_core import elf, model_check as m\nimport ctypes\nz = ctypes.c_size_t\ncode, _ = elf.assemble('k', sys.stdin.read())\n"
                   "a, b, f = m.Arena(1), m.Arena(1), m.Executable(code, z, [z, z, z])\nprint(f.call(a.hi - 71, b.hi - 71, 71))\n")
        self.assertTrue(model_check.faulted(model_check.run_isolated(snippet, asm.encode())))
        good = model_check.run_isolated(snippet, asm.replace("- 31]", "- 32]").encode())
        self.assertEqual((good.returncode, good.stdout.strip()), (0, b"71"), good.stderr[-300:])


class Clock(unittest.TestCase):
    def test_the_loops_of_the_benchmark_agree(self):
        """Every loop that is timed computes the function first, `clock` compares them. And a kernel of one instruction beats a table by far."""
        for f in LIBRARY:
            t = bench.clock(f, bench.make(f), 1024, 3)
            self.assertEqual("native" in t, f.name not in ("gamma 1/2.2", "random permutation"), f.name)
        t = bench.clock(BY_NAME["AES S-box"], bench.make(BY_NAME["AES S-box"]), 4096, 30)
        self.assertGreater(t["native"], 3 * t["kernel"])


class Model(unittest.TestCase):
    """x86-model in AnTT."""

    def test_instructions(self):
        from pare_opt_synth import x86model
        r = x86model.check()
        self.assertEqual({n: w for kind in ("laws", "states") for n, w in r[kind].items() if w}, {})
        self.assertEqual([n for n, refused in r["spoiled"].items() if not refused], [])
        self.assertEqual((set(x86model.CASES), set(x86model.LAWS)), (set(r["states"]), set(r["laws"])))
        self.assertEqual({"none"}, {str(a) for a in r["axioms"].values()})


if __name__ == "__main__":
    unittest.main()

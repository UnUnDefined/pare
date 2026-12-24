#!/usr/bin/env python3
"""Tests of the second translator, pare_contract/independent_smt.py: is it separate, is it right, and does it see what the
first one cannot?

    python3 -B tools/test_pare_independent_smt.py [-v] [-k name]

The contracts are written by the live plugin, from sources that test_pare_contract.py also uses. At most three processes.
"""
import ast
import collections
import copy
import ctypes
import functools
import json
import os
import random
import shutil
import subprocess
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import test_pare_contract as first  # noqa: E402
from pare_contract import audit, cases, hacks, independent_smt as second, isa, laws, region, schema, solvers, verify  # noqa: E402

WORK = ROOT / "target/pare-independent-tests"
WORKERS = 3
FILE = Path(second.__file__)


def quiet():
    ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)


def value_of(s, t, ms=20000):
    """What the solver says a term without free symbols is."""
    out = s.free("out", t.w)
    said, model = second.ask_bitwuzla(s.text([second.eq(out, t)]), ms)
    assert said == "sat", said
    return model["out"]


def number(rng, w):
    return rng.choice((0, 1, (1 << w) - 1, 1 << w - 1, rng.getrandbits(w), rng.getrandbits(w) & rng.getrandbits(w), rng.randrange(min(1 << w, 70))))


# -- the bug both solvers agreed on ----------------------------------------------------------------

def old_entries(t):
    """`solvers._entries` as it was before 9f5e676: the offset of T[i - 1] starts at 2^64 - 1 and never wraps around."""
    data, n, o = t.val[1], t.w // 8, t.args[0]
    c, atoms = (o.val[0], list(zip(o.args, o.val[1]))) if o.op == "lin" else (0, [(o, 1)])
    if len(atoms) != 1 or atoms[0][0].op != "zext" or atoms[0][0].args[0].w > 12:
        return None
    (x, k), = atoms
    y = x.args[0]
    return y, [solvers.table_value(data, n, c + k * i) for i in range(1 << y.w)]


def before_that_table(rare=1234, size=4095, n=1):
    """fn f(i: u16) -> u8 { let i = i & 4095; if i == 0 { return 0; } let x = T[i - 1]; if x == 7 { panic!() } x }, where only
    T[rare] is 7. Whether the panic can happen depends on one input in 4096, so samples do not find it."""
    s = hacks.Sketch(types.SimpleNamespace(contract={"args": [{"w": 16, "ptr": False, "nonnull": False, "noundef": True, "noalias": False, "readonly": False, "dereferenceable": 0}]}, id="before"))
    values = [7 if i == rare else 1 + i % 5 for i in range(size)]
    i = s.node("trunc", 12, s.arg(0))
    x = s.table("T", values, 8 * n, i)
    e = s.effects[0]
    e["object_offset"] = s.node("add", 64, e["object_offset"], s.const(64, -n % (1 << 64)))
    e["addr"] = s.node("add", 64, s.node("global", 64, x=0), e["object_offset"])
    e["guard"] = s.node("ne", 1, i, s.const(12, 0))
    return s.contract([s.node("ite", 8 * n, e["guard"], x, s.const(8 * n, 0))], s.node("and", 1, e["guard"], s.node("eq", 1, x, s.const(8 * n, 7))))


def sketch(w=8):
    """A function of one argument, to be filled in."""
    return hacks.Sketch(types.SimpleNamespace(contract={"args": [{"w": w, "ptr": False, "nonnull": False, "noundef": True, "noalias": False, "readonly": False, "dereferenceable": 0}]}, id="sketch"))


def flagged(s, op, w, a, b, flag):
    n = s.node(op, w, a, b)
    s.nodes[n]["f"] = [flag]
    return n


def by_gate(contract, claim):
    with verify.one_builder():
        return hacks.gate(region.RegionContract(copy.deepcopy(contract)), hacks.Candidate("test", claim)).proved


class OldBug(unittest.TestCase):
    def test_a_false_proof_is_caught(self):
        contract = before_that_table()
        schema.validate(copy.deepcopy(contract))
        never = laws.DeadGuard("exit", 1, 0)
        self.assertFalse(by_gate(contract, never), "the panic can happen")
        with mock.patch.object(solvers, "_entries", old_entries), mock.patch.object(verify, "_entries", old_entries):
            verify._shared = None
            self.assertTrue(by_gate(contract, never), "with the old bug both solvers call the panic dead")
        answer, why = second.Claims(contract).check("DeadGuard", {"what": "exit", "index": 1, "value": 0})
        self.assertEqual(answer, "refuted")
        self.assertRegex(why, r"arg0 = 0x[0-9a-f]?4d3\b")  # 1235, the only input that panics

    def test_the_query_itself(self):
        """The text that both solvers got, with the old bug and without, next to the text made here."""
        with verify.one_builder() as b:
            r = verify.Region(before_that_table(), b)
            step = r.step([], None, verify.Unknowns(b))
            goal = [step.exits[1]]  # sat: it can panic
            right = solvers.smtlib(goal, True)
            with mock.patch.object(solvers, "_entries", old_entries):
                wrong = solvers.smtlib(goal, True)
        self.assertNotEqual(right, wrong)
        ask = lambda text: (second.ask_bitwuzla(text.replace("(check-sat)", ""), 20000)[0], second.ask_z3(text.replace("(check-sat)", ""), 20000))  # noqa: E731
        self.assertEqual(ask(right), ("sat", "sat"))
        self.assertEqual(ask(wrong), ("unsat", "unsat"), "both solvers, and both wrong")
        c = second.Claims(before_that_table())
        text = c.s.text([second.on(c.first.value(c.c["exits"][1]["cond"]))])
        self.assertEqual(ask(text), ("sat", "sat"))

    def test_the_same_function_without_the_rare_entry(self):
        contract = before_that_table(rare=None)
        self.assertTrue(by_gate(contract, laws.DeadGuard("exit", 1, 0)))
        self.assertEqual(second.Claims(contract).check("DeadGuard", {"what": "exit", "index": 1, "value": 0})[0], "agreed")


# -- the words themselves --------------------------------------------------------------------------

class Words(unittest.TestCase):
    def test_nothing_is_shared(self):
        names = set()
        for n in ast.walk(ast.parse(FILE.read_text())):
            if isinstance(n, ast.ImportFrom):
                self.assertEqual(n.level, 0)
                names.add(n.module)
            elif isinstance(n, ast.Import):
                names |= {a.name for a in n.names}
        self.assertLessEqual(names, {"argparse", "bitwuzla", "collections", "ctypes", "float_independent", "hashlib", "json", "multiprocessing.connection", "os", "pathlib", "re", "sys", "time", "typing", "z3"})
        alone = "import runpy, sys; runpy.run_path(sys.argv[1]); print([m for m in sys.modules if 'pare' in m or m in ('terms', 'solvers', 'verify')])"
        self.assertEqual(subprocess.run([sys.executable, "-B", "-c", alone, str(FILE)], capture_output=True, text=True, check=True).stdout.strip(), "[]")

    def test_operators(self):
        """On numbers, every operator gives what the first translator gives."""
        rng, b, seen = random.Random(5), verify.Builder(), collections.Counter()
        for op, shape in schema.OPS.items():
            for _ in range(15):
                w = rng.choice((16, 32, 64) if op == "bswap" else (1, 8, 16, 32, 64))
                r, ws = w, [w] * len(shape)
                if shape == "==":
                    r = 1
                elif shape == "1WW":
                    ws = [1, w, w]
                elif op == "trunc":
                    ws, r = [rng.choice((16, 32, 64))], rng.choice((1, 8))
                elif op in ("zext", "sext"):
                    ws, r = [rng.choice((1, 8, 16))], 32
                elif op == "crc32c":
                    ws, r = [32, rng.choice((8, 16, 32, 64))], 32
                v = [number(rng, x) for x in ws]
                if op in ("udiv", "urem", "sdiv", "srem") and not v[1]:
                    continue
                s = second.Script()
                self.assertEqual(value_of(s, second.operator(s, op, r, [second.num(x, y) for x, y in zip(ws, v)])), v[0] if op == "freeze" else b.apply(op, r, [b.const(x, y) for x, y in zip(ws, v)]).val, (op, ws, v))
                seen[op] += 1
        self.assertEqual(set(seen), set(schema.OPS))

    def test_flags(self):
        """When a flag makes a result undefined, against integers without a limit."""
        rng, signed = random.Random(6), lambda v, w: v - (v >> w - 1 << w)
        for _ in range(400):
            w, op = rng.choice((4, 8, 32, 64)), rng.choice(("add", "sub", "mul", "shl"))
            flag, x, y = rng.choice(("nuw", "nsw")), number(rng, w), number(rng, w)
            if op == "shl":
                y %= w
            p, q = (x, y) if flag == "nuw" else (signed(x, w), signed(y, w) if op != "shl" else y)
            r = {"add": lambda: p + q, "sub": lambda: p - q, "mul": lambda: p * q, "shl": lambda: p << q}[op]()
            fits = 0 <= r < 1 << w if flag == "nuw" else -(1 << w - 1) <= r < 1 << w - 1
            s = second.Script()
            self.assertEqual(value_of(s, second.bit(second.flag_holds(op, flag, w, [second.num(w, x), second.num(w, y)]))), fits, (op, flag, w, x, y))

    def test_instructions(self):
        """On numbers, every instruction gives what isa.py says, and that is compared with a processor elsewhere."""
        rng, b = random.Random(7), verify.Builder()
        byte, table = lambda: rng.randrange(256), lambda: [rng.randrange(256) for _ in range(16)]
        lane = lambda: ([32, 32], 32, {"signed": rng.random() < 0.5, "lane": rng.choice((8, None))})  # noqa: E731
        some = {
            "popcnt": lambda: ([rng.choice((8, 16, 32, 64))], 32, {}), "tzcnt": lambda: ([rng.choice((1, 8, 16, 32, 64))], 32, {}), "lzcnt": lambda: ([rng.choice((8, 16, 32, 64))], 32, {}),
            "bswap": lambda: ([32], 32, {}), "rol": lambda: rng.choice((([32, 32], 32, {}), ([64], 64, {"count": rng.randrange(64)}))), "andn": lambda: ([32, 32], 32, {}),
            "bzhi": lambda: ([rng.choice((32, 64)), rng.choice((8, 32))], 32, {}), "bextr": lambda: ([64], 64, {"start": 7, "length": 11}), "pext": lambda: ([64], 64, {"mask": rng.getrandbits(64) | 1}),
            "pdep": lambda: ([rng.choice((8, 32))], 64, {"mask": rng.getrandbits(64) | 1}), "mulx": lambda: ([64, 64], 128, {}), "abs": lambda: ([32], 32, {}), "cmov": lambda: ([1, 32, 32], 32, {}),
            "add_sat": lane, "sub_sat": lane, "min": lane, "max": lane, "pclmulqdq": lambda: rng.choice((([64, 64], 128, {}), ([64], 128, {"by": rng.getrandbits(64) | 1}))),
            "gf2p8affineqb": lambda: ([32], 32, {"matrix": [byte() for _ in range(8)], "constant": byte()}), "pshufb": lambda: ([32], 32, {"table": table(), "nibble": rng.choice((None, "low", "high"))}),
            "pshufb_pair": lambda: rng.choice((([32], 32, {"low": table(), "high": table()}), ([32], 4, {"low": table(), "high": table(), "test": True}), ([32], 32, {"low": table(), "high": table(), "hit": 9}))),
            "vpternlog": lambda: ([32] * 3, 32, {"imm": byte()}), "pmaddubsw": lambda: ([8] * 4, 32, {"weights": [rng.randrange(-64, 64) for _ in range(4)]}), "pmaddwd": lambda: ([16] * 4, 32, {}),
            "psadbw": lambda: ([8] * 8, 32, {}), "psadbw_zero": lambda: ([64], 32, {}), "pavg": lambda: ([8, 8], 8, {"down": rng.random() < 0.5}), "absdiff": lambda: ([16, 16], 16, {}),
            "any_byte_equal": lambda: rng.choice((([32, 8], 1, {}), ([32], 1, {"byte": rng.choice((0, 255))}))), "any_byte_high": lambda: ([32], 1, {}), "pmovmskb": lambda: ([32], 8, {}),
            "in_range": lambda: ([8], 1, {"lo": 10, "hi": 70, "inside": rng.random() < 0.5}), "bt": lambda: ([rng.choice((6, 8, 32))], 1, {"mask": rng.getrandbits(64) | 1}),
            "crc32": lambda: ([32, rng.choice((8, 16, 32, 64))], 32, {}), **{op: lambda: ([64], 64, {}) for op in ("blsi", "blsr", "blsmsk")}, **{op: lambda: ([32, 32], 32, {}) for op in ("paddb", "psubb")},
            **{op: lambda: ([64, 64, 1], 64, {}) for op in ("adc", "sbb")}, **{op: lambda: ([64, 64, 1], 1, {}) for op in ("adc_carry", "sbb_borrow")}}
        self.assertEqual(set(some), set(second.X86))
        for op, make in some.items():
            for _ in range(20):
                ws, w, params = make()
                v, s = [number(rng, x) for x in ws], second.Script()
                want = isa.SPECS[op](b, w, [b.const(x, y) for x, y in zip(ws, v)], **params)
                self.assertEqual(value_of(s, second.X86[op](s, w, [second.num(x, y) for x, y in zip(ws, v)], **params)), want.val, (op, ws, w, params, v))

    def test_tables(self):
        rng = random.Random(8)
        for n, size in ((1, 1), (1, 7), (2, 16), (4, 20), (8, 8), (4, 3)):
            data = rng.randbytes(size)
            for at in (*range(size + 2), (1 << 64) - 1, (1 << 64) - n):
                s = second.Script()
                want = int.from_bytes(data[at:at + n], "little") if at + n <= size else 0x5A
                self.assertEqual(value_of(s, second.table_read(s, data, n, second.num(64, at), second.num(8 * n, 0x5A))), want, (n, size, at))

    def test_no_value(self):
        """(x | 240) + 15 is x - 1 for x < 16, and an `or` that is called disjoint has no value for any other x."""
        s = sketch()
        x = s.arg(0)
        for flag, answer in (("disjoint", "agreed"), (None, "refuted")):
            y = flagged(s, "or", 8, x, s.const(8, 240), flag) if flag else s.node("or", 8, x, s.const(8, 240), z=0)
            root = s.node("slt", 1, s.node("xor", 8, s.node("add", 8, y, s.const(8, 15)), s.const(8, 128)), s.const(8, 0))
            contract = s.contract([root])
            said, why = second.Claims(contract).check("Cover", {"root": root, "leaves": [x], "op": "in_range", "params": {"lo": 1, "hi": 128, "inside": True}})
            self.assertEqual(said, answer, why)
            self.assertEqual(why == second.OPEN, flag is not None, why)

    def test_freeze(self):
        """A frozen value that the source leaves open is some value, and not what the machine would have computed."""
        for flag, answer in ((None, "agreed"), ("nsw", "refuted")):
            s = sketch()
            x, one = s.arg(0), s.const(8, 1)
            y = flagged(s, "add", 8, x, one, flag) if flag else s.node("add", 8, x, one)
            contract = s.contract([x], s.node("ne", 1, s.node("freeze", 8, y), s.node("sub", 8, x, s.const(8, 255))))
            said, why = second.Claims(contract).check("DeadGuard", {"what": "exit", "index": 1, "value": 0})
            self.assertEqual(said, answer, why)
            if flag:
                self.assertIn("arg0 = 0x7f", why)

    def test_one_step(self):
        """`one_step` says that there is an e, without a quantifier. Here all of them are tried, for every input of 3 bits."""
        for op in ("add", "xor", "or", "and", "umin", "umax", "smin", "smax", "uadd_sat", "usub_sat"):
            s, w = second.Script(), 3
            x, y, u, v = (s.free(n, w) for n in "xyuv")
            some = [second.both(second.eq(y, second.operator(s, op, w, [x, second.num(w, e)])), second.eq(v, second.operator(s, op, w, [u, second.num(w, e)]))) for e in range(1 << w)]
            self.assertEqual(second.ask_bitwuzla(s.text([f"(xor {second.one_step(s, op, x, y, u, v)} {second.either(*some)})"]), 60000)[0], "unsat", op)


# -- claims about compiled code --------------------------------------------------------------------

def deep(claim):
    return json.loads(json.dumps(hacks.in_words(claim)))


def judge(contract, claim, summary=None, requires=None):
    return second.Claims(contract).check(type(claim).__name__, deep(claim), summary, requires)


def look(job):
    """Runs in a worker: what the plug-ins prove about a region, what the second translator says about it, and what it says about
    versions of these claims that a sample contradicts."""
    file, name = job
    r = next(x for x in region.load(file) if x.id == name)
    out, rng = [], random.Random(name)
    r, proofs = hacks.discover(r)
    for p in proofs:
        claim = p.candidate.claim
        if type(claim).__name__ not in second.SAYS:
            continue
        answer = judge(r.contract, claim, json.loads(json.dumps(p.summary)), list(p.requires))
        lies = []
        for what, bad in audit.damaged(r.contract, claim, rng, 3) if type(claim) is not hacks.SameAs or not r.is_loop else ():
            try:
                shown = audit.differs(r.contract, bad.contract, 1)[0] if type(bad) is hacks.SameAs else audit.Oracle(r.contract, audit.bare(bad), 1).contradiction()
            except (KeyError, IndexError, ValueError, TypeError, ZeroDivisionError, OverflowError, schema.SchemaError, verify.Unsupported):
                continue  # it makes no sense at all
            if shown is not None:
                lies.append((what, shown, *judge(r.contract, audit.bare(bad) if type(bad) is laws.Law else bad)))
        kinds = [law["law"] for law in getattr(claim, "states", ())] if type(claim) is laws.Law else [getattr(claim, "op", getattr(claim, "what", ""))]
        out.append((type(claim).__name__, kinds, *answer, lies))
    return name, out


class Compiled(unittest.TestCase):
    SOURCES = {"laws": "LAWS_RS", "pieces": "PIECES_RS", "guards": "GUARD_RS", "codec": "CODEC_RS", "hacks": "HACK_RS"}

    @classmethod
    def setUpClass(cls):
        shutil.rmtree(WORK, ignore_errors=True)
        WORK.mkdir(parents=True)
        first.WORK = WORK
        cls.files = {name: str(first.compile_rust(name, first.HEAD + getattr(first, source), "2")) for name, source in cls.SOURCES.items()}
        jobs = [(f, r.id) for f in cls.files.values() for r in region.load(f) if r.usable and not r.contract["metadata"]["region_id"].startswith("rust_eh")]
        cls.found = [answer for _, answer in second.each(look, jobs, WORKERS)]
        assert None not in cls.found, "a worker died three times on the same region"
        cls.claims = [(name, *x) for name, some in cls.found for x in some]

    def test_true_claims_are_agreed(self):
        said = collections.Counter((says, answer) for _, says, _, answer, _, _ in self.claims)
        for name, says, kinds, answer, why, _ in self.claims:
            with self.subTest(region=name, claim=says, kinds=kinds):
                self.assertIn(answer, ("agreed", "empty", "undecided"), why)
        self.assertGreater(sum(n for (_, answer), n in said.items() if answer == "agreed"), 90, said)
        self.assertLessEqual(sum(n for (_, answer), n in said.items() if answer == "undecided"), 4, said)
        kinds = {k for _, says, some, answer, _, _ in self.claims if answer == "agreed" and says == "Law" for k in some}
        self.assertLessEqual({"lag", "reduce", "affine", "gf2", "fsm", "rounds", "carry"}, kinds)
        self.assertEqual({says for says, answer in said if answer == "agreed"}, set(second.SAYS))

    def test_false_claims_are_not(self):
        """Claims with one thing changed that a sample contradicts. A solver may give up on one, but none is agreed."""
        lies = [(name, says, *x) for name, says, _, _, _, some in self.claims for x in some]
        for name, says, what, shown, answer, why in lies:
            with self.subTest(region=name, claim=says, what=what):
                self.assertNotIn(answer, ("agreed", "empty"), f"{shown} / {why}")
        self.assertGreater(len(lies), 150)
        formed = [x for x in lies if x[4] != "unsupported"]  # an instruction with the parameters of another one says nothing
        self.assertGreater(len(formed), 0.7 * len(lies))
        self.assertGreater(sum(x[4] == "refuted" for x in formed), 0.95 * len(formed))

    def test_a_dead_worker_loses_nothing(self):
        def work(job):
            mark = WORK / f"died-{job}"
            if job == 5 or job % 4 == 0 and not mark.exists():
                mark.touch()
                os.kill(os.getpid(), 11)
            return job * job

        for f in WORK.glob("died-*"):
            f.unlink()
        self.assertEqual(sorted(second.each(work, range(20), WORKERS, rounds=3)), [(i, None if i == 5 else i * i) for i in range(20)])

    def test_command_line(self):
        file = self.files["guards"]
        rows = []
        for r in region.load(file):
            if r.usable:
                r, proofs = hacks.discover(r)
                rows.append({"crate": "test", "digest": second.digest(r.contract), "region": r.id, "kind": r.contract["kind"], "sound": True,
                             "proofs": [{"by": p.candidate.hack, "says": type(p.candidate.claim).__name__, "claim": deep(p.candidate.claim), "requires": list(p.requires), "what": p.summary} for p in proofs]})
        rows = [r for r in rows if any(p["says"] == "DeadGuard" for p in r["proofs"])]
        self.assertTrue(rows)
        ask = lambda: subprocess.run([sys.executable, "-B", str(FILE), "--workers", "1", "--says", "DeadGuard", str(WORK / "d.json"), file], capture_output=True, text=True)  # noqa: E731
        (WORK / "d.json").write_text(json.dumps(rows))
        got = ask()
        self.assertEqual(got.returncode, 0, got.stdout + got.stderr)
        next(p for p in rows[0]["proofs"] if p["says"] == "DeadGuard")["claim"]["value"] ^= 1
        (WORK / "d.json").write_text(json.dumps(rows))
        got = ask()
        self.assertEqual(got.returncode, 1)
        self.assertIn("REFUTED", got.stdout)


if __name__ == "__main__":
    quiet()
    unittest.main()

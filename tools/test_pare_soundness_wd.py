#!/usr/bin/env python3
"""Undef, poison and freeze, end to end: LLVM IR through the real `opt` and the built plugin, then through everybody who judges.

    python3 -B tools/test_pare_soundness_wd.py [Class[.test]] ...

Three things have to be true of every case in pare_alive2/cases.py: where LLVM's rules allow the panic, nobody proves that it cannot
happen, and where they do not, everybody does. The third is about old contracts: the same cases without what the plugin says about
undef now are what it wrote before, and the two judges that can tell have to refuse them.

The second half is about ir_refine.py: rewrites that are wrong are all caught, rewrites that are right are all accepted.
"""
import copy
import ctypes
import functools
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from pare_alive2 import cases, ir_refine, ll_text, noundef_gate, pipeline, rewrites  # noqa: E402
from pare_contract import hacks, independent_smt, laws, region, schema, verify  # noqa: E402

ALIVE = Path.home() / ".cache/pare-alive2/bin/alive-tv"
plugin = functools.cache(pipeline.plugin)


@functools.cache
def contracts(name, mode="full"):
    return json.dumps(pipeline.extract(cases.BY_NAME[name].ir, plugin(), mode))


def found(name, mode="full"):
    """(contract, number of the exit that panics) for every complete region of the case."""
    return pipeline.judged(json.loads(contracts(name, mode)))


def claim(contract, exit_):
    return region.RegionContract(copy.deepcopy(contract)), hacks.Candidate("test", laws.DeadGuard("exit", exit_, 0))


def nodes(contract, op):
    return [(i, n) for i, n in enumerate(contract["body"]["nodes"]) if n["op"] == op]


def before_this(contract):
    """The contract as the plugin wrote it until now: a freeze is a function of its operand, and nobody says who may be undef."""
    c = copy.deepcopy(contract)
    ns = c["body"]["nodes"]
    for n in ns:
        if n["op"] == "freeze":
            n.pop("x", None)
            while "maybe_undef" in ns[n["a"][0]].get("f", ()) or ns[n["a"][0]]["op"] == "smax" and ns[ns[n["a"][0]]["a"][1]].get("v") == str(1 << n["w"] - 1):
                n["a"] = [ns[n["a"][0]]["a"][0]]
    same = {}
    for i, n in enumerate(ns):  # equal terms were one node
        if "a" in n:
            n["a"] = [same.get(k, k) for k in n["a"]]
        first = next((j for j in range(i) if ns[j] == n), None)
        if first is not None:
            same[i] = first
    text = json.loads(json.dumps(c))
    for x in text["exits"]:
        x["cond"] = same.get(x["cond"], x["cond"])
    for xs in (text.get("args", ()), text.get("live_ins", ()), text["effects"], text["body"].get("phis", ()), (text.get("function") or {}).get("args", ())):
        for x in xs:
            x.pop("noundef", None)
    return text


class Table(unittest.TestCase):
    """The nine rows of research_d4_fast_smt_verification.md and what was found on the way, in both modes of the plugin."""

    def test_nothing_false_is_proved(self):
        for mode in pipeline.MODES:
            for c in cases.CASES:
                if c.dead:
                    continue
                with self.subTest(case=c.name, mode=mode):
                    for contract, i in found(c.name, mode):
                        self.assertFalse(hacks.gate(*claim(contract, i)).proved, f"the gate: {c.why}")
                        self.assertFalse(noundef_gate.gate(*claim(contract, i)).proved, f"noundef_gate: {c.why}")
                        self.assertNotEqual(pipeline.by_second(contract, i)[0], "agreed", f"the second translator: {c.why}")

    def test_what_is_true_is_still_proved(self):
        for mode in pipeline.MODES:
            for c in cases.CASES:
                if not c.dead:
                    continue
                with self.subTest(case=c.name, mode=mode):
                    regions = found(c.name, mode)
                    self.assertTrue(regions, "no complete contract")
                    self.assertTrue(any(hacks.gate(*claim(x, i)).proved for x, i in regions), "the gate")
                    self.assertTrue(any(pipeline.by_second(x, i)[0] == "agreed" for x, i in regions), "the second translator")
                    proofs = [p for x, i in regions for p in [noundef_gate.gate(*claim(x, i))] if p.proved]
                    self.assertTrue(proofs, "noundef_gate")
                    self.assertTrue(any(not p.requires for p in proofs), [p.requires for p in proofs])

    def test_every_row_has_both(self):
        rows = {c.row for c in cases.CASES}
        self.assertLessEqual({str(i) for i in range(1, 10)} | {"nuw", "exact", "nonnull", "insertelement", "select"}, rows)
        for row in rows:
            self.assertEqual({c.dead for c in cases.CASES if c.row == row}, {True, False}, row)

    def test_the_cases_are_llvm(self):
        """LLVM's verifier takes them all."""
        with tempfile.TemporaryDirectory(prefix="pare-wd-") as d:
            for c in cases.CASES:
                Path(d, "x.ll").write_text(c.ir)
                pipeline.tool("llvm-as", Path(d, "x.ll"), "-o", os.devnull)


class OldContracts(unittest.TestCase):
    """What came out of the plugin before this. verify.py alone believes it (that was the hole), the two others must not."""

    HOLES = ("range_arg", "range_live_in", "two_freezes_arg", "two_freezes_load", "undef_minus_itself", "undef_plus_itself", "poison_from_the_last_turn")

    def test_they_are_refused(self):
        for name in self.HOLES:
            with self.subTest(name):
                for contract, i in found(name):
                    old = before_this(contract)
                    if name.startswith("range"):
                        for x in (*old.get("args", ()), *old.get("live_ins", ())):
                            if x.get("w", old["body"]["nodes"][x.get("node", 0)]["w"]) == 8:
                                x["range"] = ["0", "100"]
                    p = noundef_gate.gate(*claim(old, i))
                    self.assertFalse(p.proved)
                    self.assertIn("undef and poison", p.reason)
                    self.assertNotEqual(pipeline.by_second(old, i)[0], "agreed")

    def test_the_hole_was_there(self):
        """Otherwise the test above says nothing."""
        proved = [name for name in ("two_freezes_arg", "two_freezes_load", "undef_minus_itself", "undef_plus_itself") if any(hacks.gate(*claim(before_this(c), i)).proved for c, i in found(name))]
        self.assertEqual(len(proved), 4, proved)


class Contract(unittest.TestCase):
    """What the plugin writes now."""

    def one(self, text, mode="full", kind=None):
        cs = [c for c in pipeline.extract(cases.PANIC + text + cases.META, plugin(), mode) if kind in (None, c["kind"])]
        self.assertTrue(cs, text)
        return cs[0]

    def test_noundef_is_always_said(self):
        for name in cases.BY_NAME:
            for c in json.loads(contracts(name)):
                if not c["contract_complete"]:
                    continue
                for x in (*c.get("live_ins", ()), *c["body"].get("phis", ()), *(e for e in c["effects"] if e["kind"] in ("load", "lut", "fn_call")), *(a for a in c.get("args", ()) if c["kind"] != "straight_block")):
                    self.assertIsInstance(x.get("noundef"), bool, (name, x))

    def test_noundef_is_right(self):
        text = """
declare noundef i8 @g(i8)
declare i8 @h(i8)
define i8 @f(i8 noundef %a, i8 %b, ptr noundef %p, ptr dereferenceable(8) %q) {
  %x = load i8, ptr %p, !noundef !1
  %y = load i8, ptr %p
  %s = add i8 %a, %b
  %t = add i8 %x, %y
  %u = add i8 %s, %t
  %z = load i8, ptr %q
  %r = add i8 %u, %z
  ret i8 %r
}
"""
        c = self.one(text)
        self.assertEqual([a["noundef"] for a in c["args"]], [True, False, True, True])
        self.assertEqual([e["noundef"] for e in c["effects"]], [True, False, False])

    def test_a_freeze_of_a_value_is_shared(self):
        """Two freezes of what cannot be undef are one term. Of what can be, each has a number."""
        for noundef in (True, False):
            c = self.one(f"define i8 @f(i8 {'noundef ' if noundef else ''}%x) {{\n  %a = freeze i8 %x\n  %b = freeze i8 %x\n  %r = sub i8 %a, %b\n  ret i8 %r\n}}\n")
            ns = c["body"]["nodes"]
            root = ns[c["exits"][0]["values"][0]]
            self.assertEqual([ns[k]["op"] for k in root["a"]], ["freeze", "freeze"])
            self.assertEqual(len(set(root["a"])), 1 if noundef else 2)
            self.assertEqual(len({ns[k].get("x") for k in root["a"]}), 1 if noundef else 2)

    def test_old_readers_understand_the_mark(self):
        """mixers.py, float_laws.py and recognize.py ask schema.unsure, and it knows nothing of maybe_undef."""
        for name in ("two_freezes_arg", "two_freezes_load", "undef_minus_itself"):
            for c, _ in found(name):
                ns = c["body"]["nodes"]
                marked = {i for i, n in nodes(c, "freeze") if "maybe_undef" in ns[n["a"][0]].get("f", ())}
                self.assertTrue(marked, name)
                self.assertLessEqual(marked, set(schema.unsure(c)), name)

    def test_a_freeze_in_a_loop_is_new_in_every_turn(self):
        """n is what the loop runs to, frozen again in every turn. Nobody may say how often it runs, unless n is a number."""
        text = """
define void @f(i64 {}%n, ptr noundef %p) {{
entry:
  br label %head
head:
  %i = phi i64 [ 0, %entry ], [ %next, %head ]
  %at = getelementptr inbounds i8, ptr %p, i64 %i
  store i8 0, ptr %at
  %next = add nuw i64 %i, 1
  %most = freeze i64 %n
  %more = icmp ult i64 %next, %most
  br i1 %more, label %head, label %done
done:
  ret void
}}
"""
        for noundef in (True, False):
            for mode in pipeline.MODES:
                c = self.one(text.format("noundef " if noundef else ""), mode, "loop")
                self.assertEqual(any(x["source"] == "term" for x in c["trip"]["counted_exits"]), noundef, c["trip"])

    def test_pointers(self):
        """align and nonnull are promises like range. A load through the pointer right at the start makes it one that can be relied on."""
        for noundef, load in ((True, False), (False, False), (False, True)):
            use = "  %r = load i8, ptr %p\n" if load else "  %i = ptrtoint ptr %p to i64\n  %r = trunc i64 %i to i8\n"
            a = self.one(f"define i8 @f(ptr {'noundef ' if noundef else ''}nonnull align 8 %p) {{\n{use}  ret i8 %r\n}}\n")["args"][0]
            holds = noundef or load
            self.assertEqual((a["noundef"], a["nonnull"], a["align"]), (holds, holds, 8 if holds else 1))
            self.assertIsInstance(a["can_be_freed"], bool)

    def test_byte_type(self):
        """LLVM 23 has bN, whose bits can be poison one by one. It is declined by name."""
        ir = "define i8 @f(ptr noundef %p) {\n  %x = load b8, ptr %p\n  %r = bitcast b8 %x to i8\n  ret i8 %r\n}\n"
        c = self.one(ir)
        self.assertFalse(c["contract_complete"])
        self.assertIn("byte_type", {u["reason"] for u in c["unaccounted"]})

    def test_a_simplified_condition_does_not_hide_poison(self):
        """`x & false` is false in the terms and poison in LLVM if x is. The freeze of it is not known to be false."""
        ir = cases.straight("i8 noundef %x", "  %s = add nsw i8 %x, 1\n  %b = icmp sgt i8 %s, 0\n  %c = and i1 %b, false\n  %bad = freeze i1 %c").replace("@f(", "@g(")
        for mode in pipeline.MODES:
            for c, i in pipeline.judged(pipeline.extract(cases.PANIC + ir, plugin(), mode)):
                self.assertFalse(hacks.gate(*claim(c, i)).proved)
                self.assertNotEqual(pipeline.by_second(c, i)[0], "agreed")

    def test_a_bit_count_keeps_its_value(self):
        """LLVM puts range(0, 9) on every ctpop by itself, which takes nothing away."""
        call = "  %m = call {}i8 @llvm.ctpop.i8(i8 %x)\n  %f = freeze i8 %m\n  %bad = icmp ugt i8 %f, 8"
        for given, dead in (("range(i8 0, 9) ", True), ("", True), ("range(i8 0, 3) ", False)):
            ir = cases.PANIC + cases.straight("i8 noundef %x", call.format(given)).replace("@f(", "@g(") + "declare i8 @llvm.ctpop.i8(i8)\n"
            self.assertEqual(any(hacks.gate(*claim(c, i)).proved for c, i in pipeline.judged(pipeline.extract(ir, plugin()))), dead, given)


class SecondTranslator(unittest.TestCase):
    """independent_smt.py on its own: it has to see all of this in the JSON without the marks."""

    def test_flags_by_brute_force(self):
        """`exact` for every pair of 4-bit numbers."""
        for op, f in (("lshr", lambda x, y: y < 4 and x % (1 << y) == 0), ("ashr", lambda x, y: y < 4 and x % (1 << y) == 0), ("udiv", lambda x, y: x % y == 0),
                      ("sdiv", lambda x, y: (x ^ 8) - 8 == ((y ^ 8) - 8) * int(((x ^ 8) - 8) / ((y ^ 8) - 8)))):
            s = independent_smt.Script()
            x, y = s.free("x", 4), s.free("y", 4)
            holds = independent_smt.flag_holds(op, "exact", 4, [x, y])
            rows = [independent_smt.both(independent_smt.eq(x, independent_smt.num(4, a)), independent_smt.eq(y, independent_smt.num(4, b))) for a in range(16) for b in range(16) if (b or op[1:] != "div") and f(a, b)]
            wrong = independent_smt.both(f"(not (= {holds} {independent_smt.either(*rows)}))", *([f"(not {independent_smt.eq(y, independent_smt.num(4, 0))})"] if op[1:] == "div" else []))
            self.assertEqual(independent_smt.ask_bitwuzla(s.text([wrong]), 20000)[0], "unsat", op)

    def test_a_range_without_noundef_is_not_used(self):
        for noundef in (True, False):
            for c, i in found("range_arg_noundef"):
                c["args"][0]["noundef"] = noundef
                self.assertEqual(pipeline.by_second(c, i)[0] == "agreed", noundef)

    def test_a_value_looked_at_twice(self):
        for noundef in (True, False):
            rules = noundef_gate.Rules()
            s, t = rules.sketch(noundef=noundef), rules.sketch(noundef=noundef)
            c, d = s.contract([s.node("shl", 8, s.arg(0), s.const(8, 1))]), t.contract([t.node("add", 8, t.arg(0), t.arg(0))])
            q = independent_smt.Claims(c)
            self.assertEqual(q.check("SameAs", {"contract": d})[0], "agreed")
            self.assertEqual(q.needs, [] if noundef else ["arg 0 is initialized"])

    def test_an_overlap(self):
        """x | 0xf0 is x + 0xf0 only where they are apart, and that has to be said unless it can be shown."""
        for apart in (True, False):
            rules = noundef_gate.Rules()
            s = rules.sketch()
            x = s.node("and", 8, s.arg(0), s.const(8, 15)) if apart else s.arg(0)
            y = rules.flagged(s, "or", x, s.const(8, 240), "disjoint")
            root = s.node("slt", 1, s.node("xor", 8, s.node("add", 8, y, s.const(8, 15)), s.const(8, 128)), s.const(8, 0))
            q = independent_smt.Claims(s.contract([root]))
            said = q.check("Cover", {"root": root, "leaves": [x], "op": "in_range", "params": {"lo": 1, "hi": 128, "inside": True}})
            self.assertEqual(said, ("agreed", independent_smt.OPEN))
            self.assertEqual(bool(q.needs), not apart, q.needs)


class Refine(unittest.TestCase):
    """The refinement checker, on rewrites whose answer is known."""

    def answers(self, right):
        for r in rewrites.REWRITES:
            if r.right == right:
                with self.subTest(r.name):
                    a = ir_refine.check(r.before, r.after, "@f")
                    self.assertEqual(a.verdict, "refines" if right else "wrong", (a.why, r.why))

    def test_every_wrong_rewrite_is_caught(self):
        self.answers(False)

    def test_every_right_rewrite_is_accepted(self):
        self.answers(True)

    def test_a_function_refines_itself(self):
        for c in cases.CASES:
            with self.subTest(c.name):
                a = ir_refine.check(c.ir, c.ir, "@" + c.name, turns=2)
                self.assertEqual(a.verdict, "refines", a.why)

    def test_what_a_false_proof_would_have_done(self):
        """Take the panic out and hand the value on: right exactly where the panic is dead."""
        import re
        done = 0
        for c in cases.CASES:
            if "define i8" not in c.ir or not re.search(r"%f = freeze i8 ", c.ir):
                continue
            before = c.ir.replace("ret i8 0", "ret i8 %f")
            after = before.replace("br i1 %bad, label %panic, label %ok", "br label %ok")
            with self.subTest(c.name):
                a = ir_refine.check(before, after, "@" + c.name)
                if c.dead:
                    self.assertEqual(a.verdict, "refines", a.why)
                elif "%g" not in c.ir:  # with two freezes the original may choose the same number twice
                    self.assertEqual(a.verdict, "wrong", (a.why, c.why))
                    done += 1
        self.assertGreater(done, 8)

    def test_the_rewrites_are_llvm(self):
        with tempfile.TemporaryDirectory(prefix="pare-wd-") as d:
            for r in rewrites.REWRITES:
                for text in (r.before, r.after):
                    Path(d, "x.ll").write_text(text)
                    pipeline.tool("llvm-as", Path(d, "x.ll"), "-o", os.devnull)

    def test_an_unknown_instruction_is_not_guessed(self):
        text = "define i8 @f(ptr noundef %p) {\n  %x = atomicrmw add ptr %p, i8 1 seq_cst\n  ret i8 %x\n}\n"
        self.assertEqual(ir_refine.check(text, text, "@f").verdict, "unsupported")
        text = "define i8 @f(ptr noundef %p) {\n  %x = load volatile i8, ptr %p\n  ret i8 %x\n}\n"
        self.assertEqual(ir_refine.check(text, text, "@f").verdict, "unsupported")

    def test_reading(self):
        m = ll_text.Module('%t = type { i8, i64, [3 x i16] }\n@s = private constant <{ [2 x i8], i16 }> <{ [2 x i8] c"a\\00", i16 -1 }>\n@e = external global i8\n')
        self.assertEqual((ll_text.offsets(m.types["%t"]), ll_text.size_of(m.types["%t"])), ([0, 8, 16, 22], 24))
        self.assertEqual(m.globals["@s"]["data"], b"a\0\xff\xff")
        self.assertIsNone(m.globals["@e"]["data"])


@unittest.skipUnless(ALIVE.exists(), "alive-tv is not built, see tools/pare_alive2/build_alive2.sh")
class Alive(unittest.TestCase):
    """The same rewrites, judged by Alive2, which shares nothing with ir_refine.py."""

    # What Alive2 lets pass. The source panics if the frozen number is 100 or more, and otherwise returns it. The rewrite returns it
    # always, so it can return 200. Alive2 asks "can the source return as well?" and "can it have the same number?" one after the
    # other, and each time the freeze may choose anew. The same with `ret` in place of the panic is one question, and it says no.
    BLIND = {"range_without_noundef"}

    def ask(self, r, turns):
        with tempfile.TemporaryDirectory(prefix="pare-wd-") as d:
            for name, text in (("a.ll", r.before), ("b.ll", r.after)):
                Path(d, name).write_text(text)
            return subprocess.run([ALIVE, "--smt-to=20000", f"--src-unroll={turns}", f"--tgt-unroll={turns}", Path(d, "a.ll"), Path(d, "b.ll")], capture_output=True, text=True).stdout

    def test_it_agrees(self):
        yes, no = "Transformation seems to be correct", "Transformation doesn't verify"
        for r in rewrites.REWRITES:
            with self.subTest(r.name):
                out = next((x for x in (self.ask(r, n) for n in (4, 2)) if yes in x or no in x), "no answer")  # it gives up on some loops with more turns
                self.assertIn(yes if r.right or r.name in self.BLIND else no, out, out[-1500:])


def load_tests(loader, tests, pattern):
    tests.addTests(loader.loadTestsFromTestCase(noundef_gate.Rules))
    return tests


if __name__ == "__main__":
    ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)
    verify.TIMEOUT_MS = max(verify.TIMEOUT_MS, 10000)
    if any(a.startswith("Rules") for a in sys.argv[1:]):
        Rules = noundef_gate.Rules
    unittest.main()

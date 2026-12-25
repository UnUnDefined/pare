#!/usr/bin/env python3
"""Tests of WG-G.2: four rules that were too strict or too generous, each with the shape that lost in the third round of Dev-84.

    python3 /home/micah/work/pare-ood/pare_slot.py --slots 2 -- python3 -B tools/test_evis_wg_g2_regressions.py [Class ...]

    Calls       a loop with a call that no turn makes is proved, whatever is wrong with the function. If a turn may make it, the loop is refused
    Cursors     copies and blocks are off unless somebody asks, and what a block costs is said
    Scans       a search wants 64 idle bytes if its test is a long one, and the copies of the turns in front of it are counted
    Reductions  an entry that costs more than a short run may pay is only worth it for 32 turns

Only `Calls` needs libevis.so.
"""
import dataclasses
import functools
import os
import shutil
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))

import test_evis_vec_plugin as T  # noqa: E402  how `opt` runs with the library
from evis_opt import _context, adapters, arbiter, vec  # noqa: E402
from evis_test_plugin import evis  # noqa: E402
from pare_opt_parsers import subset_scan  # noqa: E402
from pare_opt_x86_ext import dynout_planner, kernels, planner  # noqa: E402
from test_evis_arbiter_cli import cand  # noqa: E402  a candidate that passes every gate, to be spoiled

T.WORK = ROOT / "target/wg-g2-test" / f"work-{os.getpid()}"


def tearDownModule():
    shutil.rmtree(T.WORK, ignore_errors=True)


def failed(c):
    return [g.name for g in arbiter.gates(c) if not g.passed]


# -- calls -------------------------------------------------------------------------------------------------------------------------------

# @again has a loop, so nobody follows a call of it. @large can be followed, and is too large for the contract of the loop to have its instructions.
# %skip is 0 in every turn. The loops differ in one operand: which test decides about the call of @again.
SOURCE = """target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"
define internal i32 @again(i32 noundef %x) #1 {
entry:
  br label %loop
loop:
  %n = phi i32 [ %x, %entry ], [ %m, %loop ]
  %m = lshr i32 %n, 1
  %on = icmp ugt i32 %m, 5
  br i1 %on, label %loop, label %done
done:
  ret i32 %m
}
define internal i32 @large(i32 noundef %x0) #1 {
@ROUNDS@
  ret i32 %x@LAST@
}
@LOOPS@
attributes #0 = { nounwind "target-cpu"="x86-64-v3" }
attributes #1 = { noinline nounwind }
!0 = !{}
"""
LOOP = """define void @@NAME@(ptr noalias noundef %d, ptr noalias noundef %s, i64 noundef %n) #0 {
entry:
  %some = icmp ne i64 %n, 0
  br i1 %some, label %loop, label %end
loop:
  %i = phi i64 [ 0, %entry ], [ %next, %back ]
  %skip = phi i64 [ 0, %entry ], [ 0, %back ]
  %from = getelementptr inbounds i32, ptr %s, i64 %i
  %to = getelementptr inbounds i32, ptr %d, i64 %i
  %x = load i32, ptr %from, align 4, !noundef !0
  %w = @VALUE@
  %never = icmp ne i64 %skip, 0
  %rarely = icmp eq i32 %x, 77
  %always = icmp eq i64 %skip, 0
  br i1 %@WHEN@, label %far, label %back
far:
  %z = call i32 @again(i32 noundef %x)
  br label %back
back:
  %v = phi i32 [ %w, %loop ], [ %z, %far ]
  %v1 = xor i32 %v, 1234567
  %v2 = mul i32 %v1, 77
  %v3 = lshr i32 %v2, 5
  %v4 = xor i32 %v3, %v1
  %v5 = mul i32 %v4, 12345
  store i32 %v5, ptr %to, align 4
  %next = add nuw i64 %i, 1
  %more = icmp ult i64 %next, %n
  br i1 %more, label %loop, label %end
end:
  ret void
}"""
PLAIN, FOLLOWED = "xor i32 %x, 99", "call i32 @large(i32 noundef %x)"
WHEN = ("never", "rarely", "always")


def source(kind):
    lines, n = [], 0
    for k in range(1, 60):  # x = (x ^ x >> 7) * k'
        lines += [f"  %a{k} = lshr i32 %x{n}, 7", f"  %b{k} = xor i32 %a{k}, %x{n}", f"  %x{k} = mul i32 %b{k}, {(0x9E3779B1 * k & 0x7FFFFFFF) | 1}"]
        n = k
    loops = [LOOP.replace("@NAME@", f"{kind}_{when}").replace("@VALUE@", {"plain": PLAIN, "mixed": FOLLOWED}[kind]).replace("@WHEN@", when) for when in WHEN]
    return SOURCE.replace("@ROUNDS@", chr(10).join(lines)).replace("@LAST@", str(n)).replace("@LOOPS@", chr(10).join(loops))


@functools.lru_cache(None)
def surveyed(kind):
    """(folder of contracts, folder of the survey, what is known of the contracts, function -> its loop in the survey, function -> its contract, the module)"""
    d = T.fresh(kind)
    (d / "in.ll").write_text(source(kind))
    for x in ("contracts", "survey"):
        (d / x).mkdir()
    T.llvm("opt", f"-load-pass-plugin={evis()}", "-passes=evis-contract,evis-survey", "-disable-output", d / "in.ll",
           env={"EVIS_CONTRACT_OUT": d / "contracts", "EVIS_CONTRACT_MODE": "full", "EVIS_CONTRACT_FLAGS": "calls,undef,float,blocks,function,locs,acyclic=400", "EVIS_SURVEY": d / "survey", "EVIS_SURVEY_ENGINES": "vec"})
    ctx, (m,) = _context.load(d / "contracts"), kernels.survey(d / "survey/vec")
    return d / "contracts", d / "survey", ctx, {x["function"]: x for x in m["loops"]}, {c["metadata"]["function"]: c for c in ctx.regions if c["kind"] == "loop"}, m


def callee(contract, name):
    return next((e["callee"] for e in contract["effects"] if e["kind"] == "fn_call" and e["callee"].startswith(name)), None)


class Calls(unittest.TestCase):
    def ask(self, function, claim):
        """What `vec.inside` says about the loop of `function` if somebody claims that a turn of it is that of the loop in `claim`"""
        *_, ctx, loops, contracts, m = surveyed(function.partition("_")[0])
        x, c = loops[claim], contracts[function]
        return vec.inside(ctx.region(c), c, x["about"], m["turns"][x["turn"]]["text"])

    def test_what_is_in_the_contracts(self):
        """All of them have the call, nobody follows it, and only the plugin's own reading of the loop tells them apart. Otherwise the tests below show nothing."""
        for kind in ("plain", "mixed"):
            *_, ctx, loops, contracts, _ = surveyed(kind)
            for when in WHEN:
                c = contracts[f"{kind}_{when}"]
                self.assertTrue(c["contract_complete"])
                self.assertEqual(vec.why_not(ctx.region(c), callee(c, "again")), "a function that runs something itself")
                self.assertEqual("turn" in loops[f"{kind}_{when}"], when == "never", f"{kind}_{when}")
            self.assertEqual(callee(contracts[f"{kind}_never"], "large") is not None, kind == "mixed")
        self.assertIsNone(vec.why_not(ctx.region(contracts["mixed_never"]), callee(contracts["mixed_never"], "large")))

    def test_a_call_that_no_turn_makes(self):
        """Proved, with the evidence that `planner.check` has for any other loop, and no function is named: none is in the turn"""
        *_, loops, contracts, m = surveyed("plain")
        facts, why = self.ask("plain_never", "plain_never")
        self.assertIsNone(why)
        self.assertEqual(facts.pop("callees"), [])
        x = loops["plain_never"]
        self.assertEqual((facts, None), planner.check(contracts["plain_never"], x["about"], m["turns"][x["turn"]]["text"]))

    def test_a_call_that_some_turn_makes(self):
        """The same claim about a loop that does call it for some data, or always. The plugin would not say so, and if it did nobody would believe it."""
        for kind in ("plain", "mixed"):
            self.assertIsNone(self.ask(f"{kind}_never", f"{kind}_never")[1])
            for when in ("rarely", "always"):
                self.assertEqual(self.ask(f"{kind}_{when}", f"{kind}_never"), (None, "a turn calls something"), (kind, when))

    def test_a_call_in_every_turn(self):
        """Nobody has to ask a solver whether that one is ever made, and the reason says what is wrong with the function"""
        c = surveyed("plain")[4]["plain_rarely"]
        nodes = [*c["body"]["nodes"], {"op": "const", "w": 1, "v": "1"}]
        always = {**c, "body": {**c["body"], "nodes": nodes}, "effects": [{**e, "guard": len(nodes) - 1} if e["kind"] == "fn_call" else e for e in c["effects"]]}
        r = types.SimpleNamespace(contract=always, usable=True)
        with mock.patch.object(vec, "why_not", lambda *_: "a function that may not come back"), mock.patch.object(planner, "defined", lambda _: None), \
                mock.patch.object(planner.Check, "__init__", side_effect=AssertionError("somebody asked")):
            self.assertEqual(vec.inside(r, always, {}, "{}"), (None, "a turn calls a function that may not come back"))

    def test_one_that_is_followed_next_to_it(self):
        """The function that is in the turn is followed and named, and the other one is not"""
        facts, why = self.ask("mixed_never", "mixed_never")
        self.assertIsNone(why)
        self.assertEqual([x["function"] for x in facts["callees"]], ["large"])

    def test_what_is_followed_has_to_be_right(self):
        """Only what no turn runs may have something wrong in its contract"""
        *_, ctx, loops, contracts, m = surveyed("mixed")
        c, x = contracts["mixed_never"], loops["mixed_never"]
        at = {name: next(i for i, e in enumerate(c["effects"]) if e["kind"] == "fn_call" and e["callee"].startswith(name)) for name in ("again", "large")}
        for name, fine in (("again", True), ("large", False)):
            r = ctx.region(c)
            wrong = [f"effect {at[name]}: {callee(c, name)}: something"]
            with mock.patch.object(type(r), "_child_problems", lambda self, wrong=wrong: wrong):
                facts, why = vec.inside(r, c, x["about"], m["turns"][x["turn"]]["text"])
            self.assertEqual((facts is not None, why), (True, None) if fine else (False, f"the contract does not hold: {wrong[0]}" if vec.why_not(r, callee(c, name)) is None else why), name)

    def test_from_the_survey_to_the_candidate(self):
        """The machine code too, and by the way that a compilation takes"""
        (c,) = vec.candidates(*surveyed("plain")[:2], int(os.environ.get("EVIS_WORKERS", "1")))
        self.assertEqual(c.function, "plain_never")
        self.assertNotIn("callees", c.evidence)
        self.assertTrue(c.evidence["proofs"] and all(p["proved"] for p in c.evidence["proofs"]))

    def test_the_bar_for_functions(self):
        """What every block needs: two thirds of the uops, half if data decides, and four less. Three things are different for a turn with a function in it. If LLVM makes vectors of
        that function by itself, its uops count and not the steps of the turn. If it does not, nothing is held against the block. And what a block keeps on the stack counts for all
        of them. A call that no turn makes says nothing about the loop."""
        about = lambda inlined: {"kind": "loop", "contract_complete": True, "effects": [{"kind": "fn_call", "callee": "g"}], "metadata": {"function": "f", "header_block": 1, "inlined_calls": inlined}}  # noqa: E731
        dead, followed, inlined = ([], []), ([], [{"function": "g"}]), ([{"callee": "g"}], [])
        for (inside, callees), cost, slp, forks, stack, fine in (
                (dead, 13, None, 0, 0, True), (dead, 14, None, 0, 0, False), (dead, 13, 12, 0, 0, True),  # 12 uops are those of the function, which is not in the turn
                (followed, 13, None, 0, 0, True), (followed, 8, 12, 0, 0, True), (followed, 9, 12, 0, 0, False), (followed, 6, 9, 0, 0, False),  # 1.5x, and three less
                (inlined, 8, 12, 0, 0, True), (inlined, 9, 12, 0, 0, False), (inlined, 13, None, 0, 0, True),
                (followed, 10, None, 1, 0, True), (followed, 11, None, 1, 0, False),
                (dead, 13, None, 0, 8, True), (dead, 13, None, 0, 16, False), (followed, 8, 12, 0, 1, False)):
            c = about(inside)
            row = {"function": "f", "header": 1, "lanes": 8, "steps": 20, "forks": forks, "cost": cost, "why": "", "turn_proof": {"contract": "0" * 64, "callees": callees}}
            one = types.SimpleNamespace(make=lambda *a, row=row, **k: ([{"function": "f", "header": 1, "proof": "p"}], {"p": {"turn_proof": row["turn_proof"]}}, [row]))
            ctx = types.SimpleNamespace(regions=[c], contracts=None, region=lambda c: None, summaries={}, blackboards={})
            with mock.patch.object(vec, "after_slp", lambda t, slp=slp: slp), mock.patch.object(vec, "stacks", lambda *_, stack=stack: {("f", 1, 8): stack}), mock.patch("pare_opt_x86_ext.turns.Turn", lambda t: t):
                ((entries, evidence),) = vec.with_functions(ctx, one, None, 1, {("f", 1)}, {("f", 1): {"text"}}, lambda x: True)
            case = inside, callees, cost, slp, forks, stack
            self.assertEqual(len(entries), int(fine), case)
            if fine:  # the arbiter gets the same numbers
                want = {**({"spill_ops": stack} if stack else {}), **({"slp_uops": slp} if slp and (inside or callees) else {})}
                self.assertEqual({k: evidence[entries[0]["proof"]].get(k) for k in ("spill_ops", "slp_uops")}, {"spill_ops": None, "slp_uops": None, **want}, case)


# -- cursors -----------------------------------------------------------------------------------------------------------------------------

class Cursors(unittest.TestCase):
    NAMES = ("EVIS_DYNOUT_COMPACT", "EVIS_DYNOUT_COPIES", "EVIS_DYNOUT_BLOCKS", "EVIS_DYNOUT_PARTITION")

    def moving(self, **env):
        with _context.environment(**{**dict.fromkeys(self.NAMES), **{f"EVIS_DYNOUT_{k}": v for k, v in env.items()}}):
            return vec.moving()

    def test_switches(self):
        self.assertEqual(self.moving(), {"partition"})
        self.assertEqual(self.moving(COMPACT=0, COPIES=0, BLOCKS=0, PARTITION=0), set())
        self.assertEqual(self.moving(COMPACT=1, PARTITION=0), {"compact"})
        self.assertEqual(self.moving(COPIES=1, PARTITION=0), {"expand", "copy"})
        self.assertEqual(self.moving(BLOCKS=1, PARTITION=0), {"blocks"})
        self.assertEqual(self.moving(COMPACT=1, COPIES=1, BLOCKS=1, PARTITION=1), {"compact", "expand", "copy", "blocks", "partition"})
        for name in ("COMPACT", "COPIES", "BLOCKS", "PARTITION"):
            self.assertRaises(SystemExit, self.moving, **{name: "yes"})

    def test_nobody_is_asked(self):
        """With all of them off the planner is not even looked at"""
        with _context.environment(**{k: "0" for k in self.NAMES}), mock.patch.object(vec, "surveyed_by", side_effect=lambda ctx, survey, family, *a, **k: [] if family == "coldexit" else self.fail(family)):
            self.assertEqual(vec.later(None, None, ["x"], 1), ["x"])

    def price(self, *copies):
        code = bytes.fromhex("c5fa6f06" "c5fa7f07" "c3")  # vmovdqu xmm0, [rsi]; vmovdqu [rdi], xmm0; ret
        return dynout_planner.price({"mode": "blocks", "about": {"copies": list(copies)}}, {"blocks": [{"name": "pair"}]}, None, {"pair": code})

    def test_what_blocks_cost(self):
        for n in (1, 2, 3):
            c = self.price(*["memcpy"] * n)
            self.assertEqual((c.entry_overhead_uops, c.short_exit_uops), (2 * n, 2 * n))  # two questions about each block, which the wrong ones ask in vain
            self.assertEqual(c.kernel_uops_per_turn, (3 + 2) * n)  # and the right ones ask them too
            self.assertGreaterEqual(c.min_turns, max(16, 2 * c.breakeven))
            self.assertEqual(c.code_size_bytes, 5 * n * adapters.BYTES_PER_INSTRUCTION)

    def test_the_arbiter_can_use_that(self):
        """Loops that are known to be short are left alone. With a minimum of one turn they were not."""
        c = cand("lanes", params={"dynout": {"mode": "blocks"}}, cost=dataclasses.asdict(self.price("memcpy")))
        self.assertEqual(failed(c), [])
        self.assertEqual(failed(dataclasses.replace(c, loop=dataclasses.replace(c.loop, max_turns=15))), ["breakeven"])
        many = cand("lanes", params={"dynout": {"mode": "blocks"}}, cost=dataclasses.asdict(self.price(*["memcpy"] * 6)), loop=dict(depth=2, function_loops=1))
        self.assertEqual(failed(many), ["short_runs"])  # twelve questions in each turn of an inner loop


# -- scans -------------------------------------------------------------------------------------------------------------------------------

class Scans(unittest.TestCase):
    LOOP = dict(data_dependent_exit=True, depth=1, function_loops=4)

    def scan(self, idle, size=20, name="high", peel=9, **loop):
        cost = subset_scan.price(name, [], "none", float(adapters.SEARCH_SCALAR), subset_scan.MIN[name], peel, 1, size)
        c = cand("subset_scan", params={"class": name, "peel": peel}, cost=dataclasses.asdict(cost), loop={**self.LOOP, "idle_bytes": idle, **loop})
        (c,) = adapters._ready([c], "evis_seq", "subset_scan", (), adapters.NOTHING, lambda c: adapters.LENGTH_TEST)
        return c

    def test_how_many_bytes(self):
        self.assertEqual(arbiter.IDLE_LONG_TEST, arbiter.IDLE_MIN)
        for name in ("high", "low", "full"):
            for idle, want in ((13, ["short_runs"]), (52, ["short_runs"]), (63, ["short_runs"]), (64, []), (118, []), (221, [])):
                self.assertEqual(failed(self.scan(idle, name=name)), want, (name, idle))
        for name in sorted(arbiter.SHORT_TESTS):  # a short test is another matter, and stays as it was
            self.assertEqual((failed(self.scan(10, name=name)), failed(self.scan(9, name=name))), ([], ["short_runs"]), name)

    def test_copies_are_counted(self):
        """What stays in the function is the way to the kernel and the copies of the turn. A larger turn makes larger copies."""
        size = lambda n, peel=9: self.scan(200, size=n, peel=peel).cost.code_size_bytes  # noqa: E731
        self.assertEqual(size(40, 0), adapters.STUB)
        self.assertEqual(size(40), adapters.STUB + adapters._copies(9, 20))
        self.assertEqual(size(2), adapters.STUB + adapters._copies(9, adapters.SEARCH_SCALAR))  # no turn is smaller than that
        self.assertEqual(sorted({size(n) for n in range(10, 97, 2)}), [size(n) for n in range(10, 97, 2)])

    def test_large_copies_among_other_loops(self):
        most = arbiter.COPIES_MAX
        for n in (8, 26, 38, 50, 65, 75, 87, 96):
            c = self.scan(200, size=n)
            self.assertEqual(failed(c), ["code_size"] if c.cost.code_size_bytes > most else [], n)
            self.assertEqual(failed(dataclasses.replace(c, loop=dataclasses.replace(c.loop, function_loops=1))), [], n)  # nobody else is there to be pushed aside
            self.assertEqual(failed(self.scan(200, size=n, peel=0, data_dependent_exit=False)), [], n)  # and without copies there is nothing to count
        self.assertEqual((failed(self.scan(200, size=38)), failed(self.scan(200, size=75))), ([], ["code_size"]))

    def test_other_outlined_kernels(self):
        """Without peeled turns `code_size_bytes` is the size of a function of its own, and that is not limited"""
        self.assertEqual(failed(cand("copy", loop=dict(function_loops=5), cost=dict(code_size_bytes=4000, outlined=True, peel_turns=0, short_exit_uops=2))), [])
        self.assertEqual(failed(cand("scan", loop=dict(function_loops=5), cost=dict(code_size_bytes=arbiter.COPIES_MAX, outlined=True))), [])
        self.assertEqual(failed(cand("scan", loop=dict(function_loops=5), cost=dict(code_size_bytes=arbiter.COPIES_MAX + 1, outlined=True))), ["code_size"])


# -- reductions --------------------------------------------------------------------------------------------------------------------------

class Reductions(unittest.TestCase):
    def fold(self, entry, turns, reductions=True, **cost):
        return cand("lanes", params={"reductions": [{"op": "add", "width": 64}]} if reductions else {}, cost=dict(dict(entry_overhead_uops=entry, min_turns=turns, peel_turns=0, short_exit_uops=4), **cost))

    def test_a_heavy_entry(self):
        for entry, turns, want in ((19, 16, ["breakeven"]), (19, 31, ["breakeven"]), (19, 32, []), (13, 16, ["breakeven"]), (12, 16, []), (27, 32, []), (27, 16, ["breakeven"])):
            self.assertEqual(failed(self.fold(entry, turns)), want, (entry, turns))

    def test_others_are_as_before(self):
        self.assertEqual(failed(self.fold(19, 16, reductions=False)), [])
        self.assertEqual(failed(self.fold(24, 16, reductions=False)), [])
        self.assertEqual(failed(self.fold(25, 16, reductions=False)), ["breakeven"])
        self.assertEqual(failed(self.fold(19, 16, outlined=True)), [])


if __name__ == "__main__":
    unittest.main(verbosity=2)

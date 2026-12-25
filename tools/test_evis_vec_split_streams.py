#!/usr/bin/env python3
"""Tests of two halves of one array that are two streams, and of the way that loops take which are too short for a block. W1.

    /home/micah/work/pare-ood/pare_slot.py --slots 2 -- python3 -B tools/test_evis_vec_split_streams.py [Class ...]

    Streams     `a[i]` and `a[i + 128]` for i < 128 are two streams, and four parts of one array are four. What is only read stays together
    Refused     too many turns for the distance, or a number of turns that nobody knows: one stream as before, and no block
    Proved      contract, survey, turn and proofs with both solvers, for each of the loops. What the planner says without looking at offsets
    Broken      a block that takes the wrong half, conditions that let more turns through, halves that are nearer than the program has them: `sat` in both
    Worth       the rule of the planner as it is, at least 1.5 times fewer uops per turn, chooses three of them. The others it leaves to LLVM
    Halves      the real library rewrites the loops: the same bytes as LLVM alone, with a page behind the array, and one in front, that nobody may touch
    Lengths     every loop of the walker with 0 to 64 turns against LLVM alone, and which blocks ran. Fewer turns than lanes: nothing is computed for a block
    Clears      machine code: no vzeroupper and no ymm register on the way of a loop that is too short, and none is full at any call or return
    Sanitized   the plugin with ASan and UBSan reads and rewrites the loops of this file and of `test_evis_vec_strided_speculative.py`, and says and does the same as without

The library is the one that `test_evis_vec_plugin.py` builds: all of llvm-plugin/evis of this checkout.
"""
import json
import random
import re
import shutil
import sys
import unittest
from pathlib import Path
from unittest import mock

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import test_evis_vec_plugin as T  # noqa: E402  the library, and how `opt` runs with it
import test_evis_vec_strided as S  # noqa: E402  queries that fail, and code in front of a block
import test_evis_vec_strided_speculative as P  # noqa: E402  contracts and survey from one run
import test_evis_vec_walker as V  # noqa: E402  the loops of the walker, and both libraries of them
from pare_opt_x86_ext import machine, planner, proofs, strided_planner, strided_proofs, turns  # noqa: E402
from pare_x86_core import model_check  # noqa: E402

WORK = T.BASE / f"split-{T.WORK.name}"
once, BOTH = S.once, S.BOTH

# -- loops ----------------------------------------------------------------------------------------------------------------

SPLIT = r"""
#![crate_type = "lib"]
// Butterflies of a fixed size in one array
#[no_mangle] pub unsafe extern "C" fn fly32(a: *mut u32, _w: *mut u32) -> usize {
    for i in 0..128 { let (x, y) = (*a.add(i), *a.add(i + 128)); let t = y.wrapping_mul(0x9E37); *a.add(i) = x.wrapping_add(t); *a.add(i + 128) = x.wrapping_sub(t); }
    0
}
// One turn more than the distance. The last one reads what the first one wrote, but no block does more than 128
#[no_mangle] pub unsafe extern "C" fn edge(a: *mut u32, _w: *mut u32) -> usize {
    for i in 0..129 { let (x, y) = (*a.add(i), *a.add(i + 128)); let t = y.wrapping_mul(0x9E37); *a.add(i) = x.wrapping_add(t); *a.add(i + 128) = x.wrapping_sub(t); }
    0
}
#[no_mangle] pub unsafe extern "C" fn down(a: *mut u32, _w: *mut u32) -> usize {
    let mut i = 128;
    while i > 0 { i -= 1; let (x, y) = (*a.add(i), *a.add(i + 128)); let t = y.wrapping_mul(0x9E37); *a.add(i) = x.wrapping_add(t); *a.add(i + 128) = x.wrapping_sub(t); }
    0
}
// Complex numbers with a table of factors
#[no_mangle] pub unsafe extern "C" fn fly_f64(a: *mut [f64; 2], w: *mut [f64; 2]) -> usize {
    for i in 0..64 { let (x, y, w) = (*a.add(i), *a.add(i + 64), *w.add(i));
        let t = [y[0] * w[0] - y[1] * w[1], y[0] * w[1] + y[1] * w[0]];
        *a.add(i) = [x[0] + t[0], x[1] + t[1]]; *a.add(i + 64) = [x[0] - t[0], x[1] - t[1]]; }
    0
}
// Radix 4: four parts of one array
#[no_mangle] pub unsafe extern "C" fn four(a: *mut f32, _w: *mut f32) -> usize {
    for i in 0..64 { let (p, q, r, s) = (*a.add(i), *a.add(i + 64), *a.add(i + 128), *a.add(i + 192));
        let (b, c, d, e) = (p + r, p - r, q + s, q - s);
        *a.add(i) = b + d; *a.add(i + 64) = c + e; *a.add(i + 128) = b - d; *a.add(i + 192) = c - e; }
    0
}
// Two fields of records of 20 bytes, three others stay as they are
#[no_mangle] pub unsafe extern "C" fn fly5(a: *mut [f32; 5], _w: *mut f32) -> usize {
    for i in 0..64 { let (x, y) = (*a.add(i), *a.add(i + 64)); let t = y[1] * 0.75 - y[4] * 0.5; let u = y[1] * 0.5 + y[4] * 0.75;
        (*a.add(i))[1] = x[1] + t; (*a.add(i))[4] = x[4] + u; (*a.add(i + 64))[1] = x[1] - t; (*a.add(i + 64))[4] = x[4] - u; }
    0
}
// The first half is read, the second is written, and data ends the loop
#[no_mangle] pub unsafe extern "C" fn until(a: *mut f64, _w: *mut f64) -> usize {
    let mut i = 0;
    while i < 128 { let x = *a.add(i); if x > 1000.0 { break; } let y = x * x - 3.0; *a.add(i + 128) = (y * 0.25 + x) * (x - 7.0) + (y - x) * (y + 0.5) - x * 0.125; i += 1; }
    i
}
#[no_mangle] pub unsafe extern "C" fn until4(a: *mut f32, _w: *mut f32) -> usize {
    let mut i = 0;
    while i < 256 { let x = *a.add(i); if x > 1000.0 { break; } let y = x * x - 3.0; *a.add(i + 256) = (y * 0.25 + x) * (x - 7.0) + (y - x) * (y + 0.5) - x * 0.125; i += 1; }
    i
}
"""
WHOLE = r"""
#![crate_type = "lib"]
// Two turns more than the distance: the last turn of a block could read what its first one wrote
#[no_mangle] pub unsafe extern "C" fn close(a: *mut u32) {
    for i in 0..130 { let (x, y) = (*a.add(i), *a.add(i + 128)); let t = y.wrapping_mul(0x9E37); *a.add(i) = x.wrapping_add(t); *a.add(i + 128) = x.wrapping_sub(t); }
}
#[no_mangle] pub unsafe extern "C" fn touching(a: *mut u32) {
    for i in 0..128 { let (x, y) = (*a.add(i), *a.add(i + 100)); let t = y.wrapping_mul(0x9E37); *a.add(i) = x.wrapping_add(t); *a.add(i + 100) = x.wrapping_sub(t); }
}
#[no_mangle] pub unsafe extern "C" fn unknown(a: *mut u32, n: usize) {
    for i in 0..n { let (x, y) = (*a.add(i), *a.add(i + 128)); let t = y.wrapping_mul(0x9E37); *a.add(i) = x.wrapping_add(t); *a.add(i + 128) = x.wrapping_sub(t); }
}
// Three turns: no block is that short, and nobody has to take anything apart
#[no_mangle] pub unsafe extern "C" fn few(a: *mut u32, k: *const u32) {
    for i in 0..3 { let (x, y) = (*a.add(i), *a.add(i + 128)); let t = y.wrapping_mul(*k.add(i)); *a.add(i) = x.wrapping_add(t); *a.add(i + 128) = x.wrapping_sub(t); }
}
// Read only: one stream, however far apart
#[no_mangle] pub unsafe extern "C" fn far_reads(d: *mut u32, a: *const u32) {
    for i in 0..128 { *d.add(i) = (*a.add(i)).wrapping_mul(77) ^ *a.add(i + 128) ^ *a.add(i + 256); }
}
// Neighbours that are written: one stream whose turns write a whole step
#[no_mangle] pub unsafe extern "C" fn pairs(d: *mut u32, a: *const u32) {
    for i in 0..128 { let x = *a.add(i); *d.add(2 * i) = x.wrapping_mul(77); *d.add(2 * i + 1) = x ^ 5; }
}
"""
SOURCES = {"split": SPLIT, "whole": WHOLE}
# (step, first byte, byte behind the last, is read, is written) of each stream
STREAMS = {
    "fly32": {(4, 0, 4, True, True), (4, 512, 516, True, True)},
    "edge": {(4, 0, 4, True, True), (4, 512, 516, True, True)},
    "down": {(-4, 508, 512, True, True), (-4, 1020, 1024, True, True)},
    "fly_f64": {(16, 0, 16, True, True), (16, 1024, 1040, True, True), (16, 0, 16, True, False)},
    "four": {(4, 0, 4, True, True), (4, 256, 260, True, True), (4, 512, 516, True, True), (4, 768, 772, True, True)},
    "fly5": {(20, 4, 20, True, True), (20, 1284, 1300, True, True)},
    "until": {(8, 0, 8, True, False), (8, 1024, 1032, False, True)},
    "until4": {(4, 0, 4, True, False), (4, 1024, 1028, False, True)},
}
STRIDED = ("fly5",)  # for the prover of records with gaps
CHOSEN = ("fly5", "until", "until4")  # LLVM leaves these alone
BYTES = {"fly32": 1024, "edge": 1028, "down": 1024, "fly_f64": 2048, "four": 1024, "fly5": 2560, "until": 2048, "until4": 2048}  # of the array


@once
def compiled(name):
    path = WORK / f"{name}.rs"
    path.write_text(SOURCES[name])
    return T.pipelines(path)


@once
def surveyed(name, how="default"):
    return T.look(compiled(name)[how], T.PASSES[how], f"{name}.{how}")


@once
def found(name, how="default"):
    """{loop: (what the survey says, its turn)}"""
    return {x["function"]: (x, m["turns"].get(x.get("turn"))) for m in surveyed(name, how) for x in m["loops"]}


@once
def blocks():
    """{loop: (turn, its text, {lanes: (what the plugin says about the block, machine code)}, the conditions in front)}"""
    m, = surveyed("split")
    codes, enter, out = machine.compiled(m["blocks"]), proofs.functions(m["blocks"]), {}
    for x in m["loops"]:
        t = m["turns"][x["turn"]]
        out[x["function"]] = turns.Turn(t["text"]), t["text"], {b["lanes"]: (b, codes[b["name"]]) for b in t["blocks"] if isinstance(b, dict)}, (t["lanes"], enter[t["lanes"]["name"]])
    return out


# -- Streams, Refused ------------------------------------------------------------------------------------------------------

def shape(turn):
    return [(s["stride"], s["lo"], s["hi"], s["reads"], s["writes"]) for s in turn.streams]


class Streams(unittest.TestCase):
    def test_each_part_is_one(self):
        for how in T.PASSES:
            said = {name: x for name, x in found("split", how).items() if "turn" in x[0]}
            # The other butterflies LLVM has vectorized or unrolled before a link
            self.assertTrue(set(said) == set(STREAMS) if how == "default" else set(said) >= set(CHOSEN), said.keys())
            for name in said:
                want = STREAMS[name]
                with self.subTest(f"{how} {name}"):
                    turn = turns.Turn(said[name][1]["text"])
                    if how == "default":
                        self.assertEqual(sorted(shape(turn)), sorted(want))
                    else:  # two turns of the program may be one of the loop by now, and a step is twice as far
                        self.assertEqual(sorted(x[3:] for x in shape(turn)), sorted(x[3:] for x in want))
                    # Whether they are apart is asked when the program runs, for each two of which one is written
                    written = [i for i, s in enumerate(turn.streams) if s["writes"]]
                    pairs = {frozenset(x[:2]) for x in turn.d["apart"]}
                    self.assertLessEqual({frozenset((i, j)) for i in written for j in range(len(turn.streams)) if i != j}, pairs)

    def test_what_stays_together(self):
        said = found("whole")
        for name, count, spans in (("far_reads", 2, {(4, 0, 4), (4, 0, 1028)}), ("pairs", 2, {(8, 0, 8), (4, 0, 4)})):
            with self.subTest(name):
                turn = turns.Turn(said[name][1]["text"])
                self.assertEqual(len(turn.streams), count)
                self.assertEqual({x[:3] for x in shape(turn)}, spans)


class Refused(unittest.TestCase):
    def test_reasons(self):
        """What the plugin said before there were parts, it says about these as it did"""
        said = found("whole")
        for name in ("close", "touching", "unknown", "few"):
            if name == "few" and name not in said:
                continue  # LLVM has written the three turns down one by one
            with self.subTest(name):
                self.assertNotIn("turn", said[name][0])
                self.assertEqual(said[name][0]["why"], "writes further than a step")

    def test_nothing_is_lowered(self):
        """Also not for a plan that says so"""
        m, = surveyed("whole")
        lines = [T.entry(x["function"], m["functions"][x["function"]], x["header"], "vec_lanes", m["hook"], lanes=8, min=1, turn_sha256="0" * 64) for x in m["loops"] if "turn" not in x]
        self.assertGreaterEqual(len(lines), 3)
        out, said = T.rewrite(compiled("whole")["default"], T.PASSES["default"], "whole.all", T.plan("whole.all", lines))
        self.assertEqual({a for s in said.values() for _, a, _ in s}, {"skipped"}, said)
        self.assertNotIn("evis.fast", T.text(out))


# -- Proved ----------------------------------------------------------------------------------------------------------------

class Parts(planner.Areas):
    """An address belongs to the stream whose bytes it is in. `planner.Areas` takes the first one with this root and step, whatever the distance is, and there was only one."""

    def place(self, addr):
        b, tidy, at = self.b, self.c.tidy, self.said.at
        for k, s in enumerate(self.t.streams):
            d = tidy(b.sub(addr, b.add(at(s["root"]), b.scale(self.said.k, s["stride"]))))
            if d.op == "const" and s["lo"] <= turns.signed(d.val, 64) < s["hi"]:
                return "stream", k, turns.signed(d.val, 64)
        return super().place(addr)


def turn_of(job):
    """`planner.one_turn` with `Parts`, and without its memory: what this checker has proved must not be found by the planner as it is, whose name for the same question is the same"""
    with mock.patch.object(planner, "Areas", Parts):
        return planner.check(*job)


@once
def contracts():
    return P.both(compiled("split")["default"], "split.both")


def made(of, force=None, names=tuple(STREAMS)):
    """{loop: its row}, and the evidence, each loop from the planner that it is for"""
    rows, evidence, entries = {}, {}, []
    for make, mine in ((strided_planner.make, [n for n in names if n in STRIDED]), (planner.make, [n for n in names if n not in STRIDED])):
        e, about, some = make(*contracts(), T.JOBS, force=force, turn_of=of, only=lambda x: x["function"] in mine)
        entries += e
        evidence |= about
        rows |= {r["function"]: r for r in some if r["function"] in mine}
    return entries, evidence, rows


class Proved(unittest.TestCase):
    def test_both_solvers_prove_all_of_it(self):
        entries, evidence, rows = made(turn_of, 4)
        self.assertEqual({n: r["why"] for n, r in rows.items()}, dict.fromkeys(STREAMS, ""))
        self.assertEqual({e["function"] for e in entries}, set(STREAMS))
        for e in evidence.values():
            with self.subTest(e["function"]):
                want = {"block", "entrance", "order"} | ({"page"} if e["function"].startswith("until") else set())
                self.assertEqual({next(w for w in p["name"].split() if w in ("block", "entrance", "order", "page")) for p in e["proofs"]}, want)
                self.assertTrue(all(p["proved"] and p["queries"] for p in e["proofs"]))
                self.assertGreater(e["turn_proof"]["goals"], 0)
        print(f"\n  {len(STREAMS)} loops from contract to plan, {sum(p['queries'] for e in evidence.values() for p in e['proofs'])} queries, all unsat in both solvers", end="")

    def test_every_block(self):
        """Not only the number of lanes that the planner takes"""
        jobs = []
        for name, (turn, text, some, (head, body)) in blocks().items():
            of = strided_proofs if name in STRIDED else proofs
            one = strided_planner.one_proof if name in STRIDED else planner.one_proof
            self.assertGreaterEqual(set(some), {4, 8} if name != "fly_f64" else {4}, name)
            jobs += [(name, one, ("block", (text, *some[w]))) for w in some]
            self.assertTrue(of)
        for one in {x[1] for x in jobs}:
            mine = [(name, job) for name, x, job in jobs if x is one]
            rows = planner.each(one, [job for _, job in mine], T.JOBS, [f"block {name}" for name, _ in mine])
            self.assertEqual({(name, r["name"]): r["why"] for (name, _), r in zip(mine, rows) if not r["proved"]}, {})
        print(f"\n  {len(jobs)} blocks", end="")

    def test_the_planner_as_it_is(self):
        """`planner.Areas.place` looks at root and step only. As long as it does, nothing of this gets into a plan, and that is a refusal, never a wrong proof. When it learns to look at the
        distance, `Parts` is not needed any more and all of them are proved."""
        _, _, rows = made(planner.one_turn, 4)
        said = {r["why"] for r in rows.values()}
        self.assertIn(said, ({"a turn uses more bytes than the plugin says"}, {""}))
        print(f"\n  the planner of this checkout says: {said.pop() or 'proved'}", end="")


class Broken(unittest.TestCase):
    def failed(self, name, w, code=None, spec=None, text=None):
        turn, same, some, _ = blocks()[name]
        of = strided_proofs if name in STRIDED else proofs
        ask = of.block_queries if name in STRIDED else of._block_queries
        return S.failed(ask(turns.Turn(text or same), {**some[w][0], **(spec or {})}, code or some[w][1]))

    def test_the_wrong_half(self):
        """The pointers of both halves exchanged, or one of them one element too far: the block touches bytes that are not those of its stream, and no question is even asked"""
        for name in ("fly32", "fly5", "until"):
            code = blocks()[name][2][4][1]
            for change in ("xchg rdi, rsi", f"add rsi, {8 if name == 'until' else 4}"):
                with self.subTest(f"{name}: {change}"), machine.Z3.being(True):
                    self.assertEqual(self.failed(name, 4), {})
                    with self.assertRaises(proofs.solver.Reject):
                        self.failed(name, 4, S.in_front(code, change))

    def test_a_wrong_sum(self):
        """One addition of a block is a subtraction: both solvers find numbers for which that is not the same"""
        for name, before, after, opcode in (("fly32", "vpaddd", "vpsubd", 0xFA), ("fly5", "vaddps", "vsubps", 0x5C), ("until", "vaddpd", "vsubpd", 0x5C)):
            code = blocks()[name][2][4][1]
            seen, spoiled = 0, []
            for i in machine.decode(code):
                if str(i).startswith(before + " "):
                    at = seen + (2 if code[seen] == 0xC5 else 3)
                    spoiled.append(code[:at] + bytes([opcode]) + code[at + 1:])
                seen += i.len
            with self.subTest(name), machine.Z3.being(True):
                self.assertTrue(spoiled)
                self.assertTrue(any(str(i).startswith(after + " ") for i in machine.decode(spoiled[0])))
                self.assertIn(BOTH, self.failed(name, 4, spoiled[0]).values())

    def entrance(self, name, body=None, change=lambda d: None):
        text, (head, same) = blocks()[name][1], blocks()[name][3]
        d = json.loads(text)
        change(d)
        of = strided_proofs if name in STRIDED else proofs
        return S.failed(of.entrance_queries(turns.Turn(json.dumps(d, sort_keys=True, separators=(",", ":"))), head, body or same, True))

    def test_more_turns_than_there_are(self):
        for name, turns_ in (("fly32", 127), ("until", 127), ("four", 63)):
            body = blocks()[name][3][1]
            self.assertIn(f"i64 {turns_})", body, name)
            with self.subTest(name):
                self.assertEqual(self.entrance(name), {})
                said = self.entrance(name, body.replace(f"i64 {turns_})", f"i64 {turns_ + 200})"))
                self.assertIn(BOTH, said.values(), said)

    def test_halves_that_are_nearer(self):
        """The turn says that the second half begins earlier than the conditions in front take it to. Then these do not say that the two are apart"""
        for name in ("fly32", "until"):
            def nearer(d):
                far = max(d["streams"], key=lambda s: s["lo"])
                far["lo"], far["hi"] = far["lo"] // 2, far["lo"] // 2 + far["hi"] - far["lo"]
            with self.subTest(name):
                said = self.entrance(name, change=nearer)
                self.assertIn(BOTH, said.values(), said)

    def test_as_one_stream(self):
        """What the order of turns says about both halves in one: a turn does not write one piece of a step"""
        d = json.loads(blocks()["fly32"][1])
        d["streams"] = [{**d["streams"][0], "lo": 0, "hi": 516}, d["streams"][1]]
        d["outs"] = [{"stream": 0, "elements": sorted(e for out in d["outs"] for e in out["elements"])}]
        r = proofs.order(json.dumps(d, sort_keys=True, separators=(",", ":")))
        self.assertFalse(r["proved"])


# -- Worth -----------------------------------------------------------------------------------------------------------------

class Worth(unittest.TestCase):
    def test_the_rule(self):
        entries, evidence, rows = made(turn_of)
        self.assertEqual(strided_planner.STEADY, 1.5)
        self.assertEqual({e["function"] for e in entries}, set(CHOSEN))
        for name in CHOSEN:
            r = rows[name]
            self.assertEqual(r["why"], "")
            self.assertGreaterEqual(r["steps"], 1.5 * r["cost"], name)
        for name in set(STREAMS) - set(CHOSEN):
            self.assertEqual(rows[name]["why"], "LLVM vectorizes this loop itself", name)
        print("\n  steps per turn before, uops with a block: " + ", ".join(f"{n} {rows[n]['steps']} {rows[n]['cost']} ({rows[n]['steps'] / rows[n]['cost']:.2f}x, {rows[n]['lanes']} lanes)" for n in CHOSEN), end="")


# -- Halves ----------------------------------------------------------------------------------------------------------------

_CHILD = """
import ctypes, json, random, struct, sys
sys.path.insert(0, sys.argv[1])
from pare_x86_core import model_check
job = json.loads(sys.stdin.read())
a, w, out = model_check.Arena(1), model_check.Arena(1), []
PAGE, rng = 4096, random.Random(job["seed"])
KIND = {"fly_f64": "d", "until": "d", "four": "f", "fly5": "f", "until4": "f"}
for name, so, size, stop, front in job["runs"]:
    calls = []
    for library in (job["plain"], so):
        f = getattr(ctypes.CDLL(library), name)
        f.argtypes, f.restype = [ctypes.c_void_p, ctypes.c_void_p], ctypes.c_size_t
        calls.append(f)
    kind = KIND.get(name)
    n = struct.calcsize(kind or "I")
    data = bytearray(struct.pack(f"<{size // n}{kind}", *(rng.uniform(-9, 9) for _ in range(size // n))) if kind else rng.randbytes(size))
    if stop is not None:  # the loop ends here. It has written so many numbers of the second half, and nothing behind the last one is there
        data[stop * n:stop * n + n] = struct.pack(f"<{kind}", 1001.0)
        data = data[:size // 2 + stop * n if stop else n]
    at = 0 if front else PAGE - len(data)
    factors = struct.pack("<128d", *(rng.uniform(-1, 1) for _ in range(128)))
    print(name, stop, front, file=sys.stderr, flush=True)
    got = []
    for f in calls:
        a.write(a.lo, bytes([0xA5]) * PAGE)
        a.write(a.lo + at, bytes(data))
        w.write(w.hi - 1024, factors)
        got.append((f(a.lo + at, w.hi - 1024), a.read(a.lo, PAGE)))
    out.append([got[0] == got[1], stop is None or got[0][0] == stop, got[0][1][:at] == bytes([0xA5]) * at])
print(json.dumps(out))
"""


@once
def plain(how="default"):
    out = WORK / f"split.plain.{how}.bc"
    T.llvm("opt", f"-passes={T.PASSES[how]}", compiled("split")[how], "-o", out)
    return T.library(out)


@once
def lowered(lanes, how="default"):
    """(library, {loop with a block for so many lanes}, IR)"""
    lines, name = [], f"split.{how}.{lanes}"
    for m in surveyed("split", how):
        for x in m["loops"]:
            if "turn" in x and any(isinstance(b, dict) and b["lanes"] == lanes for b in m["turns"][x["turn"]]["blocks"]):
                lines.append(T.entry(x["function"], m["functions"][x["function"]], x["header"], "vec_lanes", m["hook"], lanes=lanes, min=1, turn_sha256=x["turn"]))
    out, said = T.rewrite(compiled("split")[how], T.PASSES[how], name, T.plan(name, lines))
    if any(a != "lowered" for s in said.values() for _, a, _ in s):
        raise AssertionError(f"{how} {lanes}: {said}")
    return T.library(out), sorted(said), T.text(out)


class Halves(unittest.TestCase):
    def test_the_same_bytes(self):
        total, names = 0, set()
        for how in T.PASSES:
            for lanes in (4, 8, 16, 32):
                so, some, _ = lowered(lanes, how)
                names |= set(some)
                runs = []
                for name in some:
                    stops = [None] * 12
                    if name.startswith("until"):
                        stops = [None, None, *range(0, 128 if name == "until" else 256)]
                    runs += [[name, str(so), BYTES[name], stop, front] for stop in stops for front in (False, True)]
                r = model_check.run_isolated(_CHILD, json.dumps({"plain": str(plain(how)), "runs": runs, "seed": lanes}).encode(), args=[str(TOOLS)])
                self.assertFalse(model_check.faulted(r), f"a page was touched that must not be: {how} {lanes} {r.stderr.decode()[-200:]}")
                self.assertEqual(r.returncode, 0, r.stderr.decode()[-2000:])
                rows = json.loads(r.stdout)
                self.assertEqual(len(rows), len(runs))
                self.assertEqual([run for run, said in zip(runs, rows) if said != [True] * 3], [])
                total += len(rows)
        self.assertEqual(names, set(STREAMS))
        print(f"\n  {total} runs of rewritten loops between two pages without access: no fault, the same bytes", end="")

    def test_a_block_is_really_used(self):
        for lanes in (4, 8):
            _, some, ir = lowered(lanes)
            for name in some:
                every = "".join(re.findall(rf"^define [^\n]*@{name}(?:\.evis[\w.]*)?\(.*?^}}", ir, re.M | re.S))
                self.assertRegex(every, rf"<{lanes} x (?:i32|i64|float|double)>|<\d+ x i8>", name)


# -- Lengths ---------------------------------------------------------------------------------------------------------------

LANES = (8, 16, 32)
COUNTED = (*V.BLOCKS, "evis.count", "evis.end", "evis.clean")  # @ran has room for eight


class Lengths(unittest.TestCase):
    def one(self, lanes):
        """All loops with 0 to 64 turns. For data of all kinds, also such that ends the loop, `V.compared` asks for the same result, the same state at every way out and the same memory."""
        with mock.patch.object(V, "BLOCKS", COUNTED):
            _, log, slow, fast, _ = V.built(lanes)
            self.assertEqual({x for x, _ in log.values()}, {"lowered"})
            self.assertEqual(set(log), set(V.every()))
            run, rng = V.Run(slow, fast), random.Random(lanes)
            for name in log:
                run.ran[:] = [0] * 8
                got = run.both(name, run.arguments(name, b"", 0, rng))
                self.assertTrue(got[0] == got[1], (name, 0))
                self.assertEqual(sum(run.ran), 0, name)
            # All of it, also calls that promise 100 turns more than data lets happen
            ran = V.compared(self, list(log), slow, fast, rng, tuple(range(1, 65)))
            self.assertEqual([k for k, (times, _) in ran.items() if not times["evis.fast"]], [])
            # And which blocks run, by the number of turns that the program asks for
            for name in log:
                for n in range(1, 65):
                    run.ran[:] = [0] * 8
                    for stop in ((), (rng.randrange(n),)):
                        kinds = V.kinds_of(n, rng.choice((0, 50, 100)), stop, rng)
                        got = run.both(name, run.arguments(name, run.data(name, kinds, rng), n, rng))
                        self.assertTrue(got[0] == got[1], (name, n))
                    times = {k: v for k, v in zip(COUNTED, run.ran) if v and k not in ("evis.top", "evis.untouched")}
                    if n < lanes:
                        self.assertEqual(times, {}, f"{name}, {n} turns")
                    elif n > lanes + 2:
                        self.assertIn("evis.count", times, f"{name}, {n} turns")
        print(f"\n  {lanes} lanes: {len(log)} loops with 0 to 64 turns, the same results. With fewer than {lanes} turns nothing was computed for a block", end="")

    def test_8(self):
        self.one(8)

    def test_16(self):
        self.one(16)

    def test_32(self):
        self.one(32)


# -- Clears ----------------------------------------------------------------------------------------------------------------

NOTE = "nop dword ptr [rax + 77]"
CLEAR = "call void @llvm.x86.avx.vzeroupper()"
ROWS = """define i64 @{name}(ptr noundef %a, i64 noundef %n, i64 noundef %m, i8 noundef %most) #0 {{
entry:
  %rows = icmp ne i64 %m, 0
  br i1 %rows, label %row, label %none
none:
  ret i64 0
row:
  %j = phi i64 [ 0, %entry ], [ %j1, %done ]
  %t = phi i32 [ 0, %entry ], [ %t1, %done ]
  %from = mul i64 %j, %n
  %q = getelementptr inbounds i8, ptr %a, i64 %from
  %some = icmp ne i64 %n, 0
  br i1 %some, label %loop, label %done
loop:
  %i = phi i64 [ 0, %row ], [ %next, %back ]
  %s = phi i32 [ 0, %row ], [ %sn, %back ]
  %px = getelementptr inbounds i8, ptr %q, i64 %i
  %x = load i8, ptr %px, align 1
  %is.bad = icmp ugt i8 %x, %most
  br i1 %is.bad, label %bad, label %back
back:
  %z = zext i8 %x to i32
  %sn = add i32 %s, %z
  %next = add nuw i64 %i, 1
  %more = icmp ult i64 %next, %n
  br i1 %more, label %loop, label %done
done:
  %sum = phi i32 [ 0, %row ], [ %sn, %back ]
  %t1 = add i32 %t, %sum
{call}  %j1 = add nuw i64 %j, 1
  %again = icmp ult i64 %j1, %m
  br i1 %again, label %row, label %end
end:
  %r = zext i32 %t1 to i64
  ret i64 %r
bad:
  ret i64 -1
}}
"""


def noted(ir):
    """The same module with a note in the machine code, an instruction that does nothing, where `evis.short` sends a loop with too few turns"""
    out = []
    for f in re.split(r"(?m)^(?=define )", ir):
        if m := re.search(r"^(evis\.short\d*):.*?\n(?:  .*\n)*?  br i1 %[\w.]+, label %[\w.]+, label %([\w.]+)", f, re.M):
            short, to = map(re.escape, m.groups())
            f = f[:m.start(2) - 1] + "%scalar.only" + f[m.end(2):]
            i = j = re.search(rf"^{to}:.*\n", f, re.M).end()
            while re.match(r"  %[\w.]+ = phi ", f[j:]):
                j = f.index("\n", j) + 1
            f = f[:i] + re.sub(rf"%{short} \]", "%scalar.only ]", f[i:j]) + f[j:]
            k = f.index("\n}\n") + 1
            f = f'{f[:k]}scalar.only:\n  call void asm sideeffect inteldialect "{NOTE}", "~{{memory}}"()\n  br label %{m[2]}\n{f[k:]}'
        out.append(f)
    return "".join(out)


def assembly(folder, name, ir):
    """What LLVM makes of it. It vectorizes nothing itself, so each ymm register is one of Engine A."""
    (folder / f"{name}.ll").write_text(ir)
    T.llvm("opt", "-passes=default<O3>", "-vectorize-loops=false", "-vectorize-slp=false", folder / f"{name}.ll", "-o", folder / f"{name}.bc")
    T.llvm("llc", "-O3", "-x86-asm-syntax=intel", folder / f"{name}.bc", "-o", folder / f"{name}.s")
    return (folder / f"{name}.s").read_text()


def ways(asm, name):
    """All ways through a function: how many notes there are, whether an upper half can be full there, how many vzeroupper and ymm registers can come behind one, and how many calls and returns a full
    one can get to"""
    body = re.search(rf"^{re.escape(name)}:.*?^\.Lfunc_end\d+:", asm, re.M | re.S)[0]
    code, order = {"": []}, [""]
    for line in body.splitlines()[1:]:
        line = line.split("#")[0].strip()
        if m := re.match(r"(\.LBB\w+):", line):
            order.append(m[1])
            code[m[1]] = []
        elif line and not line.startswith(".") and not line.endswith(":"):
            code[order[-1]].append(line)
    seen, todo, out = set(), [("", False, False)], {"notes": 0, "full at a note": 0, "vzeroupper": 0, "ymm": 0, "full at a call": 0}
    while todo:
        if (at := todo.pop()) in seen:
            continue
        seen.add(at)
        b, full, short = at
        for i in code[b]:
            op = i.split()[0]
            if op == "nop" and "77" in i:
                out["notes"] += 1
                out["full at a note"] += full
                short = True
            elif op == "vzeroupper":
                out["vzeroupper"] += short
                full = False
            elif "ymm" in i:
                out["ymm"] += short
                full = True
            elif op in ("ret", "call") or op == "jmp" and ".LBB" not in i:
                if "[" in i and op == "jmp":
                    raise AssertionError(f"{name}: a table of jumps")
                out["full at a call"] += full
                if op != "call":
                    break
            elif op == "ud2":
                break
            elif op.startswith("j"):
                todo.append((i.split()[1], full, short))
                if op == "jmp":
                    break
        else:
            todo.append((order[order.index(b) + 1], full, short))
    return {k: v for k, v in out.items() if v}


class Clears(unittest.TestCase):
    @staticmethod
    @once
    def code(lanes):
        """(folder, IR after Engine A) of all loops of the walker"""
        d, survey, *_ = V.look(f"clears{lanes}", V.module(*V.every().values()))
        ir, said, _ = V.applied(d, V.entries(survey, lanes))
        if set(said) != set(V.every()) or {x for x, _ in said.values()} != {"lowered"}:
            raise AssertionError(said)
        return d, ir

    def test_the_question(self):
        """In front of everything: a difference and a comparison for each bound. No minimum, no quotient, no call, no load. Whoever is sent away does not come by a vector or `vzeroupper`."""
        for lanes in LANES:
            _, ir = self.code(lanes)
            for name in V.every():
                with self.subTest(name, lanes=lanes):
                    code = V.Code(V.function(ir, name))
                    short, = [b for b in code.blocks if re.fullmatch(r"evis\.short\d*", b)]
                    said = "\n".join(code.blocks[short])
                    self.assertRegex(said, r"br i1 %\S+, label %evis\.(top|count)\S*, label ")
                    self.assertNotRegex(said, r"@llvm\.[us]m(in|ax)|@llvm\.\w+\.sat|div |rem |mul |load |<\d+ x |vzeroupper")
                    self.assertLessEqual(len(re.findall(r" = ", said)), 14, said)
                    self.assertIn(CLEAR, V.function(ir, name))

    def test_machine_code(self):
        for lanes in LANES:
            d, ir = self.code(lanes)
            asm = assembly(d, "noted", noted(ir))
            self.assertEqual({name: x for name in V.every() if (x := ways(asm, name)) != {"notes": 1}}, {}, lanes)
        print(f"\n  {len(V.every())} loops with {', '.join(map(str, LANES))} lanes: loops that are too short meet no ymm register and no vzeroupper, and no upper half is full at a call or return", end="")

    def test_it_would_be_seen(self):
        """Without the clears of Engine A LLVM puts its own in front of the common return, which is where a loop that is too short gets to as well. And a register that is full at a return is noticed."""
        d, ir = self.code(32)
        asm = assembly(d, "left", noted(ir.replace("  " + CLEAR, "")))
        self.assertGreater(sum("vzeroupper" in ways(asm, name) for name in V.every()), 5)
        full = re.sub(r"(?m)^\s*vzeroupper.*\n", "", assembly(d, "full", noted(ir)))
        self.assertGreater(sum("full at a call" in ways(full, name) for name in V.every()), 20)

    def test_a_loop_in_a_loop(self):
        """With a call between two rows the registers are cleared behind each row. Without one it is left to LLVM, whose constants stay in registers from row to row. No return or call ever sees a full one."""
        text = V.module(ROWS.format(name="rows", call=""), ROWS.format(name="rows_told", call="  call void @tell(i64 %j, i32 %t1) #2\n"))
        d, survey, *_ = V.look("rows", text)
        ir, said, _ = V.applied(d, V.entries(survey, 16))
        self.assertEqual(said, dict.fromkeys(("rows", "rows_told"), ("lowered", "")))
        self.assertNotIn(CLEAR, V.function(ir, "rows"))
        self.assertIn(CLEAR, V.function(ir, "rows_told"))
        asm = assembly(d, "noted", noted(ir))
        self.assertNotIn("full at a call", ways(asm, "rows"))
        self.assertEqual({k: v for k, v in ways(asm, "rows_told").items() if k.startswith("full")}, {})
        slow, fast = V.library(d, "slow", text), V.library(d, "fast", ir)
        rng, C = random.Random(3), V.ctypes
        for n in (*range(0, 40), 64, 200):
            for m in (0, 1, 2, 5):
                data = bytearray(rng.randrange(200) for _ in range(n * m))
                if data and rng.randrange(3) == 0:
                    data[rng.randrange(len(data))] = 255
                for name in ("rows", "rows_told"):
                    got = []
                    for lib in (slow, fast):
                        seen = (C.c_uint64 * 16).in_dll(lib, "seen")
                        seen[:] = [0] * 16
                        f = getattr(lib, name)
                        f.restype, f.argtypes = C.c_int64, [C.c_void_p, C.c_uint64, C.c_uint64, C.c_uint8]
                        got.append((f(bytes(data), n, m, 199), tuple(seen)))
                    self.assertEqual(got[0], got[1], (name, n, m))


# -- Sanitized -------------------------------------------------------------------------------------------------------------

class Sanitized(unittest.TestCase):
    def both(self, name, source, passes, env=lambda d: {}):
        """What `opt` writes, and its folder, without and with the sanitizers in the plugin"""
        out = []
        for label, (so, more) in (("plain", (T.evis(), {})), ("watched", V.watched())):
            d = T.fresh(f"{name}.{label}")
            r = T.llvm("opt", f"-load-pass-plugin={so}", f"-passes={passes},verify", "-S", source, "-o", d / "out.ll", env={**more, **env(d)})
            self.assertNotRegex(r.stderr, "runtime error|AddressSanitizer", name)
            out.append((re.sub(r"(?m)^(; ModuleID|source_filename).*$", "", (d / "out.ll").read_text()), d))
        self.assertEqual(out[0][0], out[1][0], name)
        return [d for _, d in out]

    def test_the_loops(self):
        done = 0
        for name, of in (("split", compiled), ("whole", compiled), ("scans", P.compiled), ("refused", P.compiled)):
            for how, passes in T.PASSES.items():
                source = of(name)[how]
                with self.subTest(f"{name} {how}"):
                    found_, mine = [], []  # what all readers of Engine A say, and what the one says that these plans are for
                    for d in self.both(f"san.{name}.{how}", source, passes, lambda d: {"EVIS_SURVEY": d / "survey", "EVIS_SURVEY_ENGINES": "vec"}):
                        files = sorted((d / "survey/vec").rglob("*.json"))
                        mine = [json.loads(f.read_text()) for f in sorted((d / "survey/vec").glob("*.json"))]
                        found_.append([{k: v for k, v in json.loads(f.read_text()).items() if k != "module"} for f in files])
                    self.assertTrue(found_[0])
                    self.assertEqual(found_[0], found_[1])
                    for i, m in enumerate(mine):  # at a link each function is a module of its own
                        for lanes in (4, 8, 32):
                            lines = [T.entry(x["function"], m["functions"][x["function"]], x["header"], "vec_lanes", m["hook"], lanes=lanes, min=1, turn_sha256=x["turn"]) for x in m["loops"] if "turn" in x]
                            if lines:
                                plan = T.plan(f"san.{name}.{how}.{i}.{lanes}", lines)
                                self.both(f"san.{name}.{how}.{i}.{lanes}", source, passes, lambda d: {"EVIS_PLAN": plan, "EVIS_LOG": d / "log"})
                                done += len(lines)
        self.assertGreater(done, 50)
        print(f"\n  {done} loops rewritten with both, the same code", end="")

    def test_constants(self):
        for i, begin in enumerate((P.EMPTY, "null", "@somewhere", f"getelementptr (i8, ptr {P.EMPTY}, i64 -9223372036854775808)", "inttoptr (i64 -1 to ptr)", "inttoptr (i32 8 to ptr)", "inttoptr (i128 340282366920938463463374607431768211455 to ptr)",
                                   "addrspacecast (ptr addrspace(270) inttoptr (i32 8 to ptr addrspace(270)) to ptr)", "undef", "poison", "getelementptr (i8, ptr @somewhere, i64 9223372036854775807)")):
            path = WORK / f"constant{i}.ll"
            path.write_text(P.SLICES.format(begin=begin))
            for passes in ("evis-survey", "default<O3>"):
                with self.subTest(begin, passes=passes):
                    self.both(f"san.constant{i}.{passes[:4]}", path, passes, lambda d: {"EVIS_SURVEY": d / "survey", "EVIS_SURVEY_ENGINES": "all"})


def setUpModule():
    machine.quiet()
    shutil.rmtree(WORK, ignore_errors=True)
    WORK.mkdir(parents=True)
    T.WORK = V.WORK = P.WORK = WORK
    T.ext.WORK = WORK / "ext"
    T.ext.WORK.mkdir()


def tearDownModule():
    shutil.rmtree(WORK, ignore_errors=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)

#!/usr/bin/env python3
"""Tests of loops over records that data can end at any turn, and of pointers that the program writes down as numbers. W1.

    /home/micah/work/pare-ood/pare_slot.py --slots 2 -- python3 -B tools/test_evis_vec_strided_speculative.py [Class ...]

    Blocks      both solvers prove every block: `block`, `entrance`, `order` and `page`. One load for each turn, of 4 or 8 bytes, and nothing wider. A load
                that reads one byte too far, or a page rule that allows one byte more, gives `sat` in both
    Guarded     the real library rewrites the loops, and they run with the last record that the loop gets to at the end of a page. Behind it is one that nobody
                may touch, although `n` says that there are more records
    Refused     what must stay as it is: records too far apart for one page, elements that overlap, backward steps, elements of 1 or 2 bytes, a block whose lowest
                byte is not read for certain
    Planned     contract, survey, proofs, plan and the loops again, from end to end
    Constants   `inttoptr (i64 8 to ptr)` is the number 8 for every reader of Engine A, as it is in the contract. Globals and other address spaces are not numbers

The library is the one that `test_evis_vec_plugin.py` builds: all of llvm-plugin/evis of this checkout.
"""
import ctypes
import json
import random
import re
import shutil
import sys
import unittest
from pathlib import Path

import iced_x86 as iced

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import test_evis_vec_plugin as T  # noqa: E402  the library, and how `opt` runs with it
import test_evis_vec_strided as S  # noqa: E402  queries that fail, and code in front of a block
from evis_test_plugin import evis  # noqa: E402
from pare_opt_x86_ext import machine, planner, proofs, strided_planner, strided_proofs, turns  # noqa: E402
from pare_x86_core import model_check  # noqa: E402

WORK = T.BASE / f"speculative-{T.WORK.name}"
once, BOTH, LANES = S.once, S.BOTH, (4, 8, 16)

# -- loops ----------------------------------------------------------------------------------------------------------------

SCANS = r"""
#![crate_type = "lib"]
// Records of 40 bytes: a sphere, and how far away it is. The first one that is too far ends the loop
#[repr(C)] pub struct Sphere { t: f64, x: f64, y: f64, z: f64, r: f64 }
#[no_mangle] pub unsafe extern "C" fn rays(d: *mut f64, s: *const Sphere, n: usize) -> usize {
    let mut i = 0;
    while i < n {
        let q = &*s.add(i);
        if q.t > 1000.0 { break; }
        let b = q.x * 0.36 + q.y * 0.48 + q.z * 0.8;
        let c = q.x * q.x + q.y * q.y + q.z * q.z - q.r * q.r;
        let e = b * b - c;
        *d.add(i) = (e.abs().sqrt() - b) / (q.t + 2.0) + (e * 0.25 - c) * (b + 3.0);
        i += 1;
    }
    i
}
// The same with numbers of 4 bytes, and steps of 20
#[no_mangle] pub unsafe extern "C" fn rays4(d: *mut f32, s: *const [f32; 5], n: usize) -> usize {
    let mut i = 0;
    while i < n {
        let q = &*s.add(i);
        if q[0] > 1000.0 { break; }
        let b = q[1] * 0.36 + q[2] * 0.48 + q[3] * 0.8;
        let c = q[1] * q[1] + q[2] * q[2] + q[3] * q[3] - q[4] * q[4];
        let e = b * b - c;
        *d.add(i) = (e.abs().sqrt() - b) / (q[0] + 2.0) + (e * 0.25 - c) * (b + 3.0);
        i += 1;
    }
    i
}
// Numbers of 4 and of 8 bytes in one record of 40
#[repr(C)] pub struct Mixed { k: f32, a: f32, x: f64, b: f32, c: f32, y: f64, z: f64 }
#[no_mangle] pub unsafe extern "C" fn mixed(d: *mut f64, s: *const Mixed, n: usize) -> usize {
    let mut i = 0;
    while i < n {
        let q = &*s.add(i);
        if q.k > 1000.0 { break; }
        *d.add(i) = q.k as f64 * q.x + q.a as f64 * q.y - q.b as f64 * q.z + q.c as f64;
        i += 1;
    }
    i
}
// Whole numbers in steps of 24, and two of them decide
#[no_mangle] pub unsafe extern "C" fn last(d: *mut u64, s: *const [u64; 3], n: usize) -> usize {
    let mut i = 0;
    while i < n {
        let q = &*s.add(i);
        if q[0] == q[1] { break; }
        *d.add(i) = q[2];
        i += 1;
    }
    i
}
"""
REFUSED = r"""
#![crate_type = "lib"]
#[no_mangle] pub unsafe extern "C" fn halves(d: *mut u16, s: *const [u16; 20], n: usize) -> usize {
    let mut i = 0;
    while i < n { let q = &*s.add(i); if q[0] == 0 { break; } *d.add(i) = q[1].wrapping_mul(3) ^ q[4]; i += 1; }
    i
}
// 4 lanes are 3 * 1000 bytes and more. No page rule of 2048 bytes lets that through
#[no_mangle] pub unsafe extern "C" fn distant(d: *mut f64, s: *const [f64; 125], n: usize) -> usize {
    let mut i = 0;
    while i < n { let q = &*s.add(i); if q[0] > 9.0 { break; } *d.add(i) = q[0] * q[3]; i += 1; }
    i
}
// Records go down. The page that is there for certain would be the wrong one
#[no_mangle] pub unsafe extern "C" fn backward(d: *mut u64, s: *const [u64; 5], n: usize) -> usize {
    let mut i = 0;
    while i < n { let q = &*s.offset(-(i as isize)); if q[0] == 0 { break; } *d.add(i) = q[0] ^ q[3]; i += 1; }
    i
}
// 8 bytes, and the next turn begins 6 further: stores meet
#[no_mangle] pub unsafe extern "C" fn overlapping(d: *mut u8, s: *const [u64; 5], n: usize) -> usize {
    let mut i = 0;
    while i < n { let q = &*s.add(i); if q[0] == 0 { break; } (d.add(6 * i) as *mut u64).write_unaligned(q[0] ^ q[3]); i += 1; }
    i
}
// It writes into what it reads
#[no_mangle] pub unsafe extern "C" fn in_place(s: *mut [u64; 5], n: usize) -> usize {
    let mut i = 0;
    while i < n { let q = &mut *s.add(i); if q[0] == 0 { break; } q[3] = q[0] ^ q[4]; i += 1; }
    i
}
// The test reads byte 24 and later. Only a turn that goes on reads byte 0, which may be in the page before
#[no_mangle] pub unsafe extern "C" fn low_later(d: *mut f64, s: *const [f64; 5], n: usize) -> usize {
    let mut i = 0;
    while i < n { let q = &*s.add(i); if q[3] > 9.0 { break; } *d.add(i) = q[0] * q[3]; i += 1; }
    i
}
"""
SOURCES = {"scans": SCANS, "refused": REFUSED}
NAMES = ("rays", "rays4", "mixed", "last")
RECORD = {"rays": (40, 8, 8), "rays4": (20, 4, 4), "mixed": (40, 8, 4), "last": (24, 8, 16)}  # bytes of a record, of what is written, and those that the last turn of all reads before it leaves


@once
def compiled(name):
    path = WORK / f"{name}.rs"
    path.write_text(SOURCES[name])
    return T.pipelines(path)


@once
def surveyed(name, how="default"):
    return T.look(compiled(name)[how], T.PASSES[how], f"{name}.{how}")


@once
def blocks():
    """{loop: (turn, its text, {lanes: (what the plugin says about the block, machine code)}, the conditions in front)}"""
    out = {}
    m, = surveyed("scans")
    codes, enter = machine.compiled(m["blocks"]), proofs.functions(m["blocks"])
    for x in m["loops"]:
        t = m["turns"][x["turn"]]
        out[x["function"]] = turns.Turn(t["text"]), t["text"], {b["lanes"]: (b, codes[b["name"]]) for b in t["blocks"] if isinstance(b, dict)}, (t["lanes"], enter[t["lanes"]["name"]])
    return out


@once
def plain(name, how="default"):
    out = WORK / f"{name}.plain.{how}.bc"
    T.llvm("opt", f"-passes={T.PASSES[how]}", compiled(name)[how], "-o", out)
    return T.library(out)


@once
def lowered(lanes, how="default"):
    chosen = T.entries(surveyed("scans", how), T.HOOK[how], lanes=lanes, min=1)
    out, said = T.rewrite(compiled("scans")[how], T.PASSES[how], f"scans.{how}.{lanes}", T.plan(f"scans.{how}.{lanes}", chosen))
    if set(said) != set(NAMES) or any(a != "lowered" for s in said.values() for _, a, _ in s):
        raise AssertionError(f"{how} {lanes}: {said}")
    return T.library(out), T.text(out)


# -- Blocks ----------------------------------------------------------------------------------------------------------------

def loads(code, base):
    """[(mnemonic, offset, bytes)] of everything that is loaded relative to this register"""
    out, info = [], iced.InstructionInfoFactory()
    for i in machine.decode(code):
        for m in info.info(i).used_memory():
            if m.base == base and m.access in (iced.OpAccess.READ, iced.OpAccess.COND_READ, iced.OpAccess.READ_WRITE):
                out.append((i.mnemonic, turns.signed(m.displacement, 64), iced.MemorySizeExt.size(m.memory_size)))
    return out


@once
def way(name, w):
    """How exactly `proofs.conclude_block` has to look at floating point to prove this block: with all lemmas, with those that keep values, or bit for bit"""
    turn, _, some, _ = blocks()[name]
    for loose in (True, "value", False):
        with machine.Z3.being(loose):
            if not S.failed(strided_proofs.block_queries(turn, *some[w])):
                return loose
    raise AssertionError(f"{name} {w} is not proved")


def answers(name, w, change=None, code=None):
    """The queries that are not proved any more when something about the block is changed"""
    turn, _, some, _ = blocks()[name]
    spec, good = some[w]
    with machine.Z3.being(way(name, w)):
        return S.failed(strided_proofs.block_queries(turn, {**spec, **(change or {})}, code or good))


class Blocks(unittest.TestCase):
    def test_the_shape(self):
        """All four loops have a block for 4, 8 and 16 turns. One stream is read, in steps of a whole record, and it is the one that the page rule is about."""
        self.assertEqual(set(blocks()), set(NAMES))
        for name, (turn, _, some, _) in blocks().items():
            with self.subTest(name):
                self.assertLessEqual(set(LANES), set(some))
                k = turn.d["paged"][0]
                self.assertEqual((turn.streams[k]["stride"], turn.streams[k]["writes"]), (RECORD[name][0], False))
                self.assertTrue(turn.d["stop"])
                self.assertTrue(strided_proofs.sparse(turn))

    def test_both_solvers_prove_all_of_it(self):
        jobs = []
        for name, (_, text, some, (head, body)) in blocks().items():
            jobs += [(name, ("order", (text,))), (name, ("entrance", (text, head, body)))]
            jobs += [(name, job) for w in LANES for job in (("block", (text, *some[w])), ("page", (text, some[w][0])))]
        rows = planner.each(strided_planner.one_proof, [job for _, job in jobs], T.JOBS, [f"{job[0]} {name}" for name, job in jobs])
        self.assertEqual({(name, r["name"]): r["why"] for (name, _), r in zip(jobs, rows) if not r["proved"]}, {})
        self.assertTrue(all(r["queries"] for r in rows))
        self.assertEqual(sum(job[0] == "page" for _, job in jobs), len(NAMES) * len(LANES))
        print(f"\n  {len(NAMES)} loops, {len(NAMES) * len(LANES)} blocks, {sum(r['queries'] for r in rows)} queries, all unsat in both solvers", end="")

    def test_one_load_for_each_turn(self):
        """vmovd and vmovq, exactly the bytes of an element. No gather, whose lanes LLVM takes for ordinary loads, and nothing that reads over the end of an element."""
        for name, (turn, _, some, _) in blocks().items():
            k, step = turn.d["paged"][0], RECORD[name][0]
            for w in LANES:
                spec, code = some[w]
                with self.subTest(f"{name} {w}"):
                    self.assertNotRegex(" ".join(str(i) for i in machine.decode(code)), "gather")
                    got = [(off, n) for op, off, n in loads(code, iced.Register.RSI if k == 0 else iced.Register.RDX)]
                    self.assertTrue(got)
                    self.assertEqual({(off, off + n) for off, n in got}, {(lo + lane * step, hi + lane * step) for lane in range(w) for lo, hi in strided_proofs.fetched(turn, k)})
                    self.assertEqual((min(off for off, _ in got), max(off + n for off, n in got)), (spec["low"], spec["high"]))

    def test_a_load_that_reads_too_far(self):
        """One byte behind the last element of the last turn: `reads` says so, whatever happens to what it finds there"""
        for name, (turn, _, some, _) in blocks().items():
            k = turn.d["paged"][0]
            for w in LANES[:2]:
                spec, code = some[w]
                bad = S.in_front(code, f"movzx eax, byte ptr [{('rsi', 'rdx')[k]} + {spec['high']}]")
                with self.subTest(f"{name} {w}"):
                    self.assertEqual(answers(name, w, code=bad), {f"reads of stream {k}": BOTH})

    def test_a_block_that_leaves_the_page(self):
        """The page rule with a block that begins in front of what a turn reads for certain, or is too long for the rule, is refused. One whose end is hidden from it is found out by `reads`."""
        for name, (turn, text, some, _) in blocks().items():
            spec = some[8][0]
            k = turn.d["paged"][0]
            with self.subTest(name):
                self.assertEqual(S.failed(proofs.page_queries(turn, spec)), {})
                for change in ({"low": spec["low"] - 1}, {"high": spec["low"] + 2049}, {"high": turn.d["paged"][1]}):
                    self.assertFalse(proofs.page(text, {**spec, **change})["proved"], change)
                self.assertEqual(answers(name, 8, {"high": spec["high"] - 1}), {f"reads of stream {k}": BOTH})

    def test_a_wrong_result(self):
        turn, _, some, _ = blocks()["last"]
        spec, code = some[4]
        k = turn.d["paged"][0]
        said = answers("last", 4, code=S.in_front(code, f"add {('rsi', 'rdx')[k]}, 8"))
        self.assertTrue(said and set(said.values()) == {BOTH}, said)


# -- Guarded ---------------------------------------------------------------------------------------------------------------

_CHILD = """
import ctypes, json, random, struct, sys
sys.path.insert(0, sys.argv[1])
from pare_x86_core import model_check
job = json.loads(sys.stdin.read())
a, b, out = model_check.Arena(2), model_check.Arena(2), []
PAGES = 8192

def record(name, rng, stop):
    if name == "rays":
        return struct.pack("<5d", 1001.0 if stop else rng.uniform(-900, 1000), *(rng.uniform(-9, 9) for _ in range(4)))
    if name == "rays4":
        return struct.pack("<5f", 1001.0 if stop else rng.uniform(-900, 1000), *(rng.uniform(-9, 9) for _ in range(4)))
    if name == "mixed":
        return struct.pack("<ffdffdd", 1001.0 if stop else rng.uniform(-900, 1000), *(rng.uniform(-9, 9) for _ in range(6)))
    x = rng.getrandbits(64)
    return struct.pack("<3Q", x, x if stop else x ^ 1 << rng.randrange(64), rng.getrandbits(64))

rng = random.Random(job["seed"])
for name, so, size, wide, sure, turns, more, front in job["runs"]:
    calls = []
    for library in (job["plain"], so):
        f = getattr(ctypes.CDLL(library), name)
        f.argtypes, f.restype = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t], ctypes.c_size_t
        calls.append(f)
    data = b"".join(record(name, rng, False) for _ in range(turns))
    if more:  # one more turn begins, reads this much of its record and leaves. Nothing of the rest is there
        data += record(name, rng, True)[:sure]
    # The last byte that the loop reads is the last one of the pages, or its first byte is the first one
    at = 0 if front else PAGES - len(data)
    a.write(a.lo, bytes(rng.getrandbits(8) | 1 for _ in range(16)) * (PAGES // 16))
    a.write(a.lo + at, data)
    end = PAGES - turns * wide if turns * wide <= PAGES else 0
    print(name, turns, more, front, file=sys.stderr, flush=True)
    got = []
    for f in calls:
        b.write(b.lo, bytes([0xA5]) * PAGES)
        got.append((f(b.lo + end, a.lo + at, turns + more), b.read(b.lo, PAGES)))
    out.append([got[0] == got[1], got[0][0] == turns, bool(turns) == (got[1][1] != bytes([0xA5]) * PAGES)])
print(json.dumps(out))
"""


class Guarded(unittest.TestCase):
    def run_all(self, runs, seed=0):
        r = model_check.run_isolated(_CHILD, json.dumps({"plain": str(plain("scans")), "runs": runs, "seed": seed}).encode(), args=[str(TOOLS)])
        self.assertFalse(model_check.faulted(r), f"a page was touched that must not be: {r.stderr.decode()[-200:]}")
        self.assertEqual(r.returncode, 0, r.stderr.decode()[-2000:])
        rows = json.loads(r.stdout)
        self.assertEqual(len(rows), len(runs))
        for run, said in zip(runs, rows):
            if said != [True, True, True]:
                self.fail(f"{run[0]} {run[5:]}: same {said[0]}, so many turns {said[1]}, something written {said[2]}")
        return len(rows)

    def some(self, so, lengths):
        """`more` records are said to be there behind the last one that is"""
        for name in NAMES:
            size, wide, sure = RECORD[name]
            for turns_ in lengths:
                if (turns_ + 1) * size <= 8192 and turns_ * wide <= 8192:
                    for more in (0, 1, 500):
                        yield [name, str(so), size, wide, sure, turns_, more, False]
                    yield [name, str(so), size, wide, sure, turns_, 1, True]

    def test_where_the_memory_ends(self):
        """Every number of turns from 0 to 70, and enough to cross a page. The loop ends because of data in the very record that is cut off by the end of the page, and `n` promises 500 more."""
        total = 0
        for how in T.PASSES:
            for lanes in LANES:
                so, _ = lowered(lanes, how)
                total += self.run_all(list(self.some(so, (*range(0, 71), 99, 102, 103, 150, 201, 203))), lanes)
        print(f"\n  {total} runs of rewritten loops right in front of a page without access: no fault, the same results", end="")

    def test_a_vector_is_really_used(self):
        """The runs above mean nothing if no block ever ran."""
        for how in T.PASSES:
            _, ir = lowered(8, how)
            for name in NAMES:
                every = "".join(re.findall(rf"^define [^\n]*@{name}(?:\.evis[\w.]*)?\(.*?^}}", ir, re.M | re.S))
                self.assertRegex(every, r'asm sideeffect inteldialect "vmov[dq] \$0, [dq]word ptr \$1"', f"{how} {name}")

    def test_the_harness_notices(self):
        """A loop that reads one record too many is stopped. LLVM's own loop, told that there is one more record than there is and nothing that ends it"""
        child = _CHILD.replace("turns + more)", "turns + 1)")
        self.assertNotEqual(child, _CHILD)
        size, wide, sure = RECORD["last"]
        r = model_check.run_isolated(child, json.dumps({"plain": str(plain("scans")), "seed": 1, "runs": [["last", str(plain("scans")), size, wide, sure, 9, 0, False]]}).encode(), args=[str(TOOLS)])
        self.assertTrue(model_check.faulted(r))


# -- Refused ---------------------------------------------------------------------------------------------------------------

class Refused(unittest.TestCase):
    def why(self, how="default"):
        """{loop: what the plugin says instead of a turn, or instead of each block}"""
        out = {}
        for m in surveyed("refused", how):
            for x in m["loops"]:
                out.setdefault(x["function"], []).append({x["why"]} if "turn" not in x else {b if isinstance(b, str) else f"{b['lanes']} lanes" for b in m["turns"][x["turn"]]["blocks"]})
        return out

    def test_reasons(self):
        said = self.why()
        want = {"halves": {"parts of large or backward elements"}, "backward": {"data can end the loop and it is not clear what may be read"},
                "overlapping": {"writes further than a step"}, "in_place": {"data can end the loop, and it changes what it reads"}}
        self.assertEqual({k: said[k] for k in want}, {k: [v] for k, v in want.items()})

    def test_what_the_page_rule_refuses(self):
        """These have blocks. What is wrong is where they read, and nobody lets that through. For `distant` it is the proof `page`, for `low_later` the check of the turn, on which `page` relies
        for the lowest byte, see `proofs.page_queries`. The plugin asks for itself and does not lower either, whatever a plan says."""
        m, = surveyed("refused")
        found = {x["function"]: (x, m["turns"][x["turn"]]) for x in m["loops"] if "turn" in x}
        for b in found["distant"][1]["blocks"]:
            self.assertGreater(b["high"] - b["low"], 2048)
            self.assertFalse(proofs.page(found["distant"][1]["text"], b)["proved"], b["lanes"])
        for b in found["low_later"][1]["blocks"]:
            self.assertLess(b["low"], 24)
        c, s = both(compiled("refused")["default"], "refused.both")
        entries, _, rows = strided_planner.make(c, s, T.JOBS, force=4, only=lambda x: x["function"] in ("distant", "low_later"))
        self.assertEqual(entries, [])
        why = {r["function"]: r["why"] for r in rows}
        self.assertEqual(why["low_later"], "the fast loop looks at a byte that the loop may not read")
        self.assertRegex(why["distant"], "^not proved: page 4")
        lines = [T.entry(name, m["functions"][name], found[name][0]["header"], "vec_lanes", m["hook"], lanes=4, min=1, turn_sha256=found[name][0]["turn"]) for name in ("distant", "low_later")]
        _, said = T.rewrite(compiled("refused")["default"], T.PASSES["default"], "refused.page", T.plan("refused.page", lines))
        self.assertEqual(said, {"distant": [("vec_lanes", "skipped", "data can end the loop, and a block reads too far from what a turn reads for certain")],
                                "low_later": [("vec_lanes", "skipped", "data can end the loop before it reads the lowest byte of a block")]})

    def test_nothing_is_lowered(self):
        """Also not for a plan that says so: the refusal is in the plugin, not in who asks"""
        lines = []
        for m in surveyed("refused"):
            for x in m["loops"]:
                lines.append(T.entry(x["function"], m["functions"][x["function"]], x["header"], "vec_lanes", m["hook"], lanes=4, min=1, turn_sha256=x.get("turn", "0" * 64)))
        self.assertGreaterEqual(len(lines), 6)
        out, said = T.rewrite(compiled("refused")["default"], T.PASSES["default"], "refused.all", T.plan("refused.all", lines))
        self.assertEqual({a for s in said.values() for _, a, _ in s}, {"skipped"}, said)
        self.assertNotIn("evis.fast", T.text(out))


# -- Planned ---------------------------------------------------------------------------------------------------------------

FLAGS = "calls,undef,float,blocks,function,locs,acyclic=400"


def both(source, name, passes="default<O3>"):
    """(contracts, survey), both from one run of the real library"""
    d = T.fresh(name)
    (d / "contracts").mkdir()
    T.llvm("opt", f"-load-pass-plugin={evis()}", f"-passes={passes}", "-disable-output", source,
           env={"EVIS_SURVEY": d / "survey", "EVIS_SURVEY_ENGINES": "vec", "EVIS_CONTRACT_OUT": d / "contracts", "EVIS_CONTRACT_MODE": "full", "EVIS_CONTRACT_FLAGS": FLAGS})
    return d / "contracts", d / "survey/vec"


@once
def contracts():
    return both(compiled("scans")["default"], "scans.both")


class Planned(unittest.TestCase):
    def test_from_end_to_end(self):
        """The turn is the one of the contract, all four proofs are there, and what runs is what was proved."""
        entries, evidence, rows = strided_planner.make(*contracts(), T.JOBS, force=4)
        self.assertEqual({r["function"]: r["why"] for r in rows if r["why"]}, {})
        self.assertEqual({e["function"] for e in entries}, set(NAMES))
        for e in evidence.values():
            self.assertEqual({next(w for w in p["name"].split() if w in ("block", "entrance", "order", "page")) for p in e["proofs"]}, {"block", "entrance", "order", "page"})
            self.assertTrue(all(p["proved"] and p["queries"] for p in e["proofs"]))
            self.assertGreater(e["turn_proof"]["goals"], 0)
        chosen = [T.entry(e["function"], e["ir"], e["header"], "vec_lanes", e["hook"], lanes=e["lanes"], turn_sha256=e["turn"]) for e in entries]
        out, said = T.rewrite(compiled("scans")["default"], "default<O3>", "planned", T.plan("planned", chosen))
        self.assertEqual({f: [a for _, a, _ in s] for f, s in said.items()}, {n: ["lowered"] for n in NAMES})
        done = Guarded.run_all(self, list(Guarded.some(self, T.library(out), (0, 1, 3, 4, 5, 8, 9, 17, 33, 64, 102))), 5)
        print(f"\n  {', '.join(sorted(NAMES))}: {sum(p['queries'] for e in evidence.values() for p in e['proofs'])} queries unsat in both solvers, {done} runs with the same result", end="")

    def test_what_is_worth_it(self):
        """The rule of the planner is not touched: at least 1.5 times fewer uops per turn. The rays are, by far. Loops that only move numbers are not."""
        _, evidence, rows = strided_planner.make(*contracts(), T.JOBS)
        self.assertEqual(strided_planner.STEADY, 1.5)
        said = {r["function"]: (r["steps"], r.get("cost"), r["why"]) for r in rows}
        for name in ("rays", "rays4"):
            self.assertEqual(said[name][2], "")
            self.assertGreaterEqual(said[name][0], 1.5 * said[name][1])
        self.assertEqual(said["last"][2], "not cheaper")
        print("\n  uops per turn before, with a block: " + ", ".join(f"{k} {a} {b}{' ' + w if w else ''}" for k, (a, b, w) in said.items()), end="")


# -- Constants -------------------------------------------------------------------------------------------------------------

EMPTY = "inttoptr (i64 8 to ptr)"
# An empty slice of Rust begins and ends at 8. `%where` is where the loop begins: here a number, in the other copy an argument
SLICES = """target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"
@somewhere = external global [64 x i8]
define void @plain(ptr noundef %out, i64 noundef %n) #0 {{
entry:
  %some = icmp ne i64 %n, 0
  br i1 %some, label %loop, label %end
loop:
  %i = phi i64 [ 0, %entry ], [ %next, %loop ]
  %p = phi ptr [ {begin}, %entry ], [ %p1, %loop ]
  %x = load i32, ptr %p, align 4
  %y = xor i32 %x, 77
  %o = getelementptr inbounds i32, ptr %out, i64 %i
  store i32 %y, ptr %o, align 4
  %p1 = getelementptr inbounds i8, ptr %p, i64 4
  %next = add nuw i64 %i, 1
  %more = icmp ult i64 %next, %n
  br i1 %more, label %loop, label %end
end:
  ret void
}}
define i32 @total(i64 noundef %n) #0 {{
entry:
  %some = icmp ne i64 %n, 0
  br i1 %some, label %loop, label %end
loop:
  %i = phi i64 [ 0, %entry ], [ %next, %loop ]
  %s = phi i32 [ 0, %entry ], [ %sn, %loop ]
  %p = getelementptr inbounds i8, ptr {begin}, i64 %i
  %x = load i8, ptr %p, align 1
  %z = zext i8 %x to i32
  %sn = add i32 %s, %z
  %next = add nuw i64 %i, 1
  %more = icmp ult i64 %next, %n
  br i1 %more, label %loop, label %end
end:
  %r = phi i32 [ 0, %entry ], [ %sn, %loop ]
  ret i32 %r
}}
define i64 @checked(ptr noundef %out, i64 noundef %n) #0 {{
entry:
  %some = icmp ne i64 %n, 0
  br i1 %some, label %loop, label %end
loop:
  %i = phi i64 [ 0, %entry ], [ %next, %back ]
  %p = getelementptr inbounds i8, ptr {begin}, i64 %i
  %x = load i8, ptr %p, align 1
  %bad = icmp eq i8 %x, -1
  br i1 %bad, label %cold, label %back
back:
  %y = xor i8 %x, 5
  %o = getelementptr inbounds i8, ptr %out, i64 %i
  store i8 %y, ptr %o, align 1
  %next = add nuw i64 %i, 1
  %more = icmp ult i64 %next, %n
  br i1 %more, label %loop, label %end
cold:
  call void @fails(i64 %i) #1
  unreachable
end:
  ret i64 %n
}}
define i64 @kept(ptr noundef %out, i64 noundef %n, i8 noundef %k) #0 {{
entry:
  %some = icmp ne i64 %n, 0
  br i1 %some, label %loop, label %end
loop:
  %i = phi i64 [ 0, %entry ], [ %next, %back ]
  %c = phi i64 [ 0, %entry ], [ %cn, %back ]
  %p = getelementptr inbounds i8, ptr {begin}, i64 %i
  %x = load i8, ptr %p, align 1
  %keep = icmp ult i8 %x, %k
  br i1 %keep, label %yes, label %back
yes:
  %o = getelementptr inbounds i8, ptr %out, i64 %c
  store i8 %x, ptr %o, align 1
  %c1 = add nuw i64 %c, 1
  br label %back
back:
  %cn = phi i64 [ %c, %loop ], [ %c1, %yes ]
  %next = add nuw i64 %i, 1
  %more = icmp ult i64 %next, %n
  br i1 %more, label %loop, label %end
end:
  %r = phi i64 [ 0, %entry ], [ %cn, %back ]
  ret i64 %r
}}
declare void @fails(i64) #1
attributes #0 = {{ nounwind "target-cpu"="x86-64-v3" }}
attributes #1 = {{ cold noreturn nounwind }}
"""


def symbols(text):
    """The nodes of a turn that are values from outside, and all constants of 64 bits"""
    nodes = json.loads(text)["nodes"]
    return [n for n in nodes if n["op"] == "sym"], {int(n["c"][0]) for n in nodes if n["op"] in ("const", "sum") and n["w"] == 64}


class Constants(unittest.TestCase):
    def look(self, name, begin, text=SLICES):
        d = T.fresh(f"constants.{name}")
        (d / "in.ll").write_text(text.format(begin=begin))
        T.llvm("opt", f"-load-pass-plugin={evis()}", "-passes=evis-survey", "-disable-output", d / "in.ll", env={"EVIS_SURVEY": d / "survey"})
        out = {}
        for f in sorted((d / "survey").rglob("*.json")):
            m = json.loads(f.read_text())
            for x in m.get("loops", ()):
                if "turn" in x or "samples" in x:
                    out.setdefault(x["function"], {})[f.parent.name] = m["turns"][x["turn"]]["text"]
        return out

    def test_a_number_for_every_reader(self):
        """`vec` holds what the lanes, the walker and the cold exits read, the others have a folder of their own. No symbol is left for the slice, and its place shows up as the number 8."""
        said = self.look("eight", EMPTY)
        self.assertEqual(set(said), {"plain", "total", "checked", "kept"}, said)
        named = self.look("named", "@somewhere")
        seen = set()
        for function, by in said.items():
            for reader, text in by.items():
                with self.subTest(f"{function} {reader}"):
                    seen.add(reader)
                    outside, numbers = symbols(text)
                    self.assertTrue(numbers & {8} or any(s["lo"] == 8 for s in json.loads(text)["streams"]), text[:600])
                    self.assertEqual(len(outside) + 1, len(symbols(named[function][reader])[0]), "a global is a symbol, and this is not")
        self.assertEqual(seen, {"vec", "walker", "reduce", "coldexit", "dynout"})

    def test_null_and_a_distance(self):
        """null is 0 as it always was, and a constant distance to either is a number as well"""
        for name, begin, at in (("null", "null", 0), ("moved", f"getelementptr (i8, ptr {EMPTY}, i64 16)", 24), ("one", "inttoptr (i64 1 to ptr)", 1), ("high", "inttoptr (i64 -4096 to ptr)", 2**64 - 4096)):
            with self.subTest(name):
                for function, by in self.look(name, begin).items():
                    for reader, text in by.items():
                        streams = {s["lo"] % 2**64 for s in json.loads(text)["streams"]}
                        self.assertTrue(at in symbols(text)[1] | streams, f"{function} {reader}: {text[:500]}")

    def test_what_is_no_number(self):
        """The address of a global, and pointers of another address space, stay what they are. Nothing in the module changes, and nobody crashes."""
        for name, begin in (("global", "@somewhere"), ("inside", "getelementptr (i8, ptr @somewhere, i64 8)"), ("twice", "inttoptr (i64 add (i64 ptrtoint (ptr @somewhere to i64), i64 8) to ptr)"),
                            ("space", "addrspacecast (ptr addrspace(272) inttoptr (i64 8 to ptr addrspace(272)) to ptr)"), ("short", "addrspacecast (ptr addrspace(270) inttoptr (i32 8 to ptr addrspace(270)) to ptr)")):
            with self.subTest(name):
                for function, by in self.look(name, begin).items():
                    for reader, text in by.items():
                        self.assertTrue(symbols(text)[0], f"{function} {reader}")
                d = WORK / f"constants.{name}"
                T.llvm("opt", "-S", d / "in.ll", "-o", d / "before.ll")
                T.llvm("opt", f"-load-pass-plugin={evis()}", "-passes=evis-survey", "-S", d / "in.ll", "-o", d / "after.ll", env={"EVIS_SURVEY": d / "again"})
                bodies = lambda f: re.findall(r"^(?:define .*?^}|@[^\n]*)", (d / f).read_text(), re.M | re.S)  # noqa: E731,B023
                self.assertEqual(len(bodies("before.ll")), 5)
                self.assertEqual(bodies("before.ll"), bodies("after.ll"))

    def test_the_contract_agrees(self):
        """What it was for: the turn is proved against the contract, which has had a number there all along."""
        d = WORK / "constants.proved"
        d.mkdir()
        (d / "in.ll").write_text(SLICES.format(begin=EMPTY))
        c, s = both(d / "in.ll", "constants.both")
        _, _, rows = planner.make(c, s, T.JOBS, force="any", only=lambda x: x["function"] == "plain")
        self.assertEqual([(r["function"], r["why"]) for r in rows], [("plain", "")])
        self.assertTrue(all(p["proved"] for p in rows[0]["proofs"]))

    def test_it_runs(self):
        """A slice that is empty, and never read, in front of one that is not: `chain(empty, some)` in Rust, whose loop starts at 8 and goes on elsewhere"""
        path = WORK / "chained.rs"
        path.write_text("""#![crate_type = "lib"]
#[no_mangle] pub unsafe extern "C" fn chained(d: *mut u32, s: *const u32, n: usize) -> u32 {
    let (a, b): (&[u32], &[u32]) = if n % 7 == 3 { (&[], &[]) } else { (&[], core::slice::from_raw_parts(s, n)) };
    let mut t = 0u32;
    for (i, x) in a.iter().chain(b).enumerate() { *d.add(i) = x.wrapping_mul(77) ^ 5; t = t.wrapping_add(1); }
    t
}
""")
        source = T.pipelines(path)["default"]
        chosen = T.entries(T.look(source, "default<O3>", "chained"), T.EARLY, min=1)
        out, _ = T.rewrite(source, "default<O3>", "chained", T.plan("chained", chosen))
        slow = WORK / "chained.plain.bc"
        T.llvm("opt", "-passes=default<O3>", source, "-o", slow)
        rng, got = random.Random(1), []
        data = rng.randbytes(4 * 300)
        for so in (T.library(slow), T.library(out)):
            f = ctypes.CDLL(str(so)).chained
            f.argtypes, f.restype = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t], ctypes.c_uint32
            for n in (*range(0, 70), 299):
                to = ctypes.create_string_buffer(4 * 300)
                got.append((f(to, data, n), to.raw))
        self.assertEqual(got[:71], got[71:])


def setUpModule():
    machine.quiet()
    shutil.rmtree(WORK, ignore_errors=True)
    WORK.mkdir(parents=True)
    T.WORK = WORK
    T.ext.WORK = WORK / "ext"
    T.ext.WORK.mkdir()


def tearDownModule():
    shutil.rmtree(WORK, ignore_errors=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)

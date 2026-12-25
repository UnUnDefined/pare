#!/usr/bin/env python3
"""Tests of partitions in Engine A: loops whose turn is 4, 8, 12 or 16 copies of one step that writes its element at one or more cursors and moves some of them on.
`Mode::Partition` in evis_vec_dynout.cpp, `Cut` and what follows it in dynout_proofs.py, the kind "partition" in dynout_planner.py.

    /home/micah/work/pare-ood/pare_slot.py --slots 1 -- python3 -B tools/test_evis_w3_simd_partition.py [Class ...]
"""
import copy
import ctypes
import functools
import json
import random
import re
import sys
import unittest
from pathlib import Path
from unittest import mock

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import test_evis_vec_dynout as base  # noqa: E402  (what it has for loops, memory and `opt`; its tests stay there)
from evis_opt import arbiter, plan_schema  # noqa: E402
from evis_test_plugin import evis  # noqa: E402
from pare_contract import schema  # noqa: E402
from pare_opt_x86_ext import dynout_isa, dynout_planner, dynout_proofs as proofs_of, kernels, planner, proofs  # noqa: E402
from pare_x86_core import solver  # noqa: E402

base.WORK = base.ROOT / "target/w3-partition-test" / base.WORK.name
PROVED, SPOILED = base.PROVED, base.SPOILED
MASKS = range(16)


# -- loops ----------------------------------------------------------------------------------------------------------------------
# All of them are f(p, n, q, t, r): n turns read at p and write at q and r, and t is what the data is compared with.

def partition(name, w=64, key=None, forward=4, backward=0, outs=("q yes up", "r no up"), pred="ult", index=None, cursor=64, test=None, alias="", flags="add", joined="add nuw nsw", before="", latch=None, early=False):
    """`forward` steps read one element after the other from the front, `backward` steps from the back, in turns, as in glidesort. Each of `outs` is an output of the forward steps, and
    with a `*` in front one of the backward steps: which area, which elements move its cursor, and where it grows. `index`: numbers of so many bits are written, and not elements.
    `early`: each step writes before it reads, as sorts write down the places of what they look at."""
    size, key, both = w // 8, key or w, forward + backward
    wide = (index or w) // 8
    begin = f"  %all = mul i64 %n, {both}\n  %tail = getelementptr inbounds i{w}, ptr %p, i64 %all\n"
    for a in sorted({o.strip("*").split()[0] for o in outs if o.endswith("down")}):
        begin += f"  %{a}.end = getelementptr inbounds i8, ptr %{a}, i64 %{a}.long\n"
        begin = f"  %{a}.long = mul i64 %n, {both * wide}\n" + begin
    phis, lines = [], []
    if forward:
        phis += [("scan", "ptr", "%p", "%scan.next")]
    if backward:
        phis += [("rear", "ptr", "%tail", "%rear.next")]
    if index:
        phis += [("number", f"i{index}", "0", "%number.next")]
    count = {side: "c0" if side == "f" else "d0" for side, k in (("f", forward), ("b", backward)) if k}
    phis += [(c[0], f"i{cursor}", "0", f"%{c[0]}{k}") for c, k in zip(count.values(), [k for k in (forward, backward) if k])]
    now = {side: f"%{c[0]}" for side, c in count.items()}

    def one(side, s):
        c, tag, at_first = now[side], f"{side}{s}", len(lines)
        off = s * size if side == "f" else -(s + 1) * size
        lines.append(f"  %a{tag} = getelementptr inbounds i8, ptr {'%scan' if side == 'f' else '%rear'}, i64 {off}\n  %x{tag} = load i{w}, ptr %a{tag}, align 1\n")
        x = f"%x{tag}"
        if key < w:
            lines.append(f"  %k{tag} = trunc i{w} %x{tag} to i{key}\n")
            x = f"%k{tag}"
        lines.append((test or "  %is{tag} = icmp " + pred + " i{key} {x}, %tt\n").format(tag=tag, key=key, x=x))
        looked = len(lines)
        if index:
            lines.append(f"  %v{tag} = {joined} i{index} %number, {s}\n" if s else "")
        value, vw = (f"%v{tag}" if s else "%number", index) if index else (f"%x{tag}", w)
        lines.append(f"  %w{tag} = {'zext nneg' if cursor < 64 else 'add'} i{cursor} {c}{' to i64' if cursor < 64 else ', 0'}\n  %m{tag} = mul i64 %w{tag}, {wide}\n")
        for k, o in enumerate(outs):
            if o.startswith("*") != (side == "b"):
                continue
            area, kept, way = o.strip("*").split()
            steps = forward if side == "f" else backward
            if way == "up":
                at, sign = f"%{area}", 1
            else:
                lines.append(f"  %b{tag}.{k} = getelementptr inbounds i8, ptr %{area}.end, i64 {-wide}\n")
                at, sign = f"%b{tag}.{k}", -1
            if kept == "yes":
                lines.append(f"  %f{tag}.{k} = mul i64 %m{tag}, {sign}\n")
            else:  # steps so far, without those that were kept
                lines.append(f"  %g{tag}.{k} = mul i64 %i, {steps * wide}\n  %h{tag}.{k} = add i64 %g{tag}.{k}, {s * wide}\n  %l{tag}.{k} = sub i64 %h{tag}.{k}, %m{tag}\n  %f{tag}.{k} = mul i64 %l{tag}.{k}, {sign}\n")
            lines.append(f"  %o{tag}.{k} = getelementptr inbounds i8, ptr {at}, i64 %f{tag}.{k}\n  store i{vw} {value}, ptr %o{tag}.{k}, align 1\n")
        if early:
            lines[at_first:] = lines[looked:] + lines[at_first:looked]
        c1 = f"%{now[side][1]}{s + 1}"
        lines.append(f"  %z{tag} = zext i1 %is{tag} to i{cursor}\n  {c1} = {flags} i{cursor} {c}, %z{tag}\n")
        now[side] = c1
    for s in range(max(forward, backward)):
        if s < forward:
            one("f", s)
        if s < backward:
            one("b", s)
    if forward:
        lines.append(f"  %scan.next = getelementptr inbounds i8, ptr %scan, i64 {forward * size}\n")
    if backward:
        lines.append(f"  %rear.next = getelementptr inbounds i8, ptr %rear, i64 {-backward * size}\n")
    if index:
        lines.append(f"  %number.next = add i{index} %number, {forward}\n")
    last = [v for v in now.values()]
    ends = "".join(f"  %e{k} = {'zext' if cursor < 64 else 'add'} i{cursor} {v}{' to i64' if cursor < 64 else ', 0'}\n" for k, v in enumerate(last))
    ends += "  ret i64 %e0" if len(last) == 1 else "  %e2 = shl i64 %e1, 32\n  %e3 = or i64 %e0, %e2\n  ret i64 %e3"
    begin += "" if key == 64 else f"  %tt = trunc i64 %t to i{key}\n"
    text = base.shape(name, phis, before + "".join(lines).rstrip("\n"), ends, back="loop", alias=alias, begin=begin, **({"latch": latch} if latch else {}))
    text = text.replace("i64 noundef %cap)", f"ptr {alias}noundef %r)")
    return text.replace("%tt\n", "%t\n") if key == 64 else text


def every():
    return {
        # a stable partition into two arrays
        "two64": partition("two64"), "two32": partition("two32", 32, forward=8, pred="slt"), "two32.16": partition("two32.16", 32, forward=16, pred="ugt"), "two64.12": partition("two64.12", 64, forward=12, pred="sge"),
        # the elements that are not kept go to the back of another array, from its end on
        "back64": partition("back64", outs=("q yes up", "r no down")), "back32": partition("back32", 32, forward=8, outs=("q no up", "r yes down")),
        # glidesort: from both ends at once, and from both ends into two arrays
        "both64": partition("both64", 64, 32, 4, 4, ("q yes up", "r no up", "*q no down", "*r yes down")),
        "both32": partition("both32", 32, None, 4, 4, ("q yes up", "r no up", "*q no down", "*r yes down"), pred="slt"),
        # from the back only
        "last64": partition("last64", 64, None, 0, 4, ("*q yes down", "*r no down")), "last32": partition("last32", 32, None, 0, 8, ("*q yes up",)),
        # one output: a filter that is written out, and the places of what it finds
        "keep64": partition("keep64", 64, None, 4, outs=("q yes up",)), "keep32x8": partition("keep32x8", 32, None, 8, outs=("q yes up",), pred="ne"),
        "places32": partition("places32", 32, None, 8, outs=("q yes up", "r no up"), index=32), "places64": partition("places64", 64, None, 4, outs=("q yes up",), index=64),
        "early32": partition("early32", 32, None, 8, outs=("q yes up",), index=32, early=True),
        # the numbers of a turn are written as LLVM likes them: the low bits of the first one are known to be free
        "places.or": partition("places.or", 32, None, 4, outs=("q yes up",), index=32, joined="or disjoint", before=""),
        # a cursor of 32 bits
        "narrow": partition("narrow", 32, None, 4, outs=("q yes up", "r no up"), cursor=32, flags="add nuw nsw"),
        # between two numbers
        "between": partition("between", 32, None, 4, outs=("q yes up", "r no up"), test="  %y{tag} = add i32 {x}, -40\n  %is{tag} = icmp ult i32 %y{tag}, %tt\n"),
        "noalias": partition("noalias", alias="noalias "),
    }


WIDTH = {"two32": 32, "two32.16": 32, "back32": 32, "both32": 32, "last32": 32, "keep32x8": 32, "places32": 32, "early32": 32, "places.or": 32, "narrow": 32, "between": 32}  # and 64 for the others
STEPS = {"two32": 8, "two32.16": 16, "two64.12": 12, "back32": 8, "both64": 8, "both32": 8, "last32": 8, "keep32x8": 8, "places32": 8, "early32": 8}  # and 4 for the others
OUTPUTS = {"both64": 4, "both32": 4, "last32": 1, "early32": 1, "keep64": 1, "keep32x8": 1, "places64": 1, "places.or": 1}  # and 2 for the others
KEY = 1000


def data(name, n, share, rng):
    """n turns of elements, of which about `share` percent are below KEY"""
    w = WIDTH.get(name, 64)
    small = lambda: rng.choice((0, KEY - 1, KEY, rng.randrange(KEY)))  # noqa: E731
    top = 1 << (32 if name == "both64" else w)
    out = []
    for _ in range(n * STEPS.get(name, 4)):
        k = small() if rng.randrange(100) < share else rng.choice((KEY, KEY + 1, top - 1, top // 2, top // 2 - 1, rng.randrange(KEY, top)))
        out.append(k | rng.getrandbits(32) << 32 if name == "both64" else k)
    return base.packed(out, w)


def counted(text):
    """The same module, but it counts in @blocks how many turns the fast loops make"""
    out, inside, n = [], False, 0
    for line in text.splitlines():
        if inside and " = phi " not in line:
            out += [f"  %blocks{n} = load i64, ptr @blocks", f"  %more.blocks{n} = add i64 %blocks{n}, 1", f"  store i64 %more.blocks{n}, ptr @blocks"]
            inside, n = False, n + 1
        out.append(line)
        inside |= line.startswith("loop:")
    return "\n".join(out) + "\n@blocks = global i64 0\n"


planned, lowered, library, answers, Arena, module, function = base.planned, base.lowered, base.library, base.answers, base.Arena, base.module, base.function
once = functools.lru_cache(None)


@once
def everything():
    """(loops, candidates, rows, module after lowering, what the plugin said, (scalar, fast), folder)"""
    loops = every()
    text = module(*loops.values())
    found, rows, folder = planned("every", text)
    now, log = lowered(folder, found)
    return loops, found, rows, now, log, (library(folder, "scalar", text, "verify"), library(folder, "fast", counted(now))), folder


@once
def surveyed():
    """({loop: (loop, turn)}, {loop: contract}, survey of the module, machine code of its pieces)"""
    contracts, survey = base.look("surveyed", module(*every().values()))
    (m,) = kernels.survey(survey)
    known = {planner.key(c)[0]: c for c in schema.load(contracts, check=False).contracts if c["kind"] == "loop"}
    return {x["function"]: (x, m["turns"].get(x.get("turn"))) for x in m["loops"]}, known, m, proofs_of.compiled(m["blocks"])


LENGTHS = (*range(1, 20), 33, 100, 257)
SHARES = (0, 3, 50, 97, 100)


class Everything(unittest.TestCase):
    """All loops: found, proved from the contract to the machine code, lowered, run"""

    def test_proved(self):
        loops, found, rows, *_ = everything()
        self.assertEqual({r["function"]: r["why"] for r in rows if r["why"]}, {})
        self.assertEqual({c.function for c in found}, set(loops))
        for r in rows:
            name = r["function"]
            self.assertEqual((r["mode"], r["lanes"], r["slack"]), ("partition", 4, False))
            kinds = [" ".join(p["name"].split()[:-1]) for p in r["proofs"]]
            self.assertEqual(kinds, ["cut entrance", "whole"] + ["four"] * OUTPUTS.get(name, 2), name)
            self.assertTrue(all(p["proved"] for p in r["proofs"]) and r["turn_proof"]["goals"] > 8)
            for p in r["proofs"]:
                self.assertGreaterEqual(p["queries"], 70 if p["name"].startswith("four") else 5, p["name"])

    def test_lowered(self):
        _, found, _, now, log, *_ = everything()
        self.assertEqual([x for x in log if x["action"] != "lowered"], [])
        self.assertEqual(len(log), len(found))
        self.assertEqual(len(re.findall(r"^evis\.apart\d*:", now, re.M)), len(found))

    def test_each_load_is_frozen_once(self):
        """All that a turn reads is looked at more than once: who goes where, and what is written. That has to be the same number each time, also if it is undef or poison."""
        *_, now, _, _, _ = everything()
        blocks = re.findall(r"^loop:.*?(?=^\S)", now, re.M | re.S)
        self.assertEqual(len(blocks), len(every()))
        for block in blocks:
            loads = re.findall(r"(%\S+) = load <\d+ x i8>, ptr %\S+, align 1\n", block)
            self.assertTrue(loads, block)
            for x in loads:
                self.assertEqual(len(re.findall(rf"{re.escape(x)}\b", block)), 2, block)
                self.assertRegex(block, rf"= freeze <\d+ x i8> {re.escape(x)}\n")
            self.assertNotRegex(block, r"(?m)^  store ")  # masked stores and nothing else
            self.assertIn("maskstore", block)

    def test_run(self):
        """The same result and the same memory everywhere, whatever share of the data is kept"""
        _, found, _, _, _, libs, _ = everything()
        blocks, rng = ctypes.c_int64.in_dll(libs[1], "blocks"), random.Random(31)
        p, q, r = Arena(), Arena(), Arena()
        for name in every():
            scalar, fast = (function(lib, name) for lib in libs)
            for n in LENGTHS:
                for share in SHARES:
                    source, out, ran = data(name, n, share, rng), [], []
                    for f in (scalar, fast):
                        a = p.put(source, 64)
                        q.put(b""), r.put(b"")
                        blocks.value = 0
                        out.append((f(a, n, q.at + 4096, KEY, r.at + 4096), q.all(), r.all(), p.all()))
                        ran.append(blocks.value)
                    self.assertEqual(out[0], out[1], (name, n, share))
                    self.assertEqual(ran, [0, n if n >= 2 else 0], (name, n, share))

    def test_no_byte_too_many(self):
        """The last byte that the scalar loop writes is the last one in front of a page that nobody may touch"""
        _, _, _, _, _, libs, _ = everything()
        rng, p, q, r = random.Random(32), Arena(), Arena(), Arena()
        for name in every():
            scalar, fast = (function(lib, name) for lib in libs)
            for n in (2, 3, 5, 17):
                for share in SHARES:
                    a = p.put(data(name, n, share, rng), 64)
                    places = [x.at + 4096 for x in (q, r)]
                    ends = []
                    for x, y in ((q, r), (r, q)):  # who writes how far? Two runs over different contents: what is the same afterwards was written
                        seen = []
                        for fill in (b"\0", b"\xff"):
                            y.put(b"")
                            ctypes.memmove(x.at, fill * x.size, x.size)
                            scalar(a, n, places[0], KEY, places[1])
                            seen.append(x.all())
                        ends.append(max((i + 1 for i, (c, d) in enumerate(zip(*seen)) if c == d), default=4096))
                    at, out = [x.at + x.size - (end - 4096) for x, end in zip((q, r), ends)], []
                    for f in (scalar, fast):
                        q.put(b""), r.put(b"")
                        out.append((f(a, n, at[0], KEY, at[1]), q.all(), r.all()))
                    self.assertEqual(*out, (name, n, share))

    def test_areas_that_overlap(self):
        """However input and outputs lie, the result is that of one step after the other. The fast loop runs if they are apart, or if an output is right behind the input."""
        _, _, _, _, _, libs, _ = everything()
        rng, p, blocks = random.Random(33), Arena(4), ctypes.c_int64.in_dll(libs[1], "blocks")
        ran = {}
        for name in ("two64", "two32", "back64", "both64", "both32", "last64", "keep64", "places32", "places64", "early32", "narrow"):
            scalar, fast = (function(lib, name) for lib in libs)
            size = WIDTH.get(name, 64) // 8
            for n in (3, 9):
                long = n * STEPS.get(name, 4) * size
                far = (0, 1, 4, 8, 16, 24, 32, 40, 64, long - 32, long - 8, long, long + 8)
                spots = sorted({s * x for x in far for s in (1, -1)})
                for d in spots:
                    for e in rng.sample(spots, 5) + [d, 2 * long, -2 * long]:
                        source, out = data(name, n, 50, rng), []
                        for f in (scalar, fast):
                            p.put(b"")
                            a, blocks.value = p.at + 8192, 0
                            ctypes.memmove(a, source, len(source))
                            out.append((f(a, n, a + d, KEY, a + e), p.all()))
                        self.assertEqual(*out, (name, n, d, e))
                        ran.setdefault(name, {})[n, d, e] = blocks.value
                        if name == "keep64":  # one output: into its own input, or behind it, but never ahead of it, and only by whole elements
                            self.assertEqual(blocks.value > 0, d <= 0 and d % 8 == 0 or abs(d) >= long, (n, d))
                        elif name == "early32":  # looks at an element after it has written there
                            self.assertEqual(blocks.value > 0, abs(d) >= long, (n, d))
        for name, some in ran.items():
            self.assertTrue({0} < {bool(x) for x in some.values()}, name)  # some do and some do not


class Masks(unittest.TestCase):
    """The pieces that write four steps, all eight kinds for elements of 4 and 8 bytes: proved, run, and spoiled"""

    @classmethod
    def setUpClass(cls):
        *_, cls.m, cls.codes = surveyed()
        cls.text = cls.m["blocks"].read_text()
        cls.pieces = {n: (int(k[1]), k[2] == "yes", k[3] == "up", k[4] == "rev", cls.codes[n]) for n in cls.codes if (k := proofs_of.FOURS.fullmatch(n))}

    def queries(self, name, code=None, masks=tuple(MASKS)):
        size, kept, up, reverse, mine = self.pieces[name]
        return proofs_of.four_queries(size, kept, up, reverse, code or mine, masks)

    def changed(self, name, old, new):
        """The machine code of a piece with another line in its IR"""
        body = re.search(rf"^define \w+ @{name}\(.*?^}}", self.text, re.M | re.S)[0]
        self.assertEqual(len(re.findall(old, body, re.M)), 1, (old, body))
        return proofs_of.assembled(self.text.replace(body, re.sub(old, new, body, flags=re.M)).encode(), [name])[name]

    def test_proved_for_each_mask(self):
        self.assertGreaterEqual(len(self.pieces), 9)
        for name, (size, *_, code) in self.pieces.items():
            self.assertIn(proofs_of.places_table(size), code)
            some = self.queries(name)
            self.assertEqual({q[0].split()[1] for q in some}, {f"{m:04b}" for m in MASKS})
            self.assertEqual(answers(some), PROVED, name)
            self.assertTrue(proofs_of.four(name, code)["proved"])

    def test_the_processor_agrees(self):
        """Every instruction in all pieces of all loops: what the proofs take it for is what this processor does, and what x86-model says"""
        r = dynout_isa.against_cpu(list(self.codes.values()))
        self.assertEqual(r["mismatches"], [])
        self.assertGreater(r["instructions"], 30)
        used = {x.split()[0] for x in dynout_isa.instructions(list(self.codes.values()))}
        self.assertTrue(used & {"vpmaskmovq", "vmaskmovpd"} and used & {"vpmaskmovd", "vmaskmovps"} and "popcnt" in used, used)
        said, refused = dynout_isa.against_model(used)
        self.assertEqual({k: v for k, v in said.items() if v}, {})
        self.assertTrue(all(refused.values()))

    def test_run(self):
        """The very code that is proved, against the program written out in Python. Where it may write nothing more, the output ends at the guard page."""
        lib, rng, p, q = library(base.fresh("pieces"), "pieces", self.text), random.Random(34), Arena(1), Arena(1)
        for name, (size, kept, up, reverse, _) in self.pieces.items():
            f = getattr(lib, name)
            f.restype, f.argtypes = ctypes.c_int64, [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64]
            for m in MASKS:
                vals = rng.randbytes(4 * size)
                places, count = proofs_of.steps_of(m, kept, reverse)
                a = p.put(vals)
                for behind in (0, 64):
                    q.put(b"")
                    to = q.at + q.size - behind - size * (len(places) if up else 1)
                    want = bytearray(q.all())
                    for k, lane in places.items():
                        at = to - q.at + size * (k if up else -k)
                        want[at:at + size] = vals[size * lane:size * (lane + 1)]
                    self.assertEqual(f(a, to, m), count if up else -count, (name, m))
                    self.assertEqual(q.all(), bytes(want), (name, m))

    def test_mutant_a_wrong_byte_in_the_table(self):
        for name, (size, *_, code) in self.pieces.items():
            kind = int(self.pieces[name][1]) | self.pieces[name][2] << 1 | self.pieces[name][3] << 2
            for m, where in ((5, 0), (10, 0), (5, 1), (6, 1)):  # another lane, or another place that is written
                row = code.index(proofs_of.places_table(size)) + (16 * kind + m) * 8 * size
                at = next(row + 4 * size * where + i for i in range(4 * size) if where or code[row + 4 * size + i])  # of a place that counts, or of any mask
                at += size - 1 if where else 0  # the byte with the highest bit of a place
                bad = code[:at] + bytes([code[at] ^ (0x80 if where else 1)]) + code[at + 1:]
                with self.subTest(name=name, mask=m, where=where):
                    said = [answers([q]) for q in self.queries(name, bad, [m])]
                    self.assertIn(SPOILED, said)
                    self.assertTrue(set(said) <= {PROVED, SPOILED})
                    self.assertEqual(answers(self.queries(name, bad, [m ^ 1, m ^ 8])), PROVED)  # the other rows are as they were
                    with self.assertRaises(solver.Reject):
                        proofs_of.four(name, bad)

    def test_mutant_a_wrong_count(self):
        for name in self.pieces:
            bad = self.changed(name, r"call i64 @llvm\.ctpop\.i64\(i64 (%\d+)\)", r"and i64 \1, 7")
            wrong = [q for q in self.queries(name, bad, [9]) if q[0].split("/")[-1].startswith("count")]
            self.assertEqual([answers([q]) for q in wrong], [SPOILED], name)
            self.assertEqual(answers([q for q in self.queries(name, bad, [9]) if not q[0].split("/")[-1].startswith("count")]), PROVED)

    def test_mutant_another_order(self):
        """Two elements that are kept change places: the same elements, and not a stable partition any more"""
        for name, (size, kept, up, reverse, code) in self.pieces.items():
            m = 0b0110 if kept else 0b1001
            row = code.index(proofs_of.places_table(size)) + (16 * (int(kept) | up << 1 | reverse << 2) + m) * 8 * size
            one, two = (row + size * (k if up else 3 - k) for k in (0, 1))
            bad = bytearray(code)
            bad[one:one + size], bad[two:two + size] = code[two:two + size], code[one:one + size]
            wrong = [q for q in self.queries(name, bytes(bad), [m]) if re.search("/place [01][.]", q[0])]
            self.assertEqual([answers([q]) for q in wrong], [SPOILED] * 2, name)

    def test_mutant_a_store_that_is_too_wide(self):
        """Everything is written, and not only what the program writes: a byte behind the end, or a race with somebody else"""
        for name, (size, kept, up, *_, code) in self.pieces.items():
            few = 0 if kept else 15  # one place is written
            wide = self.changed(name, r"@llvm\.x86\.avx2\.maskstore\.(d|q\.256)\(ptr (%\d+), <4 x i(\d+)> (%\d+), ", r"@llvm.x86.avx2.maskstore.\1(ptr \2, <4 x i\3> splat (i\3 -1), ")
            try:  # LLVM may write a store with a mask of ones as a plain one, and that is refused without a question
                said = [answers([q]) for q in self.queries(name, wide, [few]) if "/nothing else." in q[0]]
            except solver.Reject as e:
                self.assertIn("something else than a masked store", str(e))
                said = [SPOILED]
            self.assertEqual(said, [SPOILED], name)
            blend = self.changed(name, r"  call void @llvm\.x86\.avx2\.maskstore\.\S+?\(ptr (%\d+), <4 x (i\d+)> (%\d+), <4 x i\d+> (%\d+)\)",
                                 r"  %was = load volatile <4 x \2>, ptr \1, align 1\n  %bits = icmp slt <4 x \2> \3, zeroinitializer\n  %both = select <4 x i1> %bits, <4 x \2> \4, <4 x \2> %was\n  store <4 x \2> %both, ptr \1, align 1")
            with self.assertRaisesRegex(solver.Reject, "something else than a masked store"):  # puts back what was there: no byte changes, and still nobody may do it. The load is volatile, or LLVM makes a masked store of these lines again
                self.queries(name, blend, [few])


RUST = """#![allow(clippy::missing_safety_doc)]
use std::ptr::copy_nonoverlapping as copy;
// glidesort's partition from both ends, written out four times
macro_rules! both {
    ($name:ident, $t:ty, $less:expr) => {
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $name(p: *mut $t, n: usize, q: *mut $t, t: u64, r: *mut $t) -> usize {
            unsafe {
                let less = $less;
                let all = 8 * n;
                let (mut scan, mut scan_end) = (p, p.add(all));
                let (mut begin, mut at_end) = (0usize, 0usize);
                let (mut scratch, mut dest_end) = (r, q.add(all));
                let scratch_end = r.add(all);
                for _ in 0..n {
                    macro_rules! one {
                        () => {
                            let k = less(&*scan, t);
                            copy(scan, q.add(begin), 1);
                            copy(scan, scratch.sub(begin), 1);
                            begin += k as usize;
                            scan = scan.add(1);
                            scratch = scratch.add(1);
                            scan_end = scan_end.sub(1);
                            dest_end = dest_end.sub(1);
                            let k = less(&*scan_end, t);
                            copy(scan_end, dest_end.add(at_end), 1);
                            copy(scan_end, scratch_end.sub(at_end + 1), 1);
                            at_end += k as usize;
                        };
                    }
                    one!();
                    one!();
                    one!();
                    one!();
                }
                begin | at_end << 32
            }
        }
    };
}
both!(ends_u64, u64, |x: &u64, t: u64| *x < t);
both!(ends_i32, i32, |x: &i32, t: u64| *x < t as i32);
both!(ends_pair, (u32, u32), |x: &(u32, u32), t: u64| x.0 < t as u32);
both!(ends_f64, f64, |x: &f64, t: u64| *x < t as f64);

/// The indices of all elements below t, eight steps in a turn
#[unsafe(no_mangle)]
pub unsafe extern "C" fn places(p: *const u32, n: usize, q: *mut u32, t: u64, _r: *mut u32) -> usize {
    unsafe {
        let (mut c, mut i) = (0usize, 0u32);
        for k in 0..n {
            let s = p.add(8 * k);
            macro_rules! one {
                ($j:expr) => {
                    *q.add(c) = i + $j;
                    c += (*s.add($j as usize) < t as u32) as usize;
                };
            }
            one!(0); one!(1); one!(2); one!(3); one!(4); one!(5); one!(6); one!(7);
            i = i.wrapping_add(8);
        }
        c
    }
}
"""


class FromRust(unittest.TestCase):
    """Loops as rustc writes them"""

    def test_from_source_to_machine_code(self):
        d = base.fresh("rust-source")
        (d / "loops.rs").write_text(RUST)
        base.run(["rustc", "--edition=2024", "-Copt-level=3", "-Ctarget-cpu=x86-64-v3", "-Ccodegen-units=1", "-Cno-vectorize-loops", "-Cno-vectorize-slp", "-Cllvm-args=-unroll-threshold=0 -unroll-runtime=false -unroll-allow-partial=false", "--crate-type=lib",
                  "--emit=llvm-ir", d / "loops.rs", "-o", d / "loops.ll"])
        text = (d / "loops.ll").read_text()
        found, rows, folder = planned("rust", text)
        self.assertEqual({r["function"]: (r["mode"], r["why"]) for r in rows}, dict.fromkeys(("ends_u64", "ends_i32", "ends_pair", "places"), ("partition", "")))
        (m,) = kernels.survey(folder / "survey/vec/dynout")
        self.assertIn("floating point", {x["function"]: x.get("why") for x in m["loops"]}["ends_f64"])  # IEEE comparisons stay what they are
        now, log = lowered(folder, found)
        self.assertEqual([x["action"] for x in log], ["lowered"] * 4)
        libs = library(folder, "o3", text), library(folder, "fast", now)
        rng, p, q, r = random.Random(35), Arena(), Arena(), Arena()
        like = {"ends_u64": "both64", "ends_i32": "both32", "ends_pair": "both64", "places": "places32"}
        for name, kind in like.items():
            for n in LENGTHS:
                for share in SHARES:
                    source = data(kind, n, share, rng)
                    for apart in (True, False):  # the second one in place, as the first call of a sort does it
                        if name == "places" and not apart:
                            continue
                        out = []
                        for lib in libs:
                            a = p.put(source, 256)
                            q.put(b""), r.put(b"")
                            out.append((function(lib, name)(a, n, q.at + 4096 if apart else a, KEY, r.at + 4096), p.all(), q.all(), r.all()))
                        self.assertEqual(*out, (name, n, share, apart))


class Refused(unittest.TestCase):
    def test_loops_that_are_none_of_these(self):
        two = partition("x")
        some = {
            "floats": (partition("floats", 64, None, 4, test="  %fl{tag} = uitofp i64 {x} to double\n  %is{tag} = fcmp olt double %fl{tag}, 1.0\n"), "floating"),
            "three": (partition("three", 64, None, 3), None),
            "five": (partition("five", 64, None, 5), "steps in one turn"),
            "bytes": (partition("bytes", 8, None, 8), "4 or 8 bytes"),
            "words": (partition("words", 32, None, 8, index=16), "4 or 8 bytes"),
            "mixed": (partition("mixed").replace("icmp ult i64 %xf2, %t", "icmp ugt i64 %xf2, %t"), "decide in different ways"),
            "other": (partition("other").replace("store i64 %xf3, ptr %of3.0", "store i64 %t, ptr %of3.0"), "write different things"),
            "volatile": (partition("volatile").replace("store i64 %xf3, ptr %of3.0", "store volatile i64 %xf3, ptr %of3.0"), ""),
            "atomic": (partition("atomic").replace("store i64 %xf3, ptr %of3.0, align 1", "store atomic i64 %xf3, ptr %of3.0 monotonic, align 8"), ""),
            "gaps": (partition("gaps").replace("%mf3 = mul i64 %wf3, 8", "%mf3 = mul i64 %wf3, 16"), ""),
            # the cursor decides when the loop ends
            "full": (partition("full", latch="  %more = icmp ult i64 %c4, %n\n  br i1 %more, label %loop, label %end"), "data can end the loop"),
            "calls": (partition("calls", before="  call void @elsewhere()\n"), ""),
        }
        _, survey = base.look("refused", module(*[f for f, _ in some.values()], two, "declare void @elsewhere()\n"))
        (m,) = kernels.survey(survey)
        said = {x["function"]: x for x in m["loops"]}
        self.assertEqual(said.pop("x")["mode"], "partition")
        for name, (_, want) in some.items():
            with self.subTest(loop=name):
                self.assertNotEqual(said.get(name, {}).get("mode"), "partition")
                self.assertTrue(name not in said or said[name].get("why"))
                self.assertIn(want or "", said.get(name, {}).get("why", want or ""))

    def test_loops_of_the_other_kinds_stay_what_they_are(self):
        """Four bytes in a row and a cursor that moves by one for each bit: nearly a partition, but an expansion if all four are kept. Whoever refuses it as the one has to look for the other."""
        loops = {"pack": partition("pack", 8, None, 4, outs=("q yes up",)), "keep8": base.keep(8, "keep8"), "two64": partition("two64")}
        (m,) = kernels.survey(base.look("others", module(*loops.values()))[1])
        self.assertEqual({x["function"]: x.get("mode") for x in m["loops"]}, {"pack": "expand", "keep8": "compact", "two64": "partition"})

    def test_functions_that_forbid_it(self):
        text = module(partition("two64")).replace('"target-cpu"="x86-64-v3"', '"target-cpu"="x86-64"')
        self.assertEqual(list(kernels.survey(base.look("old", text)[1])), [])

    def test_a_plan_that_says_otherwise(self):
        found, _, folder = planned("otherwise", module(partition("two64"), partition("keep64", outs=("q yes up",))))
        self.assertEqual({x["action"] for x in lowered(folder, found)[1]}, {"lowered"})
        param = lambda **new: lambda e: e["params"].update(new)  # noqa: E731
        for change, why in ((param(turn_sha256="0" * 64), "not the one that was proved"), (lambda e: e["params"]["dynout"].update(mode="compact"), "another kind"), (lambda e: e.update(ir_sha256="0" * 64), "not the one that was proved"),
                            (param(lanes=8, width=8), "no such number of lanes"), (param(lanes=0, width=0), "no such number of lanes")):
            now, log = lowered(folder, found, change)
            with self.subTest(why=why):
                self.assertEqual({x["action"] for x in log}, {"skipped"})
                self.assertTrue(all(why in x["why"] for x in log), log)
                self.assertNotIn("maskstore", now)


class Spoiled(unittest.TestCase):
    """Descriptions, contracts and conditions with something wrong in them"""

    @classmethod
    def setUpClass(cls):
        cls.loops, cls.contracts, cls.m, cls.codes = surveyed()

    def check(self, name, change=lambda d: None, contract=None, of=lambda c: None):
        x, t = self.loops[name]
        about, text, c = copy.deepcopy(x["about"]), json.loads(t["text"]), copy.deepcopy(self.contracts[contract or name])
        of(c)
        for d in (about, text):
            change(d)
        return proofs_of.check(c, about, json.dumps(text))

    def test_a_turn_with_something_wrong_in_it(self):
        for name in self.loops:
            self.assertIsNone(self.check(name)[1], name)
        first = lambda k, n=0, **new: lambda d: d[k][n].update(new)  # noqa: E731

        def swapped(d):  # the elements of two steps
            v = d["targets"][0]["vals"]
            v[1], v[2] = v[2], v[1]

        def bits(d):
            w = d["groups"][0]["when"]
            w[0], w[1] = w[1], w[0]

        def order(d):
            i, j = (k for k, x in enumerate(d["order"]) if x[0] == 0 and x[1] in (0, 1))
            d["order"][i], d["order"][j] = d["order"][j], d["order"][i]

        def counts(d):  # one more than were kept
            p = next(p for p in d["phis"] if p["group"] >= 0)
            p["always"] = "1"

        def twice(d):
            next(p for p in d["phis"] if p["group"] >= 0)["unit"] = "2"
        changes = {"elements": swapped, "bits": bits, "order": order, "count": counts, "unit": twice, "kept": first("targets", kept=False), "down": first("targets", up=False), "size": first("targets", size=4),
                   "root": lambda d: d["targets"][0].update(root=d["targets"][1]["root"]), "outputs change places": lambda d: d["targets"].reverse(), "one output": lambda d: d["targets"].pop(),
                   "no question": lambda d: d["pairs"].pop(), "another end": lambda d: d["more"].update({"is": not d["more"]["is"]}), "a value that stays": lambda d: d["phis"].pop(0),
                   "stream": lambda d: d["streams"][0].update(hi=d["streams"][0]["hi"] + 8), "stream elsewhere": lambda d: d["streams"][0].update(lo=d["streams"][0]["lo"] + 8, hi=d["streams"][0]["hi"] + 8)}
        for name in ("two64", "both64"):
            for what, change in changes.items():
                with self.subTest(loop=name, change=what):
                    facts, why = self.check(name, change)
                    self.assertIsNone(facts)
                    self.assertTrue(why)

    def test_an_input_that_is_written_too_early(self):
        """Input and output may only lie on each other if the output runs behind the input of the very same steps. Said of any other two areas, that is wrong."""
        def behind(k):
            def change(d):
                x = [x for x in d["pairs"] if x["how"] == "apart"][k]
                x["how"] = "behind"
            return change
        for name in ("both64", "back64", "two64"):
            n = sum(x["how"] == "apart" for x in self.loops[name][0]["about"]["pairs"])
            self.assertGreater(n, 0)
            for k in range(n):
                facts, why = self.check(name, behind(k))
                self.assertIsNone(facts)
                self.assertIn("output", why)
        x, t = self.loops["early32"]  # writes the number of an element, and then looks at the element
        self.assertEqual([p["how"] for p in x["about"]["pairs"]], ["apart"])
        self.assertEqual(self.check("early32", behind(0)), (None, "a turn may read what it has just written"))
        # A turn that reads an element after a later place was written: the contract with its first load behind all stores
        def late(c):
            e = c["effects"]
            loads = [x for x in e if x["kind"] == "load"]
            last, one = max(x["ord"] for x in e), loads[-1]
            stores = [x for x in e if x["kind"] == "store" and x["ord"] < one["ord"]]
            self.assertTrue(stores)
            loads[0]["ord"], one["ord"] = last + 1, loads[0]["ord"]
        self.assertIsNone(self.check("keep64", of=late)[0])

    def test_the_turn_of_another_loop(self):
        for claim, contract in (("two64", "noalias"), ("two64", "back64"), ("back64", "two64"), ("two64", "keep64"), ("keep64", "two64"), ("both64", "both32"), ("two32", "between"), ("places64", "keep64"), ("two64", "two64.12"), ("last64", "two64")):
            facts, why = self.check(claim, contract=contract)
            with self.subTest(claim=claim, contract=contract):
                self.assertEqual(facts is None, contract != "noalias", why)  # these two differ in what `ask` says alone, and that is for the entrance

    def test_undef_and_poison(self):
        """Every loop goes through pare_alive2/noundef_gate.py, which wants each key to be initialized: that is what the freeze behind each load of the fast loop is for"""
        for name in ("two64", "both64", "between", "places32"):
            with mock.patch.object(proofs_of.noundef_gate, "judge", wraps=proofs_of.noundef_gate.judge) as judge:
                self.assertIsNone(self.check(name)[1])
                judge.assert_called_once()
            nodes = self.contracts[name]["body"]["nodes"]
            wants = {i for n in proofs_of.noundef_gate.judge(self.contracts[name]).requires if n.kind == "initialized" for i in n.nodes}
            loads = {i for i, n in enumerate(nodes) if n["op"] == "load"}
            self.assertEqual(len(loads), len(self.loops[name][0]["about"]["order"]) // len(self.loops[name][0]["about"]["targets"]) if name != "both64" else 8)
            if name != "places32":  # there a key is used once, and any number will do
                self.assertLessEqual(loads, wants)
        with mock.patch.object(proofs_of.noundef_gate, "judge", return_value=mock.Mock(refused=["load 3 is poison"], requires=[])):
            self.assertEqual(self.check("two64"), (None, "undef or poison: load 3 is poison"))

        def promised(c):
            (x,) = [x for x in c["live_ins"] if x["kind"] == "argument" and x["arg"] == 3]
            x["range"], x["noundef"] = ["0", "100"], False
        facts, why = self.check("two64", of=promised)
        self.assertIsNone(facts)
        self.assertRegex(why, r"undef or poison: live-in \d+ has range without noundef")

    def test_keys_that_may_be_poison(self):
        """What decides about an element is computed with a promise, or frozen. The new code may rely on no promise, and a frozen number is not the one that is written, if that may be undef."""
        tests = {"nsw": "  %y{tag} = add nsw i32 {x}, 1\n  %is{tag} = icmp slt i32 %y{tag}, %tt\n", "disjoint": "  %y{tag} = or disjoint i32 {x}, %tt\n  %is{tag} = icmp slt i32 %y{tag}, 77\n",
                 "or": "  %y{tag} = or i32 {x}, %tt\n  %is{tag} = icmp slt i32 %y{tag}, 77\n", "frozen": "  %y{tag} = freeze i32 {x}\n  %is{tag} = icmp slt i32 %y{tag}, 77\n"}
        loops = {k: partition(k, 32, None, 4, test=v) for k, v in tests.items()}
        loops["init"] = re.sub(r"(%x\w+ = load i32, .*, align 1)", r"\1, !noundef !{}", loops["frozen"].replace("@frozen(", "@init("))
        text = module(*loops.values())
        found, rows, folder = planned("poison", text)
        self.assertEqual({r["function"]: r["why"] for r in rows}, {"nsw": "", "or": "", "init": "", "disjoint": "a carried value ends as something else", "frozen": "a turn writes somewhere else"})
        now, _ = lowered(folder, found)
        self.assertNotRegex(re.search(r"@nsw\(.*?^loop:(.*?)(?=^\S)", now, re.M | re.S)[1], r"(nsw|nuw|disjoint) <")
        libs, blocks, rng, p, q, r = (library(folder, "o3", text), library(folder, "fast", counted(now))), None, random.Random(36), Arena(), Arena(), Arena()
        blocks = ctypes.c_int64.in_dll(libs[1], "blocks")
        for name in ("nsw", "or", "init"):
            for n in LENGTHS:
                out, source = [], data("narrow", n, 50, rng)
                for lib in libs:
                    a, blocks.value = p.put(source, 64), 0
                    q.put(b""), r.put(b"")
                    out.append((function(lib, name)(a, n, q.at + 4096, KEY, r.at + 4096), q.all(), r.all()))
                self.assertEqual(*out, (name, n))
                self.assertEqual(blocks.value, n if n >= 2 else 0)
        contracts, _ = base.look("poison.contracts", text)
        (c,) = [c for c in schema.load(contracts, check=False).contracts if c["kind"] == "loop" and planner.key(c)[0] == "init"]
        (m,) = kernels.survey(folder / "survey/vec/dynout")
        x = next(x for x in m["loops"] if x["function"] == "init")
        self.assertIsNone(proofs_of.check(copy.deepcopy(c), x["about"], m["turns"][x["turn"]]["text"])[1])
        marked = [n for n in c["body"]["nodes"] if "maybe_undef" in n.get("f", ())]
        for n in marked:
            n["f"].remove("maybe_undef")
        if marked:  # a contract that hides what may be undef
            facts, why = proofs_of.check(c, x["about"], m["turns"][x["turn"]]["text"])
            self.assertIsNone(facts)
            self.assertIn("undef or poison", why)

    def entrance(self, name, change):
        """(queries of the conditions in front as they are, and with something else in their IR)"""
        _, t = self.loops[name]
        spec, turn = t["blocks"][0]["entrance"], proofs_of.turn_of(t["text"])
        body = proofs.functions(self.m["blocks"])[spec["name"]]
        bad = change(body)
        self.assertNotEqual(body, bad)
        return list(proofs_of.cut_entrance_queries(turn, spec, body)), lambda: list(proofs_of.cut_entrance_queries(turn, spec, bad))

    def test_conditions_that_are_not_enough(self):
        """Each question whether two areas are apart is left out once: aliasing that nobody asks about"""
        for name in ("two64", "back64", "both64", "keep64"):
            _, t = self.loops[name]
            body = proofs.functions(self.m["blocks"])[t["blocks"][0]["entrance"]["name"]]
            asked = re.findall(r"^  (%\d+) = icmp ule i64 .*$", body, re.M)[:-1]  # the last one is about the number of turns
            pairs = [x for x in self.loops[name][0]["about"]["pairs"] if x["ask"]]
            self.assertEqual(len(asked), len(pairs), name)
            for i, x in enumerate(asked):
                good, bad = self.entrance(name, lambda b: re.sub(rf"^  {x} = icmp ule i64 .*$", f"  {x} = icmp eq i64 0, 0", b, flags=re.M))
                if i == 0:
                    self.assertEqual(answers(good), PROVED, name)
                said = {q[0]: answers([q]) for q in bad() if " in all" in q[0]}
                self.assertIn(SPOILED, said.values(), (name, i))
                self.assertEqual(len({k.split()[1] for k, v in said.items() if v != PROVED}), 1, (name, i, said))  # this pair, and no other

    def test_whole_elements_and_turns(self):
        for name in ("two64", "both64"):
            _, bad = self.entrance(name, lambda b: re.sub(r"and i64 (%\d+), 7", r"and i64 \1, 3", b))
            self.assertIn(SPOILED, [answers([q]) for q in bad() if q[0].endswith("in all, one")], name)
            _, bad = self.entrance(name, lambda b: re.sub(r"icmp ule i64 (%\d+), 36028797018963968", r"icmp ule i64 \1, -1", b))
            self.assertIn(SPOILED, [answers([q]) for q in bad() if q[0] == "how many"], name)
        _, bad = self.entrance("both64", lambda b: b.replace("i64 -1\n", "i64 -2\n") if "i64 -1\n" in b else re.sub(r"sub i64 (%\d+), 1\n", r"sub i64 \1, 2\n", b, count=1))
        self.assertIn(SPOILED, [answers([q]) for q in bad() if q[0] in ("how many", "the last one")])

    def test_the_machine_code_of_another_turn(self):
        codes = lambda name: (proofs_of.turn_of(self.loops[name][1]["text"]), self.loops[name][1]["blocks"][0])  # noqa: E731
        for one, other in (("two64", "back64"), ("two32", "back32"), ("both64", "both64"), ("places64", "keep64"), ("between", "narrow")):
            turn, spec = codes(one)
            self.assertEqual(answers(proofs_of.whole_queries(turn, spec, self.codes[spec["name"]])), PROVED)
            if one != other:
                try:
                    said = answers(proofs_of.whole_queries(turn, spec, self.codes[codes(other)[1]["name"]]))
                except solver.Reject:
                    said = "refused"
                self.assertIn(said, (SPOILED, "refused") if one != "two64" else (PROVED, SPOILED, "refused"), (one, other))  # the first two read, decide and compute the same: they differ in where they write

    def test_mutants_of_the_front(self):
        """Another comparison, another carried value, a bit of another group"""
        text = self.m["blocks"].read_text()
        turn, spec = proofs_of.turn_of(self.loops["two64"][1]["text"]), self.loops["two64"][1]["blocks"][0]
        body = re.search(rf"^define i64 @{spec['name']}\(.*?^}}", text, re.M | re.S)[0]
        for old, new, what in ((r"icmp ult <4 x i64>", "icmp ule <4 x i64>", "group"), (r"call i64 @llvm\.ctpop\.i64\(i64 (%\d+)\)", r"and i64 \1, 7", "carried"), (r"ret i64 (%\d+)", r"%flip = xor i64 \1, 16\n  ret i64 %flip", "no other bit")):
            self.assertEqual(len(re.findall(old, body)), 1, body)
            bad = proofs_of.assembled(text.replace(body, re.sub(old, new, body)).encode(), [spec["name"]])[spec["name"]]
            said = {q[0]: answers([q]) for q in proofs_of.whole_queries(turn, spec, bad)}
            self.assertIn(SPOILED, [v for k, v in said.items() if what in k], what)
            self.assertEqual({v for k, v in said.items() if what not in k}, {PROVED}, what)

    def test_pieces_for_other_outputs(self):
        """The planner looks at the names of the pieces: one that puts what is kept where the rest should go is proved, and wrong here"""
        x, t = self.loops["both64"]
        t = copy.deepcopy(t)
        spec = t["blocks"][0]
        enter = proofs.functions(self.m["blocks"])
        self.assertEqual(len(dynout_planner.needed(x, t, spec, self.codes, enter, 0)), 6)
        spec["units"][0], spec["units"][1] = spec["units"][1], spec["units"][0]
        with self.assertRaisesRegex(ValueError, "pieces for other outputs"):
            dynout_planner.needed(x, t, spec, self.codes, enter, 0)


class Sanitized(unittest.TestCase):
    """The plugin with ASan and UBSan looks at all loops and lowers them, and does the same as without"""

    def test_nothing_to_complain_about(self):
        found, _, folder = planned("sane", module(*every().values()))
        plain, _ = lowered(folder, found)
        (plan,), so = folder.glob("plan*.json"), evis(sanitize=True)
        env = {"LD_PRELOAD": " ".join(base.run(["gcc", f"-print-file-name={x}"]).stdout.strip() for x in ("libasan.so", "libubsan.so")), "ASAN_OPTIONS": "detect_leaks=0:alloc_dealloc_mismatch=0", "UBSAN_OPTIONS": "print_stacktrace=1"}
        (folder / "sane").mkdir()
        for passes, out, more in (("evis-survey", folder / "nothing.ll", {"EVIS_SURVEY": folder / "sane", "EVIS_SURVEY_ENGINES": "vec"}), ("evis-lower,verify", folder / "sane.ll", {"EVIS_PLAN": plan, "EVIS_LOG": folder / "sane.log"})):
            r = base.llvm("opt", f"-load-pass-plugin={so}", f"-passes={passes}", "-S", folder / "in.ll", "-o", out, env={**env, **more})
            self.assertNotIn("runtime error", r.stderr)
            self.assertNotIn("AddressSanitizer", r.stderr)
        self.assertEqual((folder / "sane.ll").read_text(), plain)
        self.assertEqual([json.loads(x)["action"] for x in (folder / "sane.log").read_text().splitlines()], ["lowered"] * len(found))
        same = [[f.read_bytes() for f in sorted((folder / d / "vec/dynout").iterdir())] for d in ("survey", "sane")]
        self.assertEqual(same[0], same[1])


class Plans(unittest.TestCase):
    def test_what_is_planned_and_what_is_not(self):
        text = module(*every().values())
        found, rows, folder = planned("plans", text, None)
        self.assertEqual({r["function"]: r["why"] for r in rows if r["why"]}, {})
        for c in found:
            self.assertEqual((c.engine, c.kind, c.plan_kind, c.params["dynout"]), ("evis_vec", "lanes", "vec_lanes", {"mode": "partition"}))
            self.assertLess(1.25 * c.cost.kernel_uops_per_turn, c.cost.scalar_uops_per_turn)
            self.assertEqual(c.params["min"], 2)
        self.assertEqual(dynout_planner.HEAVY, (arbiter.HEAVY_ENTRY, arbiter.HEAVY_TURNS))
        result = arbiter.arbitrate(found)
        self.assertEqual({x.candidate.function for x in result.accepted}, set(every()))
        plan, _ = arbiter.make_plan(result, kernels.evis_digest(), "0" * 64)
        self.assertEqual(plan_schema.verify_plan(plan), (True, []))
        least = {e["function"]: e["params"]["min"] for e in plan["stage2_lowering"]}  # the arbiter starts nothing before 16 turns, and an entry with many questions needs 32
        self.assertEqual({k: least[k] for k in ("keep64", "both64", "both32", "noalias")}, {"keep64": 16, "both64": 32, "both32": 32, "noalias": 16})
        for value, why in (("0", "switched off"), ("1", None)):
            with mock.patch.dict("os.environ", {"EVIS_DYNOUT_PARTITION": value}):
                _, rows, _ = planned(f"switch{value}", module(partition("two64")), None)
            self.assertEqual([why in r["why"] if why else r["why"] for r in rows], [True if why else ""])

    def test_command_line(self):
        contracts, survey = base.look("main", module(partition("two64"), partition("keep64", outs=("q yes up",))))
        plan = contracts.parent / "made.json"
        for more, n in (([], 2), (["--only", "keep"], 1)):
            dynout_planner.main([str(contracts), str(survey.parent), str(plan), *more])
            self.assertEqual(plan_schema.verify_plan(json.loads(plan.read_text())), (True, []))
            self.assertEqual(len(json.loads(plan.read_text())["stage2_lowering"]), n)


class Times(unittest.TestCase):
    """LLVM -O3 alone against -O3 behind Engine A. The bounds are far from what is measured (docs/w3_partition_report.md): this finds a kernel that has become useless."""

    def test_partitions(self):
        text = module(partition("two64"), every()["both64"], every()["both32"], every()["places32"])
        found, _, d = planned("times", text)
        libs = library(d, "o3", text), library(d, "fast", lowered(d, found)[0])
        (d / "timer.c").write_text(base.TIMER)
        base.run(["cc", "-O2", "-shared", "-fPIC", d / "timer.c", "-o", d / "timer.so"])
        calls = ctypes.CDLL(str(d / "timer.so")).calls
        calls.restype, calls.argtypes = ctypes.c_double, [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_int64)]
        p, q, r = Arena(256), Arena(256), Arena(256)
        for name in ("two64", "both64", "both32", "places32"):
            for elements, least in ((64, 0.8), (4096, 1.2)):
                n, rng, at, rows = elements // STEPS.get(name, 4), random.Random(elements), p.at, []
                for _ in range(65536 // elements):
                    source = data(name, n, 50, rng)
                    ctypes.memmove(at, source, len(source))
                    rows.append((at, n, q.at, KEY, r.at))
                    at += len(source)
                table, fs = (ctypes.c_uint64 * (5 * len(rows)))(*[x for row in rows for x in row]), [ctypes.cast(getattr(lib, name), ctypes.c_void_p) for lib in libs]
                best, sums = [1e18, 1e18], [0, 0]
                for _ in range(40):
                    for k, f in enumerate(fs):
                        s = ctypes.c_int64()
                        best[k], sums[k] = min(best[k], calls(f, table, len(rows), s)), s.value
                self.assertEqual(*sums)
                print(f"  {name:8} {elements:5} elements {best[0] / 65536:6.3f} ns -> {best[1] / 65536:6.3f} ns for each  {best[0] / best[1]:5.2f}x", flush=True)
                self.assertGreater(best[0] / best[1], least, (name, elements))


if __name__ == "__main__":
    unittest.main()

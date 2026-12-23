#!/usr/bin/env python3
"""Tests of `pare_contract/mixers.py` and `pare_contract/varlen.py`.

    python3 -B tools/test_pare_mixers_varlen.py [-v] [Class ...]
    python3 -B tools/test_pare_mixers_varlen.py --targets [DIR] write target/scratch/targets.json, from the profiles of runtime_bench.py in DIR
    python3 -B tools/test_pare_mixers_varlen.py --coverage      what both find in target/pare-bench-runtime/results.json with more time
    python3 -B tools/test_pare_mixers_varlen.py --audit         Corruption for every claim that --coverage counts

    Synthetic    small Rust loops with made-up constants, compiled here with the live plugin. The claims are run against the machine code.
    Impostors    loops that are almost right, contracts that are incomplete or broken, claims that are nonsense
    RealCrates   loops of the benchmark (target/scratch/targets.json), each proved from scratch
    Names        the same with every name replaced by a random one: same claims, same proofs
    Corruption   every number, operator and condition of every proved claim changed, every part left out: nothing false may be accepted
    FastPath     what is known about a fast path never passes for the whole loop, not even if the contract is tampered with
    Wired        `hacks.gate` and `hacks.discover` give the same proofs, claims survive as JSON, and claims about loops inside are used

`Judge` is a second opinion on claims. It shares no code with the checker: it runs contracts on plain integers and says once more, in
its own words, what every claim means. At most WORKERS processes run at any time. Work files go to target/pare-mixers-varlen-tests.
"""
import collections
import copy
import ctypes
import dataclasses
import itertools
import json
import random
import re
import shutil
import signal
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import z3

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "tools/pare_bench")]

import test_pare_contract as base  # noqa: E402
from pare_contract import audit, census, fingerprint, hacks, laws, mixers, schema, varlen, verify  # noqa: E402
from pare_contract.region import RegionContract  # noqa: E402
from pare_contract.solvers import InZ3  # noqa: E402

WORK = ROOT / "target/pare-mixers-varlen-tests"
TARGETS = ROOT / "target/scratch/targets.json"
COVERED = ROOT / "target/pare-mixers-varlen-coverage.json"  # what --coverage found
WORKERS = 3
FAST = hacks.FAST_PATH

RUST = """#![crate_type = "cdylib"]
#![no_std]
#[panic_handler] fn panic(_: &core::panic::PanicInfo) -> ! { loop {} }
#[no_mangle] extern "C" fn rust_eh_personality() {}
const A: u64 = 0x9d3f_81c6_2b5e_7a49;
const B: u64 = 0x51c7_e30b_94ad_2f65;
extern "C" { #[link_name = "strnlen"] fn rare(p: *const u8, h: u32) -> u32; }  // any function that comes from outside
#[inline(always)] fn stir(x: u64) -> u64 { let x = x.wrapping_mul(A); let x = x ^ (x >> 29); x.wrapping_mul(B).rotate_left(17) }
#[no_mangle] pub unsafe extern "C" fn four_lanes(p: *const u64, n: usize, s: *mut u64) {
    let (mut a, mut b, mut c, mut d) = (*s, *s.add(1), *s.add(2), *s.add(3)); let mut i = 0;
    while i < n { let q = p.add(4 * i); a = stir(a ^ *q); b = stir(b ^ *q.add(1)); c = stir(c ^ *q.add(2)); d = stir(d ^ *q.add(3)); i += 1; }
    *s = a; *s.add(1) = b; *s.add(2) = c; *s.add(3) = d;
}
#[no_mangle] pub unsafe extern "C" fn entangled(p: *const u32, n: usize, s: *mut u32) {
    let (mut a, mut b) = (*s, *s.add(1)); let mut i = 0;
    while i < n { a = a.wrapping_add(*p.add(i)).rotate_left(11); b = b.wrapping_mul(0x2c1b_3c6d) ^ a; i += 1; }
    *s = a; *s.add(1) = b;
}
#[no_mangle] pub unsafe extern "C" fn folded(p: *const u64, n: usize, mut s: u64) -> u64 {
    let mut i = 0;
    while i < n { let m = ((*p.add(2 * i) ^ s) as u128) * ((*p.add(2 * i + 1) ^ A) as u128); s = (m as u64) ^ ((m >> 64) as u64); i += 1; } s
}
macro_rules! code { ($name:ident, $low:expr, $bits:expr, $t1:expr, $t2:expr, $t3:expr) => {
#[no_mangle] pub unsafe extern "C" fn $name(mut p: *const u8, e: *const u8, mut h: u32) -> u32 {
    while p < e {
        let b = *p; let mut v = (b & $low) as u32; let mut k = 1usize;
        if $t1(b) { let b = *p.add(1); v |= ((b & $low) as u32) << $bits; k = 2;
            if $t2(b) { let b = *p.add(2); v |= ((b & $low) as u32) << (2 * $bits); k = 3;
                if $t3(b) { let b = *p.add(3); v |= ((b & $low) as u32) << (3 * $bits); k = 4; } } }
        h = h.rotate_left(5) ^ v; p = p.add(k);
    } h
} } }
code!(seven, 0x7f, 7, |b| b & 0x80 != 0, |b| b & 0x80 != 0, |b| b & 0x80 != 0);
code!(six, 0x3f, 6, |b| b & 0xc0 == 0x40, |b| b & 0xc0 == 0x40, |b| b & 0xc0 == 0x40);
code!(odd_third, 0x7f, 7, |b| b & 0x80 != 0, |b| b & 0x80 != 0, |b| b & 0x40 != 0);
#[no_mangle] pub unsafe extern "C" fn leading(mut p: *const u8, e: *const u8, mut h: u32) -> u32 {
    while p < e {
        let b = *p; let v; let k;
        if b < 0x90 { v = b as u32; k = 1usize; }
        else if b < 0xd8 { v = ((b & 0x3f) as u32) << 7 | (*p.add(1) & 0x7f) as u32; k = 2; }
        else { v = ((b & 0x1f) as u32) << 14 | ((*p.add(1) & 0x7f) as u32) << 7 | (*p.add(2) & 0x7f) as u32; k = 3; }
        h = h.wrapping_mul(33) ^ v; p = p.add(k);
    } h
}
#[no_mangle] pub unsafe extern "C" fn fields(p: *const u16, n: usize, q: *mut [u8; 3]) {
    let mut i = 0;
    while i < n { let x = *p.add(i); let (r, g, b) = ((x >> 11) as u8, (x >> 5 & 63) as u8, (x & 31) as u8);
        *q.add(i) = [r << 3 | r >> 2, g << 2 | g >> 4, b << 3 | b >> 2]; i += 1; }
}
#[no_mangle] pub unsafe extern "C" fn records(mut p: *const u8, e: *const u8, mut h: u32) -> u32 {
    while p < e {
        let n = *p as usize; let q = p.add(1); let (mut s, mut i) = (0u32, 0);
        while i < n { s = s.rotate_left(3) ^ (*q.add(i) as u32); i += 1; }
        h = h.wrapping_mul(33) ^ s; p = q.add(n);
    } h
}
#[no_mangle] pub unsafe extern "C" fn rare_word(p: *const u64, n: usize, mut s: u64) -> u64 {
    let mut i = 0;
    while i < n { let w = *p.add(i); if w == B { s ^= rare(p as *const u8, i as u32) as u64; } s = stir(s ^ w); i += 1; } s
}
#[no_mangle] pub unsafe extern "C" fn rare_code(mut p: *const u8, e: *const u8, mut h: u32) -> u32 {
    while p < e {
        let b = *p; let mut v = (b & 0x7f) as u32; let mut k = 1usize;
        if b & 0x80 != 0 { let b = *p.add(1); v |= ((b & 0x7f) as u32) << 7; k = 2; if b & 0x80 != 0 { v = rare(p, h); k = 9; } }
        h = h.rotate_left(5) ^ v; p = p.add(k);
    } h
}
#[no_mangle] pub unsafe extern "C" fn needle(p: *const u64, n: usize, mut s: u64) -> u64 {
    let mut i = 0;
    while i < n { let w = *p.add(i); s = s.rotate_left(5) ^ w ^ (w.wrapping_mul(A) == B) as u64; i += 1; } s
}
#[no_mangle] pub unsafe extern "C" fn floats(p: *const f64, n: usize, s: *mut f64) {
    let (mut a, mut b) = (*s, *s.add(1)); let mut i = 0;
    while i < n { a = a * 1.5 + *p.add(2 * i); b = b * 1.5 + *p.add(2 * i + 1); i += 1; } *s = a; *s.add(1) = b;
}
"""

SYNTHETIC = {  # function -> (law, property, whole loop or fast path)
    "four_lanes": ("MixerLaw", "mixer", "whole region"), "entangled": ("MixerLaw", "mixer", "whole region"), "folded": ("VarlenLaw", "one case", "whole region"),
    "seven": ("VarlenLaw", "variable-length code", "whole region"), "six": ("VarlenLaw", "variable-length code", "whole region"),
    "odd_third": ("VarlenLaw", "variable-length code", "whole region"), "leading": ("VarlenLaw", "variable-length code", "whole region"),
    "fields": ("VarlenLaw", "one case", "whole region"), "records": ("VarlenLaw", "one case", "whole region"),
    "needle": ("VarlenLaw", "one case", "whole region"),
    "rare_word": ("MixerLaw", "mixer", "fast path"), "rare_code": ("VarlenLaw", "variable-length code", "fast path")}

REAL = (  # workload, end of the region's name, how many like it came before, law, property, whole loop or fast path
    ("ahash", "L0", 1, "VarlenLaw", "one case", "fast path"), ("ahash", "L0", 2, "VarlenLaw", "one case", "whole region"),
    ("bmp", "L0", 1, "VarlenLaw", "one case", "whole region"), ("bmp", "L1", 1, "VarlenLaw", "one case", "fast path"), ("bmp", "L1", 2, "VarlenLaw", "one case", "fast path"),
    ("hound", "L16", 1, "VarlenLaw", "cases", "whole region"), ("hound", "L17", 1, "VarlenLaw", "one case", "whole region"), ("hound", "L18", 1, "VarlenLaw", "one case", "whole region"),
    ("lz4_decompress", "L2", 1, "VarlenLaw", "cases", "fast path"), ("lz4_decompress", "L3", 1, "VarlenLaw", "one case", "whole region"), ("lz4_decompress", "L4", 1, "VarlenLaw", "one case", "whole region"),
    ("murmur3", "L0", 1, "MixerLaw", "mixer", "whole region"), ("murmur3", "L0", 2, "MixerLaw", "mixer by cases", "whole region"), ("murmur3", "L0", 3, "MixerLaw", "mixer by cases", "whole region"),
    ("ruzstd", "L0", 2, "MixerLaw", "mixer", "whole region"), ("ruzstd", "L1", 2, "VarlenLaw", "one case", "fast path"), ("ruzstd", "L3", 1, "VarlenLaw", "one case", "whole region"),
    ("ruzstd", "L4", 1, "VarlenLaw", "one case", "fast path"), ("ruzstd", "L5", 1, "VarlenLaw", "cases", "whole region"),
    ("seahash", "L0", 1, "MixerLaw", "mixer", "whole region"),
    ("unsigned_varint", "L0", 1, "VarlenLaw", "cases", "fast path"), ("unsigned_varint", "L1", 1, "VarlenLaw", "variable-length code", "whole region"),
    ("urlencoding", "L0", 1, "VarlenLaw", "cases", "fast path"), ("urlencoding", "L1", 2, "VarlenLaw", "one case", "whole region"), ("urlencoding", "L2", 1, "VarlenLaw", "one case", "whole region"),
    ("wildmatch", "L7", 1, "VarlenLaw", "variable-length code", "fast path"), ("wildmatch", "L9", 1, "VarlenLaw", "one case", "whole region"),
    ("xxh64", "L0", 1, "MixerLaw", "mixer", "whole region"), ("xxh64", "L0", 2, "MixerLaw", "mixer", "whole region"), ("xxh64", "L1", 1, "MixerLaw", "mixer", "whole region"),
    ("xxh64", "L1", 2, "MixerLaw", "mixer", "whole region"), ("xxh64", "L2", 1, "MixerLaw", "mixer", "whole region"), ("xxh64", "L2", 2, "MixerLaw", "mixer", "whole region"))


# -- proving -------------------------------------------------------------------------------------

def region_of(contract, near):
    r = RegionContract(contract, None, {k: RegionContract(c) for k, c in near.items()})
    return r.settled() if r.usable else r


def in_plain(p):
    """A proof as plain data. Digests are left out: they are over the text of the contract, names included."""
    def clean(x):
        return {k: clean(v) for k, v in x.items() if k != "digest"} if isinstance(x, dict) else [clean(v) for v in x] if isinstance(x, (list, tuple)) else x
    return {"proved": p.proved, "reason": p.reason, "requires": list(p.requires), "summary": json.loads(json.dumps(clean(p.summary)))}


def explain(contract, near):
    """The first claim of the two plug-ins that is proved, as JSON, and its proof. {"claim": None} if there is none."""
    out = {"claim": None, "refused": []}
    with verify.one_builder(), laws.deep():
        r = region_of(contract, near)
        for h in (*mixers.PLUGINS, *varlen.PLUGINS) if r.usable and r.check().ok else ():
            for candidate in h.propose_all(r) if h.accepts(r) else ():
                words = json.loads(json.dumps(hacks.in_words(candidate.claim)))
                p = varlen.verify_extra_claim(r, hacks.from_words(words))
                if p.proved:
                    return {**out, "claim": words, "hack": h.name, "proof": in_plain(p)}
                out["refused"].append(p.reason)
    return out


def gate(contract, near, words):
    """What the gate says to a claim in JSON."""
    with verify.one_builder(), laws.deep():
        try:
            claim = hacks.from_words(words)
        except (KeyError, TypeError) as e:
            return {"proved": False, "reason": f"no claim: {e!r}", "requires": [], "summary": {}}
        return in_plain(varlen.verify_extra_claim(region_of(contract, near), claim))


def job(x):
    """One job for a worker: (key, function, arguments) -> (key, result)."""
    key, fn, args = x
    try:
        return key, globals()[fn](*args)
    except (KeyError, IndexError, ValueError, TypeError, AssertionError, RecursionError) as e:
        return key, {"error": repr(e)[:500]}


def together(jobs):
    """{key: result}, from WORKERS processes that are not dumped if a solver crashes (census.isolate). The long jobs should come first."""
    out = dict(census.in_processes(job, jobs, WORKERS))
    wrong = {k: v["error"] for k, v in out.items() if isinstance(v, dict) and "error" in v}
    if wrong:
        raise AssertionError(f"jobs failed: {wrong}")
    return out


class Shared:
    contracts = {}  # synthetic: function -> (contract, near)
    real = {}  # (workload, end of the region's name, how many like it came before) -> entry of targets.json
    proved = {}  # key -> what `explain` found


def setUpModule():
    if WORK.exists():
        shutil.rmtree(WORK)
    WORK.mkdir(parents=True)
    (WORK / "in.rs").write_text(RUST)
    base.run([*base.RUST, "-Copt-level=3", f"-Zllvm-plugins={base.plugin()}", WORK / "in.rs", "-o", WORK / "lib.so"],
             {"PARE_CONTRACT_OUT": WORK, "PARE_CONTRACT_FUNCTION": 1, "PARE_CONTRACT_CALLS": 1})
    some = schema.load(WORK)[0]
    near = {c["metadata"]["region_id"]: c for c in some}
    for c in some:
        if c["kind"] == "loop" and c["metadata"]["depth"] == 1:
            Shared.contracts[c["metadata"]["function"]] = c, {k: x for k, x in near.items() if k != c["metadata"]["region_id"] and x["metadata"]["function"] == c["metadata"]["function"]}
    Shared.real = targets()
    jobs = [(k, "explain", (e["contract"], e["near"])) for k, e in sorted(Shared.real.items(), key=lambda x: -len(x[1]["contract"]["body"]["nodes"]))]
    Shared.proved = together(jobs + [(k, "explain", x) for k, x in Shared.contracts.items()])


def targets():
    """The entries of targets.json that REAL is about."""
    out, seen = {}, collections.Counter()
    if TARGETS.exists():
        for e in json.loads(TARGETS.read_text()).values():
            key = e["workload"], e["contract"]["metadata"]["region_id"].rpartition("#")[2]
            seen[key] += 1
            if (*key, seen[key]) in {x[:3] for x in REAL}:
                out[*key, seen[key]] = e
    return out


def contract_of(key):
    return Shared.contracts[key] if key in Shared.contracts else (Shared.real[key]["contract"], Shared.real[key]["near"])


# -- a second opinion ----------------------------------------------------------------------------

def wide(x, c):
    return c["body"]["nodes"][x[1]]["w"] if x[0] == "node" else c["body"]["nodes"][c["body"]["phis"][x[1]]["node"]]["w"] if x[0] == "next" else 64 if x[0] == "turn" else x[1]


def meant(x, at, c):
    """The value of a formula, from what the words are said to mean."""
    op, w = x[0], x[1] if len(x) > 1 else 64
    if op in ("node", "next", "turn"):
        return at[w] if op == "node" else at["next", w] if op == "next" else at["turn"]
    top, get = (1 << w) - 1, lambda y: meant(y, at, c)
    if op == "const":
        return x[2] & top
    if op == "table":
        return x[2][get(x[3])]
    if op == "matrix":
        out, y = 0, get(x[3])
        for j, column in enumerate(x[2]):
            out ^= column * (y >> j & 1)
        return out
    if op == "bits":
        return get(x[3]) >> x[2] & top
    if op == "concat":
        out = 0
        for y in x[2:]:
            out = out << wide(y, c) | get(y)
        return out
    if op in varlen.WORDS:
        v, some = [get(y) for y in x[3:]], x[2]
        if op == "run":
            return next((i for i, y in enumerate(v) if y & some[0] != some[1]), len(v))
        if op == "class":
            return sum(v[0] >= t for t in some)
        if op == "among":
            return int(any(a <= v[0] <= z for a, z in some))
        if op == "item":
            return v[1:][min(v[0], len(v) - 2)]
        if op == "decode":
            return sum((v[1 + j] & m) << up for j, m, up in some[min(v[0], len(some) - 1)]) & top
        if op == "partial":
            return int.from_bytes(bytes(v[:-1])[:v[-1]], "little")
        both = v[0] * v[1]
        return both >> w if op == "mulhi" else both >> w ^ both & top
    v = [get(y) for y in x[2:]]
    out = base.meaning(op, w, wide(x[2], c), v, [wide(y, c) for y in x[2:]])
    return 0 if out is None else int(out) & top


def stirred(regs, steps, w):
    """The registers of a lane after its program."""
    r, top = list(regs), (1 << w) - 1
    for op, d, x, *more in steps:
        if op == "copy":
            r.append(r[x])
            continue
        y, z = r[d], r[x] if op in ("add", "sub", "xor", "mul", "mulhi") else x
        r[d] = {"add": lambda: y + z, "addc": lambda: y + z, "sub": lambda: y - z, "xor": lambda: y ^ z, "xorc": lambda: y ^ z, "mul": lambda: y * z, "mulc": lambda: y * z,
                "mulhi": lambda: y * z >> w, "rot": lambda: y << z % w | y >> w - z % w, "shrx": lambda: y ^ y >> z, "shlx": lambda: y ^ y << z, "psx": lambda: y ^ (y >> z) >> (y >> more[0])}[op]() & top
    return r


class Judge(audit.Oracle):
    """Runs a loop on made-up inputs, single turns and turns that follow each other, and compares with what a claim says."""

    def __init__(self, contract, near, samples=150, seed=5):
        self.c, self.near, self.claim, self.compared, self.rng = contract, near, laws.Law(), 0, random.Random(seed)
        self.nodes, self.phis, self.loop = contract["body"]["nodes"], contract["body"].get("phis", ()), contract["kind"] == "loop"
        self.carried = [i for i, p in enumerate(self.phis) if not p["affine"]]
        self.roots = list(range(len(self.nodes)))
        self.turn = fingerprint.Turn(contract, self.roots, samples, seed)
        self.p = self.turn.program
        self.rows = list(self.turn.rows) or self.varied(samples)
        self.seen = [(row, at) for row, _ in self.walks(25, 12) for at, ok in self.outcomes([row]) if ok]
        self.seen += [(row, at) for row, (at, ok) in zip(self.rows, self.outcomes(self.rows)) if ok]
        self.begin = [row for row, _ in self.walks(25, 1)]

    def varied(self, want):
        """For contracts whose promises no random number meets, such as the header of a file: one input from Z3, and what can be made of it
        by changing a number at a time. Each is run, and counts only if it meets all that the contract asks for."""
        raw = mixers.Raw(self.c, InZ3)
        s = z3.Solver(ctx=raw.to.owner)
        s.set("timeout", 5000)
        s.add(*(z3.BitVecRef(raw.value(n)[0], raw.to.owner) == 1 for n in self.c["body"]["entry_conditions"]))
        if s.check() != z3.sat:
            return []
        first = {k: s.model().eval(z3.BitVecRef(v[0], raw.to.owner), model_completion=True).as_long() for k, v in raw.syms.items()}
        good = [tuple(first.get((kind, x), 0) for kind, x, _ in self.p.atoms)]
        good = good if self.fits(good[0]) else []
        for j in range(60 * want if good else 0):
            row = list(self.rng.choice(good))
            for a in self.rng.sample(range(len(row)), self.rng.choice((1, 1, 2))):
                kind, _, w = self.p.atoms[a]
                row[a] = fingerprint.interesting(self.rng, w, j % 12) if kind != "K" else self.rng.randrange(20)
            if len(good) < want and tuple(row) not in good and self.fits(tuple(row)):
                good.append(tuple(row))
        return good

    def fits(self, row):
        return bool(self.p.run([row])[0][-1])

    def _laws(self):
        return [p for p in super()._laws() if p["law"] != "mix"]

    def stay(self, at, before=None):
        return not any(at[x["cond"]] for x in self.c["exits"] if before is None or x["ord"] < before)

    def goes_on(self, at):
        return bool(at[self.c["body"]["backedge"]]) and self.stay(at)

    def place(self, name):
        """(node, does this turn have it) for an output that a formula is given for."""
        c, (kind, _, k) = self.c, name.partition(" ")
        if kind == "state":
            return self.phis[int(k)]["next"], self.goes_on
        i, _, j = k.rstrip("b").partition(".")
        if kind in ("exit", "result", "after"):
            x = c["exits"][int(i)]
            node = x["cond"] if kind == "exit" else (x["values"] if kind == "result" else [n for some in x["live_outs"] for n in some])[int(j)]
            return node, lambda at: self.stay(at, x["ord"]) and (kind == "exit" or at[x["cond"]])
        e = c["effects"][int(i)]
        node = {"guard": lambda: e["guard"], "value": lambda: e["val"] if e["kind"] == "bulk_fill" else e["value"], "length": lambda: e["len"], "argument": lambda: e["args"][int(j)],
                "address": lambda: schema.streams(e, c["footprint"]["ranges"][int(i)])[k.endswith("b")].addr}[kind]()
        return node, lambda at: self.stay(at, e["ord"]) and (kind == "guard" or at[e["guard"]])

    def says(self, forms, at, states=()):
        """The first formula that is wrong about this turn."""
        for name, f in dict(forms).items():
            if name[0] == "v" and name[1:].isdigit():
                node, there, got = self.claim.names[int(name[1:])], True, meant(f, at, self.c)
                want = meant(node, at, self.c)
            else:
                node, there = self.place(name)
                there, want = there(at), at[node]
                got = meant(f, at, self.c) if there else None
                if there and name.startswith("state "):
                    got = self._becomes(int(name[6:]), got, at, states)
            if there:
                self.compared += 1
                if got != want:
                    return f"{name} is {want:#x}, the formula gives {got:#x}"
        return None

    def lanes(self, some, at):
        """The laws of kind "mix": the lane after the program is what the loop goes on with."""
        for p in some if self.goes_on(at) else ():
            if p["law"] != "mix":
                continue
            ids = p["states"]
            w = self.nodes[self.phis[ids[0]]["node"]]["w"]
            if p.get("each") and at[self.phis[p["each"][0]]["node"]] >= p["each"][1]:
                return f"carried value {p['each'][0]} is not below {p['each'][1]}"
            r = stirred([*(at[self.phis[i]["node"]] for i in ids), *(meant(x, at, self.c) for x in p["words"])], p["steps"], w)
            self.compared += 1
            if len(p["out"]) != len(ids) or any(r[k] != at[self.phis[i]["next"]] for i, k in zip(ids, p["out"])):
                return f"the program is wrong about lane {ids}"
        return None

    def reading(self, reads, row, at):
        """Where the data lies, and where it lies in the next turn."""
        if not reads or not self.goes_on(at):
            return None
        effects, addr = self.c["effects"], lambda e: at[self.c["effects"][e]["addr"]]
        for e, off in reads["at"]:
            self.compared += 1
            if addr(e) != addr(reads["from"]) + off & (1 << 64) - 1:
                return f"load {e} is not {off} bytes from the first"
        listed = {e for e, _ in reads["at"]}
        for i, (e, r) in enumerate(zip(effects, self.c["footprint"]["ranges"])):
            if i not in listed and e["kind"] == "load" and r["kind"] != "lut" and at[e["guard"]]:
                return f"load {i} is not mentioned"
        then, index = list(row), self.p.index
        for i, p in enumerate(self.phis):
            if ("phi", i) in index:
                then[index["phi", i]] = at[p["next"]]
        if ("K", 0) in index:
            then[index["K", 0]] = at["turn"] + 1
        (after, _), = self.outcomes([tuple(then)])
        if after[effects[reads["from"]]["addr"]] != addr(reads["from"]) + meant(reads["stride"], at, self.c) & (1 << 64) - 1:
            return "the data moves by another distance"
        return None

    def code(self, p, at):
        """The loads of one code: where they are, when each is read, and what moves."""
        effects, some = self.c["effects"], [self.c["effects"][e] for e in p["loads"]]
        size, x = some[0]["bytes"], [at[e["value"]] for e in some]
        more = (lambda j: x[j - 1] & p["more"][0] == p["more"][1]) if "more" in p else (lambda j: x[0] >= p["starts"][j - 1])
        there = [bool(at[e["guard"]]) for e in some]
        for j in range(1, len(some)):
            if not self.stay(at, some[j]["ord"]):
                break
            self.compared += 1
            if there[j] != (there[j - 1] and more(j)):
                return f"unit {j} of a code is read at other times"
            if there[j] and at[some[j]["addr"]] != at[some[0]["addr"]] + j * size & (1 << 64) - 1 or effects[p["loads"][j]]["bytes"] != size:
                return f"unit {j} of a code lies elsewhere"
        if "cursor" in p and self.goes_on(at) and there[0]:
            n = next((j for j in range(1, len(some)) if not (there[j - 1] and more(j))), len(some))
            phi = self.phis[p["cursor"]]
            if at[phi["next"]] != at[phi["node"]] + n * size & (1 << 64) - 1:
                return "the cursor moves by something else"
        return None

    def against(self, words):
        """What a sample shows to be wrong with a claim, or None. Nonsense is wrong as well."""
        try:
            return self._against(hacks.from_words(words))
        except (KeyError, IndexError, ValueError, TypeError, OverflowError, ZeroDivisionError, AttributeError, laws.Refused) as e:
            return f"makes no sense: {e!r}"

    def _against(self, claim):
        if type(claim) not in (mixers.MixerLaw, varlen.VarlenLaw):
            self.compared += 1
            return audit.Oracle(self.c, claim).contradiction() if type(claim) in (laws.Law, audit.cases.PiecewiseLaw, laws.DeadGuard) else None
        self.claim, bounds = claim, dict(claim.bounds)
        for i, most in bounds.items():
            for row in self.begin:
                if row[self.p.index["phi", i]] > most:
                    return "a carried value starts above its bound"
        allowed = [(row, at) for row, at in self.seen if all(at[self.phis[i]["node"]] <= most for i, most in bounds.items())]
        met = collections.Counter()
        for row, at in allowed:
            if self.goes_on(at) and any(at[self.phis[i]["next"]] > most for i, most in bounds.items()):
                return "a carried value exceeds its bound"
            for n, f in getattr(claim, "readings", ()):
                self.compared += 1
                if meant(f, at, self.c) != at[n]:
                    return f"node {n} is something else"
            why = self.says({k: f for k, f in dict(claim.forms).items()}, at, getattr(claim, "states", ()))
            why = why or next(filter(None, (self.code(p, at) for p in getattr(claim, "codes", ()))), None)
            if type(claim) is mixers.MixerLaw:
                why = why or self.lanes(claim.states, at) or self.reading(claim.reads, row, at)
            if why:
                return why
            held = [i for i, c in enumerate(claim.cases) if all(meant(x, at, self.c) for x in c["when"])]
            self.compared += 1
            if claim.cases:
                if len(held) != 1:
                    return f"a turn is in the cases {held}"
                c = claim.cases[held[0]]
                met[held[0]] += 1
                why = self.says(c.get("forms", ()), at, c.get("laws", ())) or self.lanes(c.get("laws", ()), at) or self.reading(c.get("reads"), row, at)
                if why:
                    return f"case {held[0]}: {why}"
        for when, some in [((), getattr(claim, "states", ()))] + [(c["when"], c.get("laws", ())) for c in claim.cases]:
            for p in some:
                if p["law"] != "mix" and not any(x[0] in varlen.WORDS for f in when for x in audit._formulas(f)):
                    why = self.law(p, when)
                    if why:
                        return why
        for i, inner in getattr(claim, "parts", ()):
            e = self.c["effects"][i]
            child = self.near[e["child" if e["kind"] == "loop_call" else "callee"]]
            j = Judge(child, self.near, 60)
            why = j._against(inner)
            self.compared += j.compared
            if why:
                return f"part {i}: {why}"
        return None


# -- wrong claims --------------------------------------------------------------------------------

TWIST = {"add": "xor", "sub": "add", "mul": "add", "and": "or", "or": "and", "xor": "add", "eq": "ne", "ne": "eq", "ult": "ule", "ule": "ult", "ugt": "uge", "uge": "ugt", "slt": "sle", "sle": "slt",
         "umin": "umax", "umax": "umin", "smin": "smax", "smax": "smin", "lshr": "shl", "shl": "lshr", "ashr": "lshr", "zext": "sext", "sext": "zext", "addc": "xorc", "xorc": "addc", "mulc": "xorc",
         "shrx": "shlx", "shlx": "shrx", "fold": "mulhi", "mulhi": "fold", "uadd_sat": "add", "usub_sat": "sub", "run": "class", "decode": "item"}
LISTS = ("cases", "names", "forms", "readings", "bounds", "codes", "parts", "states", "words", "steps", "when", "laws", "at", "loads", "starts")


def spots(x, path=()):
    """Every number, operator, condition and list in a claim, as (kind, path)."""
    if isinstance(x, dict):
        for k, v in x.items():
            if k in LISTS and v:
                yield from (("left out", (*path, k, i)) for i in range(len(v)))
            if k == "when":
                yield from (("condition", (*path, k, i)) for i in range(len(v)))
            yield from spots(v, (*path, k))
    elif isinstance(x, list):
        if x and isinstance(x[0], str) and x[0] in TWIST:
            yield "operator", (*path, 0)
        for i, v in enumerate(x):
            yield from spots(v, (*path, i))
    elif type(x) is int:
        yield "number", path


def around(words, path):
    """The piece of a claim that a change is in, for whoever reads the list."""
    for k in path.split("/")[:-1]:
        words = words[int(k) if isinstance(words, list) else k]
    return json.dumps(words)[:160]


def altered(words, seed):
    """Versions of a claim with one thing changed: (kind, path, old, new, claim). Every number twice: one more, and one bit."""
    rng = random.Random(seed)
    for kind, path in list(spots(words)):
        old = words
        for k in path:
            old = old[k]
        if kind == "number":
            flipped = old ^ 1 << rng.randrange(max(2, abs(old).bit_length()))
            new = [old + 1, flipped if flipped != old + 1 else old - 1]
        else:
            new = {"operator": lambda: [TWIST[old]], "condition": lambda: [["not", 1, old]], "left out": lambda: [None]}[kind]()
        for v in new:
            bad = copy.deepcopy(words)
            at = bad
            for k in path[:-1]:
                at = at[k]
            if kind == "left out":
                del at[path[-1]]
            else:
                at[path[-1]] = v
            yield kind, "/".join(map(str, path)), old, v, bad


def corrupt(contract, near, words, seed, part, parts):
    """The gate and the judge on every `parts`-th changed claim: [(kind, path, old, new, accepted, why the gate refuses, what a sample shows)]."""
    out = []
    with verify.one_builder(), laws.deep():
        judge, more = Judge(contract, near), None
        fine, judge.compared = judge.against(words), 0
        r = region_of(contract, near)
        for i, (kind, path, old, new, bad) in enumerate(altered(words, seed)):
            if i % parts != part:
                continue
            p = gate_at(r, bad)
            judge.compared = 0
            shown = judge.against(bad)
            if p["proved"] and shown is None:  # then other inputs have a say as well
                more = more or Judge(contract, near, 600, 77)
                more.compared = 0
                shown, judge.compared = more.against(bad), judge.compared + more.compared
            out.append((kind, path, old if type(old) in (int, str) else "", new if type(new) in (int, str) else "", p["proved"], p["reason"][:160], shown, judge.compared))
    return fine, out


def gate_at(r, words):
    with verify.one_builder(), laws.deep():
        try:
            claim = hacks.from_words(words)
        except (KeyError, TypeError, ValueError, AttributeError) as e:
            return {"proved": False, "reason": f"no claim: {e!r}"}
        p = varlen.verify_extra_claim(r, claim)
        return {"proved": p.proved, "reason": p.reason}


# -- other names ---------------------------------------------------------------------------------

def renamed(contract, near, seed):
    """The same region with other names for every function, module, file and region. Returns {old name: new name} as well."""
    rng, other = random.Random(seed), {}

    def name(x):
        if x and x not in other:
            other[x] = "n" + "".join(rng.choice("abcdefghijklmnopqrstuvwxyz0123456789_") for _ in range(rng.randrange(12, 40)))
        return other.get(x, x)

    def swap(x, key="", meta=False):
        if isinstance(x, dict):
            return {name(k.partition("#")[0]) + "#" + k.partition("#")[2] if "#" in k else k: swap(v, k, meta or k == "metadata") for k, v in x.items()}
        if isinstance(x, list):
            return [swap(v, key, meta) for v in x]
        if not isinstance(x, str):
            return x
        if key in ("callee", "child", "region_id", "noreturn_callee", "name") or meta and key in ("function", "module", "demangled", "source"):
            head, mark, tail = x.partition("#")
            return name(head) + mark + tail
        if key == "detail":
            head, mark, tail = x.partition(":")
            return name(head) + mark + tail
        return x
    return swap(contract), swap(near), other


# -- the tests -----------------------------------------------------------------------------------

class Synthetic(unittest.TestCase):
    def test_claims(self):
        """The right kind of claim for each function, and no other scope than the contract has."""
        for name, want in SYNTHETIC.items():
            with self.subTest(name):
                x = Shared.proved[name]
                self.assertIsNotNone(x["claim"], f"{name}: {x['refused']}")
                self.assertEqual((x["claim"]["claim"], x["proof"]["summary"]["property"], x["proof"]["summary"]["scope"]), want)

    def test_constants_come_from_the_code(self):
        """The program of a lane has the numbers of the source, whatever they are."""
        for p in Shared.proved["four_lanes"]["claim"]["states"]:
            if p["law"] == "mix":
                self.assertEqual(p["steps"], [["xor", 0, 1], ["mulc", 0, 0x9D3F81C62B5E7A49], ["shrx", 0, 29], ["mulc", 0, 0x51C7E30B94AD2F65], ["rot", 0, 17]])
        self.assertEqual(Shared.proved["seven"]["claim"]["codes"], [{"loads": [0, 1, 2, 3], "more": [0x80, 0x80], "cursor": 0}])
        self.assertEqual(Shared.proved["six"]["claim"]["codes"], [{"loads": [0, 1, 2, 3], "more": [0xC0, 0x40], "cursor": 0}])
        self.assertEqual(Shared.proved["leading"]["claim"]["codes"], [{"loads": [0, 1, 2], "starts": [0x90, 0xD8], "cursor": 0}])

    def test_lanes_against_machine_code(self):
        """The lanes of a claim, run by hand over a buffer, give what the compiled function gives."""
        rng, lib = random.Random(3), ctypes.CDLL(str(WORK / "lib.so"))
        for name, w, count in (("four_lanes", 64, 4), ("entangled", 32, 2)):
            claim, c = Shared.proved[name]["claim"], Shared.contracts[name][0]
            reads, lanes = claim["reads"], [p for p in claim["states"] if p["law"] == "mix"]
            where = {c["effects"][e]["value"]: off for e, off in reads["at"]}
            ids = sorted(i for p in lanes for i in p["states"])
            self.assertEqual(len(ids), count)
            for turns in (0, 1, 2, 7, 40):
                data = rng.randbytes(turns * reads["stride"][2])
                state = [rng.getrandbits(w) for _ in range(count)]
                box = ((ctypes.c_uint64 if w == 64 else ctypes.c_uint32) * count)(*state)
                getattr(lib, name)(ctypes.c_char_p(data), ctypes.c_size_t(turns), box)
                ends = set()
                for order in itertools.permutations(ids):  # which carried value is which word of the state is not part of the claim
                    now = dict(zip(order, state))
                    for t in range(turns):
                        for p in lanes:
                            words = [int.from_bytes(data[(o := t * reads["stride"][2] + where[x[1]]):o + w // 8], "little") for x in p["words"]]
                            r = stirred([*(now[i] for i in p["states"]), *words], p["steps"], w)
                            now |= dict(zip(p["states"], [r[k] for k in p["out"]]))
                    ends.add(tuple(now[i] for i in order))
                self.assertIn(tuple(box), ends, f"{name}, {turns} turns")

    def test_codes_against_machine_code(self):
        """The code that a claim describes, read by hand, gives what the compiled function gives."""
        rng, lib = random.Random(4), ctypes.CDLL(str(WORK / "lib.so"))
        for name, low, bits in (("seven", 0x7F, 7), ("six", 0x3F, 6)):
            (code,), fn = Shared.proved[name]["claim"]["codes"], getattr(lib, name)
            fn.restype, fn.argtypes = ctypes.c_uint32, (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32)
            for size in (0, 1, 5, 300):
                data = rng.randbytes(size)
                room = ctypes.create_string_buffer(data + bytes(8))
                at, h = 0, 7
                while at < size:
                    n = 1
                    while n < len(code["loads"]) and room.raw[at + n - 1] & code["more"][0] == code["more"][1]:
                        n += 1
                    v = sum((room.raw[at + j] & low) << bits * j for j in range(n))
                    h = (h << 5 | h >> 27) & 0xFFFFFFFF ^ v
                    at += n
                start = ctypes.addressof(room)
                self.assertEqual(fn(start, start + size, 7), h, f"{name}, {size} bytes")


class Impostors(unittest.TestCase):
    def refused(self, key, words, why=None):
        c, near = contract_of(key)
        p = gate(c, near, words)
        self.assertFalse(p["proved"], f"{key}: {str(words)[:300]}")
        if why is not None:
            self.assertIn(why, p["reason"])

    def test_third_test_differs(self):
        """`odd_third` is `seven` with another third test. Its code ends one unit earlier, and what is true of `seven` is refused."""
        self.assertEqual(Shared.proved["odd_third"]["claim"]["codes"][0]["loads"], [0, 1, 2])
        claim = copy.deepcopy(Shared.proved["odd_third"]["claim"])
        claim["codes"] = Shared.proved["seven"]["claim"]["codes"]
        self.refused("odd_third", claim, "unit 3 is read at other times")
        self.refused("odd_third", Shared.proved["seven"]["claim"])

    def test_claims_about_other_loops(self):
        """A claim proved about one loop is not proved about another one that differs in what it says."""
        names = [n for n in SYNTHETIC if n != "odd_third"]
        jobs = [((a, b), "gate", (*contract_of(b), Shared.proved[a]["claim"])) for a in names for b in names if a != b]
        for (a, b), p in together(jobs).items():
            bare = Shared.proved[a]["claim"]["claim"] == "VarlenLaw" and not any(Shared.proved[a]["claim"][k] for k in ("names", "forms", "readings", "codes", "parts"))
            if not bare:  # "one case, and everything in it is short" can be true of both
                self.assertFalse(p["proved"], f"claim about {a} on {b}")

    def test_floats(self):
        self.assertFalse(Shared.proved["floats"]["claim"])
        self.refused("floats", {"claim": "VarlenLaw", "cases": [{"when": [], "forms": []}]})

    def test_incomplete_and_broken_contracts(self):
        for key in ("four_lanes", "seven"):
            c, near = contract_of(key)
            claim = hacks.from_words(Shared.proved[key]["claim"])

            def broken(change):
                """The contract is changed after it was read, so that only the gate can notice."""
                r = region_of(copy.deepcopy(c), near)
                change(r.contract)
                p = varlen.verify_extra_claim(r, claim)
                self.assertFalse(p.proved)
                return p.reason
            self.assertIn("not valid", broken(lambda x: x.update(contract_complete=False)))
            self.assertIn("not complete", broken(lambda x: x.update(contract_complete=False, unaccounted=["something"])))
            self.assertIn("not valid", broken(lambda x: x["body"]["nodes"][-1].update(a=[len(x["body"]["nodes"]) + 3])))
            self.assertIn("not valid", broken(lambda x: x.pop("exits")))

    def test_nonsense(self):
        case = {"when": [], "forms": []}
        for key, words in (("seven", {"claim": "VarlenLaw", "cases": []}), ("seven", {"claim": "VarlenLaw", "cases": [case, case]}), ("seven", {"claim": "VarlenLaw", "cases": "x"}),
                           ("seven", {"claim": "VarlenLaw", "cases": [{"when": [["const", 1, 0]]}]}), ("seven", {"claim": "MixerLaw"}), ("seven", {"claim": "VarlenLaw", "cases": [case], "names": [["node", -1]]}),
                           ("seven", {"claim": "VarlenLaw", "cases": [case], "parts": [[0, {"claim": "VarlenLaw", "cases": [case]}]]}), ("four_lanes", {"claim": "MixerLaw", "states": [{"law": "mix"}]}),
                           ("four_lanes", {"claim": "MixerLaw", "states": [{"law": "mix", "states": [], "words": [], "steps": [], "out": []}]}), ("four_lanes", {"claim": "VarlenLaw"}), ("four_lanes", {"claim": "Law"})):
            with self.subTest(words=str(words)):
                self.refused(key, words)

    def test_scope_is_not_for_the_claim_to_say(self):
        for key in ("scope", "requires", "guarded"):
            self.refused("rare_word", {**Shared.proved["rare_word"]["claim"], key: "whole region"})

    def test_wrong_for_one_number(self):
        """`needle` flips a bit if its word is the one number of 2^64 that has a certain product. No sample hits it, the solvers do."""
        c, near = contract_of("needle")
        phi = next(i for i, p in enumerate(c["body"]["phis"]) if not p["affine"] and c["body"]["nodes"][p["node"]]["w"] == 64)
        s, w = ["node", c["body"]["phis"][phi]["node"]], ["node", next(e["value"] for e in c["effects"] if e["kind"] == "load")]
        words = {"claim": "VarlenLaw", "cases": [{"when": [], "forms": [[f"state {phi}", ["xor", 64, ["fshl", 64, s, s, ["const", 64, 5]], w]]]}]}
        with laws.deep():
            self.assertIsNone(Judge(c, near, 400).against(words))
        self.refused("needle", words)
        self.assertIsNotNone(Shared.proved["needle"]["claim"])


class RealCrates(unittest.TestCase):
    def setUp(self):
        if not TARGETS.exists():
            self.skipTest(f"{TARGETS} is not there. Run tools/pare_bench/runtime_bench.py, then this file with --targets")

    def test_every_target(self):
        """Each loop in REAL has a claim of the kind that is written there, found and proved from scratch."""
        self.assertEqual({x[:3] for x in REAL}, set(Shared.real))
        for *key, law, what, scope in REAL:
            key = tuple(key)
            with self.subTest(key):
                x = Shared.proved[key]
                self.assertIsNotNone(x["claim"], x["refused"])
                self.assertEqual((x["claim"]["claim"], x["proof"]["summary"]["property"], x["proof"]["summary"]["scope"]), (law, what, scope))

    def test_judge_agrees(self):
        """Not one input contradicts a proved claim."""
        jobs = [(k, "second_opinion", (*contract_of(k), x["claim"])) for k, x in Shared.proved.items() if x["claim"]]
        for k, (why, compared) in together(jobs).items():
            self.assertIsNone(why, k)
            self.assertGreater(compared, 50, k)


def second_opinion(contract, near, words):
    with laws.deep():
        judge = Judge(contract, near, 400)
        return judge.against(words), judge.compared


def under_other_names(contract, near, seed, words):
    """(what the gate says to the claim here and there, did both searches end at the same claim, does what the search there found hold here)"""
    c, inside, other = renamed(contract, near, seed)
    old = re.compile("|".join(re.escape(x) for x in sorted(other, key=len, reverse=True) if len(x) > 12) or "$^")
    assert not old.search(json.dumps([c, inside])), "an old name is left"
    back = re.compile("|".join(other.values()))
    names = {v: k for k, v in other.items()}
    here, there = gate(contract, near, words), gate(c, inside, words)
    there = json.loads(back.sub(lambda m: json.dumps(names[m[0]])[1:-1], json.dumps(there)))
    for _ in range(3):  # a search has limits in time, and may take another way when the machine is busy
        x, y = explain(contract, near)["claim"], explain(c, inside)["claim"]
        if x == y:
            break
    return here, there, x == y, y is not None and gate(contract, near, y)["proved"], len(other)


class Names(unittest.TestCase):
    def test_names_do_not_matter(self):
        """The gate gives the very same proof whatever things are called, and the search finds the same claim."""
        keys = sorted((k for k, x in Shared.proved.items() if x["claim"]), key=lambda k: -len(contract_of(k)[0]["body"]["nodes"]))
        for k, (here, there, same, holds, names) in together([(k, "under_other_names", (*contract_of(k), str(k), Shared.proved[k]["claim"])) for k in keys]).items():
            with self.subTest(k):
                self.assertTrue(here["proved"])
                self.assertEqual(here, there)
                self.assertTrue(same and holds)
                self.assertGreaterEqual(names, 2)


def damage(claims, where):
    """Every changed version of every claim: {key: (contract, near, claim)} -> (counts, accepted and still true, accepted and false). The full list goes to a file."""
    jobs = []
    for k, (c, near, words) in claims.items():
        parts = max(1, sum(1 for _ in altered(words, str(k))) // 60)
        jobs += [((k, i), "corrupt", (c, near, words, str(k), i, parts)) for i in range(parts)]
    jobs.sort(key=lambda x: -len(x[2][0]["body"]["nodes"]))
    tally, harmless, false, unseen, each = collections.Counter(), [], [], collections.Counter(), collections.Counter()
    for (k, _), (fine, rows) in together(jobs).items():
        if fine is not None:
            false.append((k, "as it was proved", fine))
        for kind, path, old, new, accepted, reason, shown, compared in rows:
            tally[kind] += 1
            each[str(k)] += 1
            tally["refused"] += not accepted
            tally["shown false"] += shown is not None
            if accepted and (shown is not None or compared <= 50):
                false.append((k, kind, path, old, new, shown or "too little to go by"))
            elif accepted:
                harmless.append((k, kind, path, old, new, around(claims[k][2], path)))
            elif shown is None:
                unseen[re.sub(r"\d+(\.\d+)?", "N", reason)[:70]] += 1
    tally["all"] = sum(tally[k] for k in ("number", "operator", "condition", "left out"))
    where.write_text(json.dumps({"tally": tally, "each": each, "harmless": harmless, "false": false, "refused, nothing shown": unseen.most_common()}, indent=1, default=str))
    kinds = collections.Counter(kind for _, kind, *_ in harmless)
    print(f"\n{len(claims)} claims, {tally['all']} changed versions ({', '.join(f'{tally[k]} {k}' for k in ('number', 'operator', 'condition', 'left out'))}): {tally['refused']} refused, {len(harmless)} accepted that "
          f"still say something true ({', '.join(f'{n} {k}' for k, n in kinds.items())}), {len(false)} false ones accepted. The judge shows {tally['shown false']} to be false.", file=sys.stderr)
    return tally, harmless, false


class Corruption(unittest.TestCase):
    def test_nothing_false_is_accepted(self):
        """Every number, operator and condition of every proved claim, and every part left out."""
        tally, _, false = damage({k: (*contract_of(k), x["claim"]) for k, x in Shared.proved.items() if x["claim"]}, WORK / "corruption.json")
        self.assertEqual(false, [])
        self.assertGreater(tally["shown false"], tally["all"] * 0.5)  # a judge that sees nothing would prove nothing


class FastPath(unittest.TestCase):
    def test_scope(self):
        """FAST_PATH is required exactly where the region is guarded, or runs a guarded one."""
        seen = collections.Counter()
        for k, x in Shared.proved.items():
            c, near = contract_of(k)
            guarded = schema.guarded(c)
            if x["claim"] is None:
                continue
            inside = any(FAST in r for r in x["proof"]["requires"] if ": " in r)
            self.assertEqual(any(r == FAST for r in x["proof"]["requires"]), guarded or inside, k)
            self.assertEqual(x["proof"]["summary"]["scope"] == "fast path", guarded or inside, k)
            seen[x["proof"]["summary"]["scope"]] += 1
        self.assertGreater(min(seen["fast path"], seen["whole region"]), 1)

    def test_a_fast_path_inside(self):
        """A loop that runs a guarded region is itself known on the fast path only."""
        c, near = contract_of("records")
        inner = next(e["child"] for e in c["effects"] if e["kind"] == "loop_call")
        p = gate(c, near, Shared.proved["records"]["claim"])
        self.assertTrue(p["proved"])
        self.assertNotIn(FAST, p["requires"])
        real = {name: getattr(where, name) for where, name in ((hacks, "gate"), (varlen, "verify_extra_claim"))}

        def limited(name):
            def fn(r, claim):
                q = real[name](r, claim)
                return dataclasses.replace(q, requires=(*q.requires, FAST)) if r.id == inner else q
            return fn
        with mock.patch.object(hacks, "gate", limited("gate")), mock.patch.object(varlen, "verify_extra_claim", limited("verify_extra_claim")):
            p = gate(c, near, Shared.proved["records"]["claim"])
        self.assertTrue(p["proved"])
        self.assertIn(FAST, p["requires"])
        self.assertEqual(p["summary"]["scope"], "fast path")

    def test_tampered_contracts(self):
        """A guarded contract that hides its way out is refused, or it is shown that the change means nothing."""
        jobs = []
        for k, x in Shared.proved.items():
            c, near = contract_of(k)
            if x["claim"] and schema.guarded(c):
                jobs += [((k, i, what), "tampered", (c, near, bad, x["claim"])) for i, (what, bad) in enumerate(audit.tampered(c, random.Random(str(k))))]
        self.assertGreater(len(jobs), 10)
        kinds = collections.Counter()
        for (k, _, what), (proved, harmless, scope) in together(jobs).items():
            if proved:
                self.assertTrue(harmless, (k, what))
                if scope != "fast path":
                    self.assertTrue(harmless, (k, what))
            kinds[what, "accepted" if proved else "refused"] += 1
        for (what, how), n in kinds.items():
            if what.startswith(("fast path: said", "fast path: every", "fast path: guard")):
                self.assertEqual(how, "refused", what)


def tampered(contract, near, bad, words):
    """The contract is changed behind the back of `RegionContract`, which would not even take most of these."""
    with verify.one_builder(), laws.deep():
        r = region_of(contract, near)
        r.contract = bad
        p = in_plain(varlen.verify_extra_claim(r, hacks.from_words(words)))
    return p["proved"], p["proved"] and audit.harmless(contract, bad)[0], p["summary"].get("scope")


class Wired(unittest.TestCase):
    """The two files as a part of discovery."""

    def test_one_gate(self):
        """`hacks.gate` says what the gate of these claims says, to true claims and to false ones, with a proof cache and without."""
        with tempfile.TemporaryDirectory() as d:
            for key in SYNTHETIC:
                c, near = contract_of(key)
                words = Shared.proved[key]["claim"]
                bad = list({kind: b for kind, *_, b in altered(words, key)}.values())  # one of each kind
                self.assertTrue(bad)
                for cache in ({}, {"PARE_CONTRACT_CACHE": d}, {"PARE_CONTRACT_CACHE": d}):
                    with mock.patch.dict("os.environ", cache), laws.deep():
                        for x in (words, *bad):
                            p, q = hacks.gate(region_of(c, near), hacks.Candidate("test", hacks.from_words(x))), gate(c, near, x)
                            self.assertEqual(in_plain(p), q, key)
                            self.assertEqual(p.proved, q["proved"])
                self.assertTrue(gate(c, near, words)["proved"])

    def test_discovery(self):
        """Discovery ends at the same kind of claim wherever nothing stronger is found, and `census.verdict` calls it by its name."""
        jobs = [(k, "discovered", contract_of(k)) for k in SYNTHETIC]
        for key, (says, verdict, newer, claims) in together(jobs).items():
            law, what, _ = SYNTHETIC[key]
            with self.subTest(key):
                self.assertTrue(says)
                self.assertEqual(claims, 1, "one claim about the whole region is enough")
                if says == law:
                    self.assertEqual(verdict, "mixers" if law == "MixerLaw" else "one case" if Shared.proved[key]["proof"]["summary"]["branch_count"] == 1 else "varlen")
                    self.assertTrue(newer)
                else:
                    self.assertIn(verdict, ("identified", "cases", "composed"))
        self.assertIn("MixerLaw", {x[0] for x in together(jobs).values()})
        self.assertIn("VarlenLaw", {x[0] for x in together(jobs).values()})

    def test_loops_inside(self):
        """A loop that runs a mixer is composed of it, and that is not passed off as one of the old kinds."""
        c = self.nested()
        outer = next(x for x in c.values() if x["metadata"]["depth"] == 1)
        says, verdict, newer, _ = discovered(outer, {k: x for k, x in c.items() if x is not outer})
        self.assertEqual((says, verdict, newer), ("CompositionalLaw", "composed", True))

    def nested(self):
        where = WORK / "nested"
        where.mkdir()
        (where / "in.rs").write_text(RUST.split("macro_rules!")[0] + """#[no_mangle] pub unsafe extern "C" fn blocks(p: *const u32, n: usize, m: usize, out: *mut u32) {
            let mut j = 0;
            while j < m { let (mut a, mut b) = (1u32, 2u32); let q = p.add(j * 64); let mut i = 0;
                while i < n { a = a.wrapping_add(*q.add(i)).rotate_left(11); b = b.wrapping_mul(0x2c1b_3c6d) ^ a; i += 1; } *out.add(j) = a ^ b; j += 1; } }
            """)
        base.run([*base.RUST, "-Copt-level=3", f"-Zllvm-plugins={base.plugin()}", where / "in.rs", "-o", where / "lib.so"], {"PARE_CONTRACT_OUT": where, "PARE_CONTRACT_FUNCTION": 1, "PARE_CONTRACT_CALLS": 1})
        return {x["metadata"]["region_id"]: x for x in schema.load(where)[0] if x["metadata"]["function"] == "blocks" and x["kind"] == "loop"}


def discovered(contract, near):
    """(kind of the claim about the whole region, how census.verdict calls it, does it lean on the newer kinds, number of such claims)"""
    row = census.discover_region(contract, near)
    whole = [p["says"] for p in row["proofs"] if hacks.CLAIMS[p["says"]] in hacks.WHOLE and p["what"].get("tier") != "shape"]
    return whole[0] if whole else None, census.verdict(row)[0], census.leans_on_newer(row), len(whole)


# -- coverage ------------------------------------------------------------------------------------

LONG = 150  # seconds for one region


def explain_in_time(contract, near):
    def stop(*_):
        raise TimeoutError
    signal.signal(signal.SIGALRM, stop)
    signal.alarm(LONG)
    try:
        return explain(contract, near)
    except TimeoutError:
        return {"claim": None, "refused": ["out of time"]}
    finally:
        signal.alarm(0)


def coverage():
    """The shares in results.json once more, and with the regions that only these two plug-ins explain. Nothing that is there is written to."""
    import runtime_bench as bench
    from pare_contract import scan
    then = json.loads((bench.OUT / "results.json").read_text())
    profiles = {s: json.loads((bench.OUT / s / "profile.json").read_text()) for s in then["splits"]}
    weight, regions = collections.Counter(), {}
    for p in profiles.values():
        regions |= {k: e for k, e in p["regions"].items() if e["state"] != "declined"}
        for w in p["workloads"].values():
            total, mine = max(1, sum(c[-1] for c in w["cells"])), collections.Counter()
            for *_, keys, inside, _, n in w["cells"]:
                for k in (*keys, *inside):
                    mine[k] += 100 * n / total
            for k, v in mine.items():
                weight[k] = max(weight[k], v)
    rows = {}
    for k, e in regions.items():
        f = bench.OUT / "proofs" / bench.digest(e, [then["proofs"]["checker"], then["proofs"]["budget"], scan.version()])
        if weight[k] >= then["proofs"]["min_share"] and f.exists():
            rows[k] = json.loads(f.read_text())
    before = {s: bench.score(p, rows)[0] for s, p in profiles.items()}
    for s in before:
        for w, x in before[s].items():
            assert all(abs(x[k] - then["splits"][s]["workloads"][w][k]) < 1e-9 for k in bench.SHARES), f"{w}: the proofs on disk are not those of results.json"
    asked = collections.defaultdict(list)
    for k in sorted(rows, key=lambda k: -weight[k]):
        if bench.known(rows[k]) not in bench.EXPLAINED and regions[k]["contract"]["kind"] == "loop":
            asked[bench.digest(regions[k], 0)].append(k)
    found = together([(d, "explain_in_time", (regions[ks[0]]["contract"], regions[ks[0]]["near"])) for d, ks in asked.items()])
    new = {k: found[d] for d, ks in asked.items() for k in ks if found[d]["claim"]}
    known = bench.known
    with mock.patch.object(bench, "known", lambda row: "known" if row is not None and "claim" in row else known(row)):
        after = {s: bench.score(p, rows | new)[0] for s, p in profiles.items()}
    print(f"{len(asked)} different loops without an explanation were tried, {sum(bool(x['claim']) for x in found.values())} are explained now:")
    for k, x in sorted(new.items(), key=lambda y: -weight[y[0]]):
        print(f"  {weight[k]:6.2f}  {x['hack']:6}  {x['proof']['summary']['scope']:12}  {x['proof']['summary']['property']:20}  {regions[k]['contract']['metadata']['demangled'][:70]} {k.rpartition('#')[2]}")
    shares = (("explained", "whole loops"), ("fast+", "fast paths"), ("pieces+", "pieces"))
    print(f"\n{'share of the runtime that is explained, in %':28}" + "".join(f"{name:>22}" for _, name in shares))
    for s in after:
        for w in sorted(after[s], key=lambda w: before[s][w]["explained"] - after[s][w]["explained"]):
            if any(abs(after[s][w][k] - before[s][w][k]) > 1e-9 for k, _ in shares):
                print(f"  {s:5} {w:20}" + "".join(f"{before[s][w][k]:12.2f} -> {after[s][w][k]:6.2f}" for k, _ in shares))
        mean = lambda x, k: sum(y[k] for y in x[s].values()) / len(x[s])  # noqa: E731
        print(f"  {s:5} {'mean of ' + str(len(after[s])):20}" + "".join(f"{mean(before, k):12.2f} -> {mean(after, k):6.2f}" for k, _ in shares))
    COVERED.write_text(json.dumps({"before": before, "after": after, "new": {k: x | {"weight": weight[k]} for k, x in new.items()}}))


def write_targets(where):
    """Every loop of the profiles with 0.1% of a workload or more, the largest first. REAL counts loops of the same name in this order."""
    out = {}
    for s in ("train", "val"):
        p = json.loads((Path(where) / s / "profile.json").read_text())
        for w, x in p["workloads"].items():
            total, mine = max(1, sum(c[-1] for c in x["cells"])), collections.Counter()
            for *_, keys, inside, _, n in x["cells"]:
                for k in (*keys, *inside):
                    mine[k] += 100 * n / total
            for k, v in mine.most_common():
                e = p["regions"][k]
                if v >= 0.1 and e["state"] != "declined" and e["contract"]["kind"] == "loop":
                    out[f"{w} {k}"] = {"workload": w, "weight": v, "contract": e["contract"], "near": e["near"]}
    TARGETS.parent.mkdir(parents=True, exist_ok=True)
    TARGETS.write_text(json.dumps(out))
    print(f"{len(out)} loops")


def audit_all():
    import runtime_bench as bench
    regions = {}
    for s in ("train", "val"):
        regions |= json.loads((bench.OUT / s / "profile.json").read_text())["regions"]
    once = {}
    for k, x in json.loads(COVERED.read_text())["new"].items():
        once.setdefault(bench.digest(regions[k], 0), (k, x["claim"]))
    _, _, false = damage({k: (regions[k]["contract"], regions[k]["near"], words) for k, words in once.values()}, ROOT / "target/pare-mixers-varlen-audit.json")
    sys.exit(bool(false))


if __name__ == "__main__":
    if "--coverage" in sys.argv:
        coverage()
    elif "--targets" in sys.argv:
        write_targets((sys.argv[sys.argv.index("--targets") + 1:] or [ROOT / "target/pare-bench-runtime"])[0])
    elif "--audit" in sys.argv:
        audit_all()
    else:
        unittest.main(verbosity=2 if "-v" in sys.argv else 1)

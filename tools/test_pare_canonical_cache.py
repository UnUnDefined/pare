#!/usr/bin/env python3
"""Tests of the narrow keys of `pare_contract/proof_cache.py` and of `pare_contract/canonical_cache.py`.

    python3 -B tools/test_pare_canonical_cache.py [-v] [Class ...]

    Keys         every byte of every module that takes part changes the key, no byte of another one does, and what Python really runs takes part
    Twins        the same loops under other names and in another order get the same words. Shuffled contracts too
    Near         contracts that differ in one flag, width, sign, constant, table byte or promise get different words, whatever it is
    Mapping      the independent comparison turns down every numbering and every contract that is not the right one
    Questions    the same for questions to the solvers: the words mean what the terms mean, and nothing forged is believed
    Stored       limits, negative answers, forged entries, several processes at once
    Reused       a region of one crate explained with what was found in another. Wrong entries never make a proof

It compiles two small crates with the live plugin. Work files go to target/pare-canonical-tests. One process does the proofs, and never more than three write.
"""
import collections
import copy
import ctypes
import functools
import json
import multiprocessing
import os
import random
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)  # a crash is not dumped, which can stall WSL

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools")]

import test_pare_contract as base  # noqa: E402
from pare_contract import canonical_cache as cc, census, hacks, proof_cache, region, schema, solvers, terms, verify  # noqa: E402

WORK = ROOT / f"target/pare-canonical-tests/{os.getpid()}"  # two runs at once do not get in each other's way
PACKAGE = Path(proof_cache.__file__).parent
HEAD = """#![crate_type = "cdylib"]
#![no_std]
#[panic_handler] fn panic(_: &core::panic::PanicInfo) -> ! { loop {} }
#[no_mangle] extern "C" fn rust_eh_personality() {}
"""
TABLE = [(i * 167 + 13) % 256 for i in range(256)]
LOOPS = {  # each is a function body with NAME, T0 and a few names that differ from crate to crate
    "adler": "#[no_mangle] pub unsafe extern \"C\" fn NAME(p: *const u8, n: usize) -> u32 { let (mut A, mut B) = (1u32, 0u32); for i in 0..n { A = A.wrapping_add(*p.add(i) as u32); B = B.wrapping_add(A); } (B << 16) | (A & 0xffff) }",
    "crc": "#[no_mangle] pub unsafe extern \"C\" fn NAME(p: *const u8, n: usize, s: u32) -> u32 { let mut A = !s; for i in 0..n { A = T1[((A ^ *p.add(i) as u32) & 255) as usize] ^ (A >> 8); } !A }",
    "find": "#[no_mangle] pub unsafe extern \"C\" fn NAME(p: *const u8, n: usize, B: u8) -> usize { let mut A = 0; while A < n { if *p.add(A) == B { return A; } A += 1; } n }",
    "xor": "#[no_mangle] pub unsafe extern \"C\" fn NAME(p: *const u64, n: usize) -> u64 { let mut A = 0u64; for i in 0..n { A ^= (*p.add(i)).rotate_left(9).wrapping_mul(0x9e3779b97f4a7c15); } A }",
    "map": "#[no_mangle] pub unsafe extern \"C\" fn NAME(d: *mut u8, p: *const u8, n: usize) { for A in 0..n { *d.add(A) = T0[*p.add(A) as usize]; } }",
    "nested": "#[no_mangle] pub unsafe extern \"C\" fn NAME(p: *const u8, w: usize, h: usize) -> u64 { let mut A = 0u64; for y in 0..h { let mut B = 0u64; for x in 0..w { B = B.wrapping_add(*p.add(y * w + x) as u64); } A ^= B; } A }",
    "parse": "#[no_mangle] pub unsafe extern \"C\" fn NAME(p: *const u8, n: usize) -> u64 { let mut A = 0u64; for i in 0..n { let B = (*p.add(i)).wrapping_sub(48); if B < 10 { A = A.wrapping_mul(10).wrapping_add(B as u64); } } A }",
    "small": "#[no_mangle] pub extern \"C\" fn NAME(x: u32, y: u32) -> u32 { let A = (x ^ y).rotate_left(5).wrapping_mul(0x01000193); if A > y { A - y } else { y ^ 77 } }",
}
NEAR = {  # pairs that differ in one thing, and in nothing but that
    "signed": ("(a: i32, b: i32) -> i32 { if a < b { a } else { b } }", "(a: u32, b: u32) -> u32 { if a < b { a } else { b } }"),
    "widened with or without sign": ("(a: i8) -> i64 { a as i64 }", "(a: u8) -> u64 { a as u64 }"),
    "divided with or without sign": ("(a: i32) -> i32 { a / 7 }", "(a: u32) -> u32 { a / 7 }"),
    "width": ("(a: u32, b: u32) -> u32 { a.wrapping_mul(b) ^ 5 }", "(a: u64, b: u64) -> u64 { a.wrapping_mul(b) ^ 5 }"),
    "no overflow, promised": ("(a: u32, b: u32) -> u32 { unsafe { a.unchecked_add(b) } }", "(a: u32, b: u32) -> u32 { a.wrapping_add(b) }"),
    "no overflow, with or without sign": ("(a: i32, b: i32) -> i32 { unsafe { a.unchecked_add(b) } }", "(a: u32, b: u32) -> u32 { unsafe { a.unchecked_add(b) } }"),
    "constant": ("(a: u32) -> u32 { a ^ 0x1234 }", "(a: u32) -> u32 { a ^ 0x1235 }"),
    "order of operands": ("(a: u32, b: u32) -> u32 { a.wrapping_sub(b) }", "(a: u32, b: u32) -> u32 { b.wrapping_sub(a) }"),
    "table": ("(a: u8) -> u8 { T0[a as usize] }", "(a: u8) -> u8 { T2[a as usize] }"),
    "aliasing": ("(a: &mut u32, b: &u32) { *a = a.wrapping_add(*b); *a ^= *b; }", "(a: *mut u32, b: *const u32) { unsafe { *a = (*a).wrapping_add(*b); *a ^= *b; } }"),
}


def crate(names, order, tables):
    text = [HEAD] + tables
    for k in order:
        text.append(functools.reduce(lambda t, x: t.replace(*x), {"NAME": names[k], **names["also"]}.items(), LOOPS[k]))
    return "\n".join(text)


def table(name, values, kind="u8"):
    return f"static {name}: [{kind}; 256] = {list(values)};"


def crc_table():
    out = []
    for i in range(256):
        for _ in range(8):
            i = i >> 1 ^ (0xedb88320 if i & 1 else 0)
        out.append(i)
    return out


class Shared:
    one, two, near = {}, {}, {}  # function -> (contract, regions below it)


def compiled(name, source):
    """{function: [(contract, all regions of that crate)]}, the outermost loop first."""
    where = WORK / name
    where.mkdir(parents=True)
    (where / "in.rs").write_text(source)
    base.run([*base.RUST, "-Copt-level=2", "-Cno-vectorize-loops", "-Cno-vectorize-slp", f"-Zllvm-plugins={base.plugin()}", where / "in.rs", "-o", where / "lib.so"],
             {"PARE_CONTRACT_OUT": where, "PARE_CONTRACT_FUNCTION": 1, "PARE_CONTRACT_CALLS": 1})
    some = [c for c in schema.load(where)[0] if c["contract_complete"]]
    near, out = {c["metadata"]["region_id"]: c for c in some}, {}
    for c in sorted(some, key=lambda c: (c["metadata"].get("depth", 0), c["kind"])):
        out.setdefault(c["metadata"]["function"], []).append((c, {k: x for k, x in near.items() if k != c["metadata"]["region_id"]}))
    return out


def tearDownModule():
    shutil.rmtree(WORK)


def setUpModule():
    WORK.mkdir(parents=True)
    os.environ.pop("PARE_CONTRACT_CACHE", None)
    os.environ["PARE_CONTRACT_CACHE_KEY"] = str(WORK / "key/cache.key")
    names = {**{k: k for k in LOOPS}, "also": {"A": "sum", "B": "other", "T0": "FIRST", "T1": "SECOND"}}
    others = {**{k: f"zz_{i}_completely_different" for i, k in enumerate(LOOPS)}, "also": {"A": "q", "B": "state", "T0": "ZZZ", "T1": "AAA"}}
    Shared.one = compiled("one", crate(names, LOOPS, [table("FIRST", TABLE), table("SECOND", crc_table(), "u32")]))
    two = compiled("two", crate(others, list(LOOPS)[::-1], [table("UNUSED", TABLE[::-1]), table("AAA", crc_table(), "u32"), table("ZZZ", TABLE)]))
    Shared.two = {k: two[others[k]] for k in LOOPS}
    wrong = list(TABLE)
    wrong[200] ^= 1
    text = [HEAD, table("T0", TABLE), table("T2", wrong)]
    for i, pair in enumerate(NEAR.values()):
        text += [f"#[no_mangle] pub extern \"C\" fn near_{i}_{j}{x}" for j, x in enumerate(pair)]
    found = compiled("near", "\n".join(text))
    Shared.near = {k: [found[f"near_{i}_{j}"][0] for j in (0, 1)] for i, k in enumerate(NEAR)}


def regions():
    """(name, contract, regions below it) for everything in both crates."""
    return [(f"{k} {i} {c['kind']}", c, near) for some in (Shared.one, Shared.near) for k, v in some.items() for i, (c, near) in enumerate(v)]


# -- narrow keys ---------------------------------------------------------------------------------------------

QUESTIONS = [("check_self",), ("in full",), ("everything about",), ("everything",), ("contracts in a file",),
             *(("gate", "", json.dumps({"claim": k})) for k in ("SameAs", "Named", "Law", "Cover", "DeadGuard", "PiecewiseLaw", "CompositionalLaw", "MixerLaw", "VarlenLaw", "FloatLaw", "FloatNest", "FloatIdentity", "FloatDeadGuard"))]


def files_of(question, where=PACKAGE):
    roots, never = proof_cache.asked(question)
    return {f.stem for f in proof_cache.sources(*roots, where=where, never=never)}


def keys_in(where):
    """{question: key} for a copy of the package."""
    proof_cache.reach.cache_clear()
    out = {}
    for q in QUESTIONS:
        roots, never = proof_cache.asked(q)
        out[q] = proof_cache._digest({where / "proof_cache.py", *proof_cache.sources(*roots, where=where, never=never)})
    return out


class Keys(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(dir=WORK)) / "pare_contract"
        shutil.copytree(PACKAGE, self.dir, ignore=shutil.ignore_patterns("__pycache__"))
        for near in ("pare_alive2", "evis_contract"):  # what the package imports from beside it
            shutil.copytree(PACKAGE.parent / near, self.dir.parent / near, ignore=shutil.ignore_patterns("__pycache__"))
        self.addCleanup(proof_cache.reach.cache_clear)

    def test_every_byte_of_what_takes_part_and_no_other(self):
        rng, before = random.Random(8), keys_in(self.dir)
        parts = {q: files_of(q, self.dir) for q in QUESTIONS}
        changed = kept = 0
        for f in sorted(self.dir.glob("*.py")):
            text = f.read_bytes()
            for _ in range(2):
                at = rng.randrange(len(text))
                f.write_bytes(text[:at] + bytes([text[at] ^ 1 << rng.randrange(7)]) + text[at + 1:])  # anywhere: it need not be valid Python any more
                now = keys_in(self.dir)
                for q in QUESTIONS:
                    takes_part = f.stem in parts[q] or f.stem == "proof_cache"
                    self.assertEqual(now[q] != before[q], takes_part, (f.name, at, q))
                    changed, kept = changed + takes_part, kept + (not takes_part)
            f.write_bytes(text)
        self.assertEqual(keys_in(self.dir), before)
        self.assertGreater(changed, 300)
        self.assertGreater(kept, 200)

    def test_the_core_is_in_every_proof_and_unrelated_plug_ins_are_not(self):
        for q in QUESTIONS:
            if q[0] in ("check_self", "gate", "in full", "everything about"):
                self.assertLessEqual({"solvers", "terms", "verify", "schema", "region", "proof_cache"}, files_of(q) | {"proof_cache"}, q)
            if q[0] == "gate":
                self.assertLessEqual({"laws", "hacks", "claims"}, files_of(q), q)
                self.assertFalse({"isa_cover", "acyclic_hacks", "census", "corpus", "scan", "std_summaries", "audit"} & files_of(q), q)
        law, mixer, floats = (files_of(("gate", "", json.dumps({"claim": k}))) for k in ("Law", "MixerLaw", "FloatLaw"))
        self.assertFalse(law & {"mixers", "varlen", "float_laws", "branches", "algebra"})
        self.assertLessEqual({"mixers", "varlen"}, mixer)
        self.assertNotIn("float_laws", mixer)
        self.assertIn("float_laws", floats)
        self.assertFalse(floats & {"mixers", "varlen"})
        inside = files_of(("gate", "", json.dumps({"claim": "CompositionalLaw", "parts": [[0, {"claim": "VarlenLaw"}]]})))
        self.assertLessEqual({"varlen", "mixers"}, inside)  # a claim about the loop inside is judged by another file

    def test_imports_are_found_wherever_they_stand(self):
        (self.dir / "extra.py").write_text("X = 1\n\n\ndef helper():\n    from . import deeper\n    return deeper\n")
        (self.dir / "deeper.py").write_text("Y = 1\n")
        solvers_, plain = self.dir / "solvers.py", (self.dir / "solvers.py").read_text()
        law = ("gate", "", '{"claim": "Law"}')
        cases = {  # source to add to solvers.py -> does it bring in extra, and deeper?
            "\nfrom . import extra\n": (True, False),
            "\nfrom .extra import X\n": (True, False),
            "\nimport pare_contract.extra as e\n": (True, False),
            "\nfrom .extra import helper as h\nh()\n": (True, True),
            "\nfrom .extra import *\n": (True, True),
            "\nfrom . import extra as e\nTABLE = {1: e.helper}\n": (True, True),
            "\nfrom . import extra as e\nTABLE = [e]\n": (True, True),
            "\nfrom . import extra as e\ngetattr(e, 'hel' + 'per')()\n": (True, True),
            "\ntry:\n    from . import extra\nexcept ImportError:\n    pass\n": (True, False),
            "\ndef never_called_by_anyone():\n    from . import extra\n": (False, False),
            "\ndef _lower(to, t, a, inner, exact):\n    from . import extra\n    return extra.helper()\n": (True, True),
            "\nclass Session:\n    def refute(self):\n        from .extra import helper\n        return helper()\n": (True, True),
            "\nclass Session:\n    def refute(self, p):\n        return getattr(self, 'on_' + p)()\n\n    def on_x(self):\n        from . import extra\n": (True, False),
            "\nif __name__ == '__main__':\n    from . import extra\n": (False, False),
        }
        for more, (one, two) in cases.items():
            solvers_.write_text(plain + more)
            proof_cache.reach.cache_clear()
            found = files_of(law, self.dir)
            self.assertEqual(("extra" in found, "deeper" in found), (one, two), more)
        for more in ("\nimport importlib\n", "\nX = __import__('pare_' + 'contract')\n", "\nexec(open('x').read())\n", "\ndef f(:\n"):  # nobody knows what it loads
            solvers_.write_text(plain + more)
            proof_cache.reach.cache_clear()
            self.assertEqual(len(files_of(law, self.dir)), len(list(self.dir.glob("*.py"))), more)

    def test_what_python_runs_takes_part(self):
        """Every function of the package that is called while a region is checked and claims about it are judged is one that `reach` had seen coming."""
        code, seen = {}, set()

        def watch(frame, event, _):
            if event == "call" and frame.f_code not in code:
                f = Path(frame.f_code.co_filename)
                code[frame.f_code] = None
                if f.parent == PACKAGE:
                    name = frame.f_code.co_qualname.split(".<locals>")[0].split(".")
                    if name[-1][0] != "<":
                        seen.add((f.stem, name[-2] if len(name) > 1 else None, name[-1]))

        def run(question, f):
            seen.clear(), code.clear()
            sys.setprofile(watch)
            try:
                out = f()
            finally:
                sys.setprofile(None)
            roots, never = proof_cache.asked(question)
            calls = proof_cache.reach(*roots, never=never)[1]
            classes = {(m, c) for m in {m for m, *_ in seen} for c in proof_cache._facts(PACKAGE / f"{m}.py").classes}
            missed = {x for x in seen if x not in calls and x[0] != "proof_cache" and (x[0], x[2]) not in classes and x[2] not in ("__init__", "__eq__", "__hash__", "__repr__", "__new__")}
            self.assertEqual(missed - {("claims", None, "gate")}, set(), question)
            return out, len(seen)
        total, kinds = 0, collections.Counter()
        for k, c, near in everything({k: Shared.one[k] for k in ("adler", "crc", "find", "map", "nested", "small")}):
            settled = census.family(c, near).settled()
            r, n = run(("check_self",), lambda: region._checked.__wrapped__(json.dumps(c), verify.TIMEOUT_MS, False))
            row, n = run(("everything about",), lambda: census.discover_region(c, near))
            total += n
            for p in row["proofs"]:
                claim = hacks.from_words(json.loads(json.dumps({"claim": p["says"], **p["claim"]})))
                got, n = run(("gate", "", json.dumps(hacks.in_words(claim))), lambda: hacks.gate(settled, hacks.Candidate("test", claim)))
                self.assertTrue(got.proved, (k, p["says"]))
                kinds[p["says"]] += 1
        self.assertGreater(total, 1000)
        self.assertGreaterEqual(len(kinds), 3, kinds)

    def test_a_file_is_edited_while_it_runs(self):
        """Then nobody knows which version of it was loaded, and nothing that depends on it is kept, neither under the old key nor under the new one."""
        look = """if 1:
            import json, os, sys
            sys.path.insert(0, sys.argv[1])
            from pare_contract import canonical_cache as cc, proof_cache
            cache, store = proof_cache.ProofCache(sys.argv[2]), cc.Store(sys.argv[2] + "/store.sqlite")
            law, mixer = (("gate", "0" * 64, json.dumps({"claim": k})) for k in ("Law", "MixerLaw"))
            out, code = {"key": cache.key(*law), "mixer key": cache.key(*mixer)}, cc._code("question")
            if sys.argv[3] == "edit":
                proof_cache._code.cache_clear(), proof_cache.reach.cache_clear()  # as if these questions had not come up yet
                with open(sys.argv[1] + "/pare_contract/mixers.py", "a") as f:
                    f.write("# edited\\n")
                cache.put({"is": 1}, *law), cache.put({"is": 1}, *mixer), store.put("question", "k", code, "unsat", 1, "words")
                out |= {"same": out == {"key": cache.key(*law), "mixer key": cache.key(*mixer)}}
            out |= {"law": cache.get(*law), "mixer": cache.get(*mixer), "question": store.get("question", "k", code, 1, "words")}
            print(json.dumps(out))"""
        def run(what):
            return json.loads(subprocess.run([sys.executable, "-B", "-c", look, str(self.dir.parent), str(self.dir.parent / "cache"), what], capture_output=True, text=True, check=True).stdout)
        first, then = run("edit"), run("look")
        self.assertTrue(first["same"])  # its keys speak of what it started with
        self.assertEqual((first["law"], first["mixer"], first["question"]), ({"is": 1}, None, None))
        self.assertEqual((then["law"], then["mixer"], then["question"]), ({"is": 1}, None, None))
        self.assertEqual(first["key"], then["key"])
        self.assertNotEqual(first["mixer key"], then["mixer key"])

    def test_the_cache_uses_them(self):
        cache = proof_cache.ProofCache(self.dir / "cache")
        law, mixer = (("gate", "0" * 64, json.dumps({"claim": k})) for k in ("Law", "MixerLaw"))
        cache.put({"is": 1}, *law), cache.put({"is": 2}, *mixer)
        real = proof_cache._digest
        change = lambda name: mock.patch.object(proof_cache, "_digest", lambda files: real(files) + ("changed" if name in {f.stem for f in files} else ""))  # noqa: E731
        for name, kept in (("mixers", (True, False)), ("float_laws", (True, True)), ("isa_cover", (True, True)), ("solvers", (False, False)), ("laws", (False, False)), ("proof_cache", (False, False))):
            proof_cache._code.cache_clear()
            with change(name):
                self.assertEqual((cache.get(*law) is not None, cache.get(*mixer) is not None), kept, name)
        proof_cache._code.cache_clear()
        self.assertEqual((cache.get(*law), cache.get(*mixer)), ({"is": 1}, {"is": 2}))
        proof_cache.also(["canonical_cache"])  # somebody stands between the checker and the solvers
        self.addCleanup(proof_cache.also, ())
        self.assertIsNone(cache.get(*law))
        proof_cache.also(())
        self.assertIsNotNone(cache.get(*law))
        self.assertEqual(proof_cache.code(("something new", 1)), proof_cache.checker())  # a question that is not known: everything counts


# -- the same region under other names ------------------------------------------------------------------------

def shuffled(contract, rng, more_facts=True):
    """The same contract, numbered and named by chance, with operands swapped where that means nothing and with a fact about something that is used nowhere."""
    c = copy.deepcopy(contract)
    body, loop = c["body"], c["kind"] == "loop"
    old = body["nodes"]
    if more_facts:
        n = len(old)
        body["opaque"].append("somewhere else")
        old += [{"op": "opaque", "w": 64, "x": len(body["opaque"]) - 1}, {"op": "const", "w": 64, "v": str(rng.randrange(1, 1 << 40))}, {"op": "ult", "w": 1, "a": [n, n + 1]}, {"op": "const", "w": 1, "v": "1"}]
        body["assumes"].append([n + 2, n + 3])
    left, order, placed = set(range(len(old))), [], set()
    while left:
        i = rng.choice([i for i in sorted(left) if placed.issuperset(old[i].get("a", ()))][:40])
        left.discard(i), placed.add(i), order.append(i)
    new = {i: k for k, i in enumerate(order)}
    at = lambda n: None if n is None else new[n]  # noqa: E731
    mixed = lambda xs: dict(zip(range(len(xs)), rng.sample(range(len(xs)), len(xs))))  # noqa: E731
    phi, live_in, obj, glob, opaque = (mixed(x) for x in (body.get("phis", ()), c.get("live_ins", ()), c["objects"], c["globals"], body["opaque"]))
    put = lambda xs, to: [x for _, x in sorted(zip((to[i] for i in range(len(xs))), xs), key=lambda p: p[0])]  # noqa: E731
    to = {"phi": phi, "livein": live_in, "global": glob, "opaque": opaque}
    for n in old:
        if "a" in n:
            n["a"] = [new[a] for a in n["a"]]
            if n["op"] in cc.COMMUTES and rng.random() < 0.5:
                n["a"].reverse()
        if n["op"] in to:
            n["x"] = to[n["op"]][n["x"]]
    body["nodes"] = [old[i] for i in order]
    for k in ("no_poison_facts", "assumes"):
        body[k] = rng.sample([[at(n), at(g)] for n, g in body[k]], len(body[k]))
    body["entry_conditions"] = [at(n) for n in body["entry_conditions"]]
    body["opaque"] = put(body["opaque"], opaque)
    if loop:
        for p in body["phis"]:
            p.update({k: at(p[k]) for k in ("node", "init", "next")})
            if p["affine"]:
                p["affine"].update({k: at(p["affine"][k]) for k in ("start", "step")})
        body["phis"], body["backedge"] = put(body["phis"], phi), at(body["backedge"])
        for v in c["live_ins"]:
            v.update(node=at(v["node"]), **{"def": at(v["def"])})
        c["live_ins"] = put(c["live_ins"], live_in)
        t = c["trip"]
        t.update({k: at(t[k]) for k in ("exact", "symbolic_max")})
        for x in t["counted_exits"]:
            x.update({k: at(x[k]) for k in ("count", "requires")})
        c["direct_live_outs"] = [[at(n) for n in some] for some in c.get("direct_live_outs", ())]
        if c.get("function", {}).get("enter") is not None:
            c["function"]["enter"] = at(c["function"]["enter"])
    for e in c["effects"]:
        e.update({k: at(e[k]) for k in cc.EFFECT_NODES if k in e})
        e.update({k: [at(n) for n in e[k]] for k in ("args", "selectors", "exits", "returns") if k in e})
        if "outs" in e:
            e["outs"] = [[at(n), there] for n, there in e["outs"]]
        for k, m in (("object", obj), ("second_object", obj), ("global", glob), ("second_global", glob)):
            if e.get(k, -1) >= 0:
                e[k] = m[e[k]]
        e.update({k: [o if o < 0 else obj[o] for o in e[k]] for k in ("reads", "writes", "arg_objects") if k in e})
    for r in c["footprint"]["ranges"]:
        for x in (r, *([r["second"]] if "second" in r else [])):
            x.update({k: at(x[k]) for k in cc.RANGE_NODES if k in x})
            if "cursor_phi" in x:
                x["cursor_phi"] = phi[x["cursor_phi"]]
    for d in c["footprint"]["dependences"]:
        d.update({k: d[k] if d[k] < 0 else obj[d[k]] for k in ("store_object", "other_object")})
    for x in c["exits"]:
        x["cond"] = at(x["cond"])
        x.update({k: [at(n) for n in x[k]] for k in ("values",) if k in x})
        x.update({k: [[at(n) for n in some] for some in x[k]] for k in ("live_outs",) if k in x})
    if "fallback_guard" in c:
        c["fallback_guard"] = [at(n) for n in c["fallback_guard"]]
    for o in c["objects"]:
        o.update({k: m[o[k]] for k, m in (("global", glob), ("opaque", opaque)) if k in o})
    c["objects"], c["globals"] = put(c["objects"], obj), put(c["globals"], glob)
    for i, g in enumerate(c["globals"] if not any(e["kind"] in schema.CALLS for e in c["effects"]) else ()):  # else the regions it runs would have to change with it
        g["name"] = g["name"] and f"another_{rng.randrange(1 << 30)}_{i}"
    m = c["metadata"]
    m.update(function=f"f{rng.randrange(1 << 30)}", demangled="somebody::elses::function", region_id=f"else#{rng.randrange(1 << 30)}")
    return c


class Twins(unittest.TestCase):
    def test_two_crates(self):
        """Other names of functions, variables and tables, another order of functions, a table more."""
        pairs = 0
        for k in LOOPS:
            self.assertEqual(len(Shared.one[k]), len(Shared.two[k]), k)
            for (a, near_a), (b, near_b) in zip(Shared.one[k], Shared.two[k]):
                x, y = cc.canonical(a, near_a), cc.canonical(b, near_b)
                self.assertEqual(x.text, y.text, (k, a["kind"]))
                self.assertEqual(x.key, y.key)
                self.assertNotEqual(census.family(a, near_a).deep(), census.family(b, near_b).deep()) if a["globals"] else None
                pairs += 1
        self.assertGreaterEqual(pairs, 10)

    def test_shuffled(self):
        rng, same, all_ = random.Random(3), 0, 0
        for name, c, near in regions():
            want = cc.canonical(c, near)
            for _ in range(6):
                d = shuffled(c, rng)
                schema.validate(d)
                got = cc.canonical(d, near)
                all_, same = all_ + 1, same + (got.text == want.text)
                self.assertIsNone(cc.same_region(d, got.root), name)
        self.assertGreater(all_, 150)
        self.assertGreater(same / all_, 0.97, (same, all_))  # two values that nothing tells apart can end up in either order. That costs a hit

    def test_it_is_a_contract_and_a_fixed_point(self):
        for name, c, near in regions():
            f = cc.canonical(c, near)
            for x in (f.contract, *f.children.values()):
                schema.validate(x)
            self.assertEqual(cc.canonical(f.contract, f.children).text, f.text, name)

    def test_where_it_comes_from(self):
        """census.py and runtime_bench.py have the plugin write down source positions as well."""
        for name, c, near in regions():
            there = lambda x: {**x, "metadata": {**x["metadata"], "locs": ["src/lib.rs:7:3"], "source": "src/lib.rs:7"}}  # noqa: E731
            self.assertEqual(cc.canonical(there(c), {k: there(x) for k, x in near.items()}).text, cc.canonical(c, near).text, name)

    def test_nothing_foreign_is_left(self):
        for name, c, near in regions():
            text = cc.canonical(c, near).text
            for word in ({c["metadata"]["function"]} - set(OPS)) | {"FIRST", "SECOND", "in.rs", "somewhere else"}:  # one function is called xor
                self.assertNotIn(f'"{word}"', text, name)

    def test_what_a_region_runs_is_part_of_it(self):
        c, near = next((c, near) for c, near in Shared.one["nested"] if any(e["kind"] == "loop_call" for e in c["effects"]))
        want = cc.canonical(c, near)
        child = next(e["child"] for e in c["effects"] if e["kind"] == "loop_call")
        other = copy.deepcopy(near)
        n = next(n for n in other[child]["body"]["nodes"] if n["op"] == "add" and "nuw" in n.get("f", ()))
        n["f"] = [f for f in n["f"] if f != "nuw"]
        self.assertNotEqual(cc.canonical(c, other).text, want.text)
        with self.assertRaises(cc.NotCanonical):
            cc.canonical(c, {k: v for k, v in near.items() if k != child})
        more = {**near, "another": {**copy.deepcopy(c), "metadata": {**c["metadata"], "region_id": "another"}}}  # it reads something else of the same loop
        e = next(e for e in more["another"]["effects"] if e["kind"] == "loop_call")
        e["outs"] = [[n, there - 1] for n, there in e["outs"]]
        self.assertEqual(cc.canonical(c, more).text, want.text)
        own = copy.deepcopy(near)
        for e in own[child]["effects"][:1]:
            e.update(kind="loop_call", child=child)
        with self.assertRaises(cc.NotCanonical):
            cc.canonical(c, own)


# -- regions that are nearly the same ----------------------------------------------------------------------------

SILENT = {  # what can change in a contract without a change of the canonical words, and why that is right. * is any number
    "accounting", "unaccounted", "metadata",  # for people, and derived from the rest
    "effects.*.block", "effects.*.inst", "effects.*.load_after_store", "effects.*.mssa_hint", "footprint.ranges.*.source", "footprint.ranges.*.text",  # where it was, how LLVM put it
    "footprint.ranges.*.second.source", "footprint.ranges.*.second.text",
    "exits.*.to_block", "exits.*.noreturn_callee", "exits.*.from_block", "exits.*.in_call", "effects.*.ord", "exits.*.ord",  # numbers of places. Only their order counts, and it is compared
    "live_ins.*.kind", "live_ins.*.arg", "live_ins.*.name", "live_ins.*.made_at", "live_outs_made_at", "args.*.kind", "args.*.component", "args.*.arg", "args.*.made_at", "body.phis.*.made_at",
    "trip.text", "trip.counted_exits.*.source", "trip.counted_exits.*.block", "body.phis.*.affine.source", "globals.*.name", "direct_live_outs", "outputs.*.name", "continuations.*.block",
    "function", "objects.*.name", "objects.*.kind", "objects.*.arg", "objects.*.opaque",  # for a loop: a value from before it, whatever made it
}
OPS = {"add": "sub", "sub": "add", "mul": "add", "and": "or", "or": "and", "xor": "or", "shl": "lshr", "lshr": "ashr", "ashr": "lshr", "udiv": "sdiv", "sdiv": "udiv", "urem": "srem", "srem": "urem", "ult": "slt",
       "slt": "ult", "ule": "sle", "sle": "ule", "ugt": "sgt", "sgt": "ugt", "uge": "sge", "sge": "uge", "eq": "ne", "ne": "eq", "zext": "sext", "sext": "zext", "umin": "smin", "umax": "smax", "smin": "umin", "smax": "umax"}


FACTS = ("no_poison_facts", "assumes", "entry_conditions")


def leaves(x, path=()):
    """(path, value) of everything in a contract that is not made of parts, and of every list of flags or facts as a whole."""
    if isinstance(x, dict):
        for k, v in x.items():
            yield from leaves(v, (*path, k))
    elif isinstance(x, list) and x and path[-1] not in ("f", "fmf"):
        for i, v in enumerate(x):
            yield from leaves(v, (*path, i))
    else:
        yield path, x


def other(path, v, rng):
    """Another value for a field, as near as possible."""
    if path[-1] in ("f", "fmf"):
        some = ("nuw", "nsw", "exact", "disjoint") if path[-1] == "f" else ("nnan", "ninf", "nsz")
        return [x for x in v if x != v[-1]] if v and rng.random() < 0.5 else [*v, next(x for x in some if x not in v)]
    if isinstance(v, bool):
        return not v
    if isinstance(v, int):
        return v - 1 if v > 0 and path[-1] not in ("w", "bytes", "size", "align") else v + 1
    if path[-1] == "op":
        return OPS.get(v)
    if path[-1] == "v":
        return str(int(v) ^ 1)
    if path[-1] == "bytes" and v:
        i = rng.randrange(len(v))
        return v[:i] + f"{int(v[i], 16) ^ 1:x}" + v[i + 1:]
    return "something else" if isinstance(v, str) else 1 if v is None else None  # and an empty list stays


def replaced(x, path, v):
    if not path:
        return v
    out = copy.copy(x)
    out[path[0]] = replaced(x[path[0]], path[1:], v)
    return out


def silent(path):
    p = [("*" if isinstance(k, int) else k) for k in path]
    return any(".".join(p[:i]) in SILENT for i in range(1, len(p) + 1))


class Near(unittest.TestCase):
    def test_pairs_of_rust_functions(self):
        for k, ((a, x), (b, y)) in Shared.near.items():
            self.assertNotEqual(cc.canonical(a, x).key, cc.canonical(b, y).key, k)

    def test_one_change_anywhere(self):
        """Every number, flag, name of an operation, promise and byte of a contract is changed on its own. Then the words are others, or the region is
        turned down, or it was one of the fields in SILENT, or a fact that is known twice, or one about something that the region does not use.
        The number of a result of a call is a name: schema.py sees to it that no two have the same."""
        rng, seen, tried, lost = random.Random(5), collections.Counter(), 0, collections.Counter()
        for name, c, near in regions() * 2:
            want = cc.canonical(c, near)
            facts = {(k, *(want.root.nodes[n] for n in (f if isinstance(f, list) else [f]))) for k in FACTS for f in want.contract["body"][k]}
            some = [(p, v) for p, v in leaves(c) if not silent(p)]
            for path, v in some if len(some) < 260 else rng.sample(some, 260):
                w = other(path, v, rng)
                if w is None:
                    continue
                d, tried = replaced(c, path, w), tried + 1
                try:
                    got = cc.canonical(d, near)
                except cc.NotCanonical:
                    seen["turned down"] += 1
                    continue
                unused = path[:2] == ("body", "nodes") and (path[2] not in want.root.here or path[3] == "x" and c["body"]["nodes"][path[2]]["op"] in ("call_out", "call_exit")) or path[0] == "objects" and path[1] not in {e.get(k) for e in c["effects"] for k in ("object", "second_object")} \
                    or path[0] == "body" and path[1] in FACTS and (path[1], *(f if isinstance(f := c["body"][path[1]][path[2]], list) else [f])) not in facts \
                    or path[:2] == ("body", "entry_conditions") and v == c.get("function", {}).get("enter") \
                    or path[:2] == ("body", "opaque") and c["body"]["opaque"][path[2]] != "alloca" and c["kind"] == "loop" or path[0] == "live_ins" and path[1] not in want.root.live_ins \
                    or path[0] == "args" and path[1] not in {n.get("x") for i, n in enumerate(c["body"]["nodes"]) if n["op"] == "arg" and i in want.root.here}
                if got.text == want.text:
                    if not unused:
                        lost[f"{'.'.join('*' if isinstance(k, int) else k for k in path)}: {v!r} -> {w!r}"] += 1
                    continue
                seen["other words"] += 1
                if cc.same_region(d, want.root) is None and not unused and path[-1] != "nonnull":  # the words may say less than the region does
                    lost[f"only the words see it: {'.'.join(map(str, path))}: {v!r} -> {w!r} in {name}"] += 1
        self.assertEqual(dict(lost), {})
        self.assertGreater(tried, 5000)
        self.assertGreater(seen["other words"], 4000, seen)

    def test_named_differences(self):
        """The five of the assignment and some more, each on every place where it can be, all different from each other."""
        def on(what, test, change):
            out = []
            for name, c, near in regions():
                for i, n in enumerate(c["body"]["nodes"]):
                    if test(n) and i in cc.canonical(c, near).root.here:
                        d = copy.deepcopy(c)
                        change(d["body"]["nodes"][i])
                        out.append((name, cc.canonical(c, near).key, cc.canonical(d, near).key))
            self.assertTrue(out, what)
            for name, a, b in out:
                self.assertNotEqual(a, b, (what, name))
        flags = lambda f: lambda n: n.update(f=sorted({*n.get("f", ())} ^ {f}))  # noqa: E731
        on("nsw", lambda n: n["op"] in ("add", "sub", "mul", "shl"), flags("nsw"))
        on("nuw", lambda n: n["op"] in ("add", "sub", "mul", "shl"), flags("nuw"))
        on("exact", lambda n: n["op"] in ("lshr", "udiv", "ashr", "sdiv"), flags("exact"))
        on("disjoint", lambda n: n["op"] == "or", flags("disjoint"))
        on("noundef", lambda n: n["op"] in ("load", "arg", "livein", "phi"), lambda n: n.update(noundef=True))
        on("width", lambda n: n["op"] in ("add", "xor", "mul", "zext"), lambda n: n.update(w=n["w"] * 2))
        on("sign", lambda n: n["op"] in ("ult", "slt", "zext", "sext", "lshr", "ashr", "udiv", "sdiv"), lambda n: n.update(op=OPS[n["op"]]))

    def test_promises_that_are_not_known_yet(self):
        """Whatever a new plugin says in a new field is in the words, or the region is turned down. Nothing new is ever dropped in silence."""
        for name, c, near in regions()[::3]:
            want = cc.canonical(c, near).key
            for where in ("effects", "exits", "live_ins", "globals", "args", "objects"):
                if c.get(where) and where != "objects":
                    used = cc.canonical(c, near).root
                    i = used.live_ins[0] if where == "live_ins" and used.live_ins else next((n["x"] for j, n in enumerate(c["body"]["nodes"]) if n["op"] == "arg" and j in used.here), None) if where == "args" else 0
                    if i is None or where == "live_ins" and not used.live_ins or where == "globals" and not used.contract["globals"]:
                        continue
                    self.assertNotEqual(cc.canonical(replaced(c, (where, i), {**c[where][i], "noundef": not c[where][i].get("noundef", False)}), near).key, want, (name, where))
                    with self.assertRaises(cc.NotCanonical, msg=(name, where)):
                        cc.canonical(replaced(c, (where, i), {**c[where][i], "another_node": 3}), near)
            for path in ((), ("body",), ("metadata",)):
                x = functools.reduce(lambda x, k: x[k], path, c)
                with self.assertRaises(cc.NotCanonical, msg=(name, path)):
                    cc.canonical(replaced(c, path, {**x, "promise": True}), near)


class Mapping(unittest.TestCase):
    def test_wrong_numbers(self):
        """Two numbers of the mapping swapped, or one replaced: always noticed, unless the two mean the same."""
        rng, tried = random.Random(1), 0
        for name, c, near in regions():
            x = cc.canonical(c, near).root
            self.assertIsNone(cc.same_region(c, x), name)
            for k in ("nodes", "phis", "live_ins"):
                some = getattr(x, k)
                for _ in range(12 if len(some) > 1 else 0):
                    i, j = rng.sample(range(len(some)), 2)
                    y = copy.copy(x)
                    wrong = list(some)
                    wrong[i] = some[j]
                    if rng.random() < 0.7:
                        wrong[j] = some[i]
                    setattr(y, k, wrong)
                    tried += 1
                    self.assertIsNotNone(cc.same_region(c, y), (name, k, i, j))
        self.assertGreater(tried, 300)

    def test_another_region(self):
        some = regions()
        for name, c, near in some:
            for other_name, d, more in some:
                if cc.canonical(c, near).text != cc.canonical(d, more).text:
                    self.assertIsNotNone(cc.same_region(d, cc.canonical(c, near).root), (name, other_name))

    def test_more_facts_are_noticed(self):
        for name, c, near in regions():
            x = copy.copy(cc.canonical(c, near).root)
            x.contract = copy.deepcopy(x.contract)
            bit = next((i for i, n in enumerate(x.contract["body"]["nodes"]) if n["w"] == 1), None)
            if bit is not None:
                x.contract["body"]["assumes"].append([bit, bit])
                self.assertIn("more than is known", cc.same_region(c, x) or "", name)


# -- questions to the solvers ---------------------------------------------------------------------------------------

def recipe(rng, size):
    """Steps to build a few terms of one bit, as data, so that they can be built twice."""
    steps, widths = [("sym", w, i) for i, w in enumerate(rng.choices((8, 16, 32), k=rng.randint(2, 5)))], []
    widths = [w for _, w, _ in steps]
    for _ in range(size):
        op, i = rng.choice(("add", "sub", "mul", "xor", "and", "or", "scale", "shift", "ite", "zext", "ext", "load", "table")), rng.randrange(len(steps))
        w = widths[i]
        same = [j for j, v in enumerate(widths) if v == w]
        if op == "zext" and w >= 32 or op == "ext" and w <= 8:
            continue
        steps.append((op, i, rng.choice(same), rng.choice(same), rng.randrange(1, 200)))
        widths.append({"zext": 2 * w, "ext": w // 2, "load": 8, "table": 8}.get(op, w))
    goals = [(rng.choice(("eq", "ult", "slt", "ne")), i, rng.choice([j for j, v in enumerate(widths) if v == widths[i]])) for i in rng.choices(range(len(steps)), k=rng.randint(1, 4))]
    return steps, goals


DATA = bytes(TABLE)


def built(b, steps, goals, prefix, rng):
    """The terms of a recipe in a Builder that has seen other things before, under names of its own, with operands in any order."""
    syms = {s: b.sym(f"{prefix}{s[2]}", s[1]) for s in rng.sample([s for s in steps if s[0] == "sym"], sum(s[0] == "sym" for s in steps))}
    out = []
    for s in steps:
        if s[0] == "sym":
            out.append(syms[s])
            continue
        op, x, y, z, k = s[0], *(out[i] for i in s[1:4]), s[4]
        if op in ("add", "mul", "xor", "and", "or"):
            x, y = (x, y) if rng.random() < 0.5 else (y, x)
            t = b.apply(op, x.w, [x, y]) if op != "add" else b.add(x, y)
        elif op == "sub":
            t = b.sub(x, y)
        elif op == "scale":
            t = b.apply("mul", x.w, [x, b.const(x.w, k)])
        elif op == "shift":
            t = b.apply("lshr", x.w, [x, b.const(x.w, k % x.w)])
        elif op == "ite":
            t = b.ite(b.ult(x, y), z, x)
        elif op == "zext":
            t = b.zext(x, 2 * x.w)
        elif op == "ext":
            t = b.ext(x, 1, x.w // 2)
        elif op == "load":
            t = b.select(f"{prefix}memory", b.zext(x, 64) if x.w < 64 else x)
        else:
            t = b.lut(DATA, 1, b.zext(b.ext(x, 0, 8), 64))
        out.append(t)
    made = {"eq": b.eq, "ult": b.ult, "slt": b.slt, "ne": lambda x, y: b.inv(b.eq(x, y))}
    return rng.sample([made[op](out[i], out[j]) for op, i, j in goals], len(goals))


def said(text, values, memory):
    """What the lines of a question come to for these values of the unknowns."""
    _, lines, wanted = json.loads(text)
    out, parts = [], []
    for op, w, args, val in lines:
        a = [out[i] for i in args]
        if op == "sym":
            v = values[val] & terms.mask(w)
        elif op == "const":
            v = val
        elif op == "select":
            v = memory(val, a[0])
        elif op == "lut":
            v = DATA[a[0]] if a[0] < 256 else 0
        else:
            v = terms.evaluate(op, w, tuple(val) if op == "lin" else val, [parts[i] for i in args], a)
        out.append(v)
        parts.append(terms.Term(op, w, (), val, len(parts)))
    return [out[i] for i in wanted]


class Questions(unittest.TestCase):
    def setUp(self):
        self.addCleanup(cc.remember_questions, None)

    def pair(self, seed):
        rng = random.Random(seed)
        steps, goals = recipe(rng, rng.randint(2, 14))
        a, b = verify._new_builder(), verify._new_builder()
        for i in range(rng.randrange(20)):
            b.add(b.sym(f"noise{i}", 32), b.const(32, i))
        return steps, goals, (a, built(a, steps, goals, "x", rng)), (b, built(b, steps, goals, "another_", rng))

    def test_names_and_order_do_not_matter(self):
        same = all_ = 0
        for seed in range(400):
            _, _, (_, one), (_, two) = self.pair(seed)
            if any(t.op == "const" for t in one):
                continue
            x, y = ([g.canonical(p, True) for p in g.parts(ts, True)] for g, ts in ((cc.Goals(), one), (cc.Goals(), two)))
            all_ += 1
            same += sorted(q.text for q in x) == sorted(q.text for q in y)
        self.assertGreater(all_, 150)
        self.assertGreater(same / all_, 0.9, (same, all_))

    def test_the_words_mean_what_the_terms_mean(self):
        rng, asked = random.Random(4), 0
        for seed in range(400):
            _, _, (_, ts), _ = self.pair(seed)
            g = cc.Goals()
            for p in g.parts(ts, True):
                q = g.canonical(p, True)
                self.assertIsNone(cc.same_question(q.text, p, True, q.terms, q.unknowns))
                for _ in range(4):
                    values, salt = [rng.choice((0, 1, rng.getrandbits(64), rng.getrandbits(5))) for _ in q.unknowns], rng.getrandbits(20)
                    memory = lambda m, at: (at * 31 + salt + (at >> 3)) & 255  # noqa: E731
                    known = dict(zip(q.unknowns, values))
                    want = {t.id: v for t, v in zip(p, terms.run_terms(p, lambda t: known[t.val] & terms.mask(t.w), lambda name, at: memory(0, at)))}
                    self.assertEqual(said(q.text, values, memory), [want[q.terms[i][0].id] for i in json.loads(q.text)[2]])
                    asked += 1
        self.assertGreater(asked, 1500)

    def test_parts_have_nothing_in_common(self):
        b = verify._new_builder()
        x, y, z, u = (b.sym(n, 8) for n in "xyzu")
        some = [b.ult(x, y), b.ult(y, b.const(8, 9)), b.ult(z, b.const(8, 3)), b.eq(u, b.select("m", b.zext(z, 64)))]
        parts = cc.Goals().parts(some, True)
        self.assertEqual(sorted(len(p) for p in parts), [2, 2])
        t = b.lut(DATA, 1, b.zext(x, 64))
        two = [b.ult(t, b.const(8, 7)), b.ult(b.lut(DATA, 1, b.zext(z, 64)), b.const(8, 7))]
        self.assertEqual([len(cc.Goals().parts(two, exact)) for exact in (True, False)], [2, 1])  # a table that is an unknown function is one unknown

    def test_near_questions(self):
        """The same steps with one number, operator or width changed."""
        tried = 0
        texts = lambda ts: sorted(q.text for g in (cc.Goals(),) for q in (g.canonical(p, True) for p in g.parts(ts, True)))  # noqa: E731
        for x, y in (("ult", "slt"), ("lshr", "ashr"), ("udiv", "sdiv"), ("urem", "srem"), ("shl", "lshr"), ("and", "or"), ("add", "sub")):
            for w in (8, 32):
                made = []
                for op in (x, y):
                    b = verify._new_builder()
                    p, q, r = b.sym("p", w), b.sym("q", w), b.sym("r", w)
                    t = b.ult(p, q) if op == "ult" else b.slt(p, q) if op == "slt" else b.ult(b.apply(op, w, [p, q]), r)
                    made.append(texts([t]))
                self.assertNotEqual(*made, (x, y, w))
                tried += 1
        b = verify._new_builder()
        p, q, r = (b.sym(n, 8) for n in "pqr")
        self.assertEqual(texts([b.eq(b.add(p, q), r)]), texts([b.eq(b.sub(p, q), r)]))  # p + q = r and r + q = p, which is the same question
        for a, c in ((5, 6), (128, 129)):
            made = []
            for k, w in ((a, 8), (c, 8), (a, 16)):
                b = verify._new_builder()
                made.append(texts([b.ult(b.apply("mul", w, [b.sym("p", w), b.sym("q", w)]), b.const(w, k))]))
            self.assertEqual(len({str(m) for m in made}), 3)
        b = verify._new_builder()
        i = b.zext(b.sym("i", 8), 64)
        wrong = bytearray(DATA)
        wrong[77] ^= 1
        self.assertNotEqual(texts([b.ult(b.lut(DATA, 1, i), b.const(8, 9))]), texts([b.ult(b.lut(bytes(wrong), 1, i), b.const(8, 9))]))
        p, q = b.sym("p", 8), b.sym("q", 8)
        self.assertNotEqual(texts([b.ult(p, q), b.ult(q, b.const(8, 9))]), texts([b.ult(q, p), b.ult(q, b.const(8, 9))]))  # which of the two is small
        self.assertEqual(tried, 14)

    def test_forged_words_are_noticed(self):
        rng, tried = random.Random(2), 0
        for seed in range(200):
            _, _, (_, ts), _ = self.pair(seed)
            g = cc.Goals()
            for p in g.parts(ts, True):
                q = g.canonical(p, True)
                x = json.loads(q.text)
                line = rng.choice(x[1])
                how = rng.randrange(4)
                if how == 0:
                    line[1] += 8
                elif how == 1 and isinstance(line[3], int):
                    line[3] += 1
                elif how == 2 and line[2]:
                    line[2][0] = max(0, line[2][0] - 1) if line[2][0] else 1
                else:
                    line[0] = "add" if line[0] != "add" else "xor"
                tried += 1
                self.assertIsNotNone(cc.same_question(json.dumps(x), p, True, q.terms, q.unknowns), (seed, how, line))
                if len(q.unknowns) > 1:
                    self.assertIsNotNone(cc.same_question(q.text, p, True, q.terms, (q.unknowns[0],) * len(q.unknowns)))
        self.assertGreater(tried, 150)

    def ask(self, prefix, what, limit=20000):
        """(answer, did it reach a solver, the example) in a Builder of its own."""
        b = verify._new_builder()
        x, y = b.sym(prefix + "x", 32), b.sym(prefix + "y", 32)
        more, low = b.ult(b.sym(prefix + "z", 8), b.const(8, 77)), lambda t: b.ult(t, b.const(32, 1 << 12))
        product = b.apply("mul", 32, [x, y])
        ts = {"unsat": [b.eq(b.ext(b.apply("mul", 32, [x, x]), 0, 2), b.const(2, 2)), more],
              "sat": [b.eq(product, b.const(32, 35)), low(x), low(y), b.ult(b.const(32, 1), x), b.ult(b.const(32, 1), y)],
              "hard": [b.eq(b.apply("mul", 64, [b.zext(x, 64), b.zext(y, 64)]), b.const(64, 2 ** 61 - 1)), b.ult(b.const(32, 1), x), b.ult(b.const(32, 1), y)]}[what]  # a prime
        s = verify.session(b)
        r = s.refute(ts, True, limit)
        return r, s.calls > 0, s.example(ts, True) if r == "sat" and s.new else None

    def test_answers_are_found_again(self):
        store = cc.Store(WORK / "questions.sqlite")
        with mock.patch.object(cc, "WORTH_MS", 0):
            cc.remember_questions(store)
            self.assertEqual(self.ask("a", "unsat")[:2], ("unsat", True))
            self.assertEqual(self.ask("b", "unsat")[:2], ("unsat", False))
            r, asked, example = self.ask("a", "sat")
            self.assertEqual((r, asked), ("sat", True))
            r, asked, example = self.ask("other", "sat")
            self.assertEqual((r, asked), ("sat", False))
            self.assertEqual({example["otherx"], example["othery"]}, {5, 7})  # with the values, under the names here
            self.assertEqual(self.ask("a", "hard", 150)[:2], ("unknown", True))
            self.assertEqual(self.ask("b", "hard", 150)[:2], ("unknown", False))
            self.assertEqual(self.ask("b", "hard", 100)[:2], ("unknown", False))
            self.assertTrue(self.ask("b", "hard", 300)[1])  # there is more time now, so it is tried again
            other = cc.Store(store.path)  # another process, which writes after this one has opened the file
            self.assertFalse(store.met(77, "c"))
            other.put("question", "k", "c", "unsat", 1, "words", None, 77)
            self.assertTrue(store.met(77, "c"))
            with mock.patch.object(verify, "STRICT_SMT", True):
                self.assertTrue(self.ask("c", "unsat")[1])
        cc.remember_questions(None)
        self.assertTrue(self.ask("d", "unsat")[1])

    def test_nothing_forged_is_believed(self):
        path = WORK / "forged.sqlite"
        with mock.patch.object(cc, "WORTH_MS", 0):
            cc.remember_questions(cc.Store(path))
            self.assertEqual(self.ask("a", "sat")[0], "sat")
            for change in ("status = 'unsat'", "status = 'unsat', mac = NULL", "answer = 'null', status = 'unsat', mac = substr(mac, 2) || '0'"):
                with sqlite3.connect(path) as db:
                    before = db.execute("SELECT * FROM answers").fetchall()
                    db.execute(f"UPDATE answers SET {change}")
                db.close()
                store = cc.Store(path)
                cc.remember_questions(store)
                r, asked, _ = self.ask("b", "sat")
                self.assertEqual((r, asked), ("sat", True), change)
                self.assertGreater(store.rejected, 0)
                with sqlite3.connect(path) as db:
                    db.execute("DELETE FROM answers")
                    db.executemany(f"INSERT INTO answers VALUES ({', '.join('?' * 10)})", before)
                db.close()


# -- the store ---------------------------------------------------------------------------------------------------------

def writer(path, me, n):
    store = cc.Store(path)
    for i in range(n):
        store.put("region", f"own {me} {i}", "c", "proved", 1, f"words {me} {i}", [me, i])
        store.put("region", f"shared {i}", "c", "unknown" if me else "proved", me + 1, f"words {i}", [i])
        assert store.get("region", f"own {me} {i}", "c", 1, f"words {me} {i}") == ("proved", [me, i])


class Stored(unittest.TestCase):
    def store(self, name):
        return cc.Store(WORK / f"{name}.sqlite")

    def test_limits_and_negative_answers(self):
        s = self.store("limits")
        s.put("question", "k", "c", "unknown", 100, "words")
        self.assertEqual(s.get("question", "k", "c", 100, "words"), ("unknown", None))
        self.assertEqual(s.get("question", "k", "c", 60, "words"), ("unknown", None))
        self.assertIsNone(s.get("question", "k", "c", 101, "words"))  # more time: try again
        s.put("question", "k", "c", "unknown", 50, "words")  # says less than what is there
        self.assertIsNotNone(s.get("question", "k", "c", 100, "words"))
        s.put("question", "k", "c", "unknown", 200, "words")
        self.assertIsNotNone(s.get("question", "k", "c", 200, "words"))
        s.put("question", "k", "c", "sat", 10, "words", [1, 2])
        self.assertEqual(s.get("question", "k", "c", 10 ** 6, "words"), ("sat", [1, 2]))  # an answer is one for any limit
        s.put("question", "k", "c", "unknown", 10 ** 7, "words")
        self.assertEqual(s.get("question", "k", "c", 10 ** 6, "words"), ("sat", [1, 2]))

    def test_the_whole_key_counts(self):
        s = self.store("key")
        s.put("region", "k", "c", "proved", 1, "words", 1)
        self.assertIsNotNone(s.get("region", "k", "c", 1, "words"))
        self.assertIsNone(s.get("region", "k", "another checker", 1, "words"))
        self.assertIsNone(s.get("question", "k", "c", 1, "words"))
        self.assertIsNone(s.get("region", "k", "c", 1, "the same hash, and other words"))
        with mock.patch.object(proof_cache, "_versions", lambda: ["another solver"]):
            self.assertIsNone(self.store("key").get("region", "k", "c", 1, "words"))
        reader = cc.Store(WORK / "key.sqlite", write=False)
        reader.put("region", "new", "c", "proved", 1, "words", 1)
        self.assertIsNone(reader.get("region", "new", "c", 1, "words"))
        self.assertIsNotNone(reader.get("region", "k", "c", 1, "words"))

    def test_what_nobody_vouches_for(self):
        s = self.store("unsigned")
        s.put("region", "k", cc.SEED, "proved", 1, "words", 1)
        self.assertIsNone(s.get("region", "k", "c", 1, "words"))
        self.assertIsNone(s.get("region", "k", cc.SEED, 1, "words"))
        self.assertEqual(s.get("region", "k", "c", 1, "words", seeds=True), ("proved", 1))
        s.put("region", "nothing", cc.SEED, "refuted", 1, "words", 1)
        self.assertIsNone(s.get("region", "nothing", "c", 1, "words", seeds=True))  # that nothing is found is never taken from somebody else
        s.put("region", "k", "an older checker", "refuted", 1, "words", 0)
        self.assertEqual(s.get("region", "k", "c", 1, "words", seeds=True), ("proved", 1))
        s.put("region", "k", "c", "refuted", 1, "words", 2)
        self.assertEqual(s.get("region", "k", "c", 1, "words", seeds=True), ("refuted", 2))  # what was found here comes first
        with sqlite3.connect(s.path) as db:
            db.execute("UPDATE answers SET answer = '3' WHERE code = 'c'")
        self.assertEqual(s.get("region", "k", "c", 1, "words", seeds=True), ("proved", 1))  # changed by somebody without the key: as if it were not there
        self.assertIsNone(s.get("region", "k", "c", 1, "words"))

    def test_a_damaged_seed(self):
        s = self.store("damaged")
        for change in ("words = x'00'", "words = NULL", "answer = '{'", "answer = NULL", "words = 7"):
            s.put("region", "k", cc.SEED, "proved", 1, "words", 1)
            self.assertIsNotNone(s.get("region", "k", "c", 1, "words", seeds=True))
            s._do(f"UPDATE answers SET {change}")
            self.assertIsNone(s.get("region", "k", "c", 1, "words", seeds=True), change)

    def test_several_processes(self):
        path, n = WORK / "many.sqlite", 60
        ctx = multiprocessing.get_context("fork")
        store = cc.Store(path)  # open before the fork
        some = [ctx.Process(target=writer, args=(path, me, n)) for me in range(3)]
        for p in some:
            p.start()
        for p in some:
            p.join(120)
        self.assertEqual([p.exitcode for p in some], [0, 0, 0])
        for i in range(n):
            self.assertEqual(store.get("region", f"shared {i}", "c", 99, f"words {i}"), ("proved", [i]))
            for me in range(3):
                self.assertEqual(store.get("region", f"own {me} {i}", "c", 1, f"words {me} {i}"), ("proved", [me, i]))
        self.assertEqual(store._do("PRAGMA integrity_check"), [("ok",)])
        self.assertEqual(store._do("PRAGMA journal_mode"), [("wal",)])


# -- proofs of another crate ----------------------------------------------------------------------------------------------

def brief(row):
    """What counts about a result, apart from times and names."""
    return row["sound"], census.verdict(row), sorted((p["by"], p["says"]) for p in row["proofs"]), row["over"]


def everything(some):
    """[(function, "function" or "loop" and which one, contract, regions below it)], the first two as one name."""
    return [(f"{k} {i} {c['kind']}", c, near) for k, v in some.items() for i, (c, near) in enumerate(v)]


def loop(some, k):
    """(name, contract, regions below it) for the innermost loop of a function."""
    return [x for x in everything({k: some[k]}) if x[1]["kind"] == "loop"][-1]


class Reused(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.was, census.BUDGET = census.BUDGET, 20
        cls.store, cls.rows = cc.Store(WORK / "regions.sqlite"), {}
        for k, c, near in everything(Shared.one):
            cls.rows[k], how = cc.discover(c, near, cls.store)
            assert how == "miss", (k, how)

    @classmethod
    def tearDownClass(cls):
        census.BUDGET = cls.was

    def test_the_other_crate(self):
        found = 0
        for k, c, near in everything(Shared.two):
            start = time.process_time()
            row, how = cc.discover(c, near, self.store, new=False)
            quick, start = time.process_time() - start, time.process_time()
            plain = census.discover_region(c, near)
            self.assertEqual(how, "hit", k)
            self.assertEqual(brief(row), brief(plain), k)
            self.assertEqual(row["function"], c["metadata"]["demangled"])
            settled = census.family(c, near).settled()
            for p in row["proofs"]:  # once more, from the words of the row alone: the numbers in it are those of this crate
                claim = hacks.from_words(json.loads(json.dumps({"claim": p["says"], **p["claim"]})))
                got = hacks.gate(settled, hacks.Candidate("test", claim))
                self.assertTrue(got.proved, (k, p["says"], got.reason))
                found += 1
            print(f"  {k}: {len(row['proofs'])} proofs, {quick:.2f} s instead of {time.process_time() - start:.2f}", file=sys.stderr)
        self.assertGreater(found, 12)

    def test_through_the_proof_cache(self):
        """The way `census.py runtime` goes, with nothing but an environment variable."""
        self.addCleanup(cc.remember_questions, None)
        k, c, near = loop(Shared.two, "crc")
        with mock.patch.dict(os.environ, {proof_cache.CANONICAL: str(self.store.path)}):
            store = cc.opened(str(self.store.path))
            before = store.hits
            row = census.prove_one(("k", json.dumps(c), json.dumps(near)))[1]
            self.assertEqual((brief(row), store.hits - store.saved), (brief(self.rows[k]), before + 1))
            self.assertIs(cc._kept, store)  # and the solvers are behind it too
        cc.remember_questions(None)
        with mock.patch.object(cc, "discover", side_effect=AssertionError):
            self.assertEqual(brief(census.prove_one(("k", json.dumps(c), json.dumps(near)))[1]), brief(self.rows[k]))

    def test_shuffled_regions(self):
        rng = random.Random(9)
        for k in ("adler", "crc", "map"):
            k, c, near = loop(Shared.one, k)
            d = shuffled(c, rng)
            row, how = cc.discover(d, near, self.store, new=False)
            self.assertEqual((how, brief(row)), ("hit", brief(self.rows[k])), k)

    def test_a_near_region_is_a_miss(self):
        k, c, near = loop(Shared.one, "crc")
        d = copy.deepcopy(c)
        g = d["globals"][0]
        g["bytes"] = g["bytes"][:-1] + f"{int(g['bytes'][-1], 16) ^ 1:x}"
        row, how = cc.discover(d, near, self.store, new=False)
        self.assertEqual(how, "miss")
        self.assertNotEqual(brief(row)[1], brief(self.rows[k])[1])

    def damaged(self, change):
        """A store in which every claim was changed, by somebody who does not have the key."""
        book = self.store.book()
        for r in book["regions"]:
            r["answer"] = json.loads(json.dumps(r["answer"]))
            change(r["answer"])
        path = Path(tempfile.mkdtemp(dir=WORK)) / "seed.sqlite"
        s = cc.Store(path)
        self.assertEqual(s.seed(json.loads(json.dumps(book))), len(book["regions"]))
        return s

    def test_a_book_of_seeds(self):
        s, hits = self.damaged(lambda a: None), 0
        for k, c, near in everything(Shared.two):
            row, how = cc.discover(c, near, s, new=False)
            explained = census.verdict(self.rows[k])[0] in census.EXPLAINED
            self.assertEqual((how, brief(row)), ("hit" if explained else "miss", brief(self.rows[k])), k)
            hits += explained
        self.assertGreaterEqual(hits, 4)

    def test_wrong_entries_never_make_a_proof(self):
        def another_law(a):
            for p in a["proofs"]:
                for law in p["claim"].get("states", ()):
                    if isinstance(law, dict):
                        law["law"] = "lag" if law["law"] != "lag" else "reduce"
        ways = {"laws": another_law, "states": lambda a: [p["claim"].update(states=p["claim"]["states"][1:]) for p in a["proofs"] if p["claim"].get("states")],
                "numbers that do not exist": lambda a: [law.update(states=[99]) for p in a["proofs"] for law in p["claim"].get("states", ()) if isinstance(law, dict)],
                "a proof of nothing": lambda a: a.update(proofs=[{"by": "me", "claim": {"claim": "DeadGuard", "what": "exit", "index": 0, "value": 0}, "note": {}}]),
                "not sound": lambda a: a.update(sound=False), "half of it": lambda a: a.pop("over"), "something else": lambda a: a.update(proofs=[3])}
        for what, change in ways.items():
            s, turned_down = self.damaged(change), 0
            for k in ("adler", "crc", "xor", "map"):
                k, c, near = loop(Shared.two, k)
                row, how = cc.discover(c, near, s, new=False)
                self.assertEqual(brief(row), brief(self.rows[k]), (what, k))  # as if there had been no store
                turned_down += how == "refused"
            self.assertGreaterEqual(turned_down, 3, what)

    def test_every_number_in_a_claim_is_rewritten(self):
        """One claim for each way in which laws are written. In what comes out, every value of the region has its new number, and all else is as it was."""
        k, c, near = loop(Shared.one, "nested")
        canon = cc.canonical(c, near).root
        n = [["node", i] for i in (0, len(canon.nodes) - 1, 1)]
        when = ["not", 1, n[1]]
        laws_ = [{"law": "affine", "states": [0], "cases": [[n[0], 10], [when, None], [None, 1]]}, {"law": "affine", "states": [0, 1], "matrix": [[1, 0], [1, 1]]},
                 {"law": "bit_buffer", "states": [1], "count": 0, "order": "lsb", "steps": [{"take": n[1]}, {"put": ["zext", 64, n[2]], "bits": 8}]}, {"law": "carry", "states": [0], "store": 0, "total": ["add", 128, n[0], n[1]], "minus": 1},
                 {"law": "rounds", "states": [0, 1], "steps": [["add", 0, n[1]], ["rotl", 1, 7]], "out": [1, 0]}, {"law": "mix", "states": [0], "words": [n[0], n[2]], "steps": [["xor", 0, 1]], "out": [2]}]
        one = {"when": [when, n[0]], "laws": laws_, "forms": [["state 1", ["next", 0]], ["exit 0", n[2]]]}
        some = [{"claim": "Law", "states": laws_, "forms": [["state 0", n[1]]], "bounds": [[1, 255]]}, {"claim": "PiecewiseLaw", "cases": [one], "ordered": True, "bounds": [], "names": [n[0], when]},
                {"claim": "MixerLaw", "states": [], "forms": [], "bounds": [], "cases": [one], "reads": {"from": 0, "stride": ["const", 64, 4], "at": [[0, 4]]}},
                {"claim": "VarlenLaw", "cases": [one], "names": [when], "forms": [["v0", n[1]]], "readings": [[n[2][1], n[0]]], "bounds": [], "codes": [{"loads": [0], "starts": [128], "cursor": 1}], "parts": []},
                {"claim": "FloatIdentity", "node": n[1][1], "formula": ["fadd", 32, n[0], n[2]]}, {"claim": "Cover", "root": n[0][1], "leaves": [n[1][1], None], "op": "x", "params": {"lo": 1, "hi": 0, "mask": 1}}]
        there, back = cc.Words(canon), cc.Words(canon, here=False)

        def nodes(x):
            if isinstance(x, dict):
                return [n for v in x.values() for n in nodes(v)]
            return ([x[1]] if len(x) == 2 and x[0] == "node" else [n for y in x for n in nodes(y)]) if isinstance(x, list) else []
        for x in some:
            y = there.claim(x)
            self.assertEqual(nodes(y), [canon.nodes[i] for i in nodes(x)], x["claim"])
            self.assertEqual(back.claim(y), x)
        self.assertNotEqual([canon.nodes[i] for i in nodes(some[0])], nodes(some[0]))
        got = there.claim(some[0])["states"]
        self.assertEqual([p["states"] for p in got], [[canon.phis[i] for i in p["states"]] for p in laws_])
        self.assertEqual((got[1]["matrix"], got[3]["store"], got[4]["out"]), ([[1, 0], [1, 1]], 0, [1, 0]))  # these are not numbers of values

    def test_the_store_never_stands_in_the_way(self):
        """A claim that cannot be written down, or a file that cannot be read or written: the search goes on as if there were no store."""
        k, c, near = loop(Shared.two, "crc")
        with mock.patch.object(cc.Words, "claim", side_effect=AttributeError):
            for store in (self.store, cc.Store(WORK / "nothing.sqlite")):
                row, how = cc.discover(c, near, store)
                self.assertEqual((brief(row), how), (brief(self.rows[k]), "refused" if store is self.store else "miss"))
        self.assertEqual(cc.Store(WORK / "nothing.sqlite")._do("SELECT count(*) FROM answers"), [(0,)])
        broken = cc.Store(WORK / "broken.sqlite")
        self.addCleanup(cc.remember_questions, None)
        cc.remember_questions(broken)
        with mock.patch.object(broken, "_do", side_effect=sqlite3.DatabaseError("damaged")):
            row, how = cc.discover(c, near, broken)
        self.assertEqual((brief(row), how), (brief(self.rows[k]), "miss"))
        self.assertGreater(broken.failed, 1)
        with mock.patch.object(cc, "canonical", side_effect=KeyError("x")):
            self.assertEqual(brief(cc.discover(c, near, self.store)[0]), brief(self.rows[k]))

    def test_negative_answers(self):
        c, near = Shared.one["find"][0]
        calls, s = [], cc.Store(WORK / "negative.sqlite")

        def search(contract, children):
            calls.append(len(hacks.everything()))
            return {"kind": "loop", "float": False, "sound": True, "proofs": [], "errors": [], "over": ["slow"] if len(calls) < 9 else []}
        self.assertEqual(cc.discover(c, near, s, search)[1], "miss")
        row, how = cc.discover(c, near, s, search)
        self.assertEqual((how, row["over"], calls[-1]), ("hit", ["slow"], 0))  # nobody looked, and it still says that the clock ran out
        with mock.patch.object(census, "BUDGET", 40):
            self.assertEqual(cc.discover(c, near, s, search)[1], "miss")
            self.assertGreater(calls[-1], 5)
            self.assertEqual(cc.discover(c, near, s, search)[1], "hit")
        self.assertEqual(cc.discover(c, near, s, search)[1], "hit")
        self.assertEqual(hacks.everything()[0], hacks.HACKS[0])  # the plug-ins are back


if __name__ == "__main__":
    unittest.main(verbosity=2 if "-v" in sys.argv else 1)

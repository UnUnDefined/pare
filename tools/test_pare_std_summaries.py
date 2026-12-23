#!/usr/bin/env python3
"""Tests of tools/pare_contract/std_summaries.py, and the measurement of what it is worth.

    python3 -B tools/test_pare_std_summaries.py [-v] [name filter]     the tests, at most 3 processes
    python3 -B tools/test_pare_std_summaries.py --measure              before and after on all workloads of tools/pare_bench

The tests call the real functions of the installed toolchain. Work files go to target/.
"""
import collections
import copy
import ctypes
import json
import os
import random
import re
import shutil
import statistics
import subprocess
import sys
import time
import unittest
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "tools/pare_bench")]

from pare_contract import census, hacks, region, schema, std_summaries as std, verify  # noqa: E402
from pare_contract.std_summaries import ALLOCATES, BUILTIN, COMPLETE, NORETURN, STD_SUMMARIES, Refused, Ref  # noqa: E402

WORKERS = int(os.environ.get("PARE_WORKERS", 3))  # the machine is shared: 3 in all
BY_PATH = {s.path: s for s in STD_SUMMARIES.values()}
UTF8 = BY_PATH["core::str::converts::from_utf8"]
UNDEFINED = {  # these leave something undefined: the number that comes with None, the length of an error that is only a cut off end
    "core::str::converts::from_utf8", "core::slice::memchr::memchr_aligned", "core::slice::memchr::memrchr_aligned",
    "<std::time::SystemTime>::checked_add", "<std::time::SystemTime>::checked_sub", "<std::time::Instant>::checked_add", "<std::time::Instant>::checked_sub"}

HARMLESS = {  # stores that can be left out and no call notices
    ("core::unicode::unicode_data::conversions::to_lower", "fn effect 8, store of 4 bytes"): "the third character, over a 0 that is there already. No lower case mapping has three",
    ("<std::path::Components as Iterator>::next", "fn effect 17, store of 8 bytes"): "NOT TESTED: behind a way out of a loop that no path tried here takes",
    ("<std::path::Components as Iterator>::next", "fn effect 18, store of 8 bytes"): "NOT TESTED: the same"}

CRATE = """
use std::{path::Path, slice::from_raw_parts as raw, str::from_utf8};
#[unsafe(no_mangle)] pub unsafe extern "C" fn t_valid(p: *const u8, n: usize) -> usize { match from_utf8(unsafe { raw(p, n) }) {
    Ok(s) => s.len() + 1000, Err(e) => e.valid_up_to() + 2000 * e.error_len().unwrap_or(0) } }
#[unsafe(no_mangle)] pub unsafe extern "C" fn t_find(p: *const u8, n: usize, c: u8) -> bool { unsafe { raw(p, n) }.contains(&c) }
#[unsafe(no_mangle)] pub unsafe extern "C" fn t_absolute(p: *const u8, n: usize) -> bool { from_utf8(unsafe { raw(p, n) }).is_ok_and(|s| Path::new(s).is_absolute()) }
#[unsafe(no_mangle)] pub extern "C" fn t_alphabetic(c: u32) -> bool { char::from_u32(c).is_some_and(char::is_alphabetic) }
#[unsafe(no_mangle)] pub unsafe extern "C" fn t_owned(p: *const u8, n: usize) -> usize { match from_utf8(unsafe { raw(p, n) }) { Ok(s) => Box::leak(s.to_string().into_boxed_str()).len(), Err(_) => 0 } }
"""


def run_alone(fn, jobs):
    """fn(job) for all jobs, in processes that may crash."""
    return list(census.in_processes(fn, jobs, WORKERS))


def alone(fn, *args):
    return run_alone(lambda job: fn(*job), [args])[0]


def crate():
    """A small crate, built like the real ones: (directory with its bitcode, {function: contract}). Kept for this toolchain and extractor."""
    d = std.library().dir / "test-crate"
    if not (d / "libsmall.so").exists() or (d / "small.rs").read_text() != CRATE:
        shutil.rmtree(d, ignore_errors=True)
        (d / "out").mkdir(parents=True)
        (d / "small.rs").write_text(CRATE)
        env = {**{k: v for k, v in os.environ.items() if not k.startswith("PARE_")}, "PARE_CONTRACT_OUT": str(d / "out"), **{f"PARE_CONTRACT_{k}": v for k, v in std.MODES.items()}}
        subprocess.run(["rustc", "--edition=2024", "-Copt-level=3", "-Ccodegen-units=1", "--crate-type=cdylib", "-Csave-temps", f"-Zllvm-plugins={census.plugin()}", "small.rs", "-o", "libsmall.so"], cwd=d, env=env, check=True, capture_output=True)
    return d, {r.function: r for r in region.load(d / "out") if r.id.endswith("#fn")}


# -- mutants -------------------------------------------------------------------------------------------------------------------

SWAPS = {"add": "sub", "sub": "add", "and": "or", "or": "and", "xor": "or", "shl": "lshr", "lshr": "ashr", "ult": "ule", "ule": "ult", "ugt": "uge", "uge": "ugt", "slt": "sle", "sle": "slt", "sgt": "sge", "sge": "sgt", "eq": "ne", "ne": "eq"}


USED = ("guard", "addr", "value", "dst", "src", "len", "lhs", "rhs", "ptr", "byte", "args")  # fields of an effect that decide what it does


def live_nodes(symbol):
    """(region id, node) of everything that a result, a store or a way out depends on and that takes different values in the test runs. The rest of a contract is there for
    the solvers: bounds, facts LLVM knew, what a value would be on a way that is not taken. A mistake there cannot change what the contract computes."""
    seen, value, s, probe = collections.defaultdict(lambda: collections.defaultdict(set)), verify.Region.value, STD_SUMMARIES[symbol], std._probe()

    def watch(self, i, memo, frame=None):
        v = value(self, i, memo, frame)
        mine = seen[self.c["metadata"]["region_id"]]
        for known in (memo, self.base):
            for k, x in known.items():
                if len(mine[k]) < 2 and x.op == "const":
                    mine[k].add(x.val)
        return v

    verify.Region.value = watch
    calls = s.cases()
    for c in calls[::max(1, len(calls) // 40)]:
        std.compare(s, c, s.region, probe)
    verify.Region.value = value
    needed = {}
    for r in (s.region, *s.region.below()):
        c, body = r.contract, r.contract["body"]
        stack = [n for e in c["effects"] for f in USED if f in e for n in (e[f] if isinstance(e[f], list) else [e[f]])] + [n for x in c["exits"] for n in (x["cond"], *x.get("values", ()))]
        stack += [n for p in body.get("phis", ()) for n in (p["init"], p["next"])] + ([body["backedge"]] if r.is_loop else []) + [there for e in s.region.contract["effects"] if e.get("child") == r.id for _, there in e["outs"]]
        needed[r.id] = set()
        while stack:
            n = stack.pop()
            if n is not None and n not in needed[r.id]:
                needed[r.id].add(n)
                stack += body["nodes"][n].get("a", ())
    return sorted((k, i) for k, mine in seen.items() for i, x in mine.items() if len(x) > 1 and i in needed[k])


def wrong_outputs(symbol):
    """Every value the summary returns made larger by one, and every store and copy left out."""
    r = STD_SUMMARIES[symbol].region
    family = {x.id: x.contract for x in (r, *r.below())}
    for k, c in family.items():
        for i in range(len(c["exits"][c["returns"][0]]["values"]) if k == r.id else 0):
            m = copy.deepcopy(c)
            nodes, values = m["body"]["nodes"], m["exits"][m["returns"][0]]["values"]
            w = nodes[values[i]]["w"]
            nodes += [{"op": "const", "w": w, "v": "1"}, {"op": "add", "w": w, "a": [values[i], len(nodes)]}]
            values[i] = len(nodes) - 1
            yield f"returned value {i}", {**family, k: m}, r.id, k
        for i, e in enumerate(c["effects"]):
            if e["kind"] == "store" or e["kind"] in schema.BULK:
                m = copy.deepcopy(c)
                m["body"]["nodes"].append({"op": "const", "w": 1, "v": "0"})
                m["effects"][i]["guard"] = len(m["body"]["nodes"]) - 1
                yield f"{k.rsplit('#', 1)[1]} effect {i}, {e['kind']} of {e.get('bytes', 'some')} bytes", {**family, k: m}, r.id, k


def mutants(symbol, count):
    """Contracts of the summary's family with one node changed: a constant, an operation, or the operands of a selection."""
    r = STD_SUMMARIES[symbol].region
    family = {x.id: x.contract for x in (r, *r.below())}
    node = lambda k, i: family[k]["body"]["nodes"][i]  # noqa: E731
    live = [(k, i) for k, i in live_nodes(symbol) if len(node(k, i).get("a", ())) > 1]
    spots = {(k, i, i) for k, i in live if node(k, i)["op"] in SWAPS and len(node(k, i)["a"]) == 2 or node(k, i)["op"] == "select"}
    spots |= {(k, i, j) for k, i in live for j in node(k, i)["a"] if node(k, j)["op"] == "const" and node(k, j)["w"] > 1}
    rng = random.Random(f"mutants of {symbol}")
    for k, i, j in rng.sample(sorted(spots), min(count, len(spots))):
        c = copy.deepcopy(family[k])
        nodes = c["body"]["nodes"]
        n = nodes[i]
        if i != j:  # another constant, for this operation only. It has to come first in the table
            other = {**nodes[j], "v": str(int(nodes[j]["v"]) + 1 & (1 << nodes[j]["w"]) - 1)}
            found = next((x for x in range(i) if nodes[x] == other), None)
            if found is None:
                nodes[j] = other
            else:
                n["a"] = [found if x == j else x for x in n["a"]]
        elif n["op"] == "select":
            n["a"] = [n["a"][0], n["a"][2], n["a"][1]]
        else:
            n["op"] = SWAPS[n["op"]]
        n.pop("f", None)
        yield f"{k.rsplit('#', 1)[1]} node {i} {node(k, i)}" + (f" with {node(k, j)['v']} + 1" if i != j else ""), {**family, k: c}, r.id, k


def judge_mutants(job):
    symbol, count = job
    return [judge_mutant(symbol, *m) for m in list(mutants(symbol, count) if count else wrong_outputs(symbol))]


def judge_mutant(symbol, what, family, top, changed):
    """(symbol, what was changed, who noticed)."""
    verify.TIMEOUT_MS = 1000
    s, probe, original = STD_SUMMARIES[symbol], std._probe(), STD_SUMMARIES[symbol].region
    try:
        r = census.family(family[top], {k: c for k, c in family.items() if k != top})
        calls = s.cases()
        random.Random(1).shuffle(calls)
        for c in calls:
            why, left_open = std.compare(s, c, r, probe)
            if why or left_open and left_open > std.compare(s, c, original, probe)[1]:  # or it says less than before
                return symbol, what, "real function"
        check, _ = census.limited(r.check, 4)
        if check is not None and not check.ok:
            return symbol, what, "solvers"
        old = original.contract if changed == top else original.regions[changed].contract
        same, _ = census.limited(lambda: verify.equivalent(old, family[changed]).equivalent, 4)
        return symbol, what, "the same function" if same else "NOBODY"
    except (schema.SchemaError, IndexError, ValueError) as e:
        return symbol, what, f"schema: {type(e).__name__}"
    except (AttributeError, KeyError, verify.Unsupported):
        return symbol, what, "NOBODY"


# -- independent definitions -----------------------------------------------------------------------------------------------------

def utf8_by_the_book(s):
    """(length of the valid beginning, length of what is wrong or None if the text just ends). Unicode 16, table 3-7."""
    i = 0
    while i < len(s):
        a = s[i]
        if a < 0x80:
            i += 1
            continue
        want, low, high = (1, 0x80, 0xBF) if 0xC2 <= a <= 0xDF else (2, 0xA0 if a == 0xE0 else 0x80, 0x9F if a == 0xED else 0xBF) if 0xE0 <= a <= 0xEF else (
            3, 0x90 if a == 0xF0 else 0x80, 0x8F if a == 0xF4 else 0xBF) if 0xF0 <= a <= 0xF4 else (0, 0, 0)
        if not want:
            return i, 1
        for k in range(want):
            if i + 1 + k >= len(s):
                return i, None
            if not low <= s[i + 1 + k] <= high:
                return i, k + 1
            low, high = 0x80, 0xBF
        i += want + 1
    return i, 0


def against_the_book(_):
    """What the contracts compute, compared with definitions that share nothing with Rust or LLVM."""
    verify.ConcreteMemory, at, out, n = std.Undefined, 0x10000, 0x20000, collections.Counter()

    def run(path, args, data=b"", room=0):
        memory = {**{at + i: x for i, x in enumerate(data)}, **{out + i: 0xA5 for i in range(room)}}
        n[path] += 1
        return BY_PATH[path].run(args, memory), memory

    for s in std._utf8():
        _, m = run("core::str::converts::from_utf8", [out, at, len(s)], s, 24)
        first, wrong = utf8_by_the_book(s)
        number = lambda k, size=8: int.from_bytes(bytes(m[out + k + i] for i in range(size)), "little")  # noqa: E731
        if wrong == 0:
            assert (number(0), number(8), number(16)) == (0, at, len(s)), s
        else:
            assert (number(0), number(8), number(16, 1)) == (1, first, int(wrong is not None)) and wrong in (None, m[out + 17]), (s, first, wrong)
        r, _ = run("core::str::count::char_count_general_case", [at, len(s)], s)
        assert r == [sum(x & 0xC0 != 0x80 for x in s)], s
    for c, s in std._find():
        for path, found in (("core::slice::memchr::memchr_aligned", s.find(c)), ("core::slice::memchr::memrchr_aligned", s.rfind(c))):
            if path.endswith("::memrchr_aligned") or len(s) >= 16:
                r, _ = run(path, [c, at, len(s)], s)
                assert r[0] == (found >= 0) and (found < 0 or r[1] == found), (path, c, s, r)
    for ty, w, most in (("u8", 8, 3), ("u16", 16, 5), ("u32", 32, 10), ("u64", 64, 20), ("u128", 128, 39)):
        for v in std._edges(w, 40):
            (p, size), m = run(f"<{ty}>::_fmt", [v, at, most], bytes(most))
            assert bytes(m[p + i] for i in range(size)) == str(v).encode() and p + size == at + most, (ty, v)
    return dict(n)


def small_crate_for_real(job):
    """The contract of a caller, with the summaries in it, against the compiled caller."""
    name, contract, near, calls, memory, so = job
    probe, r = std._probe(), census.family(contract, near)
    probe.at[name] = ctypes.cast(getattr(ctypes.CDLL(so), name), ctypes.c_void_p).value
    s = std.Summary(name, name, COMPLETE, "", memory)
    return name, [why for why, _ in (std.compare(s, std.Call(*c), r, probe) for c in calls) if why][:2], len(calls)


class Std(unittest.TestCase):
    def test_registry(self):
        """Only functions of the standard library and libc, under the names they claim to have."""
        names = [s.symbol for s in STD_SUMMARIES.values() if s.kind != BUILTIN]
        plain = subprocess.run(["c++filt", "-s", "rust"], input="\n".join(names), capture_output=True, text=True, check=True).stdout.splitlines()
        for symbol, name in zip(names, plain, strict=True):
            s, name = STD_SUMMARIES[symbol], re.sub(r"\[[0-9a-f]+\]", "", name)
            self.assertRegex(symbol, r"CshsQAVp5ESaY_4core|CsaShv9IV0ntU_5alloc|Cs7Kr3QAYZTSC_3std|CsiwXPDrQxTLA_7___rustc")
            self.assertEqual(re.sub(r"[^a-z_]", "", name.lower())[-8:], re.sub(r"[^a-z_]", "", s.path.lower())[-8:], name)
        for s in STD_SUMMARIES.values():
            types = std._pieces(re.fullmatch(r".*? \((.*)\)", s.sig, re.S)[1]) if not s.sig.startswith("{") else std._pieces(re.fullmatch(r"\{.*?\} \((.*)\)", s.sig)[1])
            for i, m in s.memory.items():
                self.assertTrue(types[i].startswith("ptr"), s.path)
                self.assertRegex(m, r"^(r|w|rw)(#\d+|\d+)(>(r|w|rw))?$")
                sret = re.search(r"sret\(\[(\d+) x i8\]\)", types[i])
                self.assertTrue(not sret or re.match(rf"r?w{sret[1]}(>|$)", m), s.path)
            self.assertTrue(s.cases or s.kind == ALLOCATES, s.path)
        self.assertEqual(collections.Counter(s.kind for s in STD_SUMMARIES.values())[ALLOCATES], 5)

    def test_every_summary_against_rustc(self):
        """No entry is left out, and nothing is taken from an earlier run."""
        for f in std.library().dir.glob("verified-*.json"):
            f.unlink()
        reports = std.verify_all_summaries_against_rustc(WORKERS)
        self.assertEqual(set(reports), set(STD_SUMMARIES))
        self.assertEqual([r for r in reports.values() if not r["ok"]], [])
        for s, r in reports.items():
            self.assertGreaterEqual(r["calls"], {COMPLETE: 150, BUILTIN: 150, ALLOCATES: 30, NORETURN: 1}[r["kind"]], r["path"])
            self.assertEqual(r["open"] > 0, r["path"] in UNDEFINED, r["path"])
        print(f"\n  {len(reports)} summaries, {sum(r['calls'] for r in reports.values())} calls of real functions, all agree; {sum(r['open'] for r in reports.values())} values or bytes are undefined by contract")

    def test_against_definitions(self):
        n = alone(against_the_book, 0)
        self.assertGreater(min(n.values()), 40)
        self.assertGreater(sum(n.values()), 4000)

    def test_wrong_outputs(self):
        """Every returned value and every store of every summary matters to at least one of the calls."""
        found = [x for some in run_alone(judge_mutants, [(s.symbol, 0) for s in STD_SUMMARIES.values() if s.kind == COMPLETE]) for x in some]
        print(f"\n  {len(found)} wrong outputs: {dict(collections.Counter(x[2] for x in found))}")
        self.assertGreater(len(found), 190)
        self.assertEqual({(STD_SUMMARIES[s].path, what): who for s, what, who in found if who != "real function"}, dict.fromkeys(HARMLESS, "NOBODY"))

    def test_mutants(self):
        """One mistake somewhere inside. Either somebody notices, or the solvers prove that it makes no difference, or it is listed here."""
        found = [x for some in run_alone(judge_mutants, [(s.symbol, 3) for s in STD_SUMMARIES.values() if s.kind == COMPLETE]) for x in some]
        who = collections.Counter(x[2].split(":")[0] for x in found)
        print(f"\n  {len(found)} mutants: {dict(who)}")
        for s, what, w in found:
            if w == "NOBODY":
                print("  not noticed:", STD_SUMMARIES[s].path, what)
        self.assertGreater(len(found), 95)
        self.assertLess(who["NOBODY"], len(found) * 0.15)

    def test_wrong_abi(self):
        """Any difference in the types, or in how something is passed, and there is no match."""
        for s in STD_SUMMARIES.values():
            self.assertIs(std.match_std_symbol(s.symbol, s.sig), s)
            wrong = {s.sig.replace("i64", "i32", 1), s.sig.replace("i32", "i64", 1), s.sig.replace("ptr", "i64", 1), s.sig.replace("i8", "i16", 1), s.sig.replace("zeroext ", ""), s.sig.replace(")", ", i64)") if s.sig.endswith("()") is False else s.sig[:-1] + "i64)",
                     re.sub(r" sret\(.*?\)", "", s.sig), re.sub(r"sret\(\[(\d+)", r"sret([1\1", s.sig), s.sig.replace("(ptr, ", "(", 1), "fastcc " + s.sig, "signext " + s.sig, s.sig[:-1] + ", ...)", ""} - {s.sig}
            for sig in wrong:
                self.assertIsNone(std.match_std_symbol(s.symbol, sig), (s.path, sig))
                self.assertIn(s.path, std.why_not(s.symbol, sig))

    def test_unknown_symbols(self):
        for name in ("_RNvNtNtCshsQAVp5ESaY_4core3str8converts9from_utf9", "_RNvNtNtCsAAAAAAAAAAA_4core3str8converts9from_utf8", UTF8.symbol + "_", UTF8.symbol[:-1], "from_utf8", "", "strlen", "malloc",
                     "_RNvNtNtCskJ0m2vXnQd4_9humantime8duration14parse_duration", "_ZN4core3str8converts9from_utf817h0123456789abcdefE"):
            self.assertIsNone(std.match_std_symbol(name, UTF8.sig), name)
        self.assertEqual(std.signature('declare noundef range(i64 0, 9) { i64, i64 } @f(i8 noundef zeroext, ptr noalias noundef nonnull readonly captures(address, read_provenance), i64 noundef range(i64 0, 9)) unnamed_addr #15'),
                         ("f", "{ i64, i64 } (i8 zeroext, ptr, i64)"))
        self.assertEqual(std.signature("declare fastcc void @g(ptr dead_on_unwind noalias writable sret([24 x i8]) align 8 captures(none) dereferenceable(24), ...) #1"), ("g", "fastcc void (ptr sret([24 x i8]), ...)"))
        self.assertRaises(Refused, std.signature, "@x = global i32 0")

    def test_preconditions(self):
        """A call the real function must not get is refused, not answered."""
        data = {0x1000 + i: 65 for i in range(256)}
        ok = [0x1000, 0x1040, 32]
        self.assertIsNone(UTF8.refuses(ok))
        for bad, why in (([0x1000, 0x1008, 32], "overlap"), ([0x1040, 0x1040, 32], "overlap"), ([0x1000, 0x1017, 1], "overlap"), ([0x1001, 0x1040, 32], "aligned"), ([0, 0x1040, 32], "null"), ([0x1000, 0, 0], "null"),
                         ([0x1000, 0x1040, 1 << 63], "range"), ([0x1000, 0x1040], "arguments"), ([1 << 64, 0x1040, 32], "range")):
            self.assertIn(why, UTF8.refuses(bad))
            with self.assertRaises(Refused):
                UTF8.run(bad, dict(data))
        self.assertIsNone(UTF8.refuses([0x1000, 0x1018, 32]))  # next to each other
        new = BY_PATH["<core::str::pattern::StrSearcher>::new"]
        self.assertIsNone(new.refuses([0x1000, 0x1080, 9, 0x1082, 3]))  # two texts that are only read may overlap
        self.assertIn("overlap", new.refuses([0x1000, 0x1080, 9, 0x1060, 3]))
        for path, args in (("core::slice::memchr::memchr_aligned", [65, 0x1000, 15]), ("<u64>::_fmt", [7, 0x1000, 19]), ("core::unicode::unicode_data::n::lookup_slow", [0xD800]), ("core::unicode::unicode_data::n::lookup_slow", [0x110000]),
                           ("alloc::sync::arcinner_layout_for_value_layout", [3, 8]), ("<core::io::error::repr::Repr>::new_custom", [0x1001]), ("<std::time::SystemTime>::checked_add", [0x1000, 1, 10**9])):
            with self.assertRaises(Refused, msg=path):
                BY_PATH[path].run(args, dict(data))
        with self.assertRaises(KeyError):  # one byte less than it says
            UTF8.run(ok, {k: v for k, v in data.items() if k != 0x1040 + 31})

    def test_callers(self):
        """A small crate: contracts that ended at the call are extended, agree with the compiled crate, and go into discovery like any other."""
        d, before = crate()
        after = {r.function: r for r in std.summarize_external_calls(before.values(), d, WORKERS)}
        self.assertEqual({n: (before[n].complete, r.complete, r.guarded) for n, r in after.items()},
                         {"t_valid": (False, True, False), "t_find": (False, True, False), "t_absolute": (False, True, False), "t_alphabetic": (False, True, False), "t_owned": (False, False, True)})
        texts, r = [s for i, s in enumerate(std._utf8()) if i % 4 == 0], random.Random(1)
        byte = [((Ref(0), len(s)), ((s, i % 5),)) for i, s in enumerate(texts)]
        calls = {"t_valid": byte, "t_absolute": byte + [((Ref(0), len(s)), ((s, 1),)) for s in std._paths()], "t_find": [((Ref(0), len(s), c), ((s, i % 5),)) for i, (c, s) in enumerate(std._find())],
                 "t_alphabetic": [((c,),) for c in (*std._points(), 0xD800, 0xDFFF, 0x110000, 2**32 - 1, *(r.getrandbits(32) for _ in range(50)))]}
        jobs = [(n, after[n].contract, {k: x.contract for k, x in after[n].regions.items() if k != after[n].id}, c, {} if n == "t_alphabetic" else {0: "r#1"}, str(d / "libsmall.so")) for n, c in calls.items()]
        done = run_alone(small_crate_for_real, jobs)
        self.assertEqual([x for x in done if x[1]], [])
        print(f"\n  {sum(x[2] for x in done)} calls of compiled callers agree with their extended contracts")
        for n, x in after.items():
            m = x.metadata["std_summaries"]
            schema.validate(x.contract)
            self.assertTrue(verify.check_self(x.contract).ok)
            self.assertTrue(x.check().ok)
            self.assertEqual(m["mode"], "complete" if x.complete else "guarded_fast_path")
            self.assertEqual(m["requires"], [] if x.complete else [hacks.FAST_PATH])
            self.assertEqual(m["toolchain"], std.library().toolchain)
            settled, proofs = hacks.discover(x)
            self.assertEqual(settled.id, x.id)
            self.assertTrue(all(p.proved and (hacks.FAST_PATH in p.requires) == x.guarded for p in proofs), n)
        self.assertEqual(after["t_valid"].metadata["std_summaries"]["used"], ["core::str::converts::from_utf8"])

    def test_allocation_is_never_complete(self):
        """Not in the bodies that are added, not in a caller, not under any flag."""
        lib, allocators = std.library(), {s.symbol for s in STD_SUMMARIES.values() if s.kind == ALLOCATES}
        text = std._tool("llvm-dis", lib.bodies, "-o", "-").stdout.decode()
        self.assertFalse([x for x in re.findall(r"^define .*?@([\w.$]+)\(", text, re.M) if x in allocators])
        for s in allocators:
            self.assertRaises(Refused, lib.region, s)
        for s in STD_SUMMARIES.values():
            if s.kind == COMPLETE:
                seen, inlined = std._below(lib.contracts, f"{s.symbol}#fn")
                self.assertFalse(({x.split("#")[0] for x in seen} | inlined) & allocators, s.path)
        d, before = crate()
        x = std.enrich_contract(before["t_owned"], d)
        self.assertTrue(x.guarded and not x.complete and x.fallbacks)
        self.assertTrue(any("rust_alloc" in u["detail"] or "alloc_shim" in u["detail"] for u in x.contract["fallback"]["instead_of"]))
        pretending = copy.deepcopy(x.contract)
        pretending["region_mode"] = "full"
        self.assertRaises(schema.SchemaError, schema.validate, pretending)
        for name in ("pare_boxed", "pare_pushed"):
            self.assertFalse(std.probe_contracts()[f"{name}#fn"].complete)

    def test_without_the_code(self):
        d, before = crate()
        with self.assertRaisesRegex(Refused, "does not contain what comes after the call"):
            std.enrich_contract(before["t_valid"])
        other = copy.deepcopy(before["t_valid"].contract)
        other["metadata"]["module"] = "another"
        with self.assertRaisesRegex(Refused, "no code for module another"):
            std.enrich_contract(other, d)

    def test_only_what_passed(self):
        """A summary that failed its test is not used, nor one that is declared with other types than it has."""
        d, before = crate()
        name, file = next(iter(std._modules(d).items()))
        real, reports = std.verify_all_summaries_against_rustc, std.verify_all_summaries_against_rustc(WORKERS)
        try:
            std.verify_all_summaries_against_rustc = lambda *_: {**reports, UTF8.symbol: {**reports[UTF8.symbol], "ok": False}}
            log = {}
            out = std.summarize_external_calls([before["t_valid"], before["t_find"]], d, 1, log)
        finally:
            std.verify_all_summaries_against_rustc = real
        self.assertIs(out[0], before["t_valid"])
        self.assertTrue(out[1].complete)
        self.assertIn("did not pass", log[name, UTF8.symbol])
        text = std.at_hook(file).decode()
        declared = next(x for x in text.split("\n") if x.startswith("declare ") and f"@{UTF8.symbol}(" in x)
        self.assertEqual(std.signature(declared), (UTF8.symbol, UTF8.sig))
        wrong = text.replace(declared, declared.replace("sret([24 x i8])", "sret([32 x i8])")).encode()
        folder = Path(std.tempfile.mkdtemp(dir=std.library().dir))
        (folder / "wrong.ll").write_bytes(wrong)
        log = {}
        out = std.summarize_external_calls([before["t_valid"], before["t_find"]], {name: folder / "wrong.ll"}, 1, log)
        shutil.rmtree(folder)
        self.assertIs(out[0], before["t_valid"])
        self.assertTrue(out[1].complete)
        self.assertIn("this is void (ptr sret([32 x i8])", log[name, UTF8.symbol])

    def test_never_weaker(self):
        """An extended contract replaces the old one only if it says more."""
        d, before = crate()
        whole, fast, declined = std.enrich_contract(before["t_valid"], d).contract, std.enrich_contract(before["t_owned"], d).contract, {"contract_complete": False}
        shorter = copy.deepcopy(fast)
        shorter["fallback"]["instead_of"].append({"reason": "external_call", "detail": "something else"})
        order = (declined, shorter, fast, whole)
        self.assertEqual([[std.better(a, b) for b in order] for a in order], [[i > j for j in range(4)] for i in range(4)])
        other = copy.deepcopy(fast)
        other["fallback"]["instead_of"] = [{"reason": "external_call", "detail": "something else"}]
        self.assertFalse(std.better(other, fast) or std.better(fast, other))  # each knows something the other does not
        done = std.enrich_contract(before["t_valid"], d)
        self.assertIs(std.enrich_contract(done, d), done)


# -- the measurement ------------------------------------------------------------------------------------------------------------------

BENCH = ROOT / "target/pare-std-bench"
STAGES = ("before", "callers", "bodies")  # as it is, with the callers extended, and with the contracts of the library functions themselves
SHOWN = ("whole", "pieces", "fast", "around", "declined", "none", "known", "cases", "composed", "explained", "pieces+", "fast+")


def state(c):
    return ("declined", "fast", "whole")[std._rank(c)]


def discover(job):
    key, before, near_before, after, near_after = job
    census.BUDGET = 20
    return key, *(census.discover_region(c, near) if c["contract_complete"] else None for c, near in ((before, near_before), (after, near_after)))


def timed(job):
    """Seconds to extract one module as it is, and with the summaries."""
    name, file = job
    start = time.perf_counter()
    text = std.at_hook(file)
    ready = Path(std.tempfile.mkdtemp(dir=std.OUT)) / "hook.ll"
    ready.write_bytes(text)
    out = [time.perf_counter() - start]
    for with_std in (False, True):
        start = time.perf_counter()
        std.extract(ready, name, with_std)
        out.append(time.perf_counter() - start)
    shutil.rmtree(ready.parent)
    return out


def measure():
    """Same workloads, same profile, same provers with the same budget. Only the contracts change."""
    import corpus
    import runtime_bench as rb
    clock, published = time.monotonic(), rb.OUT
    checker = rb.hashlib.sha256()  # as in runtime_bench, without this module: the provers do not use it, and proofs of an earlier run stay valid
    for f in sorted((ROOT / "tools/pare_contract").glob("*.py")):
        if f.name != "std_summaries.py":
            checker.update(f.name.encode() + f.read_bytes())
    rb.checker, rb.FLAGS = checker.hexdigest, rb.FLAGS + " -Csave-temps"
    out = lambda stage: BENCH / stage  # noqa: E731

    def say(*what):
        print(f"[{time.monotonic() - clock:5.0f} s]", *what, flush=True)

    counted_file = BENCH / "counted.json"
    if not counted_file.exists():
        rb.OUT = out("before")
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(lambda s: rb.build(s, 1), corpus.SPLITS))
        say("built")
        todo = [(s, w) for s in corpus.SPLITS for w in rb.workloads(s)]
        with ThreadPoolExecutor(WORKERS) as pool:
            found = dict(zip(todo, pool.map(lambda x: rb.callgrind(*x), todo)))
        wrong = [w for (_, w), (result, _) in found.items() if corpus.WORKLOADS[w]["result"] != result]
        if wrong:
            raise SystemExit(f"other results than the manifest expects: {wrong}")
        counted_file.write_text(json.dumps([[s, w, result, [[where == str(rb.binary(s)), at, n] for (where, at), n in cost.items()]] for (s, w), (result, cost) in found.items()]))
        say("profiled")
    counted = collections.defaultdict(dict)
    for s, w, result, cost in json.loads(counted_file.read_text()):
        counted[s][w] = result, cost
    reports = std.verify_all_summaries_against_rustc(WORKERS)
    say("summaries verified:", sum(r["ok"] for r in reports.values()), "of", len(reports))

    changed, moved, refused = [], collections.Counter(), {}
    for s in corpus.SPLITS:
        old = [r for r in region.load(out("before") / s / "contracts") if not r.metadata.get("on_demand")]
        start = time.monotonic()
        new = std.summarize_external_calls(old, out("before") / s / "target", WORKERS, refused)
        say(s, len(old), "regions,", len(list((out("before") / s / "target").glob("**/*.no-opt.bc"))), "modules extended in", round(time.monotonic() - start, 1), "s")
        mine = [(a, b) for a, b in zip(old, new) if a is not b]
        moved.update((s, state(a.contract), state(b.contract)) for a, b in mine)
        changed += [(s, a, b) for a, b in mine]
        gone = {(a.metadata["module"], a.id) for a, _ in mine}
        for stage in STAGES[1:]:
            d = out(stage) / s
            shutil.rmtree(d, ignore_errors=True)
            (d / "contracts").mkdir(parents=True)
            for x in ("target", "src", "bin"):
                (d / x).symlink_to(out("before") / s / x)
            with open(d / "contracts/a.jsonl", "w", encoding="utf-8") as f:
                for part in sorted((out("before") / s / "contracts").glob("*.jsonl")):
                    for line in part.read_text(encoding="utf-8").splitlines():
                        m = json.loads(line).get("metadata", {})
                        if (m.get("module"), m.get("region_id")) not in gone:
                            f.write(line + "\n")
                for i, (_, b) in enumerate(mine):  # each with the regions it runs, as a module of its own
                    for x in (b, *(b.regions[k] for k in b.regions if k != b.id)):
                        f.write(json.dumps({**x.contract, "metadata": {**x.metadata, "module": f"{b.metadata['module']}+std{i}", "on_demand": x is not b}}) + "\n")
                if stage == "bodies":
                    known = {k for x in STD_SUMMARIES.values() if x.kind == COMPLETE and reports[x.symbol]["ok"] for k in (f"{x.symbol}#fn", *(k for k in std.library().contracts if k.startswith(f"{x.symbol}#")))}
                    for k, c in std.library().contracts.items():
                        f.write(json.dumps({**c, "metadata": {**c["metadata"], "module": "std", "on_demand": k not in known}}) + "\n")
    print("  regions:", {f"{s} {a}->{b}": n for (s, a, b), n in sorted(moved.items())})
    print("  not used:", dict(collections.Counter(refused.values())) or "nothing")
    print("  returned without the claims that could not be proved:", sum(b.metadata["std_summaries"]["claims_dropped"] for *_, b in changed), "of", len(changed))
    print("  by summary:", collections.Counter(x for *_, b in changed for x in b.metadata["std_summaries"]["used"]).most_common())

    with ProcessPoolExecutor(WORKERS) as pool:
        list(pool.map(attributed, [(str(out(stage)), s, counted[s]) for stage in STAGES for s in corpus.SPLITS]))
    say("attributed")
    rb.OUT, results = published, {}
    for stage in STAGES:
        profiles = {s: json.loads((out(stage) / s / "profile.json").read_text()) for s in corpus.SPLITS}
        rows, stats = rb.prove(profiles, WORKERS, 20, 0.1, False, False)
        say(stage, stats["regions"], "regions,", stats["proved_now"], "proved now in", stats["wall"], "s,", stats["cpu"], "CPU s;", stats["over_budget"], "over budget")
        results[stage] = {s: rb.score(profiles[s], rows)[0] for s in corpus.SPLITS}
    print(f"\n{'percent, mean of':22}" + "".join(f"{x:>10}" for x in SHOWN))
    for s in corpus.SPLITS:
        for stage in STAGES:
            print(f"{s + ', ' + stage:22}" + "".join(f"{statistics.mean(r[x] for r in results[stage][s].values()):10.2f}" for x in SHOWN))
    print("\nworkloads that moved by 0.05 points or more: before -> callers -> bodies")
    for s in corpus.SPLITS:
        for w in results["before"][s]:
            rows = {x: [results[stage][s][w][x] for stage in STAGES] for x in SHOWN}
            some = [f"{x} {' -> '.join(f'{v:.1f}' for v in r)}" for x, r in rows.items() if max(r) - min(r) >= 0.05]
            if some:
                print(f"  {w:20}{', '.join(some)}")
    (BENCH / "results.json").write_text(json.dumps(results, indent=1))

    # what the provers say about every region that was extended, executed or not
    jobs = [((s, i), a.contract, {k: x.contract for k, x in a.regions.items() if k in {y.id for y in a.below()}}, b.contract, {k: x.contract for k, x in b.regions.items() if k != b.id}) for i, (s, a, b) in enumerate(changed)]
    found = {key: (x, y) for key, x, y in census.in_processes(discover, jobs, WORKERS)}
    says, verdicts, crates = {"before": collections.Counter(), "after": collections.Counter()}, collections.Counter(), collections.defaultdict(collections.Counter)
    for i, (s, a, b) in enumerate(changed):
        pair = found[s, i]
        for name, row in zip(says, pair):
            says[name].update({p["says"] + (", fast path only" if hacks.FAST_PATH in p["requires"] else "") for p in row["proofs"]} if row else ())
        level = [state(c.contract) + " " + (rb.known(r) if r else "-") for c, r in zip((a, b), pair)]
        verdicts[s, *level] += 1
        crates[re.match(r"[<&]*(?:dyn )?(\w+)", b.name)[1]][level[0] + " -> " + level[1]] += 1
        assert all((hacks.FAST_PATH in p["requires"]) == b.guarded for p in pair[1]["proofs"]), b.id
        if rb.known(pair[1]) in rb.EXPLAINED:
            print("  explained now:", *level, b.name, b.id.split("#")[-1])
    say("discovered")
    for k in sorted(says["before"] | says["after"]):
        print(f"  regions with {k + ':':36}{says['before'][k]:4} -> {says['after'][k]}")
    for k, n in sorted(verdicts.items(), key=lambda x: -x[1]):
        print(f"  {n:4} {k[0]:6}{k[1]} -> {k[2]}")
    for c, n in sorted(crates.items(), key=lambda x: -sum(x[1].values())):
        print(f"  {c:20}{sum(n.values()):4}  {dict(n.most_common())}")

    files = [x for s in corpus.SPLITS for x in std._modules(out("before") / s / "target").items()]
    with ThreadPoolExecutor(WORKERS) as pool:
        hook, plain, more = map(sum, zip(*pool.map(timed, files)))
    print(f"  {len(files)} modules, CPU s: {hook:.1f} to get to the hook again (a plugin is there already), {plain:.1f} to extract as it is, {more:.1f} with the summaries")
    say("checkouts with changes:", [c for c, x in corpus.CRATES.items() if x["dir"] and corpus.dirty(c)] or "none")


def attributed(job):
    import runtime_bench as rb
    out, split, counted = job
    rb.OUT = Path(out)
    rb.attribute(split, {w: (result, collections.Counter({(str(rb.binary(split)) if ours else "other", at): n for ours, at, n in cost})) for w, (result, cost) in counted.items()})


if __name__ == "__main__":
    if "--measure" in sys.argv:
        measure()
        sys.exit()
    argv = [a for a in sys.argv[1:] if a.startswith("-")]
    names = [a for a in sys.argv[1:] if not a.startswith("-")]
    unittest.main(argv=[sys.argv[0], *argv, *(x for n in names for x in ("-k", n))])

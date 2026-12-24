#!/usr/bin/env python3
"""One reproducer for every soundness bug that TCB-H2b has fixed, each next to something right that still has to work.

    /home/micah/work/pare-ood/pare_slot.py --slots 2 -- python3 -B tools/test_evis_tcb_h2b.py [Class ...]

    Assembly    P0-1     evis_seq_lower.cpp: the code generator did not know that the inline assembly reads memory
    Limbs       P0-5a    evis_seq_lower.cpp: the size of 2^61 limbs is 0 bytes
    Parsers     P0-7     evis_seq_parsers.cpp: a value passed on to a load over a store that may go to the same place
    Assumed     HGP-01   evis_hints.cpp: an assumption about a bit that can be poison
    Planner     HGP-02   pare_opt_hints/planner.py: a proof that leans on `or disjoint`
    Phis        HGP-04   noundef_gate.py: `phi nnan`
    Freezes     HGP-05   noundef_gate.py: a freeze of what an operation without flags has made poison
    Swaps       HGP-06   noundef_gate.py: a replacement that shows poison which the original hides
    Promises    HGP-07   noundef_gate.py: `dereferenceable` without noundef
    Panics      independent_smt.py: a panic path that does more than panic

To see the bugs, copy this file into a checkout of 5e19e3b and run it there. docs/tcb_h2b_soundness_report.md has the list.
"""
import ctypes
import functools
import json
import mmap
import os
import random
import re
import signal
import sys
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import test_evis_hints_plugin as hints  # noqa: E402  how to record a function and apply a plan of hints
import test_evis_seq_plugin as seq  # noqa: E402  how to lower Rust with a plan for Engine B
from evis_contract import blackboard  # noqa: E402
from pare_alive2 import ir_refine, noundef_gate, pipeline  # noqa: E402
from pare_contract import hacks, independent_smt, laws, region  # noqa: E402
from pare_opt_hints import planner  # noqa: E402

PAGE, U64 = seq.PAGE, ctypes.c_uint64

RUST = r"""
type P = *const u8; type M = *mut u8; type PP = *mut P;
#[no_mangle] pub unsafe extern "C" fn stored_find(p: P, n: usize, q: M, v: u8) -> usize { *q = v; let mut i = 0; while i < n { if *p.add(i) == b'"' { break } i += 1; } i }
const HEX: [u8; 256] = { let mut t = [255u8; 256]; let mut i = 0; while i < 10 { t[48 + i] = i as u8; i += 1; } i = 0; while i < 6 { t[65 + i] = 10 + i as u8; t[97 + i] = 10 + i as u8; i += 1; } t };
#[no_mangle] pub unsafe extern "C" fn hex_decode(p: P, n: usize, out: M) -> usize {
    let mut i = 0; while i < n { let h = HEX[*p.add(2 * i) as usize]; if h == 255 { break } let l = HEX[*p.add(2 * i + 1) as usize]; if l == 255 { break } *out.add(i) = h << 4 | l; i += 1; } i }
#[no_mangle] pub unsafe extern "C" fn mul_acc(y: *mut u64, x: *const u64, n: usize, m: u64) -> u64 {
    let mut c = 0u64; for i in 0..n { let t = *y.add(i) as u128 + *x.add(i) as u128 * m as u128 + c as u128; *y.add(i) = t as u64; c = (t >> 64) as u64; } c }
// The byte at **a is read in every turn, and matters only next to a '<'. In between, *a is not a place to read from. What decides about the next turn
// comes from memory, so there has to be a dry run.
#[no_mangle] pub unsafe extern "C" fn store_store_load(p: P, n: usize, a: PP, b: PP, bad: P, good: P, off: P) -> usize {
    let mut i = 0; while i < n { let c = *p.add(i); if c == b'"' { break } if *off == 1 { break } *a = bad; *b = good; let v = **a; if (v == 1) & (c == b'<') { break } i += 1; } i }
#[no_mangle] pub unsafe extern "C" fn load_store_load(p: P, n: usize, a: PP, b: PP, bad: P, good: P, off: P) -> usize {
    let mut i = 0; while i < n { let c = *p.add(i); if c == b'"' { break } if *a == off { break } *b = good; let v = **a; if (v == 1) & (c == b'<') { break } *a = bad; i += 1; } i }
"""
PARSERS = ("store_store_load", "load_store_load")


@functools.lru_cache(None)
def lowered():
    """All of RUST, by LLVM alone and with a plan for every loop."""
    d = seq.folder("h2b")
    source = seq.raw(d, "h2b", RUST + seq.PARSER_RS.replace("type P = *const u8;", ""))
    plain, _, _ = seq.built(d, source, "plain")
    found = seq.surveyed(d, source, "s")["functions"]
    entries = [seq.scans("stored_find", seq.but(b'"')), {"function": "hex_decode", "kind": "seq_hex_decode", "loads": [0, 2], "min": 16}, {"function": "mul_acc", "kind": "seq_limbs", "min": 4},
               *(e for f in (*PARSERS, "quoted", "copy_until") for e in seq.runs(f, found.get(f, {}).get("loops", ())))]
    library, said, ir = seq.built(d, source, "lowered", entries)
    return types.SimpleNamespace(dir=d, plain=plain, library=library, ir=ir, said={k.split("#")[0]: v for k, v in said.items()})


def alone(library, name, *args):
    """What a call returns in a process of its own, or the signal that ends it."""
    out, into = os.pipe()
    child = os.fork()
    if not child:
        ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)  # PR_SET_DUMPABLE
        f = getattr(ctypes.CDLL(str(library)), name)
        f.restype = U64
        os.write(into, str(f(*map(U64, args))).encode())
        os._exit(0)
    os.close(into)
    with os.fdopen(out) as pipe:
        said = pipe.read()
    _, status = os.waitpid(child, 0)
    return signal.Signals(os.WTERMSIG(status)).name if os.WIFSIGNALED(status) else int(said)


# -- P0-1 ------------------------------------------------------------------------------------------------------------------------

class Assembly(unittest.TestCase):
    CALL = re.compile(r'call ([^\n"]*?) asm ([^\n"]*)"([^\n"]+)", "([^\n"]*)"\((.*)\) #\d+')

    def reads(self):
        """[(result, flags, text, constraints, operands)] of the assembly that gets a pointer, in the loops that are not parsers"""
        out = {}
        for f in ("stored_find", "hex_decode"):
            self.assertEqual(lowered().said[f], ("lowered", ""))
            calls = [m.groups() for m in self.CALL.finditer(seq.body(lowered().ir, f)) if re.search(r"\bptr\b", m[5])]
            self.assertTrue(calls, f)
            out |= {(f, c[2]): c for c in calls}
        return list(out.values())

    def test_what_the_code_generator_is_told(self):
        for _, flags, text, constraints, _ in self.reads():
            with self.subTest(text[:40]):
                self.assertIn("sideeffect", flags)
                self.assertIn("~{memory}", constraints)
        mir = seq.tool("llc", "-O3", f"-mcpu={seq.FULL}", "-stop-after=finalize-isel", lowered().dir / "lowered.ll2.ll", "-o", "-").stdout
        for f in ("stored_find", "hex_decode"):
            body = re.search(rf"^name: +{f}$.*?^\.\.\.$", mir, re.M | re.S)[0]
            lines = [x for x in re.findall(r'INLINEASM &"([^"]+)", ([^,]*),', body) if "ymm" in x[0]]
            self.assertTrue(lines)
            for text, flags in lines:
                with self.subTest(f, text=text[:40]):
                    self.assertLessEqual({"sideeffect", "mayload", "maystore"}, set(re.findall(r"\w+", flags)))

    def behind_a_store(self, name, call, value):
        """The same call right after a store. `value`: %v itself, or something that takes a while."""
        result, flags, text, constraints, operands = call
        params, args = ["ptr %q", "i64 %a", "i64 %b"], []
        for x in re.findall(r"(?:<[^>]*>|\([^)]*\)|[^,<(])+", operands):
            kind = re.match(r"\s*(<[^>]*>|\w+)", x)[1]
            if "%" in x or "@" in x:
                args.append(f"{kind} %p{len(params)}")
                params.append(args[-1])
            else:
                args.append(x)
        result = re.search(r"(<[^>]*>|\w+)$", result)[1]
        ll = lowered().dir / f"{name}.ll"
        ll.write_text(f"""
define {result} @late({", ".join(params)}) #0 {{
  %m = {value}
  %t = trunc i64 %m to i8
  store i8 %t, ptr %q, align 1
  %r = call {result} asm {flags}"{text}", "{constraints}"({", ".join(args)}) #1
  ret {result} %r
}}
attributes #0 = {{ "target-cpu"="znver4" }}
attributes #1 = {{ memory(read) nounwind willreturn }}
""")
        return ll

    def test_nothing_is_read_before_an_earlier_store(self):
        for i, call in enumerate(self.reads()):
            for value in ("add i64 %a, 0", "mul i64 %a, %b"):
                with self.subTest(call[2][:40], value=value):
                    code = seq.tool("llc", "-O3", self.behind_a_store(f"late{i}{value[0]}", call, value), "-o", "-").stdout
                    store, asm = re.search(r"^\tmovb\t%\w+, \(%\w+\)", code, re.M), code.index("#APP")
                    self.assertIsNotNone(store, code)
                    self.assertLess(store.start(), asm, code)

    def test_a_loose_load_sees_the_store(self):
        call, = (c for c in self.reads() if c[2].startswith("vmovdqu $0"))
        shim = """
#include <immintrin.h>
extern __m256i late(char *q, uint64_t a, uint64_t b, const char *p);
void see(char *q, uint64_t a, uint64_t b, const char *p, char *out) { _mm256_storeu_si256((__m256i *)out, late(q, a, b, p)); }
"""
        for value in ("add i64 %a, 0", "mul i64 %a, %b"):
            with self.subTest(value):
                see = ctypes.CDLL(str(seq.linked(lowered().dir, f"see{value[0]}", [self.behind_a_store(f"see{value[0]}", call, value)], extra=shim))).see
                see.restype, memory, out = None, ctypes.create_string_buffer(b"a" * 64), ctypes.create_string_buffer(32)
                at = ctypes.addressof(memory)
                see(U64(at + 3), U64(85), U64(1), U64(at), out)
                self.assertEqual(out.raw, b"aaaU" + b"a" * 28)

    def test_the_loops_still_do_the_same(self):
        same, rng = seq.Same(lowered().plain, lowered().library), random.Random(1)
        lengths = (*range(0, 70, 3), 200, 257, 1000)
        seq.compare(same, "hex_decode", rng, lengths)
        for n in lengths:
            for text in seq.texts(rng, n):
                for at in {0, n // 2, max(n - 1, 0)}:
                    same.call("stored_find", (same.src.lo, n, same.src.lo + at, rng.choice(b'a"')), (same.src.lo, text))


# -- P0-5a -----------------------------------------------------------------------------------------------------------------------

class Limbs(unittest.TestCase):
    def after(self, library, n, gap):
        """Two pages after y += x * m, where y begins `gap` bytes behind x and the numbers run into the page behind."""
        size = 2 * PAGE
        at = seq.LIBC.mmap(None, size + PAGE, 0, mmap.MAP_SHARED | mmap.MAP_ANONYMOUS, -1, 0)
        try:
            self.assertEqual(seq.LIBC.mprotect(at, size, mmap.PROT_READ | mmap.PROT_WRITE), 0)
            ctypes.memmove(at, random.Random(n).randbytes(size), size)
            return alone(library, "mul_acc", at + gap, at, n, 0x9E3779B97F4A7C15), ctypes.string_at(at, size - 128)  # the last ones may be on their way
        finally:
            seq.LIBC.munmap(ctypes.c_void_p(at), ctypes.c_size_t(size + PAGE))

    def test_numbers_on_top_of_each_other(self):
        """2^61 numbers are 0 bytes modulo 2^64, and 0 bytes are apart from everything. The loop ends at the page behind, and until then it has to do what
        it says, one limb after the other."""
        self.assertEqual(lowered().said["mul_acc"], ("lowered", ""))
        for n in (1 << 61, (1 << 61) + 1, (1 << 62) + 4, 100):
            for gap in (8, 16, 24):
                with self.subTest(n=n, gap=gap):
                    plain, mine = (self.after(x, n, gap) for x in (lowered().plain, lowered().library))
                    self.assertEqual(plain[0] == "SIGSEGV", n > 100)
                    self.assertTrue(plain == mine, (plain[0], mine[0]))

    def test_other_numbers(self):
        seq.compare(seq.Same(lowered().plain, lowered().library), "mul_acc", random.Random(2), (*range(0, 40), 100, 1000))


# -- P0-7 ------------------------------------------------------------------------------------------------------------------------

class Parsers(unittest.TestCase):
    def test_a_pointer_that_another_store_repairs(self):
        """Where a and b are one place, the pointer in it is good whenever it is followed. The dry run leaves out the stores, and followed the bad one."""
        text = b"a" * 1000 + b'"'
        memory = seq.Arena()
        cell, good = memory.lo + 2048, memory.lo + 3000
        for f in PARSERS:
            for b in (cell, cell + 8):
                with self.subTest(f, one_place=b == cell, plan=lowered().said.get(f)):
                    ctypes.memmove(memory.lo, text, len(text))
                    ctypes.memmove(cell, good.to_bytes(8, "little"), 8)
                    bad = 0 if b == cell else good
                    for library in (lowered().plain, lowered().library):
                        self.assertEqual(alone(library, f, memory.lo, 2000, cell, b, bad, good, good + 8), 1000)

    def test_the_others_are_still_lowered(self):
        same, rng = seq.Same(lowered().plain, lowered().library), random.Random(3)
        for f in ("quoted", "copy_until"):
            self.assertEqual(lowered().said[f], ("lowered", ""))
            seq.compare_parser(same, f, rng, (0, 1, 15, 16, 17, 40, 64, 100, 257, 1000))


# -- HGP-01 ---------------------------------------------------------------------------------------------------------------------

class Assumed(unittest.TestCase):
    IR = "define i1 @f(i8 noundef %x, i8 noundef %k, i1 noundef %c) {{\n  %p = {}\n  %q = {}\n  %b = icmp eq i8 %p, %q\n  %s = select i1 %c, i1 %b, i1 false\n  ret i1 %s\n}}\n"

    def hinted(self, name, ir):
        """The function after the hint that %b is true, with EVIS_HINTS_FLAGS=assume."""
        ll, where = hints.WORK / f"{name}.ll", hints.WORK / f"{name}-survey"
        ll.write_text(ir)
        hints.opt("plain", ll, "evis-hints", f"{name}-recorded", EVIS_SURVEY=where)
        record, = (r for f in (where / "hints").glob("record-*.jsonl") for r in hints.lines(f))
        hint = {"id": "f#bit", "kind": "bit", "block": 0, "at": 2, "value": True, "tests": "icmp eq i8", "requires": []}
        entry = {"id": "hint_f", "module": record["module"], "function": "f", "hook": record["hook"], "ir_sha256": record["fingerprint"], "blocks": 1, "hints": [hint], "proof": "bitwuzla+z3:by hand"}
        log = hints.WORK / f"{name}.jsonl"
        out = hints.opt("plain", ll, "evis-hints", f"{name}-out", EVIS_PLAN=hints.plan(name, stage1_hints=[entry]), EVIS_LOG=log, EVIS_HINTS_FLAGS="assume,nocleanup")
        self.assertEqual([x for r in hints.lines(log, engine="hints") for x in r["hints"]], [["f#bit", "applied"]])
        return out.read_text()

    def test_a_bit_that_can_be_poison(self):
        """A select may hide it. To assume it is undefined, whoever looks at it later."""
        for i, (p, q) in enumerate((("add nuw i8 %x, 1", "add i8 %x, 1"), ("or disjoint i8 %x, 1", "or i8 %x, 1"), ("shl i8 %x, %k", "shl i8 %x, %k"), ("lshr exact i8 %x, 1", "lshr i8 %x, 1"))):
            with self.subTest(p):
                before = self.IR.format(p, q)
                after = self.hinted(f"poison{i}", before)
                self.assertNotIn("call void @llvm.assume", after)
                self.assertNotIn("select i1 %c, i1 %b", after)  # the constant is there all the same
                self.assertEqual(ir_refine.check(before, after, "@f").verdict, "refines")

    def test_a_bit_that_cannot(self):
        before = self.IR.format("add i8 %x, 1", "sub i8 %x, -1")
        after = self.hinted("sure", before)
        self.assertIn("call void @llvm.assume(i1 %b)", after)
        self.assertEqual(ir_refine.check(before, after, "@f").verdict, "refines")


# -- HGP-02 ---------------------------------------------------------------------------------------------------------------------

def contracts(ir):
    return pipeline.extract(ir, pipeline.plugin())


class Planner(unittest.TestCase):
    LOOP = """
define i8 @f(i8 noundef %a, i1 noundef %c, i32 noundef %n) {{
entry:
  %x = {}
  br label %loop
loop:
  %i = phi i32 [ 0, %entry ], [ %next, %loop ]
  %y = or disjoint i8 %x, 1
  %z = add i8 %x, 1
  %eq = icmp eq i8 %y, %z
  %s = select i1 %c, i1 %eq, i1 false
  %next = add nuw nsw i32 %i, 1
  %done = icmp eq i32 %next, %n
  br i1 %done, label %exit, label %loop
exit:
  %r = zext i1 %s to i8
  ret i8 %r
}}
"""

    def asked(self, x):
        """The proof that %eq is always true, for a hint."""
        c, = (c for c in contracts(self.LOOP.format(x)) if c["kind"] == "loop")
        nodes = c["body"]["nodes"]
        eq, = (i for i, n in enumerate(nodes) if n["op"] == "eq" and any("disjoint" in nodes[k].get("f", ()) for k in n["a"]))
        return planner.prove(region.RegionContract(c), laws.DeadGuard("node", eq, 1))

    def test_a_proof_that_takes_the_word_of_an_or(self):
        with self.assertRaises(planner.Refused) as e:
            self.asked("xor i8 %a, 7")  # can be odd, and then %y is poison
        self.assertIn("takes something for granted", str(e.exception.args))

    def test_a_proof_that_does_not_need_it(self):
        self.assertEqual(self.asked("shl i8 %a, 1").requires, ())


# -- HGP-04 ---------------------------------------------------------------------------------------------------------------------

class Phis(unittest.TestCase):
    LOOP = """
define i32 @f(float noundef %a, i32 noundef %n) {{
entry:
  br label %loop
loop:
  %i = phi i32 [ 0, %entry ], [ %next, %loop ]
  %x = phi {} float [ %a, %entry ], [ %x, %loop ]
  %g = freeze float %x
  %h = freeze float %x
  %gi = bitcast float %g to i32
  %hi = bitcast float %h to i32
  %d = sub i32 %gi, %hi
  %next = add nuw nsw i32 %i, 1
  %done = icmp eq i32 %next, %n
  br i1 %done, label %exit, label %loop
exit:
  ret i32 %d
}}
"""

    def test_a_promise_on_a_phi(self):
        """NaN is a number like any other for `noundef`, and poison for `phi nnan`."""
        for flags, safe in (("nnan", False), ("ninf", False), ("nnan ninf", False), ("nsz", True), ("", True)):
            with self.subTest(flags):
                c, = (c for c in contracts(self.LOOP.format(flags)) if c["kind"] == "loop")
                x, = (i for i, p in enumerate(c["body"]["phis"]) if p["next"] == p["node"])
                self.assertEqual(x in noundef_gate._safe_phis(c), safe)
                if not safe:
                    self.assertNotIn(x, blackboard.build_blackboard(c).noundef.safe_phis)
                old = json.loads(json.dumps(c))  # as it was before the plugin marked such freezes
                for n in old["body"]["nodes"]:
                    if "maybe_undef" in n.get("f", ()):
                        n["f"].remove("maybe_undef")
                self.assertEqual(noundef_gate.judge(old).ok, safe)


# -- contracts by hand -----------------------------------------------------------------------------------------------------------

ARG = {"w": 8, "ptr": False, "nonnull": False, "noundef": True, "noalias": False, "readonly": False, "dereferenceable": 0}


def sketch(*args):
    return hacks.Sketch(types.SimpleNamespace(contract={"args": [{**ARG, **a} for a in args]}, id="by hand"))


# -- HGP-05 ---------------------------------------------------------------------------------------------------------------------

class Freezes(unittest.TestCase):
    def refused(self, make, **flags):
        """Two uses of a freeze without a number, of what `make(sketch, x, k)` computes. It may have been two freezes."""
        s = sketch({"w": 32}, {"w": 32})
        i = make(s, s.arg(0), s.arg(1))
        s.nodes[i].update(flags)
        w = s.nodes[i]["w"]
        f = s.node("freeze", w, i)
        return noundef_gate.judge(s.contract([s.node("xor", w, f, s.node("shl", w, f, s.const(w, 1)))])).refused

    def test_operations_that_make_poison(self):
        two = ("shl", "lshr", "ashr", "ushl_sat", "sshl_sat", "sdiv", "udiv", "srem", "urem")
        cases = {op: lambda s, x, k, op=op: s.node(op, 32, x, k) for op in two} | {op: lambda s, x, k, op=op: s.node(op, 32, x) for op in ("abs", "ctlz", "cttz", "fptosi", "fptoui")}
        cases |= {"shl by 32": lambda s, x, k: s.node("shl", 32, x, s.const(32, 32)), "shl by up to 63": lambda s, x, k: s.node("shl", 32, x, s.node("and", 32, k, s.const(32, 63)))}
        for name, make in cases.items():
            with self.subTest(name):
                self.assertEqual(len(self.refused(make)), 1)
        for op, flags in (("add", {"f": ["nuw"]}), ("fadd", {"fmf": ["nnan"]}), ("fneg", {"fmf": ["ninf"]})):
            with self.subTest(op, **flags):
                self.assertEqual(len(self.refused(lambda s, x, k, op=op: s.node(op, 32, x, *[k] * (op != "fneg")), **flags)), 1)

    def test_operations_that_do_not(self):
        cases = {"add": lambda s, x, k: s.node("add", 32, x, k), "shl by 31": lambda s, x, k: s.node("shl", 32, x, s.const(32, 31)), "shl by up to 31": lambda s, x, k: s.node("shl", 32, x, s.node("and", 32, k, s.const(32, 31))),
                 "umin": lambda s, x, k: s.node("umin", 32, x, k)}
        for name, make in cases.items():
            with self.subTest(name):
                self.assertEqual(self.refused(make), ())


# -- HGP-06, HGP-07 -------------------------------------------------------------------------------------------------------------

def pair(params, before, after):
    return tuple(f"define i8 @f({params}) {{\n{x}\n}}\n" for x in (before, after))


_xk, _mask = "i8 noundef %x, i8 noundef %y, i1 noundef %k", "  %m = sext i1 %k to i8\n  %r = and i8 %m, %p\n  ret i8 %r"
_select = "  %r = select i1 %k, i8 %p, i8 0\n  ret i8 %r"
_two = "ptr noundef %p, ptr noundef %q, i1 noundef %k"
_deref = "  %v = load i8, ptr %p\n  %r = select i1 %c, i8 %v, i8 0\n  ret i8 %r"
_branch = "  br i1 %c, label %read, label %skip\nread:\n  %v = load i8, ptr %p\n  ret i8 %v\nskip:\n  ret i8 0"


class Swaps(unittest.TestCase):
    WRONG = {
        **{op: pair(_xk, f"  %p = {op}\n{_select}", f"  %p = {op}\n{_mask}") for op in ("add nuw i8 %x, 1", "sub nsw i8 %x, %y", "shl i8 %x, %y", "lshr exact i8 %x, 1")},
        # The first load of the one is at p, whose value counts, and the first load of the other is at q
        "the other load": pair(_two, "  %a = load i8, ptr %p\n  %b = load i8, ptr %q\n  %h = lshr i8 %a, 4\n  %z = lshr i8 %h, 4\n  %s = select i1 %k, i8 %b, i8 0\n  %r = add i8 %z, %s\n  ret i8 %r",
                               "  %b = load i8, ptr %q\n  %a = load i8, ptr %p\n  %m = sext i1 %k to i8\n  %r = and i8 %m, %b\n  ret i8 %r"),
        "a read that dereferenceable allows": pair("ptr dereferenceable(8) %p, i1 noundef %c", _branch, _deref),
    }
    RIGHT = {
        "without the flag": pair(_xk, f"  %p = add nuw i8 %x, 1\n{_select}", f"  %p = add i8 %x, 1\n{_mask}"),
        "back to a select": pair(_xk, f"  %p = add nuw i8 %x, 1\n{_mask}", f"  %p = add nuw i8 %x, 1\n{_select}"),
        "a shift that is short enough": pair(_xk, f"  %n = and i8 %y, 7\n  %p = shl i8 %x, %n\n{_select}", f"  %n = and i8 %y, 7\n  %p = shl i8 %x, %n\n{_mask}"),
        "looked at in any case": pair(_xk, "  %p = add nuw i8 %x, 1\n  %r = xor i8 %p, -1\n  ret i8 %r", "  %p = add nuw i8 %x, 1\n  %r = sub i8 -1, %p\n  ret i8 %r"),
        "loads in another order": pair(_two, "  %a = load i8, ptr %p\n  %b = load i8, ptr %q\n  %r = add i8 %a, %b\n  ret i8 %r", "  %b = load i8, ptr %q\n  %a = load i8, ptr %p\n  %r = add i8 %b, %a\n  ret i8 %r"),
        "a read that noundef and dereferenceable allow": pair("ptr noundef dereferenceable(8) %p, i1 noundef %c", _branch, _deref),
    }

    def asked(self, before, after):
        (c,), (other,) = map(contracts, (before, after))
        return noundef_gate.gate(region.RegionContract(c), hacks.Candidate("test", hacks.SameAs(other)))

    def test_poison_that_the_original_hides(self):
        for name, (before, after) in self.WRONG.items():
            with self.subTest(name):
                self.assertEqual(ir_refine.check(before, after, "@f").verdict, "wrong")
                p = self.asked(before, after)
                self.assertFalse(p.proved and not p.requires, p.reason)

    def test_what_may_be_replaced(self):
        for name, (before, after) in self.RIGHT.items():
            with self.subTest(name):
                self.assertEqual(ir_refine.check(before, after, "@f").verdict, "refines")
                p = self.asked(before, after)
                self.assertEqual((p.proved, p.requires), (True, ()), p.reason)

    def test_an_unknown_value_in_the_replacement(self):
        """`undef` in a contract is undef or poison, and nobody can tell."""
        s, t = sketch({"w": 1}), sketch({"w": 1})
        c = s.contract([s.node("ite", 8, s.arg(0), s.node("undef", 8, x=0), s.const(8, 0))])
        other = t.contract([t.node("and", 8, t.node("sext", 8, t.arg(0)), t.node("undef", 8, x=0))])
        self.assertIn("undef or poison", str(noundef_gate.judge(c, hacks.SameAs(other)).refused))
        self.assertTrue(noundef_gate.judge(c, laws.DeadGuard("exit", 0, 1)).ok)  # in what is there already, it may be anything


class Promises(unittest.TestCase):
    def test_a_promise_without_noundef(self):
        for promise in ({"dereferenceable": 8}, {"dereferenceable_or_null": 8}, {"nonnull": True}):
            for noundef in (False, True):
                with self.subTest(promise, noundef=noundef):
                    s = sketch({"w": 64, "ptr": True, "noundef": noundef, **promise})
                    self.assertEqual(noundef_gate.judge(s.contract([s.arg(0)])).ok, noundef)
        s = sketch({"w": 64, "ptr": True, "noundef": False})  # which promises nothing
        self.assertTrue(noundef_gate.judge(s.contract([s.arg(0)])).ok)

    def test_what_rust_says_about_a_reference(self):
        """`&[u8; 8]`: the promise is still in the contract, and the contract is still believed."""
        c, = contracts("define i8 @f(ptr noalias noundef readonly align 1 dereferenceable(8) %p) {\n  %q = getelementptr inbounds nuw i8, ptr %p, i64 7\n  %v = load i8, ptr %q\n  ret i8 %v\n}\n")
        self.assertEqual((c["args"][0]["noundef"], c["args"][0]["dereferenceable"]), (True, 8))
        self.assertTrue(noundef_gate.judge(c).ok)


# -- independent_smt.py -----------------------------------------------------------------------------------------------------------

class Panics(unittest.TestCase):
    def test_a_panic_path_that_does_more(self):
        for more in (False, True):
            with self.subTest(more):
                s = sketch({})
                c = s.contract([s.node("add", 8, s.arg(0), s.const(8, 1))], s.node("eq", 1, s.arg(0), s.const(8, 255)))
                other = json.loads(json.dumps(c))
                other["exits"][1]["effects_on_the_way"] = more
                for one, two in ((c, other), (other, c)):
                    self.assertEqual(independent_smt.Claims(one).check("SameAs", {"contract": two})[0], "unsupported" if more else "agreed")


if __name__ == "__main__":
    pipeline.quiet()
    unittest.main()

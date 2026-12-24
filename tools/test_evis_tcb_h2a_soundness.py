#!/usr/bin/env python3
"""One reproducer for every soundness bug that TCB-H2a has fixed, each next to something right that still has to work.

    /home/micah/work/pare-ood/pare_slot.py --slots 1 -- python3 -B tools/test_evis_tcb_h2a_soundness.py [Class ...]

    Tables    T4-P0-1   inductive.py: a read of a table that is shorter than the read
    Copies    T4-P0-2   pare_opt_parsers/proofs.py: a turn of the copy loop that changes rcx or ymm1
              T4-P1-4   the same file: what PCLMULQDQ does to the upper half of a ymm register
    Guards    HGP-03    pare_clang/apart_guard.py: contracts that contradict each other, or that say what nobody has proved
    Refiner   HGP-08/9  pare_alive2: promises without noundef, stores of undef, floating point that gives poison, sdiv by -1
    Floats    T4-P1-5   pare_opt_x86_ext/turns.py: the order of the operands decides which NaN comes out
    Pixel     P0-5b, P0-6, P0-10a   evis_vec_pixel.cpp
    Prefix    P0-8      evis_seq_vec_prefix.cpp

To see the bugs, run the same file against the code before the fixes: copy it into a checkout of 41a92a9 and set EVIS_H2A_PLUGIN to a libevis.so of
that commit. Then nearly every test fails. EVIS_H2A_PLUGIN=target/evis/asan/libevis.so runs the plugin's tests with the sanitizers. docs/tcb_h2a_soundness_report.md has the list.
"""
import copy
import ctypes
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import iced_x86 as iced
import z3 as z

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))

import test_evis_vec_plugin as vec  # noqa: E402  how to make a plan and run `opt` with it
from pare_alive2 import ir_refine, parts  # noqa: E402
from pare_clang import apart_guard, driver  # noqa: E402
from pare_contract import schema  # noqa: E402
from pare_contract.terms import Builder  # noqa: E402
from pare_opt_parsers import kernels as parser_kernels, proofs as parser_proofs  # noqa: E402
from pare_opt_x86_ext import turns  # noqa: E402
from pare_x86_core import elf, inductive, solver, x86sem  # noqa: E402

OTHER = os.environ.get("EVIS_H2A_PLUGIN")
PLUGIN = Path(OTHER or ROOT / "target/evis/libevis.so")
WORK = vec.WORK


def setUpModule():
    ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)  # PR_SET_DUMPABLE: some tests crash on purpose
    WORK.mkdir(parents=True)
    unittest.addModuleCleanup(shutil.rmtree, WORK, ignore_errors=True)
    if not OTHER:
        r = subprocess.run(["bash", ROOT / "llvm-plugin/build_evis.sh"], capture_output=True, text=True)  # does nothing if it is up to date
        if r.returncode:
            raise RuntimeError(r.stderr[-3000:])
    vec.evis = lambda: PLUGIN
    if PLUGIN.parent.name == "asan":  # as in test_evis_seq_plugin.py: LLVM has an `operator new` of its own
        plain, more = vec.llvm, {"LD_PRELOAD": " ".join(vec.run(["gcc", f"-print-file-name={x}"]).stdout.strip() for x in ("libasan.so", "libubsan.so")),
                                 "ASAN_OPTIONS": "detect_leaks=0:alloc_dealloc_mismatch=0", "UBSAN_OPTIONS": "print_stacktrace=1:halt_on_error=1"}
        vec.llvm = lambda name, *args, env=None, ok=True: plain(name, *args, env={**(more if name == "opt" else {}), **(env or {})}, ok=ok)


def both(result):
    """What Bitwuzla and Z3 say, each on its own."""
    return result.bitwuzla_status, result.z3_status


# -- T4-P0-1 ------------------------------------------------------------------------------------------------------------------

class Tables(unittest.TestCase):
    CODE = "movzx eax, dil\nmov rax, qword ptr [rsi + rax]\nret\n"  # 8 bytes at table + b, for any byte b

    def bounds(self, size):
        table, b = z.BitVecs("table b", 64)

        def queries():
            proof = inductive.Bounded(inductive.Program(elf.assemble("f", self.CODE)[0]), "f", {x86sem.RDI: b, x86sem.RSI: table}, [inductive.Region("table", table, size, data=bytes(range(256)) * 2 if size == 512 else bytes(size))])
            for _ in proof.paths():
                pass
            return proof.queries()
        return solver.conclude("table", queries)

    def test_a_table_that_is_shorter_than_the_read(self):
        """len - n - start was computed modulo 2^64: 4 - 8 - 0 is a very large bound, and every index was inside"""
        for size in (1, 4, 7):
            with self.subTest(size):
                r = self.bounds(size)
                self.assertFalse(r.verified)
                self.assertIn("depends on data", str(r.details))

    def test_other_tables(self):
        self.assertEqual(both(self.bounds(100)), ("sat", "sat"))  # long enough for the first index and not for the last
        self.assertEqual(both(self.bounds(8)), ("sat", "sat"))
        self.assertTrue(self.bounds(512).verified)


# -- T4-P0-2, T4-P1-4 -----------------------------------------------------------------------------------------------------------

class Copies(unittest.TestCase):
    END = "cmp rax, rcx\n    jb 6b\n"

    def proved(self, extra):
        """The proof of the copy kernel with something in its loop that is only done if another turn follows. What a turn does before it leaves the
        loop shows at once. This shows one turn later, and that turn began with what the first one had found."""
        text = parser_kernels.texts()["kCopy"]
        self.assertEqual(text.count(self.END), 1, text)
        code = elf.assemble("copy", text.replace(self.END, f"cmp rax, rcx\njae 8f\n{extra}{self.END}8:\n"))[0]
        return solver.conclude("copy", lambda: parser_proofs.Copy(code).run())

    def test_what_a_turn_may_not_change(self):
        for extra in ("lea rcx, [rcx + 1000]\n", "lea rcx, [rcx + rcx]\n", "vpxor ymm1, ymm1, ymm1\n", "vmovdqa ymm1, ymm0\n"):
            with self.subTest(extra):
                r = self.proved(extra)
                self.assertFalse(r.verified)
                self.assertEqual(both(r), ("sat", "sat"), r.details)

    def test_the_kernel_is_still_proved(self):
        self.assertTrue(self.proved("").verified)
        self.assertTrue(self.proved("lea rcx, [rcx + 8]\nlea rcx, [rcx - 8]\n").verified)

    # At the end of a kernel that is right: all ones into ymm15, a product in its lower half, then the upper half is added to the first result. The VEX
    # form clears that half, the older form leaves it alone, and so the result is one less.
    UPPER = "vpcmpeqd ymm15, ymm15, ymm15\n%s\nvextracti128 xmm15, ymm15, 1\nvmovq rcx, xmm15\nadd qword ptr [rdx], rcx\nvzeroupper\nret\n"

    def bits(self, product):
        name = "pare_bits_toggle"
        code = parser_proofs.compiled()[name]
        end = code.index(bytes.fromhex("c5f877c3"))  # vzeroupper, ret
        last = [i for i in iced.Decoder(64, code[:end])][-1]
        self.assertFalse(last.is_ip_rel_memory_operand)
        self.assertEqual(last.next_ip, end)
        jump = b"\xe9" + (len(code) - last.ip - 5).to_bytes(4, "little")  # over the constants, to what is put behind them
        code = code[:last.ip] + jump + code[last.ip + 5:] + code[last.ip:end] + elf.assemble("f", self.UPPER % product)[0]
        return solver.conclude(name, lambda: parser_proofs.bits(name, code=code))

    def test_the_upper_half_after_a_product(self):
        self.assertTrue(self.bits("vpclmulqdq xmm15, xmm15, xmm15, 0").verified)
        r = self.bits("pclmulqdq xmm15, xmm15, 0")
        self.assertFalse(r.verified)
        self.assertEqual(both(r), ("sat", "sat"), r.details)
        r = self.bits("vpclmulqdq ymm15, ymm15, ymm15, 0")  # two products
        self.assertFalse(r.verified)


# -- HGP-03 ----------------------------------------------------------------------------------------------------------------------

VIEW_C = """
#include <stddef.h>
#include <stdint.h>
struct view { uint8_t *p; size_t n; };
void add(struct view *d, const struct view *s) { for (size_t i = 0; i < d->n; i++) d->p[i] += 3 * s->p[i]; }
"""


class Guards(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        work = WORK / "guards"
        work.mkdir()
        (work / "view.c").write_text(VIEW_C)
        driver.compile_file(work / "view.c", work, (*driver.FLAGS, "-fPIC"))
        d = json.loads(next((work / "drafts").glob("*.json")).read_text())
        cls.contracts = [c for c in schema.load(work / "contracts-a", check=False).contracts if c["metadata"]["module"] == d["name"]]
        (cls.entry,) = d["loops"]
        kinds = {cls.entry["function"]: ("old", "loop"), cls.entry["fast"]: ("copy", "loop"), cls.entry["guard"]: ("guard", "acyclic_function")}
        cls.who = {kinds[c["metadata"]["function"]][0]: i for i, c in enumerate(cls.contracts) if kinds.get(c["metadata"]["function"], (0, 0))[1] == c["kind"]}

    def attempt(self, *changes):
        """None if the draft is proved after these changes to its contracts, or why not"""
        contracts = copy.deepcopy(self.contracts)
        for change in changes:
            change({k: contracts[i] for k, i in self.who.items()})
        try:
            apart_guard.prove(self.entry, contracts)
        except apart_guard.No as e:
            return str(e)

    @staticmethod
    def node(c, **n):
        c["body"]["nodes"].append(n)
        return len(c["body"]["nodes"]) - 1

    def flagged(self, c, op, a, number, flag):
        """`a op number` with a flag, which says something about a because the program would be undefined otherwise"""
        w = c["body"]["nodes"][a]["w"]
        i = self.node(c, op=op, w=w, a=[a, self.node(c, op="const", w=w, v=str(number))], f=[flag])
        c["body"]["no_poison_facts"].append([i, self.node(c, op="const", w=1, v="1")])
        return i

    def nonsense(self, c):
        self.flagged(c, "add", self.node(c, op="const", w=8, v="255"), 1, "nuw")

    @staticmethod
    def stored(c):
        return next(e for e in c["effects"] if e["kind"] == "store")

    def loaded(self, c):
        """The byte that comes from the place that is written"""
        return next(e for e in c["effects"] if e["kind"] == "load" and e["addr"] == self.stored(c)["addr"])["value"]

    def another_value(self, c):
        self.stored(c)["value"] = self.loaded(c)

    def test_as_it_is(self):
        self.assertIsNone(self.attempt())
        self.assertIn("the copy writes the same", self.attempt(lambda c: self.another_value(c["copy"])))

    def test_facts_that_contradict_each_other(self):
        """255 + 1 does not wrap around, says the old loop. From that everything follows, and a copy that writes other values was proved."""
        for changes in ((lambda c: self.nonsense(c["old"]),), (lambda c: self.nonsense(c["old"]), lambda c: self.another_value(c["copy"]))):
            self.assertRegex(self.attempt(*changes) or "proved", "contradict")

    def test_facts_that_contradict_only_together(self):
        """The old loop says that a pointer is less than 2^63, and the copy says that it is not. Each of them may be right."""
        i, k = next((i, x["cell"]) for i, x in enumerate(self.entry["args"]) if "cell" in x)
        spot = self.entry["cells"][k]["load"]

        def old(c):
            e = next(e for e in c["old"]["effects"] if [e["block"], e["inst"]] == list(spot))
            self.flagged(c["old"], "add", e["value"], 1 << 63, "nuw")

        def new(c):
            v = next(v for v in c["copy"]["live_ins"] if v["kind"] == "argument" and v["arg"] == i)
            self.flagged(c["copy"], "sub", v["node"], 1 << 63, "nuw")
        self.assertIsNone(self.attempt(old))
        self.assertIsNone(self.attempt(new))
        self.assertIn("no input is known to meet the facts", self.attempt(old, new) or "proved")
        self.assertIn("no input is known to meet the facts", self.attempt(old, new, lambda c: self.another_value(c["copy"])) or "proved")

    def test_a_promise_without_noundef(self):
        """A value that breaks `range` is poison, and nothing is undefined yet. In each of the three contracts."""
        for who in ("old", "copy", "guard"):
            def change(c):
                for v in c[who].get("live_ins") or c[who]["args"]:
                    v.update(noundef=False, **{"nonnull": True} if v["ptr"] else {"range": ["0", "1"]})
            with self.subTest(who):
                self.assertRegex(self.attempt(change) or "proved", "undef or poison in the .* without noundef")

    def test_a_flag_that_nobody_has_proved(self):
        """`or disjoint` in the old loop where the copy adds: the same only if no bit is in both"""
        def change(c):
            old, value = c["old"], self.stored(c["old"])
            add = old["body"]["nodes"][value["value"]]
            self.assertEqual(add["op"], "add")
            value["value"] = self.node(old, op="or", w=8, a=list(add["a"]), f=["disjoint"])
            old["body"]["no_poison_facts"].append([value["value"], self.node(old, op="const", w=1, v="1")])
        self.assertIn("the copy writes the same", self.attempt(change) or "proved")

    def test_a_value_that_the_copy_looks_at_more_often(self):
        """2 * x is even. x + x need not be if x is undef."""
        def twice(who, op):
            def change(c):
                x = self.loaded(c[who])
                self.stored(c[who])["value"] = self.node(c[who], op="add", w=8, a=[x, x]) if op == "add" else self.node(c[who], op="mul", w=8, a=[x, self.node(c[who], op="const", w=8, v="2")])
            return change
        self.assertIsNone(self.attempt(twice("old", "mul"), twice("copy", "mul")))
        self.assertIsNone(self.attempt(twice("old", "add"), twice("copy", "add")))
        self.assertIsNone(self.attempt(twice("old", "add"), twice("copy", "mul")))
        self.assertIn("more often than in the old loop", self.attempt(twice("old", "mul"), twice("copy", "add")) or "proved")


# -- HGP-08, HGP-09 ----------------------------------------------------------------------------------------------------------------

HEAD = """declare void @use(i8 noundef) nounwind
declare void @take(i8) nounwind willreturn
declare void @takep(ptr) nounwind willreturn
declare ptr @get() nounwind willreturn
declare i32 @llvm.fptosi.sat.i32.f32(float)
declare float @llvm.sqrt.f32(float)
declare <2 x float> @llvm.sqrt.v2f32(<2 x float>)
declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1)
declare void @llvm.memset.p0.i64(ptr, i8, i64, i1)
"""
META = "\n!0 = !{i64 8}\n!1 = !{}\n"
CASES = []


def case(name, right, params, before, after, kind="i8"):
    whole = lambda body: f"{HEAD}define {kind} @f({params}) {{\n{body}\n}}{META}"  # noqa: E731
    CASES.append((name, right, whole(before), whole(after)))


def heads(name, right, one, two):
    """Two functions that differ in their first line too."""
    CASES.append((name, right, HEAD + one + META, HEAD + two + META))


# -- dereferenceable is not noundef ----------------------------------------------------------------
case("arg_deref_freeze", False, "ptr dereferenceable(8) %p", "  %q = freeze ptr %p\n  ret ptr %q", "  ret ptr %p", "ptr")
case("arg_deref_noundef_freeze", True, "ptr noundef dereferenceable(8) %p", "  %q = freeze ptr %p\n  ret ptr %q", "  ret ptr %p", "ptr")
case("load_deref_freeze", False, "ptr noundef %a", "  %p = load ptr, ptr %a, align 8, !dereferenceable !0\n  %q = freeze ptr %p\n  ret ptr %q", "  %p = load ptr, ptr %a, align 8, !dereferenceable !0\n  ret ptr %p", "ptr")
case("load_deref_noundef_freeze", True, "ptr noundef %a", "  %p = load ptr, ptr %a, align 8, !dereferenceable !0, !noundef !1\n  %q = freeze ptr %p\n  ret ptr %q", "  %p = load ptr, ptr %a, align 8, !dereferenceable !0, !noundef !1\n  ret ptr %p", "ptr")
case("call_deref_freeze", False, "", "  %p = call dereferenceable(8) ptr @get()\n  %q = freeze ptr %p\n  ret ptr %q", "  %p = call dereferenceable(8) ptr @get()\n  ret ptr %p", "ptr")
case("call_deref_noundef_freeze", True, "", "  %p = call noundef dereferenceable(8) ptr @get()\n  %q = freeze ptr %p\n  ret ptr %q", "  %p = call noundef dereferenceable(8) ptr @get()\n  ret ptr %p", "ptr")
# If it is null it is poison, and then the freeze may give another number.
case("load_deref_is_not_null", True, "ptr noundef %a, i1 noundef %c", "  %p = load ptr, ptr %a, align 8, !dereferenceable !0\n  %q = freeze ptr %p\n  %n = icmp eq ptr %q, null\n  %r = zext i1 %n to i8\n  ret i8 %r",
     "  %p = load ptr, ptr %a, align 8, !dereferenceable !0\n  ret i8 0")
case("load_added_deref", False, "ptr noundef %a", "  %p = load ptr, ptr %a, align 8\n  ret i8 0", "  %p = load ptr, ptr %a, align 8, !dereferenceable !0\n  ret i8 0")
case("call_added_deref", False, "", "  %p = call ptr @get()\n  ret i8 0", "  %p = call dereferenceable(8) ptr @get()\n  ret i8 0")
case("load_dropped_deref", True, "ptr noundef %a", "  %p = load ptr, ptr %a, align 8, !dereferenceable !0\n  ret ptr %p", "  %p = load ptr, ptr %a, align 8\n  ret ptr %p", "ptr")
case("load_deref_same", True, "ptr noundef %a", "  %p = load ptr, ptr %a, align 8, !dereferenceable !0\n  %r = load i8, ptr %p\n  %s = add i8 %r, 0\n  ret i8 %s", "  %p = load ptr, ptr %a, align 8, !dereferenceable !0\n  %r = load i8, ptr %p\n  ret i8 %r")
case("arg_deref_load_ahead", False, "ptr dereferenceable(1) %p, i1 noundef %c", "  br i1 %c, label %a, label %b\na:\n  %x = load i8, ptr %p\n  ret i8 %x\nb:\n  ret i8 0", "  %x = load i8, ptr %p\n  br i1 %c, label %a, label %b\na:\n  ret i8 %x\nb:\n  ret i8 0")
case("arg_deref_noundef_load_ahead", True, "ptr noundef dereferenceable(1) %p, i1 noundef %c", "  br i1 %c, label %a, label %b\na:\n  %x = load i8, ptr %p\n  ret i8 %x\nb:\n  ret i8 0", "  %x = load i8, ptr %p\n  br i1 %c, label %a, label %b\na:\n  ret i8 %x\nb:\n  ret i8 0")
# A pointer to an own stack slot is dereferenceable.
case("deref_of_a_slot", False, "", "  %s = alloca i64, align 8\n  %h = alloca ptr, align 8\n  store ptr %s, ptr %h, align 8\n  %p = load ptr, ptr %h, align 8, !dereferenceable !0\n  %n = icmp eq ptr %p, %s\n  %r = zext i1 %n to i8\n  ret i8 %r",
     "  ret i8 0")
case("deref_of_a_slot_right", True, "", "  %s = alloca i64, align 8\n  %h = alloca ptr, align 8\n  store ptr %s, ptr %h, align 8\n  %p = load ptr, ptr %h, align 8, !dereferenceable !0\n  %n = icmp eq ptr %p, %s\n  %r = zext i1 %n to i8\n  ret i8 %r",
     "  ret i8 1")

# -- promises that only the second function makes ------------------------------------------------------
heads("arg_added_noundef", False, "define i8 @f(i8 %x) {\n  %r = freeze i8 %x\n  ret i8 %r\n}", "define i8 @f(i8 noundef %x) {\n  ret i8 %x\n}")
heads("arg_added_nonnull", False, "define ptr @f(ptr noundef %x) {\n  ret ptr %x\n}", "define ptr @f(ptr noundef nonnull %x) {\n  ret ptr %x\n}")
heads("arg_dropped_noundef", True, "define i8 @f(ptr noundef nonnull %x) {\n  ret i8 0\n}", "define i8 @f(ptr %x) {\n  ret i8 0\n}")
heads("ret_added_nonnull", False, "define ptr @f(ptr noundef %x) {\n  ret ptr %x\n}", "define nonnull ptr @f(ptr noundef %x) {\n  ret ptr %x\n}")
heads("ret_same_nonnull", True, "define nonnull ptr @f(ptr noundef %x) {\n  ret ptr %x\n}", "define nonnull ptr @f(ptr noundef %x) {\n  ret ptr %x\n}")
case("call_added_nonnull", False, "ptr noundef %x", "  call void @takep(ptr %x)\n  ret void", "  call void @takep(ptr nonnull %x)\n  ret void", "void")

# -- stores of undef -----------------------------------------------------------------------------------
case("store_freeze_dropped", False, "ptr noundef %p, i8 %x", "  %y = freeze i8 %x\n  store i8 %y, ptr %p\n  ret void", "  store i8 %x, ptr %p\n  ret void", "void")
case("store_freeze_undef", False, "ptr noundef %p", "  %y = freeze i32 undef\n  store i32 %y, ptr %p, align 1\n  ret void", "  store i32 undef, ptr %p, align 1\n  ret void", "void")
case("store_freeze_only_undef", False, "ptr noundef %p, ptr noundef %q", "  %x = load i32, ptr %q, align 1\n  %y = freeze i32 %x\n  store i32 %y, ptr %p, align 1\n  ret void", "  %x = load i32, ptr %q, align 1\n  store i32 %x, ptr %p, align 1\n  ret void", "void")
case("store_freeze_added", None, "ptr noundef %p, i8 %x", "  store i8 %x, ptr %p\n  ret void", "  %y = freeze i8 %x\n  store i8 %y, ptr %p\n  ret void", "void")
case("store_same", True, "ptr noundef %p, i8 %x", "  store i8 %x, ptr %p\n  ret void", "  %y = add i8 %x, 0\n  store i8 %y, ptr %p\n  ret void", "void")
case("store_same_wide", True, "ptr noundef %p, i64 %x", "  store i64 %x, ptr %p, align 1\n  ret void", "  store i64 %x, ptr %p, align 1\n  ret void", "void")
case("store_same_vector", True, "ptr noundef %p, <4 x i32> %x", "  store <4 x i32> %x, ptr %p, align 1\n  ret void", "  store <4 x i32> %x, ptr %p, align 1\n  ret void", "void")
case("store_dead_first", True, "ptr noundef %p, i8 %x, i8 %y", "  store i8 %y, ptr %p\n  store i8 %x, ptr %p\n  ret void", "  store i8 %x, ptr %p\n  ret void", "void")
case("store_partly_dropped", False, "ptr noundef %p, i8 %x", "  %y = freeze i8 %x\n  %z = or i8 %y, 1\n  store i8 %z, ptr %p\n  ret void", "  %z = or i8 %x, 1\n  store i8 %z, ptr %p\n  ret void", "void")
case("store_partly_same", True, "ptr noundef %p, i8 %x", "  %z = or i8 %x, 1\n  %a = add i8 %z, 0\n  store i8 %a, ptr %p\n  ret void", "  %z = or i8 %x, 1\n  store i8 %z, ptr %p\n  ret void", "void")
case("store_then_load_twice", False, "ptr noundef %p, i8 %x", "  store i8 %x, ptr %p\n  ret i8 0", "  store i8 %x, ptr %p\n  %a = load i8, ptr %p\n  %b = load i8, ptr %p\n  %r = sub i8 %a, %b\n  ret i8 %r")
case("store_noundef_load_twice", True, "ptr noundef %p, i8 noundef %x", "  store i8 %x, ptr %p\n  ret i8 0", "  store i8 %x, ptr %p\n  %a = load i8, ptr %p\n  %b = load i8, ptr %p\n  %r = sub i8 %a, %b\n  ret i8 %r")
case("store_to_load", True, "ptr noundef %p, i8 %x", "  store i8 %x, ptr %p\n  %a = load i8, ptr %p\n  ret i8 %a", "  store i8 %x, ptr %p\n  ret i8 %x")
case("store_partly_load_twice", False, "ptr noundef %p, i8 %x", "  %z = or i8 %x, 1\n  store i8 %z, ptr %p\n  ret i8 0", "  %z = or i8 %x, 1\n  store i8 %z, ptr %p\n  %a = load i8, ptr %p\n  %b = load i8, ptr %p\n  %r = sub i8 %a, %b\n  ret i8 %r")
case("memset_freeze_dropped", False, "ptr noundef %p, i8 %x", "  %y = freeze i8 %x\n  call void @llvm.memset.p0.i64(ptr %p, i8 %y, i64 4, i1 false)\n  ret void", "  call void @llvm.memset.p0.i64(ptr %p, i8 %x, i64 4, i1 false)\n  ret void", "void")
case("memset_same", True, "ptr noundef %p, i8 %x", "  call void @llvm.memset.p0.i64(ptr %p, i8 %x, i64 4, i1 false)\n  ret void", "  call void @llvm.memset.p0.i64(ptr %p, i8 %x, i64 4, i1 false)\n  ret void", "void")
case("memcpy_keeps_undef", False, "ptr noundef %p, ptr noundef %q, i8 %x", "  %y = freeze i8 %x\n  store i8 %y, ptr %q\n  call void @llvm.memcpy.p0.p0.i64(ptr %p, ptr %q, i64 1, i1 false)\n  ret void", "  store i8 %x, ptr %q\n  call void @llvm.memcpy.p0.p0.i64(ptr %p, ptr %q, i64 1, i1 false)\n  ret void", "void")
case("lane_poison_spreads", False, "ptr noundef %p, i32 noundef %x", "  %v = insertelement <2 x i32> poison, i32 %x, i32 0\n  store <2 x i32> %v, ptr %p, align 1\n  ret void", "  store <2 x i32> poison, ptr %p, align 1\n  ret void", "void")
case("lane_poison_may_go", True, "ptr noundef %p, i32 noundef %x", "  %v = insertelement <2 x i32> poison, i32 %x, i32 0\n  store <2 x i32> %v, ptr %p, align 1\n  ret void", "  %v = insertelement <2 x i32> zeroinitializer, i32 %x, i32 0\n  store <2 x i32> %v, ptr %p, align 1\n  ret void", "void")
case("two_looks", False, "i8 %x, i8 %y", "  %f = freeze i8 %x\n  %a = and i8 %f, -2\n  %b = and i8 %y, 1\n  %r = or i8 %a, %b\n  ret i8 %r", "  %a = and i8 %x, -2\n  %b = and i8 %y, 1\n  %r = or i8 %a, %b\n  ret i8 %r")

case("two_looks_undef", False, "i8 %y", "  %f = freeze i8 undef\n  %a = and i8 %f, -2\n  %b = and i8 %y, 1\n  %r = or i8 %a, %b\n  ret i8 %r", "  %a = and i8 undef, -2\n  %b = and i8 %y, 1\n  %r = or i8 %a, %b\n  ret i8 %r")
case("two_looks_undef_same", True, "i8 %y", "  %a = and i8 undef, -2\n  %b = and i8 %y, 1\n  %r = or i8 %a, %b\n  ret i8 %r", "  %a = and i8 undef, -2\n  %b = and i8 %y, 1\n  %r = or i8 %b, %a\n  ret i8 %r")

# -- floating point that can give poison ------------------------------------------------------------------
X = "float noundef %x"
case("fptosi_freeze", False, X, "  %a = fptosi float %x to i32\n  %r = freeze i32 %a\n  ret i32 %r", "  %r = fptosi float %x to i32\n  ret i32 %r", "i32")
case("fptosi_freeze_same", True, X, "  %a = fptosi float %x to i32\n  %r = freeze i32 %a\n  ret i32 %r", "  %a = fptosi float %x to i32\n  %r = freeze i32 %a\n  ret i32 %r", "i32")
case("fptoui_hoist", False, "float noundef %x, i1 noundef %c", "  br i1 %c, label %a, label %b\na:\n  %r = fptoui float %x to i8\n  %n = freeze i8 %r\n  call void @use(i8 noundef %n)\n  ret void\nb:\n  ret void", "  %r = fptoui float %x to i8\n  br i1 %c, label %a, label %b\na:\n  call void @use(i8 noundef %r)\n  ret void\nb:\n  ret void", "void")
case("fptosi_hoist_unused", True, "float noundef %x, i1 noundef %c", "  br i1 %c, label %a, label %b\na:\n  %r = fptosi float %x to i32\n  ret i32 %r\nb:\n  ret i32 0", "  %r = fptosi float %x to i32\n  br i1 %c, label %a, label %b\na:\n  ret i32 %r\nb:\n  ret i32 0", "i32")
case("fptosi_hoist_branch", False, "float noundef %x, i1 noundef %c", "  br i1 %c, label %a, label %b\na:\n  %r = fptosi float %x to i32\n  %t = icmp eq i32 %r, 0\n  br i1 %t, label %b, label %d\nb:\n  ret i32 0\nd:\n  ret i32 1", "  %r = fptosi float %x to i32\n  %t = icmp eq i32 %r, 0\n  br i1 %t, label %b, label %a\na:\n  br i1 %c, label %d, label %b\nb:\n  ret i32 0\nd:\n  ret i32 1", "i32")
for flag in ("nnan", "ninf", "fast"):
    case(f"fadd_{flag}_freeze", False, "float noundef %x, float noundef %y", f"  %a = fadd {flag} float %x, %y\n  %r = freeze float %a\n  ret float %r", f"  %r = fadd {flag} float %x, %y\n  ret float %r", "float")
    case(f"fadd_{flag}_same", True, "float noundef %x, float noundef %y", f"  %a = fadd {flag} float %x, %y\n  ret float %a", f"  %r = fadd {flag} float %x, %y\n  ret float %r", "float")
case("fadd_plain_freeze", True, "float noundef %x, float noundef %y", "  %a = fadd float %x, %y\n  %r = freeze float %a\n  ret float %r", "  %r = fadd float %x, %y\n  ret float %r", "float")
case("select_nnan_freeze", False, "float noundef %x, float noundef %y, i1 noundef %c", "  %a = select nnan i1 %c, float %x, float %y\n  %r = freeze float %a\n  ret float %r", "  %r = select nnan i1 %c, float %x, float %y\n  ret float %r", "float")
case("sqrt_nnan_freeze", False, X, "  %a = call nnan float @llvm.sqrt.f32(float %x)\n  %r = freeze float %a\n  ret float %r", "  %r = call nnan float @llvm.sqrt.f32(float %x)\n  ret float %r", "float")
case("sqrt_vector_nnan", False, "<2 x float> noundef %x", "  %a = call nnan <2 x float> @llvm.sqrt.v2f32(<2 x float> %x)\n  %r = freeze <2 x float> %a\n  ret <2 x float> %r", "  %r = call nnan <2 x float> @llvm.sqrt.v2f32(<2 x float> %x)\n  ret <2 x float> %r", "<2 x float>")
case("sqrt_flag_dropped", None, X, "  %r = call nnan float @llvm.sqrt.f32(float %x)\n  ret float %r", "  %r = call float @llvm.sqrt.f32(float %x)\n  ret float %r", "float")
case("sqrt_flag_changes", False, X, "  %r = call float @llvm.sqrt.f32(float %x)\n  ret float %r", "  %r = call afn float @llvm.sqrt.f32(float %x)\n  ret float %r", "float")
case("uitofp_nneg", False, "i32 noundef %x", "  %r = uitofp i32 %x to float\n  ret float %r", "  %r = uitofp nneg i32 %x to float\n  ret float %r", "float")

# -- division -----------------------------------------------------------------------------------------------
case("sdiv_poison_ahead", False, "i32 noundef %x, i32 noundef %d, i1 noundef %c", "  %p = add nsw i32 %x, 1\n  %z = icmp eq i32 %d, 0\n  br i1 %z, label %b, label %m\nm:\n  br i1 %c, label %a, label %b\na:\n  %r = sdiv i32 %p, %d\n  ret i32 %r\nb:\n  ret i32 0",
     "  %p = add nsw i32 %x, 1\n  %z = icmp eq i32 %d, 0\n  br i1 %z, label %b, label %m\nm:\n  %r = sdiv i32 %p, %d\n  br i1 %c, label %a, label %b\na:\n  ret i32 %r\nb:\n  ret i32 0", "i32")
for op in ("sdiv", "srem"):
    case(f"{op}_poison_by_minus_one", False, "i32 noundef %x", "  ret i32 0", f"  %p = add nsw i32 2147483647, 1\n  %r = {op} i32 %p, -1\n  ret i32 0", "i32")
    case(f"{op}_undef_by_minus_one", False, "i32 %x", "  ret i32 0", f"  %r = {op} i32 %x, -1\n  ret i32 0", "i32")
    case(f"{op}_literal_undef", False, "", "  ret i32 0", f"  %r = {op} i32 undef, -1\n  ret i32 0", "i32")
    case(f"{op}_poison_by_two", True, "i32 %x", "  ret i32 0", f"  %r = {op} i32 %x, 2\n  ret i32 0", "i32")
    case(f"{op}_same", True, "i32 %x, i32 %y", f"  %r = {op} i32 %x, %y\n  ret i32 %r", f"  %r = {op} i32 %x, %y\n  ret i32 %r", "i32")
    case(f"{op}_small", True, "i32 noundef %x", "  ret i32 0", f"  %a = and i32 %x, 255\n  %r = {op} i32 %a, -1\n  ret i32 0", "i32")


class Refiner(unittest.TestCase):
    """(name, is it right?, before, after). None: right, but nobody has to see it."""

    def test_cases(self):
        for name, right, before, after in CASES:
            for check in (ir_refine.check, parts.check)[:1 + (before != after)]:
                with self.subTest(name, how=check.__module__):
                    a = check(before, after, "@f")
                    self.assertIn(a.verdict, ("refines", "wrong", "undecided"), a.why)
                    if right is not None:
                        self.assertEqual(a.verdict == "refines", right, a)
        self.assertGreater(sum(right is False for _, right, _, _ in CASES), 35)

    def test_what_is_only_unknown_is_not_called_wrong(self):
        for name in ("store_partly_load_twice",):
            _, _, before, after = next(c for c in CASES if c[0] == name)
            self.assertEqual(ir_refine.check(before, after, "@f").verdict, "undecided")

    def test_llvm_takes_dereferenceable_for_noundef(self):
        """Why a rewrite that adds this promise has to be right in both readings: LLVM removes the freeze, which the refiner now calls wrong."""
        _, _, before, _ = next(c for c in CASES if c[0] == "load_deref_freeze")
        (WORK / "deref.ll").write_text(before)
        after = vec.llvm("opt", "-S", "-passes=instsimplify", WORK / "deref.ll", "-o", "-").stdout
        self.assertNotIn("freeze", after)


# -- T4-P1-5 -----------------------------------------------------------------------------------------------------------------------------

class Floats(unittest.TestCase):
    NANS = 0x7FC00001, 0x7FC00002

    def test_the_processor_keeps_the_first_nan(self):
        """So x + y and y + x are not the same bits, and `loose` is the word for not minding that."""
        for op in ("addss", "mulss"):
            (WORK / f"{op}.c").write_text("""#include <stdint.h>
uint32_t f(uint32_t a, uint32_t b) { __asm__("movd %0, %%xmm0; movd %1, %%xmm1; OP %%xmm1, %%xmm0; movd %%xmm0, %0" : "+r"(a) : "r"(b) : "xmm0", "xmm1"); return a; }""".replace("OP", op))
            vec.run(["gcc", "-O1", "-shared", "-fPIC", "-o", WORK / f"{op}.so", WORK / f"{op}.c"])
            f = ctypes.CDLL(str(WORK / f"{op}.so")).f
            f.restype = ctypes.c_uint32
            x, y = self.NANS
            self.assertEqual((f(x, y), f(y, x)), (x, y))

    def on_z3(self, loose, name):
        on = turns.OnZ3(loose)
        x, y, c = z.BitVecs("x y c", 32)
        more = [c] if name == "fma" else []
        a, b = on.ieee(name, 32, [x, y, *more]), on.ieee(name, 32, [y, x, *more])
        return solver.conclude(name, lambda: [("order", a != b)]), on.lemmas

    def on_terms(self, loose, name):
        b = Builder()
        on = turns.OnTerms(b, loose)
        x, y, c = (b.sym(n, 32) for n in "xyc")
        more = [c] if name == "fma" else []
        return on.ieee(name, 32, [x, y, *more]) is on.ieee(name, 32, [y, x, *more]), on.lemmas

    def test_the_order_of_operands(self):
        for name in ("fadd", "fmul", "fma"):
            with self.subTest(name):
                r, lemmas = self.on_z3(False, name)
                self.assertEqual((both(r), lemmas), (("sat", "sat"), set()))
                self.assertEqual(self.on_terms(False, name), (False, set()))
                r, lemmas = self.on_z3(True, name)
                self.assertTrue(r.verified)
                self.assertEqual(lemmas, {turns.COMMUTES[name]})
                self.assertEqual(self.on_terms(True, name), (True, {turns.COMMUTES[name]}))


# -- P0-5b, P0-6, P0-10a ------------------------------------------------------------------------------------------------------------------

LOOP = """target triple = "%(triple)s"
define void @f(ptr %%s, ptr %%d, i64 %%n) %(attributes)s {
entry:
  %%some = icmp ne i64 %%n, 0
  br i1 %%some, label %%loop, label %%end
loop:
  %%i = phi i64 [ 0, %%entry ], [ %%next, %%loop ]
%(body)s
  %%next = add nuw i64 %%i, 1
  %%more = icmp ult i64 %%next, %%n
  br i1 %%more, label %%loop, label %%end
end:
  ret void
}
"""
V3, ONLY_AVX2 = '"target-cpu"="x86-64-v3"', '"target-features"="+avx2"'
ELF = "x86_64-unknown-linux-gnu"
NOT = """  %at = mul i64 %i, STEP
  %p = getelementptr i8, ptr %s, i64 %at
  %x = load i8, ptr %p, align 1
  %y = xor i8 %x, -1
  %q = getelementptr i8, ptr %d, i64 %at
  store i8 %y, ptr %q, align 1"""
SPILL = NOT.replace("STEP", "1") + """
  %r = getelementptr i8, ptr %q, i64 1
  store i8 %x, ptr %r, align 1"""  # the next turn reads this one if s == d
BACK = """  %p = phi ptr [ %s, %entry ], [ %p1, %loop ]
  %q = phi ptr [ %d, %entry ], [ %q1, %loop ]
  %x = load i8, ptr %p, align 1
  %y = xor i8 %x, -1
  store i8 %y, ptr %q, align 1
  %p1 = getelementptr i8, ptr %p, i64 -1
  %q1 = getelementptr i8, ptr %q, i64 -1"""
HEAD_ASM, TAIL_ASM = "vpcmpeqb ymm1, ymm1, ymm1\n.Lround:\nvmovdqu xmm0, xmmword ptr [rdi]\nvpxor xmm2, xmm0, xmm1\n", "add rdi, 16\nadd rsi, 16\nsub rdx, 16\njne .Lround\nvzeroupper\nret\n"
NOT_ASM = HEAD_ASM + "vmovdqu xmmword ptr [rsi], xmm2\n" + TAIL_ASM  # 16 turns of NOT with a step of 1
SPILL_ASM = HEAD_ASM + "vpextrb eax, xmm0, 15\nvmovdqu xmmword ptr [rsi], xmm2\nmov byte ptr [rsi + 16], al\n" + TAIL_ASM  # right if s and d are apart


class Pixel(unittest.TestCase):
    count = 0

    def loop(self, body, triple=ELF, attributes=V3):
        Pixel.count += 1
        path = WORK / f"pixel{self.count}.ll"
        path.write_text(LOOP % {"triple": triple, "attributes": attributes, "body": body})
        return path

    def formula(self, source):
        rows = vec.look_pixels(source, "default<O3>", source.stem)
        (row,) = [r for r in rows if r["function"] == "f" and r["hook"] == vec.EARLY]
        return row["formula"], row["why"]

    def lowered(self, source, asm, formula=None, least=16):
        """(bitcode, action, why) with a plan that has this kernel for the formula of the loop"""
        formula = formula or self.formula(source)[0]
        self.assertTrue(formula)
        k = {"formula": formula, "asm": asm, "min": least, "proof": vec.TEST}
        Pixel.count += 1
        name = f"{source.stem}.{self.count}"  # a log of its own
        out, said = vec.rewrite(source, "default<O3>", name, vec.plan(name, (), [k]))
        rows = [(action, why) for _, action, why in said["f"]]  # one for each place in the pipeline where it was tried
        return out, *(("lowered", "") if ("lowered", "") in rows else rows[0])

    def results(self, source, out, *cases):
        """What the loop does alone, and with the kernel, for (start of s, start of d, n) in 300 bytes"""
        plain = source.with_suffix(".plain.bc")
        vec.llvm("opt", "-passes=default<O3>", source, "-o", plain)
        rows = []
        for x in (plain, out):
            f = ctypes.CDLL(str(vec.library(x))).f
            f.restype, f.argtypes = None, [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
            got = []
            for s, d, n in cases:
                mem = ctypes.create_string_buffer(bytes(k * 37 % 251 for k in range(300)), 300)
                f(ctypes.addressof(mem) + s, ctypes.addressof(mem) + d, n)
                got.append(mem.raw)
            rows.append(got)
        return rows

    def test_a_turn_that_reads_what_the_last_one_wrote(self):
        """d[i] = ~s[i]; d[i + 1] = s[i]. The guard let s == d pass, whatever a turn writes behind its own place."""
        source = self.loop(SPILL)
        out, action, why = self.lowered(source, SPILL_ASM)
        self.assertEqual((action, why), ("lowered", ""))
        a, b = self.results(source, out, (0, 150, 100), (150, 0, 100), (0, 0, 100), (7, 7, 16), (0, 0, 15))
        self.assertEqual(a, b)

    def test_in_place(self):
        """Without such a write s == d is fine, and still fast."""
        source = self.loop(NOT.replace("STEP", "1"))
        out, action, why = self.lowered(source, NOT_ASM)
        self.assertEqual((action, why), ("lowered", ""))
        a, b = self.results(source, out, (0, 150, 100), (0, 0, 100), (0, 1, 100), (1, 0, 100))
        self.assertEqual(a, b)
        ir = vec.body(vec.text(out), "f")
        self.assertRegex(ir, r"icmp eq ptr %[\w.]+, %[\w.]+\n")
        self.assertNotRegex(vec.body(vec.text(self.lowered(self.loop(SPILL), SPILL_ASM)[0]), "f"), r"icmp eq ptr %[\w.]+, %[\w.]+\n")

    def test_pointers_that_move_backwards(self):
        formula, why = self.formula(self.loop(BACK))
        self.assertEqual((formula, why), ("", "a pointer that moves backwards"))

    def test_sizes_that_wrap_around(self):
        """2^60 turns of 16 bytes are 0 bytes modulo 2^64, and nothing overlaps with 0 bytes."""
        most = 1 << 50
        source = self.loop(NOT.replace("STEP", "16"))
        out, action, why = self.lowered(source, "ret")
        self.assertEqual((action, why), ("lowered", ""))
        ir = vec.body(vec.text(out), "f")
        (turns_,) = re.findall(rf"(%[\w.]+) = (?:tail )?call i64 @llvm\.umin\.i64\(i64 [^,]+, i64 {most}\)", ir)
        t = z.BitVec("t", 64)
        self.assertRegex(ir, rf"shl [\w ]*i64 {turns_}, 4|(%[\w.]+) = add [\w ]*i64 {turns_}, -1")  # the size is made of the smaller number
        for step in (1, 16, 4096):
            size = lambda n: z.ZeroExt(64, n) * step + 4096 * 8 >= z.BitVecVal(1 << 64, 128)  # noqa: B023,E731
            self.assertEqual(both(solver.conclude("size", lambda: [("fits", z.And(z.ULE(t, most), size(t)))])), ("unsat", "unsat"))
            if step > 1:
                self.assertEqual(both(solver.conclude("size", lambda: [("any number of turns", size(t))])), ("sat", "sat"))
        for step, why in ((4096, ""), (4097, "a pointer that moves too far in a turn"), ((1 << 62), "a pointer that moves too far in a turn")):
            self.assertEqual(self.formula(self.loop(NOT.replace("STEP", str(step))))[1], why)

    def test_other_systems(self):
        """The kernel takes its arguments in rdi, rsi and rdx, and its section is one of ELF."""
        for triple in ("x86_64-pc-windows-msvc", "x86_64-pc-windows-gnu", "x86_64-apple-macosx14.0.0", "x86_64-pc-windows-msvc-elf"):
            with self.subTest(triple):
                source = self.loop(NOT.replace("STEP", "1"), triple)
                out, action, why = self.lowered(source, NOT_ASM, self.formula(self.loop(NOT.replace("STEP", "1")))[0])
                self.assertEqual(action, "skipped", why)
                self.assertIn("not a target with ELF", why)
                self.assertNotIn("evis_pixel_", vec.text(out))

    def test_instructions_that_the_function_may_not_use(self):
        """The assembler takes them all, and only AVX2 was asked for."""
        source = self.loop(NOT.replace("STEP", "1"), attributes=ONLY_AVX2)
        formula = self.formula(source)[0]
        known = {"shrx rax, rax, rcx": "bmi2", "pext rax, rax, rcx": "bmi2", "andn rax, rax, rcx": "bmi", "vfmadd213ps ymm3, ymm4, ymm5": "fma", "vpclmulqdq xmm3, xmm3, xmm3, 0": "pclmul",
                 "vgf2p8affineqb ymm3, ymm3, ymm3, 0": "gfni", "adcx rax, rcx": "adx"}
        allowed = [None, *known]
        for more in allowed:
            with self.subTest(more):
                asm = NOT_ASM.replace("vzeroupper", (more or "nop") + "\nvzeroupper")
                _, action, why = self.lowered(source, asm, formula)
                self.assertEqual((action, why), ("lowered", "") if more is None else ("skipped", "the function is not compiled for all instructions of the kernel"))
                if more:
                    _, action, why = self.lowered(self.loop(NOT.replace("STEP", "1"), attributes=f'"target-features"="+avx2,+{known[more]}"'), asm, formula)
                    self.assertEqual((action, why), ("lowered", ""))

    def test_instructions_that_nobody_knows(self):
        source = self.loop(NOT.replace("STEP", "1"))
        formula = self.formula(source)[0]
        for more in ("vpaddd zmm3, zmm3, zmm3", "vpaddb ymm17, ymm3, ymm3", "vpaddd ymm3 {k1}, ymm3, ymm3", "vpaddd ymm3, ymm3, dword ptr [rdi]{1to8}", "vpermb ymm3, ymm3, ymm3", "vpermq ymm3, ymm3, ymm4",
                     "vpbroadcastb ymm3, eax", "vpsllw ymm3, ymmword ptr [rdi], 3", "cpuid", "syscall", "rep movsb", "mov r17, rax", ".byte 0x62", ".incbin \"x\"", "nop; vpternlogd ymm3, ymm3, ymm3, 1",
                     "x: vpopcntb ymm3, ymm3", "VPADDD ZMM3, ZMM3, ZMM3"):
            with self.subTest(more):
                out, action, why = self.lowered(source, NOT_ASM.replace("vzeroupper", more + "\nvzeroupper"), formula)
                self.assertEqual(action, "skipped")
                self.assertIn("something that is not known", why)
                self.assertNotIn("evis_pixel_", vec.text(out))


# -- P0-8 ------------------------------------------------------------------------------------------------------------------------------------

PUSH_RS = """#![crate_type = "lib"]
#![allow(static_mut_refs, internal_features)]
#[repr(C)] pub struct Buf { cap: usize, at: *mut u32, len: usize, seen: u32 }
extern "C" { fn grow4(v: *mut Buf); fn publish(v: *mut Buf); fn fill(v: *mut Buf); }
static mut SHARED: Buf = Buf { cap: 0, at: 4 as *mut u32, len: 0, seen: 0 };
#[no_mangle] pub static mut SEEN: u32 = 0;
macro_rules! push { ($p:ident, $n:ident, $v:expr, $x:ident, $s:ident, $($more:tt)*) => { for i in 0..$n {
    let $x = *$p.add(i) as u32; let l = $v.len; let $s = $v.seen; if l == $v.cap { grow4(&raw mut $v) } *$v.at.add(l) = $x; $v.len = l + 1; $($more)* } } }
// `seen` is written in some turns only. Whoever got the address may write it too, from another thread, as long as this one does not.
#[no_mangle] pub unsafe extern "C" fn escaped(p: *const u8, n: usize) { let mut v = Buf { cap: 0, at: 4 as *mut u32, len: 0, seen: 0 }; publish(&raw mut v); push!(p, n, v, x, s, if x == 200 { v.seen = s | 1; }); publish(&raw mut v); }
#[no_mangle] pub unsafe extern "C" fn global(p: *const u8, n: usize) { push!(p, n, SHARED, x, s, if x == 200 { SHARED.seen = s | 1; }); }
#[no_mangle] pub unsafe extern "C" fn pointer(p: *const u8, n: usize, v: *mut Buf) { push!(p, n, (*v), x, s, if x == 200 { (*v).seen = s | 1; }); }
// Written in every turn: then the write at the end is nothing new.
#[no_mangle] pub unsafe extern "C" fn always(p: *const u8, n: usize, v: *mut Buf) { push!(p, n, (*v), x, s, (*v).seen = s ^ x;); }
#[no_mangle] pub unsafe extern "C" fn plain(p: *const u8, n: usize, v: *mut Buf) { push!(p, n, (*v), x, _s,); }
"""


class Prefix(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        d = WORK / "prefix"
        d.mkdir()
        (d / "push.rs").write_text(PUSH_RS)
        cls.source = vec.bitcode(d / "push.rs")
        out = d / "out.ll"
        vec.llvm("opt", "-S", f"-load-pass-plugin={PLUGIN}", "-passes=default<O3>,verify", cls.source, "-o", out, env={"EVIS_VEC_PREFIX": 1, "EVIS_LOG": d / "log"})
        cls.ir = out.read_text()
        cls.log = (d / "log").read_text() if (d / "log").exists() else ""

    def fast(self, name):
        return re.search(rf"^define [^\n]*@{name}\.evis\.fast.*?^}}", self.ir, re.M | re.S)

    def test_a_field_that_only_some_turns_write(self):
        for name in ("escaped", "global", "pointer"):
            with self.subTest(name):
                self.assertIsNone(self.fast(name))

    def test_a_field_that_every_turn_writes(self):
        for name in ("always", "plain"):
            with self.subTest(name):
                self.assertIsNotNone(self.fast(name), self.log)


if __name__ == "__main__":
    unittest.main(verbosity=2)

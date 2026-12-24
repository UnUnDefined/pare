#!/usr/bin/env python3
"""The ten P0 findings of the Layer 1 audit (F-01 to F-10), as LLVM IR that goes through the real `opt` and the real libevis.so, and then
through everybody who judges a contract: verify.py with Bitwuzla and Z3, noundef_gate.py, and independent_smt.py.

    pare_slot.py --slots 1 -- python3 -B tools/test_evis_tcb_layer1_soundness.py [-v] [Class[.test]] ...
    pare_slot.py --slots 1 -- env EVIS_TCB_ASAN=1 python3 -B tools/test_evis_tcb_layer1_soundness.py       with ASan and UBSan in the plugin
    python3 -B tools/test_evis_tcb_layer1_soundness.py --survey [name ...]                                 a table of who says what, no test

    EVIS_TCB_PLUGIN=FILE    another build of the plugin, an old one for example, to see what it got wrong

There are two kinds of cases, hand-written against the LangRef and not derived from anything Pare says:

    Panic   a function that panics on a condition. `right` says whether LLVM's rules make the panic impossible. If they do not, nobody may
            prove that it cannot happen.
    Swap    two functions. `right` says whether the second may stand in for the first. If it may not, nobody may prove that it does.

Every wrong case has a right one next to it that differs in little, so that refusing everything does not pass for being right.
"""
import copy
import functools
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import NamedTuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from pare_alive2 import noundef_gate, pipeline  # noqa: E402
from pare_contract import hacks, independent_smt, laws, region, schema, verify  # noqa: E402

PLUGIN = ROOT / "llvm-plugin"
ASAN = os.environ.get("EVIS_TCB_ASAN") == "1"
FINDINGS = [f"F-{i:02}" for i in range(1, 11)]

# -- the cases ----------------------------------------------------------------------------------------------------------------------------


class Panic(NamedTuple):
    finding: str
    name: str
    right: bool
    ir: str
    why: str = ""


class Swap(NamedTuple):
    finding: str
    name: str
    right: bool
    orig: str
    repl: str
    why: str = ""


CASES = []
HEAD = """target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"
"""
DECLS = """
declare void @panic() noreturn cold
declare void @panic_with(ptr) noreturn cold
declare i32 @llvm.ctlz.i32(i32, i1)
declare i32 @llvm.cttz.i32(i32, i1)
declare i32 @llvm.abs.i32(i32, i1)
declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1)
declare void @llvm.memmove.p0.p0.i64(ptr, ptr, i64, i1)
declare void @llvm.memcpy.p0.p0.i128(ptr, ptr, i128, i1)
"""


def module(ir):
    """With the declarations that it uses."""
    used = set(re.findall(r"@([\w.]+)", ir))
    return HEAD + "\n".join(x for x in DECLS.splitlines() if x and re.search(r"@([\w.]+)", x)[1] in used) + "\n" + ir


def panic(finding, name, right, params, body, why="", more=""):
    """`body` computes %bad, on which the function panics."""
    CASES.append(Panic(finding, name, right, f"""{more}
define i8 @f({params}) {{
entry:
{body}
  br i1 %bad, label %panic, label %ok
panic:
  call void @panic()
  unreachable
ok:
  ret i8 0
}}
""", why))


def swap(finding, name, right, orig, repl, why=""):
    CASES.append(Swap(finding, name, right, orig, repl, why))


def f(result, params, body):
    return f"define {result} @f({params}) {{\n{body}\n}}\n"


# F-01: `select a, b, false` hides poison of b, `and a, b` does not, and neither hides poison of a.

_store = "  %z = zext i1 {} to i8\n  store i8 %z, ptr %out\n  ret void"
_x = "i1 noundef %x, ptr noundef %out"
_hidden = "  %y = select i1 %x, i1 false, i1 poison\n"
_zero, _one = (f("void", _x, f"  store i8 {i}, ptr %out\n  ret void") for i in (0, 1))
swap("F-01", "store_and_poison", False, _zero, f("void", _x, _hidden + "  %r = and i1 %x, %y\n" + _store.format("%r")), "x = 0 stores poison")
swap("F-01", "store_or_poison", False, _one, f("void", _x, "  %y = select i1 %x, i1 poison, i1 true\n  %r = or i1 %x, %y\n" + _store.format("%r")), "x = 1 stores poison")
swap("F-01", "select_poison_cond", False, _zero, f("void", _x, _hidden + "  %s = select i1 %y, i1 %x, i1 false\n" + _store.format("%s")), "a select on poison is poison")
swap("F-01", "return_and_poison", False, f("i1", "i1 noundef %x", "  ret i1 false"), f("i1", "i1 noundef %x", _hidden + "  %r = and i1 %y, %x\n  ret i1 %r"))
swap("F-01", "poison_not_taken", True, _zero, f("void", _x, _hidden + "  %s = select i1 %x, i1 %y, i1 false\n" + _store.format("%s")), "where x = 1, y is false, and elsewhere it is not looked at")
swap("F-01", "poison_not_taken_or", True, _one, f("void", _x, "  %y = select i1 %x, i1 poison, i1 true\n  %s = select i1 %x, i1 true, i1 %y\n" + _store.format("%s")))
panic("F-01", "freeze_and_hidden", False, "i1 noundef %x", _hidden + "  %r = and i1 %x, %y\n  %bad = freeze i1 %r")
_wraps = "  %full = icmp eq i8 %a, -1\n  %w = add nuw i8 %a, 1\n  %z = icmp eq i8 %w, 7\n"
panic("F-01", "freeze_and_wraps", False, "i8 noundef %a", _wraps + "  %n = xor i1 %full, true\n  %r = and i1 %n, %z\n  %f = freeze i1 %r\n  %bad = and i1 %full, %f", "255 + 1 is poison, also next to a false one")
panic("F-01", "freeze_and_does_not_wrap", True, "i8 noundef %a", _wraps.replace(" nuw", "") + "  %n = xor i1 %full, true\n  %r = and i1 %n, %z\n  %f = freeze i1 %r\n  %bad = and i1 %full, %f")
_looks = """
define i8 @f(i1 noundef %x, i8 noundef %a) {{
entry:
  %w = add nuw i8 %a, 1
  %z = icmp eq i8 %w, 7
  %s = {}
  br i1 %s, label %ok, label %next
next:
  %bad = icmp eq i8 %a, -1
  br i1 %bad, label %panic, label %ok
panic:
  call void @panic()
  unreachable
ok:
  ret i8 0
}}
"""
CASES.append(Panic("F-01", "branch_on_a_select", False, _looks.format("select i1 %x, i1 %z, i1 false"), "where x is 0 nobody has looked at 255 + 1"))
CASES.append(Panic("F-01", "branch_on_both", True, _looks.format("select i1 %z, i1 %x, i1 false"), "here everybody has"))
CASES.append(Panic("F-01", "branch_under_the_same", True, """
define i8 @f(i1 noundef %x, i1 noundef %y) {
entry:
  br i1 %x, label %a, label %m
a:
  br label %m
m:
  %p = phi i1 [ undef, %entry ], [ false, %a ]
  br i1 %x, label %b, label %ok
b:
  br i1 %p, label %panic, label %ok
panic:
  call void @panic()
  unreachable
ok:
  ret i8 0
}
""", "the undefined value is only looked at where it is not there: conditions of paths may say so"))

# F-02: a term may be simplified only if what could make it poison is still said.

panic("F-02", "freeze_select_poison_cond", False, "i8 noundef %a", "  %s = select i1 poison, i8 %a, i8 %a\n  %f = freeze i8 %s\n  %bad = icmp ne i8 %f, %a", "a select on poison is poison")
panic("F-02", "freeze_select_poison_cond_sum", False, "i8 noundef %a", "  %b = add i8 %a, 1\n  %s = select i1 poison, i8 %b, i8 %b\n  %f = freeze i8 %s\n  %bad = icmp ne i8 %f, %b", "the same, and the arms are no argument")
swap("F-02", "return_select_poison_cond", False, f("i8", "i8 noundef %a", "  ret i8 %a"), f("i8", "i8 noundef %a", "  %s = select i1 poison, i8 %a, i8 %a\n  ret i8 %s"))
panic("F-02", "freeze_select_equal_arms", True, "i8 noundef %a, i1 noundef %c", "  %s = select i1 %c, i8 %a, i8 %a\n  %f = freeze i8 %s\n  %bad = icmp ne i8 %f, %a")
panic("F-02", "freeze_and_false_poison", False, "i8 noundef %a", "  %s = and i1 false, poison\n  %bad = freeze i1 %s")
panic("F-02", "freeze_or_true_poison", False, "i8 noundef %a", "  %s = or i1 true, poison\n  %t = freeze i1 %s\n  %bad = xor i1 %t, true")
panic("F-02", "freeze_and_false", True, "i1 noundef %a", "  %s = and i1 false, %a\n  %bad = freeze i1 %s")
_x8 = "i8 noundef %x"
_same = f("i8", _x8, "  ret i8 %x")
_nneg = "  %z = zext nneg i8 %x to i32\n  %t = trunc i32 %z to i8\n"
swap("F-02", "trunc_zext_nneg", False, _same, f("i8", _x8, _nneg + "  ret i8 %t"), "poison where x is negative")
swap("F-02", "trunc_zext", True, _same, f("i8", _x8, _nneg.replace("nneg ", "") + "  ret i8 %t"))
swap("F-02", "trunc_zext_nneg_of_a_small_one", True, f("i8", _x8, "  %m = and i8 %x, 127\n  ret i8 %m"), f("i8", _x8, "  %m = and i8 %x, 127\n" + _nneg.replace("%x", "%m") + "  ret i8 %t"))
panic("F-02", "freeze_trunc_zext_nneg", False, _x8, _nneg + "  %f = freeze i8 %t\n  %bad = icmp ne i8 %f, %x")
for _name, _inst, _value, _w in (("add_nuw", "add nuw i8 255, 1", 0, 8), ("sub_nsw", "sub nsw i8 -128, 1", 127, 8), ("mul_nuw", "mul nuw i8 16, 16", 0, 8), ("shl_nuw", "shl nuw i8 255, 1", 254, 8),
                                 ("lshr_exact", "lshr exact i8 3, 1", 1, 8), ("or_disjoint", "or disjoint i8 1, 1", 1, 8), ("zext_nneg", "zext nneg i8 -1 to i16", 255, 16),
                                 ("trunc_nuw", "trunc nuw i16 256 to i8", 0, 8), ("trunc_nsw", "trunc nsw i16 128 to i8", 128, 8), ("icmp_samesign", "icmp samesign ult i8 -1, 1", 0, 1)):
    _t = f"i{_w}"
    swap("F-02", f"constant_{_name}", False, f(_t, _x8, f"  ret {_t} {_value}"), f(_t, _x8, f"  %c = {_inst}\n  ret {_t} %c"), "poison, whatever the bits are")
    panic("F-02", f"freeze_constant_{_name}", False, _x8, f"  %c = {_inst}\n  %f = freeze {_t} %c\n  %bad = icmp ne {_t} %f, {_value}")
swap("F-02", "constant_add_nuw_that_fits", True, f("i8", _x8, "  ret i8 3"), f("i8", _x8, "  %c = add nuw i8 1, 2\n  ret i8 %c"))
swap("F-02", "constant_shift_exact_that_fits", True, f("i8", _x8, "  ret i8 2"), f("i8", _x8, "  %c = lshr exact i8 4, 1\n  ret i8 %c"))
panic("F-02", "freeze_constant_expression", False, _x8, "  %f = freeze i64 add nuw (i64 ptrtoint (ptr @g to i64), i64 -1)\n  %bad = icmp ne i64 %f, add (i64 ptrtoint (ptr @g to i64), i64 -1)", "an address and 2^64 - 1 wrap", "@g = external global i8\n")
panic("F-02", "freeze_constant_expression_plain", True, _x8, "  %f = freeze i64 add (i64 ptrtoint (ptr @g to i64), i64 -1)\n  %bad = icmp ne i64 %f, add (i64 ptrtoint (ptr @g to i64), i64 -1)", "", "@g = external global i8\n")
panic("F-02", "freeze_fcmp_true", False, "float noundef %x", "  %c = fcmp nnan true float %x, 0.0\n  %f = freeze i1 %c\n  %bad = xor i1 %f, true", "poison for a NaN")

# F-03: poison of a vector is poison of one lane.

_lane = """
define i8 @f(i32 noundef %x, i32 noundef %y, i32 noundef %idx) {{
entry:
  %is = icmp eq i32 %idx, {}
  br i1 %is, label %do, label %ok
do:
  %one = add nuw i32 %y, 1
  %v0 = insertelement <2 x i32> poison, i32 %x, i32 0
  %v1 = insertelement <2 x i32> %v0, i32 %one, i32 1
  %e = extractelement <2 x i32> %v1, i32 %idx
  %z = icmp eq i32 %e, 0
  br i1 %z, label %ok, label %next
next:
  %bad = icmp eq i32 %y, -1
  br i1 %bad, label %panic, label %ok
panic:
  call void @panic()
  unreachable
ok:
  ret i8 0
}}
"""
CASES.append(Panic("F-03", "extract_the_other_lane", False, _lane.format(0), "only %x is looked at, so y + 1 may wrap"))
CASES.append(Panic("F-03", "extract_this_lane", True, _lane.format(1), "y + 1 is looked at, and it does not wrap"))
_cast = """
define i8 @f(i16 noundef %x, i16 noundef %y) {{
entry:
  %one = add nuw i16 %y, 1
  %v0 = insertelement <3 x i16> <i16 poison, i16 7, i16 poison>, i16 %x, i32 0
  %v1 = insertelement <3 x i16> %v0, i16 %one, i32 2
  %w = bitcast <3 x i16> %v1 to <2 x i24>
  %e = extractelement <2 x i24> %w, i32 {}
  %z = icmp eq i24 %e, 0
  br i1 %z, label %ok, label %next
next:
  %bad = icmp eq i16 %y, -1
  br i1 %bad, label %panic, label %ok
panic:
  call void @panic()
  unreachable
ok:
  ret i8 0
}}
"""
CASES.append(Panic("F-03", "bitcast_the_other_lane", False, _cast.format(0), "the first 24 bits are %x and half of the 7"))
CASES.append(Panic("F-03", "bitcast_this_lane", True, _cast.format(1), "the other 24 bits have y + 1 in them"))
panic("F-03", "extract_past_the_end", False, "<2 x i8> noundef %v, i32 noundef %i", "  %e = extractelement <2 x i8> %v, i32 %i\n  %f = freeze i8 %e\n  %a = extractelement <2 x i8> %v, i32 0\n  %b = extractelement <2 x i8> %v, i32 1\n"
      "  %p = icmp ne i8 %f, %a\n  %q = icmp ne i8 %f, %b\n  %bad = and i1 %p, %q", "poison if the index is no lane")
panic("F-03", "extract_inside", True, "<2 x i8> noundef %v, i32 noundef range(i32 0, 2) %i", "  %e = extractelement <2 x i8> %v, i32 %i\n  %f = freeze i8 %e\n  %a = extractelement <2 x i8> %v, i32 0\n  %b = extractelement <2 x i8> %v, i32 1\n"
      "  %p = icmp ne i8 %f, %a\n  %q = icmp ne i8 %f, %b\n  %bad = and i1 %p, %q")

# F-04: a division by zero is undefined, and in SMT-LIB it is a number.

_xy = "i32 noundef %x, i32 noundef %y"


def divides(test, instead, op):
    return f"define i32 @f({_xy}) {{\nentry:\n{test}\n  br i1 %z, label %zero, label %div\nzero:\n  ret i32 {instead}\ndiv:\n  %q = {op} i32 %x, %y\n  ret i32 %q\n}}\n"


_is0 = "  %z = icmp eq i32 %y, 0"
_over = "  %m = icmp eq i32 %x, -2147483648\n  %n = icmp eq i32 %y, -1\n  %z = and i1 %m, %n"
_bare = "  %q = {} i32 %x, %y\n  ret i32 %q"
swap("F-04", "udiv_by_zero", False, divides(_is0, -1, "udiv"), f("i32", _xy, _bare.format("udiv")), "bvudiv(x, 0) is -1")
swap("F-04", "urem_by_zero", False, divides(_is0, "%x", "urem"), f("i32", _xy, _bare.format("urem")), "bvurem(x, 0) is x")
swap("F-04", "srem_by_zero", False, divides(_is0, "%x", "srem"), f("i32", _xy, _bare.format("srem")), "bvsrem(x, 0) is x")
swap("F-04", "sdiv_too_large", False, divides(_over, -2147483648, "sdiv"), f("i32", _xy, _bare.format("sdiv")), "2^31 is no i32. bvsdiv gives -2^31")
swap("F-04", "srem_too_large", False, divides(_over, 0, "srem"), f("i32", _xy, _bare.format("srem")), "undefined as well, bvsrem gives 0")
swap("F-04", "udiv_as_before", True, f("i32", _xy, _bare.format("udiv")), divides(_is0, 5, "udiv"), "the first one has already divided by it")
swap("F-04", "udiv_by_a_number", True, f("i32", _xy, "  %q = udiv i32 %x, 8\n  ret i32 %q"), f("i32", _xy, "  %q = lshr i32 %x, 3\n  ret i32 %q"))
swap("F-04", "shift_to_udiv_by_a_number", True, f("i32", _xy, "  %q = lshr i32 %x, 3\n  ret i32 %q"), f("i32", _xy, "  %q = udiv i32 %x, 8\n  ret i32 %q"))
_after = "  %q = {} i32 %x, %y\n  %a = icmp eq i32 %x, -2147483648\n  %b = icmp eq i32 %y, -1\n  %over = and i1 %a, %b\n  %zero = icmp eq i32 %y, 0\n  %bad = {}"
panic("F-04", "zero_after_a_division", True, _xy, _after.format("udiv", "or i1 %zero, false"))
panic("F-04", "too_large_after_a_division", True, _xy, _after.format("sdiv", "or i1 %over, %zero"))
panic("F-04", "too_large_after_an_unsigned_one", False, _xy, _after.format("udiv", "or i1 %over, %zero"), "0x80000000 / 0xffffffff is fine without a sign")

# F-05: nuw and nusw of a GEP are about each index, each product and each sum.

_gep = "  %q = getelementptr {} {}, ptr null, {}\n  %e = getelementptr {}, ptr null, {}\n  %f = freeze ptr %q\n  %bad = icmp ne ptr %f, %e"


def gep(name, right, params, flags, ty, idx, why=""):
    panic("F-05", name, right, params, _gep.format(flags, ty, idx, ty, idx), why)


gep("gep_nuw_i32_neg", False, "i32 noundef %i", "nuw", "i8", "i32 %i", "a negative index is poison")
gep("gep_nuw_i32", True, "i32 noundef range(i32 0, 100) %i", "nuw", "i8", "i32 %i")
gep("gep_nuw_i64", True, "i64 noundef %i", "nuw", "i8", "i64 %i", "0 + i never wraps")
gep("gep_nuw_i128", False, "i128 noundef %i", "nuw", "i8", "i128 %i", "2^64 does not fit into an index")
gep("gep_nusw_i128", False, "i128 noundef %i", "nusw", "i8", "i128 %i", "2^64 does not fit into an index")
gep("gep_nuw_i128_fits", True, "i128 noundef range(i128 0, 100) %i", "nuw", "i8", "i128 %i")
gep("gep_nuw_add_wrap", False, "i64 noundef %i", "nuw", "[4 x i8]", "i64 %i, i64 5", "(2^62 - 1) * 4 + 5 wraps in the sum")
gep("gep_nuw_add_fits", True, "i64 noundef range(i64 0, 100) %i", "nuw", "[4 x i8]", "i64 %i, i64 5")
gep("gep_nuw_two_indices", False, "i64 noundef %i, i64 noundef %j", "nuw", "[4 x i8]", "i64 %i, i64 %j")
gep("gep_nusw_two_indices", False, "i64 noundef %i, i64 noundef %j", "nusw", "[4 x i8]", "i64 %i, i64 %j")
gep("gep_nuw_two_indices_fit", True, "i64 noundef range(i64 0, 100) %i, i64 noundef range(i64 0, 100) %j", "nuw", "[4 x i8]", "i64 %i, i64 %j")
gep("gep_nuw_same_index_twice", False, "i64 noundef %i", "nuw", "[4 x i8]", "i64 %i, i64 %i", "4i can fit where 4i + i does not")
_loaded = "  %q = getelementptr {}i8, ptr %p, i128 %i\n  %v = load i8, ptr %q\n  %bad = icmp ugt i128 %i, 18446744073709551615"
panic("F-05", "wide_index_of_a_load", True, "ptr noundef %p, i128 noundef %i", _loaded.format("nuw "), "the address would be poison")
panic("F-05", "wide_index_of_a_load_without_nuw", False, "ptr noundef %p, i128 noundef %i", _loaded.format(""))

# F-06: an argument that breaks a promise is poison in the function that was called, whoever made the promise.


def called(name, right, ty, promise, at_call, why=""):
    params, body = f"{ty} noundef %x", f"  %r = call {ty} @h({ty} {at_call} %x)\n  %bad = icmp ne {ty} %r, %x"
    panic("F-06", name, right, params, body, why, f"define internal {ty} @h({ty} {promise} %a) {{\n  %f = freeze {ty} %a\n  ret {ty} %f\n}}\n")


called("dereferenceable", False, "ptr", "dereferenceable(4)", "")
called("dereferenceable_noundef", True, "ptr", "noundef dereferenceable(4)", "")
called("dereferenceable_or_null", False, "ptr", "dereferenceable_or_null(4)", "")
called("range_at_the_call", False, "i32", "", "range(i32 0, 10)")
called("range_noundef_at_the_call", True, "i32", "", "noundef range(i32 0, 10)")
called("nonnull_at_the_call", False, "ptr", "", "nonnull")
called("align_at_the_call", False, "ptr", "", "align 8")
called("dereferenceable_at_the_call", False, "ptr", "", "dereferenceable(4)")
called("nothing_promised", True, "i32", "", "")
panic("F-06", "range_two_calls_up", False, "i32 noundef %x", "  %r = call i32 @g(i32 range(i32 0, 10) %x)\n  %bad = icmp ne i32 %r, %x", "",
      "define internal i32 @h(i32 %a) {\n  %f = freeze i32 %a\n  ret i32 %f\n}\ndefine internal i32 @g(i32 %a) {\n  %r = call i32 @h(i32 %a)\n  ret i32 %r\n}\n")

# F-07: a pointer that is not what it promises to be is poison, and that is undefined behaviour only with noundef.


def reads(attributes):
    return f("i8", f"ptr {attributes} %p, i1 noundef %c", "entry:\n  br i1 %c, label %do, label %skip\ndo:\n  %v = load i8, ptr %p\n  ret i8 %v\nskip:\n  ret i8 0"), \
        f("i8", f"ptr {attributes} %p, i1 noundef %c", "  %v = load i8, ptr %p\n  %r = select i1 %c, i8 %v, i8 0\n  ret i8 %r")


swap("F-07", "read_ahead", False, *reads("dereferenceable(16)"), "p may be null as long as c is false")
swap("F-07", "read_ahead_noundef", True, *reads("noundef nofree dereferenceable(16)"))
swap("F-07", "read_ahead_or_null", False, *reads("noundef dereferenceable_or_null(16)"), "p may be null")

# F-08: what makes these poison or undefined is said by the second operand, or by the name.


def counts(op, flag, before="", x="%x"):
    return f("i32", "i32 noundef %x", f"{before}  %r = call i32 @llvm.{op}.i32(i32 {x}, i1 {flag})\n  ret i32 %r")


for _op, _w in (("ctlz", 0), ("cttz", 0), ("abs", -2147483648)):
    swap("F-08", f"{_op}_poison", False, counts(_op, "false"), counts(_op, "true"), f"poison for {_w}")
    swap("F-08", f"{_op}_poison_gone", True, counts(_op, "true"), counts(_op, "false"))
    _other = f"  %z = icmp eq i32 %x, {_w}\n  br i1 %z, label %a, label %b\na:\n  ret i32 {32 if _w == 0 else _w}\nb:\n"
    swap("F-08", f"{_op}_poison_not_met", True, counts(_op, "false"), counts(_op, "true", "entry:\n" + _other))
swap("F-08", "ctlz_never_zero", True, counts("ctlz", "false", "  %o = or i32 %x, 1\n", "%o"), counts("ctlz", "true", "  %o = or i32 %x, 1\n", "%o"))
_copy = "  call void @llvm.{}.p0.p0.i64(ptr %d, ptr %s, i64 {}, i1 false)\n  ret void"
_ds = "ptr noundef %d, ptr noundef %s"
for _n in (1, 8, 24):
    swap("F-08", f"memmove_to_memcpy_{_n}", _n == 1, f("void", _ds, _copy.format("memmove", _n)), f("void", _ds, _copy.format("memcpy", _n)), "undefined where they overlap" if _n > 1 else "one byte cannot overlap halfway")
swap("F-08", "memcpy_to_memmove", True, f("void", _ds, _copy.format("memcpy", 8)), f("void", _ds, _copy.format("memmove", 8)))
swap("F-08", "memcpy_to_itself", True, f("void", _ds, _copy.format("memcpy", 8)), f("void", _ds, _copy.format("memcpy", 8)))
_apart = "  call void @llvm.{}.p0.p0.i64(ptr %d, ptr %s, i64 8, i1 false)\n  %a = ptrtoint ptr %d to i64\n  %b = ptrtoint ptr %s to i64\n  %m = sub i64 %a, %b\n  %bad = icmp eq i64 %m, {}"
panic("F-08", "overlap_after_memcpy", True, _ds, _apart.format("memcpy", 7))
panic("F-08", "equal_after_memcpy", False, _ds, _apart.format("memcpy", 0), "a copy onto itself is allowed")
panic("F-08", "overlap_after_memmove", False, _ds, _apart.format("memmove", 7))

# F-09: a panic is something that happens, `unreachable` is something that does not.


def leaves(path, before="", x="i32 noundef %x"):
    return f("i32", x, f"entry:\n{before}  %neg = icmp slt i32 %x, 0\n  br i1 %neg, label %bad, label %ok\nbad:\n{path}  unreachable\nok:\n  ret i32 %x")


_panics = "  call void @panic()\n"
_slot = "  %a = alloca i32\n"
_message = "  store {}i32 1, ptr %a\n  call void @{}(ptr %a)\n"
swap("F-09", "panic_to_unreachable", False, leaves(_panics), leaves(""), "the panic is gone, and anything may happen in its place")
swap("F-09", "unreachable_to_anything", True, leaves(""), f("i32", "i32 noundef %x", "  ret i32 %x"))
swap("F-09", "panic_to_panic", True, leaves(_panics), leaves(_panics))
swap("F-09", "maybe_a_panic", False, leaves(_panics, x="i32 noundef %x, i1 noundef %c"),
     leaves("  br i1 %c, label %p, label %u\np:\n  call void @panic()\n  unreachable\nu:\n", x="i32 noundef %x, i1 noundef %c"), "one way is a panic, the other is not")
swap("F-09", "volatile_on_the_way", False, leaves(_panics), leaves("  store volatile i32 1, ptr %a\n" + _panics, _slot), "somebody wants to see that store")
swap("F-09", "volatile_read_on_the_way", False, leaves(_panics), leaves("  %v = load volatile i32, ptr %a\n" + _panics, _slot))
_known = "ptr noundef %out, i32 noundef %x"
swap("F-09", "a_store_that_others_see", False, leaves(_panics, _slot + "  store ptr %a, ptr %out\n", _known), leaves("  store i32 1, ptr %a\n" + _panics, _slot + "  store ptr %a, ptr %out\n", _known), "who catches the panic knows where a is")
panic("F-09", "after_unreachable", True, "i32 noundef %x", "  %neg = icmp slt i32 %x, 0\n  br i1 %neg, label %u, label %go\nu:\n  unreachable\ngo:\n  %bad = icmp eq i32 %x, -5")

# F-10: a cycle with two ways in is no loop to LLVM, and must not be taken for a straight line.

_after_loop = """loop:
  %res = phi i32 [ %a1, %A ], [ %b1, %B ], [ %r1, %loop ]
  %i = phi i32 [ 0, %A ], [ 0, %B ], [ %i1, %loop ]
  %r1 = add i32 %res, 1
  %i1 = add i32 %i, 1
  %more = icmp ult i32 %i1, 4
  br i1 %more, label %loop, label %exit
exit:
  ret i32 %r1
}
"""
IRREDUCIBLE = """
define i32 @f(i1 noundef %c, i32 noundef %n) {
entry:
  br i1 %c, label %A, label %B
A:
  %a = phi i32 [ 0, %entry ], [ %b1, %B ]
  %a1 = add i32 %a, 1
  %doneA = icmp uge i32 %a1, %n
  br i1 %doneA, label %loop, label %B
B:
  %b = phi i32 [ 0, %entry ], [ %a1, %A ]
  %b1 = add i32 %b, 2
  %doneB = icmp uge i32 %b1, %n
  br i1 %doneB, label %loop, label %A
""" + _after_loop
# What the summary said: nobody comes back to A, so if B is not done, the function never returns.
ONCE = """
define i32 @f(i1 noundef %c, i32 noundef %n) {
entry:
  br i1 %c, label %A, label %B
A:
  %a1 = add i32 0, 1
  %doneA = icmp uge i32 %a1, %n
  br i1 %doneA, label %loop, label %B
B:
  %b = phi i32 [ 0, %entry ], [ %a1, %A ]
  %b1 = add i32 %b, 2
  %doneB = icmp uge i32 %b1, %n
  br i1 %doneB, label %loop, label %panic
panic:
  call void @panic()
  unreachable
""" + _after_loop

BY_NAME = {c.name: c for c in CASES}
assert len(BY_NAME) == len(CASES)

# -- the plugin -----------------------------------------------------------------------------------------------------------------------------


@functools.cache
def plugin():
    if os.environ.get("EVIS_TCB_PLUGIN"):
        return Path(os.environ["EVIS_TCB_PLUGIN"])
    r = subprocess.run(["bash", PLUGIN / "build_evis.sh"], env={**os.environ, "SANITIZE": str(int(ASAN))}, capture_output=True, text=True)
    if r.returncode or "warning" in r.stderr:
        raise RuntimeError(r.stderr[-5000:])
    return Path(r.stdout.split()[-1])


@functools.cache
def runtimes():
    return " ".join(subprocess.run(["gcc", f"-print-file-name={x}"], capture_output=True, text=True, check=True).stdout.strip() for x in ("libasan.so", "libubsan.so"))


def extract(ir, mode="full"):
    """Every contract that libevis.so writes about this module. Under the sanitizers also no word from them."""
    if not ASAN:
        return pipeline.extract(ir, plugin(), mode)
    with tempfile.TemporaryDirectory(prefix="evis-tcb-") as d:
        Path(d, "in.ll").write_text(ir)
        env = {**{k: v for k, v in os.environ.items() if not k.startswith(("PARE_CONTRACT", "EVIS_CONTRACT"))}, "LD_LIBRARY_PATH": str(pipeline.DEV / "lib"), "PARE_CONTRACT_OUT": d,
               **{f"PARE_CONTRACT_{k}": v for k, v in pipeline.MODES[mode].items()}, "LD_PRELOAD": runtimes(), "UBSAN_OPTIONS": "print_stacktrace=1",
               "ASAN_OPTIONS": "detect_leaks=0:alloc_dealloc_mismatch=0:detect_container_overflow=0:detect_stack_use_after_return=1"}
        r = subprocess.run([pipeline.DEV / "bin/opt", f"-load-pass-plugin={plugin()}", "-passes=pare-contract", "-disable-output", Path(d, "in.ll")], capture_output=True, text=True, env=env, timeout=300)
        if r.returncode or "runtime error:" in r.stderr or "AddressSanitizer" in r.stderr:
            raise AssertionError(r.stderr[-6000:])
        return [c for x in sorted(Path(d).glob("*.jsonl")) for c in map(json.loads, x.read_text().splitlines()) if "kind" in c]


@functools.cache
def written(ir, mode="full"):
    out = extract(module(ir), mode)
    for c in out:
        schema.validate(c)
    return json.dumps(out)


def contracts(ir, mode="full", function="f"):
    return [c for c in json.loads(written(ir, mode)) if c["metadata"]["function"] == function]


# -- the judges -----------------------------------------------------------------------------------------------------------------------------


def dead(contract, exit_):
    """{judge: does it say that this exit is never taken?}"""
    r, claim = region.RegionContract(copy.deepcopy(contract)), hacks.Candidate("tcb", laws.DeadGuard("exit", exit_, 0))
    return {"gate": hacks.gate(r, claim).proved, "noundef_gate": noundef_gate.gate(r, claim).proved, "independent_smt": pipeline.by_second(contract, exit_)[0] == "agreed"}


NO_NODES = {"ord", "inst", "block", "from_block", "to_block", "bytes", "align", "w", "size", "x"}


def tidy(contract):
    """Without the undefined values that nothing refers to any more. Who reads a contract refuses each `undef` in the second function, also such
    a left-over one, and then a wrong case would be refused by luck, and a right one for no reason."""
    c = copy.deepcopy(contract)
    nodes = c["body"]["nodes"]

    def ints(x):
        if isinstance(x, dict):
            return {i for k, v in x.items() if k not in NO_NODES for i in ints(v)}
        return {i for v in x for i in ints(v)} if isinstance(x, list) else {x} if type(x) is int else set()

    work, used = [i for i in ints([c["exits"], c["effects"], {k: v for k, v in c["body"].items() if k != "nodes"}]) if 0 <= i < len(nodes)], set()
    while work:
        i = work.pop()
        if i not in used:
            used.add(i)
            work += nodes[i].get("a", ())
    for i, n in enumerate(nodes):
        if n["op"] == "undef" and i not in used:
            nodes[i] = {"op": "const", "w": n["w"], "v": "0"}
    return c


def stands_in(orig, repl):
    """{judge: does it say that the second may stand in for the first?}"""
    r = region.RegionContract(copy.deepcopy(orig))
    return {"replaces": verify.replaces(orig, repl).equivalent, "gate": hacks.gate(r, hacks.Candidate("tcb", hacks.SameAs(repl))).proved,
            "noundef_gate": noundef_gate.gate(r, hacks.Candidate("tcb", hacks.SameAs(repl))).proved,
            "independent_smt": independent_smt.Claims(copy.deepcopy(orig)).check("SameAs", {"contract": copy.deepcopy(repl)})[0] == "agreed"}


@functools.cache
def verdicts(name, mode="full"):
    """What each judge says, over all complete contracts, and why there is none."""
    c = BY_NAME[name]
    if isinstance(c, Panic):
        found = contracts(c.ir, mode)
        said = [dead(x, i) for x, i in pipeline.judged(found)]
        whole = [x for x in found if x["kind"] == "acyclic_function" and x["contract_complete"]]
        if whole and not any(pipeline.panics(x) for x in whole):  # Layer 1 has settled it by itself, and everybody takes its word
            said.append(dict.fromkeys(("gate", "noundef_gate", "independent_smt"), True))
        return {k: any(s[k] for s in said) for k in ("gate", "noundef_gate", "independent_smt")}, "" if said else reasons(found)
    pair = [next((x for x in contracts(ir, mode) if x["kind"] == "acyclic_function"), None) for ir in (c.orig, c.repl)]
    if any(x is None or not x["contract_complete"] for x in pair):
        return dict.fromkeys(("replaces", "gate", "noundef_gate", "independent_smt"), False), reasons([x for x in pair if x])
    asked = stands_in(*pair)
    again = stands_in(pair[0], tidy(pair[1]))
    return {k: again[k] or asked[k] for k in asked}, ""


def reasons(found):
    return "no complete contract with it: " + ", ".join(sorted({u["reason"] for x in found for u in x.get("unaccounted", ())}))


# independent_smt.py compares when a panic is reached and what was written before, and never reads `effects_on_the_way`. That is for those who own
# it. Whatever it agrees to has to go through the gate as well, and that one does read it.
BLIND = {"maybe_a_panic": ("independent_smt",)}

# -- tests -----------------------------------------------------------------------------------------------------------------------------------


class Witnesses(unittest.TestCase):
    """One test for each finding: nobody believes what is wrong, and everybody still believes what is right."""

    def check(self, finding):
        mine = [c for c in CASES if c.finding == finding]
        self.assertEqual({c.right for c in mine}, {True, False})
        for c in mine:
            with self.subTest(c.name, right=c.right):
                said, why = verdicts(c.name)
                if c.right:
                    self.assertEqual(said, dict.fromkeys(said, True), why)
                else:
                    for mode in ("full", "default"):  # with and without undefined values, calls and floats
                        said = {k: v for k, v in verdicts(c.name, mode)[0].items() if k not in BLIND.get(c.name, ())}
                        self.assertEqual(said, dict.fromkeys(said, False), (mode, c.why))


def _one_test(finding):
    def test(self):
        self.check(finding)
    return test


for _f in FINDINGS[:-1]:  # F-10 is about loops, see Written
    setattr(Witnesses, f"test_{_f.replace('-', '')}", _one_test(_f))


class Written(unittest.TestCase):
    """What the contract says, where the judges alone would not show it."""

    def one(self, ir, mode="full", kind="acyclic_function"):
        found = [c for c in contracts(ir, mode) if c["kind"] == kind]
        self.assertEqual(len(found), 1, [c["kind"] for c in contracts(ir, mode)])
        return found[0]

    def reasons(self, c):
        return {u["reason"] for u in c["unaccounted"]}

    def test_F10(self):
        """The function around the loop is a cycle with two ways in. So nothing is said about it, and the loop itself is as good as any."""
        for ir, complete in ((IRREDUCIBLE, False), (ONCE, True)):
            c = self.one(ir, kind="loop")
            self.assertTrue(c["contract_complete"], c["unaccounted"])
            self.assertEqual((c["function"]["complete"], c["function"].get("reason")), (complete, None if complete else "irreducible_cfg"))

    def test_F10_nobody_mixes_them_up(self):
        a, b = (self.one(x, kind="loop") for x in (IRREDUCIBLE, ONCE))
        self.assertTrue(verify.equivalent(b, copy.deepcopy(b)).equivalent)
        self.assertFalse(verify.equivalent(a, b).equivalent)
        self.assertFalse(verify.equivalent(b, a).equivalent)

    def test_F01_the_store_is_undefined(self):
        """Refused before as well, but only for an `undef` that was left over: the value written was the number 0."""
        for name, whole in (("store_and_poison", True), ("store_or_poison", True), ("select_poison_cond", True), ("poison_not_taken", False), ("poison_not_taken_or", False)):
            c = self.one(BY_NAME[name].repl)
            nodes, work, seen = c["body"]["nodes"], [e["value"] for e in c["effects"] if e["kind"] == "store"], set()
            self.assertEqual(len(work), 1)
            while work:
                i = work.pop()
                seen.add(nodes[i]["op"])
                work += nodes[i].get("a", ())
            self.assertEqual("undef" in seen, whole, name)

    def test_F07_the_bytes(self):
        """How many bytes can be read is said for a pointer with noundef, and only if nobody can free it while the region runs."""
        read = "define i8 @f(ptr {} %p) {{\n{}  %v = load i8, ptr %p\n  ret i8 %v\n}}\n"
        calls = """define internal void @g(ptr noundef %q) noinline nounwind {
entry:
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %n, %loop ]
  %a = getelementptr inbounds nuw i8, ptr %q, i64 %i
  store i8 1, ptr %a
  %n = add nuw nsw i64 %i, 1
  %e = icmp eq i64 %n, 9
  br i1 %e, label %out, label %loop
out:
  ret void
}
"""
        for attributes, before, bytes_, or_null in (("noundef dereferenceable(16)", "", 16, 0), ("dereferenceable(16)", "", 0, 0), ("nonnull dereferenceable(16)", "", 0, 0),
                                                    ("noundef dereferenceable_or_null(16)", "", 0, 16), ("dereferenceable_or_null(16)", "", 0, 0),
                                                    ("noundef dereferenceable(16)", "  call void @g(ptr %p)\n", 0, 0), ("noundef nofree dereferenceable(16)", "", 16, 0)):
            c = self.one((calls if before else "") + read.format(attributes, before))
            a = c["args"][0]
            self.assertEqual(bool(before), any(e["kind"] == "fn_call" for e in c["effects"]))
            self.assertEqual((a["dereferenceable"], a["dereferenceable_or_null"]), (bytes_, or_null), attributes)

    def test_F09_on_the_way(self):
        """`effects_on_the_way`: does somebody see more than the panic? The memory that is gone after it does not count, if nobody else knows where it is."""
        extra = "@seen = global ptr null\ndeclare void @use(ptr)\n"
        both = "  %a = alloca ptr\n  %b = alloca i32\n"
        for name, before, path, effects in (
                ("nothing", "", _panics, False), ("own memory", _slot, "  store i32 1, ptr %a\n" + _panics, False),
                ("a message", _slot, "  store i32 1, ptr %a\n  call void @panic_with(ptr %a)\n", False),
                ("a message in two parts", both, "  store i32 1, ptr %b\n  store ptr %b, ptr %a\n  call void @panic_with(ptr %a)\n", False),
                ("a global", "", "  store ptr null, ptr @seen\n" + _panics, True),
                ("volatile", _slot, "  store volatile i32 1, ptr %a\n" + _panics, True), ("a volatile load", _slot, "  %v = load volatile i32, ptr %a\n" + _panics, True),
                ("atomic", _slot, "  store atomic i32 1, ptr %a release, align 4\n" + _panics, True),
                ("memory that others know", _slot + "  store ptr %a, ptr @seen\n", "  store i32 1, ptr %a\n" + _panics, True),
                ("through another slot", both + "  store ptr %b, ptr %a\n  %c = load ptr, ptr %a\n  store ptr %c, ptr @seen\n", "  store i32 1, ptr %b\n" + _panics, True),
                ("one way is no panic", "  %c = icmp slt i32 %x, -9\n", "  br i1 %c, label %p, label %u\np:\n  call void @panic()\n  unreachable\nu:\n", True)):
            with self.subTest(name):
                c = next(c for c in contracts(extra + leaves(path, before)) if c["kind"] == "acyclic_function")
                self.assertEqual([x["effects_on_the_way"] for x in c["exits"] if x["target_kind"] == "noreturn_panic"], [effects])

    def test_F08_no_new_words(self):
        """That 0 is poison is said with the words there are. For a loop, which nobody exchanges as a whole, it is said nowhere, as before."""
        for op in ("ctlz", "cttz", "abs"):
            for flag, undefined in (("true", True), ("false", False)):
                nodes = self.one(counts(op, flag))["body"]["nodes"]
                self.assertEqual([sorted(n) for n in nodes if n["op"] == op], [["a", "op", "w"]])
                self.assertEqual(any(n["op"] == "undef" for n in nodes), undefined)

    def test_P1_length_of_128_bits(self):
        c = self.one(f("void", "ptr noundef %d, ptr noundef %s, i128 noundef %n", "  call void @llvm.memcpy.p0.p0.i128(ptr %d, ptr %s, i128 %n, i1 false)\n  ret void"))
        self.assertFalse(c["contract_complete"])
        self.assertIn("unsupported_call", self.reasons(c))

    def test_P1_assumptions(self):
        """What an operand bundle of `llvm.assume` says is in the contract, or there is no contract."""
        ir = "declare void @llvm.assume(i1)\n" + f("i64", "ptr noundef %p", "  call void @llvm.assume(i1 true) [BUNDLE]\n  %a = ptrtoint ptr %p to i64\n  %r = and i64 %a, 7\n  ret i64 %r")
        plain, zero = (self.one(f("i64", "ptr noundef %p", x)) for x in ("  %a = ptrtoint ptr %p to i64\n  %r = and i64 %a, 7\n  ret i64 %r", "  ret i64 0"))
        for bundle, complete, is_zero in (('"align"(ptr %p, i64 8)', True, True), ('"align"(ptr %p, i64 4)', True, False), ('"nonnull"(ptr %p)', True, False), ('"dereferenceable"(ptr %p, i64 8)', False, False)):
            c = self.one(ir.replace("BUNDLE", bundle))
            self.assertEqual(c["contract_complete"], complete, bundle)
            self.assertEqual(verify.replaces(c, zero).equivalent, is_zero, bundle)
            self.assertFalse(verify.replaces(plain, c).equivalent, bundle)  # undefined where the first one is not

    def test_P1_values_for_the_slow_path(self):
        """What is computed in a turn that leaves the fast path, and used on the other side, is one of the results."""
        ir = """declare void @other(i32)
define void @f(ptr noundef %p, i64 noundef %n) {
entry:
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %j, %next ]
  %q = getelementptr inbounds nuw i32, ptr %p, i64 %i
  %v = load i32, ptr %q
  %w = mul i32 %v, 7
  %rare = icmp eq i32 %v, 9
  br i1 %rare, label %slow, label %next, !prof !0
slow:
  call void @other(i32 %w)
  br label %next
next:
  store i32 0, ptr %q
  %j = add nuw i64 %i, 1
  %done = icmp eq i64 %j, %n
  br i1 %done, label %exit, label %loop
exit:
  ret void
}
!0 = !{!"branch_weights", i32 1, i32 1000}
"""
        c = next(c for c in contracts(ir) if c["kind"] == "loop" and c.get("region_mode") == "guarded_fast_path")
        products = {i for i, n in enumerate(c["body"]["nodes"]) if n["op"] == "mul"}
        self.assertTrue(products & {i for xs in c["direct_live_outs"] for i in (xs if isinstance(xs, list) else [xs])}, c["direct_live_outs"])

    def test_P1_other_targets(self):
        """Lanes are numbered from the low end and addresses have 64 bits, in all that is written down here."""
        body = "  %v = load i32, ptr %p\n  ret i32 %v"
        here = f("i32", "ptr noundef %p", body)
        for layout, complete in (("e-p:64:64-i64:64-n8:16:32:64-S128", True), ("E-p:64:64-i64:64-n8:16:32:64-S128", False), ("e-p:32:32-i64:64-n8:16:32-S128", False), ("e-p:64:64:64:32-i64:64-n8:16:32:64-S128", False)):
            found = extract(f'target datalayout = "{layout}"\n' + here)
            for c in found:
                schema.validate(c)
            self.assertEqual({c["contract_complete"] for c in found}, {complete}, layout)
            self.assertEqual({r for c in found for r in self.reasons(c)}, set() if complete else {"unsupported_target"}, layout)


def survey(names):
    wrong = 0
    print(f"{'':6}{'case':36}{'right':7}{'':4}who says yes")
    for c in CASES:
        if names and c.name not in names and c.finding not in names:
            continue
        said, why = verdicts(c.name)
        yes = [k for k, v in said.items() if v]
        note = "" if c.right == bool(yes) and (not c.right or len(yes) == len(said)) else "FALSE PROOF" if not c.right else "not proved"
        wrong += note == "FALSE PROOF"
        print(f"{c.finding:6}{c.name:36}{'yes' if c.right else 'NO':7}{'-' if not yes else '':4}{', '.join(yes)}  {note} {why}", flush=True)
    print(f"{wrong} false proofs")


if __name__ == "__main__":
    pipeline.quiet()
    if sys.argv[1:2] == ["--survey"]:
        sys.exit(survey(sys.argv[2:]))
    unittest.main()

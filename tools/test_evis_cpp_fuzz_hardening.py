#!/usr/bin/env python3
"""Nasty synthetic IR through every pass of libevis.so: nothing may hang, crash, or make AddressSanitizer or UBSan complain.

    python3 -B tools/test_evis_cpp_fuzz_hardening.py                      all cases, the usual library and the one with the sanitizers
    python3 -B tools/test_evis_cpp_fuzz_hardening.py --time [CASE ...]    a table of times, without a limit of 5 s and without unittest
    EVIS_WORKERS=2         how many runs of opt side by side: no more than the gate has given
    EVIS_FUZZ_ALL=1        also the cases that are known to fail because of a file outside of this work, see ELSEWHERE
    EVIS_FUZZ_PLUGIN=DIR   take DIR/libevis.so and DIR/asan/libevis.so, for example of an older commit, instead of building them

Each case is a module of LLVM IR about one thing that has gone wrong in a plugin before or could: formulas that share their parts 45 levels deep, inner
cycles without instructions, blocks with thousands of predecessors, exception handling, odd types, offsets at the ends of int64_t. It goes through `opt`

    O3     -passes=default<O3>, as rustc and clang run the plugin. LLVM simplifies most of the oddities away first
    raw    the passes of the plugin alone on the IR as it is written here, so that they see all of it
    contracts   a few cases also with the contracts alone, in a size that would take LLVM or another engine too long, see ARGS

with every engine surveying, all contracts, drafts of all C guards, vec_prefix and the anti-SLP trial switched on. 5 s for each run, LLVM's own time included.
The usual library gets 2 MB of stack, as in the threads of rustc.
"""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

from pare_opt_x86_ext import kernels  # noqa: E402

LIMIT = 5.0
HEAD = 'target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"\ntarget triple = "x86_64-unknown-linux-gnu"\n'
CPU = '"target-cpu"="x86-64-v3" "target-features"="+pclmul"'  # the vector engines leave functions for less alone
RAW = "evis-clang-guard,evis-hints,evis-contract-module,evis-survey,function(evis-anti-slp)"
FULL = "calls,undef,float,blocks,function,locs,text,blocks_min=1,acyclic=4000"

CASES = {}


def case(f):
    CASES[f.__name__] = f
    return f


def lines(*groups):
    return "\n".join(x for g in groups for x in ([g] if isinstance(g, str) else g)) + "\n"


def loop(body, args="ptr noalias %in, ptr noalias %out, i64 %n", name="f", ret="void", phis=(), result="", attrs="nounwind", before=(), done=(), latch_from="%loop"):
    """for (i = 0; i != n; ++i) body. The body may use %i and its phis, and has to leave the loop block open."""
    return lines(f"define {ret} @{name}({args}) {attrs} {{", "entry:", *before, "  %some = icmp ne i64 %n, 0", "  br i1 %some, label %loop, label %done", "loop:",
                 f"  %i = phi i64 [ 0, %entry ], [ %next, {latch_from} ]", *phis, body, "  %next = add nuw i64 %i, 1", "  %more = icmp ult i64 %next, %n",
                 "  br i1 %more, label %loop, label %done", "done:", *done, f"  ret {ret} {result}".rstrip(), "}")


def switched(text):
    """The same loops with a switch of 20 cases in front of each turn that goes to the same place in any case. The symbolic and the walker kernels and the
    pixel formulas refuse those at once, reductions and filters do not: so these get to see the loop even where another engine would never be done with it."""
    text = re.sub(r"^(define .*?)\)", r"\1, i32 %mode)", text, flags=re.M)
    cases = "\n    ".join(f"i32 {k}, label %turn" for k in range(20))
    head = re.compile(r"^loop:\n((?:  %\S+ = phi .*\n)+)", re.M)
    text = head.sub(lambda m: f"loop:\n{m[1]}  switch i32 %mode, label %turn [ {cases} ]\nturn:\n", text)
    parts = re.split(r"(?m)^(?=turn:)", text)
    # Whatever came from the block of the header now comes from the one behind the switch.
    return re.sub(r", %loop \]", ", %turn ]", "".join(parts))


# ---------------------------------------------------------------------------------------------------------------------
# Formulas that share their parts


def diamond(depth, w=64, name="x"):
    """depth steps of x ^= x >> 1: a line of instructions, and 2^depth ways through its formula."""
    return [y for i in range(depth) for y in (f"  %{name}s{i} = lshr i{w} %{name}{i}, 1", f"  %{name}{i + 1} = xor i{w} %{name}{i}, %{name}s{i}")]


@case
def diamond_45_levels():
    chain = lines("  %p = getelementptr inbounds i64, ptr %in, i64 %i", "  %x0 = load i64, ptr %p", diamond(45))
    lanes = loop(chain + "  %g = icmp ult i64 %x45, 1000000\n  %s = select i1 %g, i64 %x45, i64 0\n  %b = trunc i64 %s to i8\n  %q = getelementptr inbounds i8, ptr %out, i64 %i\n  store i8 %b, ptr %q", name="lanes")
    fold = loop(chain + "  %b = trunc i64 %x45 to i8\n  %acc1 = xor i8 %acc, %b", args="ptr noalias %in, i64 %n", name="fold", ret="i8", phis=["  %acc = phi i8 [ 0, %entry ], [ %acc1, %loop ]"],
                result="%r", done=["  %r = phi i8 [ 0, %entry ], [ %acc1, %loop ]"])
    return lanes + fold


@case
def accumulator_diamond():
    return switched(accumulators())


def accumulators():
    """acc = c ? acc + x : acc + y, 45 times in a turn. The accumulator is in both arms each time."""
    body = ["  %p = getelementptr inbounds i32, ptr %in, i64 %i", "  %x = load i32, ptr %p"]
    for k in range(45):
        body += [f"  %c{k} = icmp sgt i32 %x, {7 * k + 3}", f"  %u{k} = add i32 %a{k}, %x", f"  %v{k} = add i32 %a{k}, {k + 1}", f"  %a{k + 1} = select i1 %c{k}, i32 %u{k}, i32 %v{k}"]
    return loop(lines(body), args="ptr noalias %in, i64 %n", ret="i32", phis=["  %a0 = phi i32 [ 0, %entry ], [ %a45, %loop ]"], result="%r", done=["  %r = phi i32 [ 0, %entry ], [ %a45, %loop ]"])


@case
def condition_diamond():
    return switched(conditions())


def conditions():
    """The test that ends the loop is an `and` of an `and` of ..., each twice, 45 levels deep, and one more of `or`."""
    out = []
    for name, op in (("all", "and"), ("any", "or")):
        body = ["  %t0 = icmp ult i64 %i, %a"]
        for k in range(45):
            body += [f"  %p{k} = icmp ult i64 %i, %b{k % 4}", f"  %q{k} = icmp ne i64 %i, %b{(k + 1) % 4}", f"  %l{k} = {op} i1 %t{k}, %p{k}", f"  %r{k} = {op} i1 %q{k}, %t{k}", f"  %t{k + 1} = {op} i1 %l{k}, %r{k}"]
        go = "label %latch, label %done" if op == "and" else "label %done, label %latch"
        out.append(lines(f"define i32 @{name}(ptr noalias %in, i64 %n, i64 %a, i64 %b0, i64 %b1, i64 %b2, i64 %b3) nounwind {{", "entry:", "  br label %loop", "loop:",
                         "  %i = phi i64 [ 0, %entry ], [ %next, %latch ]", "  %acc = phi i32 [ 0, %entry ], [ %acc1, %latch ]", body, f"  br i1 %t45, {go}", "latch:",
                         "  %p = getelementptr inbounds i32, ptr %in, i64 %i", "  %x = load i32, ptr %p", "  %acc1 = add i32 %acc, %x", "  %next = add nuw i64 %i, 1", "  %more = icmp ult i64 %next, %n",
                         "  br i1 %more, label %loop, label %done", "done:", "  %res = phi i32 [ %acc, %loop ], [ %acc1, %latch ]", "  ret i32 %res", "}"))
        out.append(out[-1].replace(f"@{name}(", f"@{name}_filter(").replace("ptr noalias %in,", "ptr noalias %in, ptr noalias %out,").replace(
            "  %acc = phi i32 [ 0, %entry ], [ %acc1, %latch ]", "  %acc = phi i32 [ 0, %entry ], [ %acc1, %latch ]\n  %o = phi i64 [ 0, %entry ], [ %o1, %latch ]").replace(
            "  %acc1 = add i32 %acc, %x", "  %acc1 = add i32 %acc, 1\n  %qq = getelementptr inbounds i32, ptr %out, i64 %o\n  store i32 %x, ptr %qq\n  %keep = icmp sgt i32 %x, 5\n  %kz = zext i1 %keep to i64\n  %o1 = add i64 %o, %kz"))
    return "".join(out)


@case
def cursor_diamond():
    """A filter whose cursor moves by a formula that shares its parts, so that the condition it hangs on is hard to find."""
    body = lines("  %p = getelementptr inbounds i64, ptr %in, i64 %i", "  %x0 = load i64, ptr %p", diamond(45), "  %step = and i64 %x45, 1", "  %q = getelementptr inbounds i64, ptr %out, i64 %o",
                 "  store i64 %x0, ptr %q", "  %o1 = add i64 %o, %step")
    return loop(body, ret="i64", phis=["  %o = phi i64 [ 0, %entry ], [ %o1, %loop ]"], result="%r", done=["  %r = phi i64 [ 0, %entry ], [ %o1, %loop ]"])


@case
def fibonacci_sums(levels=60):
    """x[k+1] = x[k] + x[k-1]: sums only, so nothing stops who writes them as a linear form, and 2^60 ways to the leaves."""
    out = []
    for name, first in (("moving", "  %x0 = add i64 %i, 0"), ("walking", "  %x0 = add i64 %o, 0")):
        body = [first, "  %x1 = add i64 %x0, %a"] + [f"  %x{k + 1} = add i64 %x{k}, %x{k - 1}" for k in range(1, levels)]
        body += [f"  %q = getelementptr inbounds i8, ptr %out, i64 %x{levels}", f"  %p = getelementptr inbounds i8, ptr %in, i64 %x{levels}", "  %v = load i8, ptr %p", "  store i8 %v, ptr %q", f"  %o1 = add i64 %x{levels}, %x{levels - 1}"]
        out.append(loop(lines(body), args="ptr noalias %in, ptr noalias %out, i64 %n, i64 %a", name=name, phis=["  %o = phi i64 [ 0, %entry ], [ %o1, %loop ]"]))
    return "".join(out)


@case
def fibonacci_growth(levels=60):
    """The same with the header of a vector that grows: vec_prefix writes the tested length as a linear form."""
    body = ["  %x0 = add i64 %i, 0", "  %x1 = add i64 %x0, 1"] + [f"  %x{k + 1} = sub i64 %x{k}, %x{k - 1}" for k in range(1, levels)]
    body += ["  %len = load i64, ptr %lenp", "  %cap = load i64, ptr %v", "  %sum = add i64 %len, %x" + str(levels), "  %full = icmp eq i64 %sum, %cap", "  br i1 %full, label %grow, label %put", "grow:",
             "  call void @grow(ptr %v)", "  br label %put", "put:", "  %data = load ptr, ptr %datap", "  %q = getelementptr inbounds i8, ptr %data, i64 %len", "  store i8 7, ptr %q",
             "  %len1 = add i64 %len, 1", "  store i64 %len1, ptr %lenp"]
    return "declare void @grow(ptr) cold noinline\n" + loop(lines(body), args="ptr noalias %v, i64 %n", latch_from="%put",
                                                               before=["  %datap = getelementptr inbounds i8, ptr %v, i64 8", "  %lenp = getelementptr inbounds i8, ptr %v, i64 16"]).replace("[ %next, %loop ]", "[ %next, %put ]")


@case
def boolean_lattice(levels=8):
    return switched(lattice(levels))


def lattice(levels=8):
    """Eight levels of `and` over eight `or` of two each: what holds whenever the loop goes on is looked for on both sides of each `or`."""
    body = [f"  %v0_{j} = icmp ult i64 %i, %b{j}" for j in range(8)]
    for lv in range(1, levels + 1):
        for j in range(8):
            body += [f"  %o{lv}_{j} = or i1 %v{lv - 1}_{j}, %v{lv - 1}_{(j + 1) % 8}"]
        for j in range(8):
            body += [f"  %w{lv}_{j}_0 = and i1 %o{lv}_{j}, %o{lv}_{(j + 1) % 8}"] + [f"  %w{lv}_{j}_{m} = and i1 %w{lv}_{j}_{m - 1}, %o{lv}_{(j + m + 1) % 8}" for m in range(1, 8)]
            body += [f"  %v{lv}_{j} = and i1 %w{lv}_{j}_7, %v0_{j}"]
    args = ", ".join(f"i64 %b{j}" for j in range(8))
    return lines(f"define i64 @f(ptr noalias %out, {args}) nounwind {{", "entry:", "  br label %loop", "loop:", "  %i = phi i64 [ 0, %entry ], [ %next, %latch ]", body, f"  br i1 %v{levels}_0, label %latch, label %done",
                 "latch:", "  %q = getelementptr inbounds i8, ptr %out, i64 %i", "  store i8 1, ptr %q", "  %next = add nuw i64 %i, 1", "  br label %loop", "done:", "  ret i64 %i", "}")


@case
def bounded_diamonds():
    """A pointer that moves by a choice of a choice of ..., and an index made of min, max and or: bounds are read off both sides."""
    steps = ["  %p0 = load i64, ptr %in", "  %m0 = and i64 %p0, 255", "  %k0 = and i64 %p0, 15"]
    for k in range(45):
        steps += [f"  %c{k} = icmp ugt i64 %p0, {k * 5 + 1}", f"  %u{k} = add i64 %k{k}, 1", f"  %w{k} = add i64 %k{k}, 3", f"  %k{k + 1} = select i1 %c{k}, i64 %u{k}, i64 %w{k}"]
        steps += [f"  %l{k} = call i64 @llvm.umin.i64(i64 %m{k}, i64 %n)", f"  %h{k} = call i64 @llvm.umax.i64(i64 %m{k}, i64 %a)", f"  %m{k + 1} = or i64 %l{k}, %h{k}"]
        steps += [f"  %t{k} = trunc i64 %m{k + 1} to i32"]
    steps += ["  %z = and i64 %m45, -16", "  %q = getelementptr inbounds i8, ptr %cur, i64 %k45", "  %r = getelementptr inbounds i8, ptr %out, i64 %z", "  store i8 1, ptr %r", "  %b = load i8, ptr %cur", "  store i8 %b, ptr %q"]
    return "declare i64 @llvm.umin.i64(i64, i64)\ndeclare i64 @llvm.umax.i64(i64, i64)\n" + loop(
        lines(steps), args="ptr %in, ptr %out, i64 %n, i64 %a, ptr %s", phis=["  %cur = phi ptr [ %s, %entry ], [ %q, %loop ]"])


@case
def long_chain_of_choices(count=1000):
    """A thousand `select` one after the other, and then the question which it was: each comparison goes down the whole chain."""
    body = ["  %p = getelementptr inbounds i32, ptr %in, i64 %i", "  %x = load i32, ptr %p", "  %s0 = add i32 %x, 1"]
    for k in range(count):
        body += [f"  %c{k} = icmp eq i32 %x, {k * 3 + 1}", f"  %s{k + 1} = select i1 %c{k}, i32 {k * 7 + 5}, i32 %s{k}"]
    body += [f"  %is = icmp eq i32 %s{count}, 12", "  %b = zext i1 %is to i8", "  %q = getelementptr inbounds i8, ptr %out, i64 %i", "  store i8 %b, ptr %q"]
    return loop(lines(body))


# ---------------------------------------------------------------------------------------------------------------------
# Control flow


@case
def empty_cycles():
    """Inner cycles that hold phis and branches only, one with two ways in."""
    natural = lines("define void @natural(ptr noalias %p, i64 %n, i1 %flag) {", "entry:", "  br label %h", "h:", "  %i = phi i64 [ 0, %entry ], [ %next, %latch ]", "  br i1 %flag, label %a, label %latch", "a:",
                    "  %x = phi i64 [ %i, %h ], [ %y, %b ]", "  br label %b", "b:", "  %y = phi i64 [ %x, %a ]", "  br i1 %flag, label %a, label %latch", "latch:", "  %v = phi i64 [ %i, %h ], [ %y, %b ]",
                    "  %g = getelementptr inbounds i64, ptr %p, i64 %i", "  store i64 %v, ptr %g", "  %next = add nuw nsw i64 %i, 1", "  %more = icmp ult i64 %next, %n", "  br i1 %more, label %h, label %done", "done:", "  ret void", "}")
    three = lines("define void @three(ptr noalias %p, i64 %n, i1 %f, i1 %g, i1 %e) {", "entry:", "  br label %h", "h:", "  %i = phi i64 [ 0, %entry ], [ %next, %latch ]", "  br i1 %f, label %a, label %b", "a:",
                  "  %x = phi i64 [ %i, %h ], [ %z, %c ]", "  br label %b", "b:", "  %y = phi i64 [ %i, %h ], [ %x, %a ]", "  br label %c", "c:", "  %z = phi i64 [ %y, %b ]", "  br i1 %g, label %a, label %latch", "latch:",
                  "  %q = getelementptr inbounds i64, ptr %p, i64 %i", "  store i64 %z, ptr %q", "  %next = add nuw nsw i64 %i, 1", "  %more = icmp ult i64 %next, %n", "  br i1 %more, label %h, label %done", "done:", "  ret void", "}")
    forever = lines("define void @forever(ptr %p, i1 %f) {", "entry:", "  br i1 %f, label %a, label %b", "a:", "  br label %b", "b:", "  br label %c", "c:", "  br label %a", "}")
    return natural + three + forever


@case
def self_loops():
    """Blocks that jump to themselves for ever, inside, behind and in place of a loop."""
    return lines("define void @dead_end(ptr noalias %p, i64 %n) {", "entry:", "  br label %h", "h:", "  %i = phi i64 [ 0, %entry ], [ %next, %latch ]", "  %q = getelementptr inbounds i8, ptr %p, i64 %i",
                 "  %x = load i8, ptr %q", "  %bad = icmp eq i8 %x, 7", "  br i1 %bad, label %spin, label %latch", "spin:", "  br label %spin", "latch:", "  store i8 1, ptr %q", "  %next = add nuw i64 %i, 1",
                 "  %more = icmp ult i64 %next, %n", "  br i1 %more, label %h, label %done", "done:", "  ret void", "}",
                 "define void @only() {", "entry:", "  br label %spin", "spin:", "  br label %spin", "}",
                 "define void @writes(ptr %p) {", "entry:", "  br label %spin", "spin:", "  store i8 0, ptr %p", "  br label %spin", "}",
                 "define void @both(ptr %p, i1 %c) {", "entry:", "  br label %h", "h:", "  store i8 0, ptr %p", "  br i1 %c, label %h, label %h", "}")


@case
def switches_to_nowhere():
    """Switches with no case, with the default only, and layers of them whose every way ends in `unreachable`: 60 ways out of each of 7 layers."""
    out = [lines("define void @none(ptr noalias %p, i64 %n) {", "entry:", "  br label %h", "h:", "  %i = phi i64 [ 0, %entry ], [ %next, %go ]", "  %q = getelementptr inbounds i32, ptr %p, i64 %i", "  %x = load i32, ptr %q",
                 "  switch i32 %x, label %latch []", "latch:", "  switch i32 %x, label %u [ i32 1, label %go", "    i32 2, label %go ]", "u:", "  unreachable", "go:", "  store i32 %x, ptr %q", "  %next = add nuw i64 %i, 1",
                 "  %more = icmp ult i64 %next, %n", "  br i1 %more, label %h, label %done", "done:", "  ret void", "}",
                 "define void @all_dead(ptr %p, i64 %n, i32 %x) {", "entry:", "  br label %h", "h:", "  %i = phi i64 [ 0, %entry ], [ %next, %h ]", "  %next = add i64 %i, 1", "  store i64 %i, ptr %p",
                 "  switch i32 %x, label %a [ i32 1, label %b", "    i32 2, label %h ]", "a:", "  unreachable", "b:", "  unreachable", "}")]
    layers = ["define void @layers(ptr noalias %p, i64 %n, i32 %k) {", "entry:", "  br label %h", "h:", "  %i = phi i64 [ 0, %entry ], [ %next, %latch ]", "  %q = getelementptr inbounds i32, ptr %p, i64 %i", "  %x = load i32, ptr %q",
              "  %bad = icmp eq i32 %x, 99", "  br i1 %bad, label %a0, label %latch"]
    for d in range(7):
        for side in "ab":
            to = [f"i32 {k}, label %{'ab'[k % 2]}{d + 1}" for k in range(60)]
            layers += [f"{side}{d}:", f"  switch i32 %k, label %a{d + 1} [ " + "\n    ".join(to) + " ]"]
    layers += ["a7:", "  unreachable", "b7:", "  unreachable", "latch:", "  store i32 1, ptr %q", "  %next = add nuw i64 %i, 1", "  %more = icmp ult i64 %next, %n", "  br i1 %more, label %h, label %done", "done:", "  ret void", "}"]
    return "".join(out) + lines(layers)


@case
def exceptions():
    """invoke, landingpad, cleanup, catchswitch, catchpad and their returns, in loops and behind them."""
    itanium = lines("declare void @may(i64)", "declare i32 @__gxx_personality_v0(...)", "declare ptr @__cxa_begin_catch(ptr)", "declare void @__cxa_end_catch()",
                    "define void @caught(ptr noalias %p, i64 %n) personality ptr @__gxx_personality_v0 {", "entry:", "  br label %h", "h:", "  %i = phi i64 [ 0, %entry ], [ %next, %latch ]",
                    "  invoke void @may(i64 %i) to label %ok unwind label %pad", "pad:", "  %lp = landingpad { ptr, i32 } catch ptr null", "  %e = extractvalue { ptr, i32 } %lp, 0", "  %c = call ptr @__cxa_begin_catch(ptr %e)",
                    "  call void @__cxa_end_catch()", "  br label %latch", "ok:", "  %q = getelementptr inbounds i8, ptr %p, i64 %i", "  store i8 1, ptr %q", "  br label %latch", "latch:", "  %next = add nuw i64 %i, 1",
                    "  %more = icmp ult i64 %next, %n", "  br i1 %more, label %h, label %done", "done:", "  ret void", "}",
                    "define i64 @cleaned(ptr noalias %p, i64 %n) personality ptr @__gxx_personality_v0 {", "entry:", "  br label %h", "h:", "  %i = phi i64 [ 0, %entry ], [ %next, %ok ]",
                    "  %q = getelementptr inbounds i8, ptr %p, i64 %i", "  store i8 1, ptr %q", "  %next = add nuw i64 %i, 1", "  invoke void @may(i64 %i) to label %ok unwind label %pad", "ok:", "  %more = icmp ult i64 %next, %n",
                    "  br i1 %more, label %h, label %done", "done:", "  ret i64 %i", "pad:", "  %lp = landingpad { ptr, i32 } cleanup", "  store i8 2, ptr %p", "  resume { ptr, i32 } %lp", "}")
    windows = lines("declare i32 @__CxxFrameHandler3(...)", "define void @funclets(ptr %p, i64 %n) personality ptr @__CxxFrameHandler3 {", "entry:", "  br label %h", "h:",
                    "  %i = phi i64 [ 0, %entry ], [ %next, %latch ]", "  invoke void @may(i64 %i) to label %latch unwind label %sw", "sw:", "  %cs = catchswitch within none [label %cp] unwind label %cl", "cp:",
                    "  %c = catchpad within %cs [ptr null, i32 64, ptr null]", "  store i8 1, ptr %p", "  catchret from %c to label %latch", "cl:", "  %cu = cleanuppad within none []", "  store i8 2, ptr %p",
                    "  cleanupret from %cu unwind to caller", "latch:", "  %next = add nuw i64 %i, 1", "  %more = icmp ult i64 %next, %n", "  br i1 %more, label %h, label %done", "done:", "  ret void", "}")
    return itanium + windows


@case
def indirect_jumps():
    """indirectbr and callbr, as the header, the latch and the way out of a loop."""
    return lines("@table = private constant [2 x ptr] [ptr blockaddress(@threaded, %a), ptr blockaddress(@threaded, %b)]",
                 "define void @threaded(ptr noalias %p, i64 %n) {", "entry:", "  br label %h", "h:", "  %i = phi i64 [ 0, %entry ], [ %x, %a ], [ %y, %b ]", "  %k = and i64 %i, 1",
                 "  %q = getelementptr inbounds [2 x ptr], ptr @table, i64 0, i64 %k", "  %to = load ptr, ptr %q", "  indirectbr ptr %to, [label %a, label %b, label %done]", "a:", "  %x = add i64 %i, 1", "  store i64 %i, ptr %p",
                 "  br label %h", "b:", "  %y = add i64 %i, 3", "  %more = icmp ult i64 %y, %n", "  br i1 %more, label %h, label %done", "done:", "  ret void", "}",
                 "define void @asm_goto(ptr noalias %p, i64 %n) {", "entry:", "  br label %h", "h:", "  %i = phi i64 [ 0, %entry ], [ %next, %latch ]",
                 '  callbr void asm sideeffect "", "r,!i"(i64 %i) to label %latch [label %out]', "latch:", "  %q = getelementptr inbounds i8, ptr %p, i64 %i", "  store i8 1, ptr %q", "  %next = add nuw i64 %i, 1",
                 "  %more = icmp ult i64 %next, %n", "  br i1 %more, label %h, label %done", "out:", "  ret void", "done:", "  ret void", "}")


@case
def giant_switch():
    """A loop around a switch of 500 cases with a block each, all of which come together in the latch."""
    out = ["define i64 @machine(ptr noalias %p, i64 %n) {", "entry:", "  br label %h", "h:", "  %i = phi i64 [ 0, %entry ], [ %next, %latch ]", "  %s = phi i64 [ 0, %entry ], [ %s1, %latch ]",
           "  %q = getelementptr inbounds i32, ptr %p, i64 %i", "  %x = load i32, ptr %q", "  switch i32 %x, label %latch [ " + "\n    ".join(f"i32 {k * 3}, label %b{k}" for k in range(500)) + " ]"]
    for k in range(500):
        out += [f"b{k}:", f"  %v{k} = {('add', 'xor', 'mul')[k % 3]} i64 %s, {k * 11 + 1}", "  br label %latch"]
    out += ["latch:", "  %s1 = phi i64 [ %s, %h ], " + ", ".join(f"[ %v{k}, %b{k} ]" for k in range(500)), "  %next = add nuw i64 %i, 1", "  %more = icmp ult i64 %next, %n", "  br i1 %more, label %h, label %done", "done:", "  ret i64 %s1", "}"]
    return lines(out)


def ladder(rungs, name, to, test, backwards=False):
    """A test after the other, each with a way to the same block. Written `backwards` that block has its predecessors in the other order."""
    out = [f"define i64 @{name}(ptr noalias %p, i64 %n, i64 %a) {{", "entry:", "  br label %h", "h:", "  %i = phi i64 [ 0, %entry ], [ %next, %latch ]", "  %q = getelementptr inbounds i32, ptr %p, i64 %i",
           "  %x = load i32, ptr %q", "  br label %r0"]
    steps = [[f"r{k}:", f"  %c{k} = {test(k)}", f"  br i1 %c{k}, label %{to}, label %r{k + 1}"] for k in range(rungs)]
    out += [x for step in (reversed(steps) if backwards else steps) for x in step]
    out += [f"r{rungs}:", "  store i32 5, ptr %q", "  br label %latch", "latch:", "  %next = add nuw i64 %i, 1", "  %more = icmp ult i64 %next, %n", "  br i1 %more, label %h, label %done", "done:", "  ret i64 %i", "}"]
    return lines(out)


@case
def ladder_to_the_latch():
    """1500 tests, each of which can go on to the next turn: the conditions of 1500 edges into one block are joined, and join in pairs."""
    return "".join(ladder(1500, f"skips{b:d}", "latch", lambda k: f"icmp slt i32 %x, {k * 5 - 3000}", b) for b in (False, True))


@case
def ladder_out():
    """900 ways out of a loop, each of which says how many turns there can be."""
    return ladder(900, "bounds", "done", lambda k: f"icmp uge i64 %i, {100000 + k * 7}") + ladder(900, "ends", "done", lambda k: f"icmp eq i64 %i, {100000 + k * 7}")


@case
def nested_shared_exits():
    """Loops four deep, with one block that all of them can leave to and one that all of them can panic in."""
    out = ["declare void @panic() cold noreturn", "define i64 @f(ptr noalias %p, i64 %n) {", "entry:", "  br label %h0"]
    for d in range(4):
        up = "entry" if d == 0 else f"h{d - 1}"
        out += [f"h{d}:", f"  %i{d} = phi i64 [ 0, %{up} ], [ %j{d}, %l{d} ]", f"  %b{d} = icmp ugt i64 %i{d}, %n"]
        out += [f"  br i1 %b{d}, label %out, label %h{d + 1}"] if d < 3 else ["  %q = getelementptr i8, ptr %p, i64 %i3", "  %x = load i8, ptr %q", "  %bad = icmp eq i8 %x, 0", "  br i1 %bad, label %boom, label %w", "w:", "  store i8 3, ptr %q", "  br i1 %b3, label %out, label %l3"]
    for d in (3, 2, 1, 0):
        out += [f"l{d}:", f"  %j{d} = add nuw i64 %i{d}, 1", f"  %m{d} = icmp ult i64 %j{d}, %n", f"  br i1 %m{d}, label %h{d}, label %" + (f"l{d - 1}" if d else "out")]
    out += ["out:", "  %r = phi i64 [ %i0, %h0 ], [ %i1, %h1 ], [ %i2, %h2 ], [ %i3, %w ], [ 0, %l0 ]", "  ret i64 %r", "boom:", "  call void @panic()", "  unreachable", "}"]
    return lines(out)


@case
def nested_constant_turns():
    """Five loops of 60 turns inside each other: written out, the innermost block runs 60^5 times."""
    out = ["define void @f(ptr noalias %p, i64 %n) {", "entry:", "  br label %h0"]
    for d in range(6):
        up = "entry" if d == 0 else f"h{d - 1}"
        out += [f"h{d}:", f"  %i{d} = phi i64 [ 0, %{up} ], [ %j{d}, %l{d} ]", f"  br label %h{d + 1}"]
    out += ["h6:", "  store volatile i8 1, ptr %p" if False else "  store i8 1, ptr %p", "  br label %l5"]
    for d in range(5, -1, -1):
        out += [f"l{d}:", f"  %j{d} = add nuw i64 %i{d}, 1", f"  %m{d} = icmp ult i64 %j{d}, " + ("%n" if d == 0 else "60"), f"  br i1 %m{d}, label %h{d}, label %" + (f"l{d - 1}" if d else "out") + ", !llvm.loop !0"]
    return lines(out, "out:", "  ret void", "}", '!0 = distinct !{!0, !1, !2}', '!1 = !{!"llvm.loop.unroll.disable"}', '!2 = !{!"llvm.loop.mustprogress"}')


@case
def many_latches():
    """Three latches, one of them twice, and a loop with two ways in."""
    return lines("define i64 @f(ptr noalias %p, i64 %n, i1 %c) {", "entry:", "  br label %h", "h:", "  %i = phi i64 [ 0, %entry ], [ %a1, %a ], [ %b1, %b ], [ %d1, %d ], [ %d1, %d ]", "  %q = getelementptr inbounds i8, ptr %p, i64 %i",
                 "  %x = load i8, ptr %q", "  switch i8 %x, label %d [ i8 1, label %a", "    i8 2, label %b ]", "a:", "  %a1 = add i64 %i, 1", "  store i8 9, ptr %q", "  br label %h", "b:", "  %b1 = add i64 %i, 2", "  br label %h",
                 "d:", "  %d1 = add i64 %i, 3", "  %e = icmp ugt i64 %d1, %n", "  switch i8 %x, label %out [ i8 5, label %h", "    i8 6, label %h ]", "out:", "  ret i64 %i", "}",
                 "define void @two_ways_in(ptr noalias %p, i64 %n, i1 %c) {", "entry:", "  br i1 %c, label %a, label %b", "a:", "  %i = phi i64 [ 0, %entry ], [ %k, %b ]", "  %q = getelementptr inbounds i8, ptr %p, i64 %i",
                 "  store i8 1, ptr %q", "  br label %b", "b:", "  %j = phi i64 [ 5, %entry ], [ %i, %a ]", "  %k = add i64 %j, 1", "  %more = icmp ult i64 %k, %n", "  br i1 %more, label %a, label %out", "out:", "  ret void", "}")


@case
def code_nobody_reaches():
    """Unreachable blocks, where a pointer may be made of itself, and phis in reachable blocks that name them."""
    return lines("define void @f(ptr noalias %p, i64 %n) {", "entry:", "  br label %h", "dead:", "  %w = getelementptr inbounds i8, ptr %w, i64 1", "  %z = add i64 %z, 1", "  %s = select i1 true, ptr %s, ptr %w", "  br label %h",
                 "dead2:", "  %l = load i8, ptr %w", "  store i8 %l, ptr %s", "  br label %latch", "h:", "  %i = phi i64 [ 0, %entry ], [ %next, %latch ], [ %z, %dead ]", "  %c = phi ptr [ %p, %entry ], [ %c1, %latch ], [ %w, %dead ]",
                 "  %x = load i8, ptr %c", "  %y = add i8 %x, 1", "  store i8 %y, ptr %c", "  br label %latch", "latch:", "  %u = phi i8 [ %x, %h ], [ 3, %dead2 ]", "  %c1 = getelementptr inbounds i8, ptr %c, i64 1",
                 "  %next = add nuw i64 %i, 1", "  %more = icmp ult i64 %next, %n", "  br i1 %more, label %h, label %done", "done:", "  ret void", "}")


@case
def deep_ifs():
    """250 tests of the data in a row, each with something to do on one side: 2^250 ways through the turn."""
    out = ["define i32 @f(ptr noalias %in, ptr noalias %out, i64 %n) {", "entry:", "  br label %h", "h:", "  %i = phi i64 [ 0, %entry ], [ %next, %latch ]", "  %a0 = phi i32 [ 0, %entry ], [ %a250, %latch ]", "  %o = phi i64 [ 0, %entry ], [ %o1, %latch ]",
           "  %p = getelementptr inbounds i32, ptr %in, i64 %i", "  %x = load i32, ptr %p", "  br label %t0"]
    for k in range(250):
        out += [f"t{k}:"] + ([f"  %a{k} = phi i32 [ %a{k - 1}, %t{k - 1} ], [ %y{k - 1}, %d{k - 1} ]"] if k else []) + [f"  %b{k} = and i32 %x, {k * 9 + 1}", f"  %c{k} = icmp eq i32 %b{k}, {k + 1}", f"  br i1 %c{k}, label %d{k}, label %t{k + 1}", f"d{k}:",
                f"  %y{k} = mul i32 %a{k}, {2 * k + 3}", f"  br label %t{k + 1}"]
    out += ["t250:", "  %a250 = phi i32 [ %a249, %t249 ], [ %y249, %d249 ]", "  %keep = icmp sgt i32 %a250, 3", "  br i1 %keep, label %put, label %latch", "put:", "  %q = getelementptr inbounds i32, ptr %out, i64 %o", "  store i32 %x, ptr %q",
            "  %o2 = add i64 %o, 1", "  br label %latch", "latch:", "  %o1 = phi i64 [ %o, %t250 ], [ %o2, %put ]", "  %next = add nuw i64 %i, 1", "  %more = icmp ult i64 %next, %n", "  br i1 %more, label %h, label %done", "done:", "  ret i32 %a250", "}"]
    return lines(out)


# ---------------------------------------------------------------------------------------------------------------------
# Types and instructions


def maps_and_folds(types, op="xor", more=()):
    out = []
    for t, ops in types:
        tag = re.sub(r"\W+", "_", t).strip("_")
        body = lines(f"  %p = getelementptr inbounds {t}, ptr %in, i64 %i", f"  %x = load {t}, ptr %p", [f"  %y{k} = {o.replace('T', t)}" for k, o in enumerate(ops)], f"  %q = getelementptr inbounds {t}, ptr %out, i64 %i", f"  store {t} %y{len(ops) - 1}, ptr %q")
        out.append(loop(body, name="map_" + tag))
        first = ops[0].split()[0]
        zero = {"half": "0.0", "float": "0.0", "bfloat": "0.0", "double": "0.0", "fp128": "zeroinitializer", "x86_fp80": "zeroinitializer"}.get(t, "zeroinitializer")
        out.append(loop(lines(f"  %p = getelementptr inbounds {t}, ptr %in, i64 %i", f"  %x = load {t}, ptr %p", f"  %acc1 = {first} {t} %acc, %x"), args="ptr noalias %in, i64 %n", name="fold_" + tag, ret=t,
                        phis=[f"  %acc = phi {t} [ {zero}, %entry ], [ %acc1, %loop ]"], result="%r", done=[f"  %r = phi {t} [ {zero}, %entry ], [ %acc1, %loop ]"]))
    return "".join(out)


@case
def odd_integers():
    w = ["add T %x, 3", "xor T %y0, %x", "lshr T %y1, 1", "mul T %y2, %x"]
    one = ["xor T %x, 1", "and T %y0, %x"]
    count = loop("  %p = getelementptr inbounds i8, ptr %in, i64 %i\n  %x = load i8, ptr %p\n  %c = icmp eq i8 %x, 3\n  %z = zext i1 %c to i24\n  %acc1 = add i24 %acc, %z", args="ptr noalias %in, i64 %n", name="count_i24", ret="i24",
                 phis=["  %acc = phi i24 [ 0, %entry ], [ %acc1, %loop ]"], result="%r", done=["  %r = phi i24 [ 0, %entry ], [ %acc1, %loop ]"])
    small = lines("define i1 @small_counter(ptr noalias %in) {", "entry:", "  br label %loop", "loop:", "  %i = phi i2 [ 0, %entry ], [ %next, %loop ]", "  %a = phi i1 [ false, %entry ], [ %b, %loop ]", "  %z = zext i2 %i to i128",
                  "  %p = getelementptr inbounds i8, ptr %in, i128 %z", "  %x = load i8, ptr %p", "  %t = trunc i8 %x to i1", "  %b = xor i1 %a, %t", "  %next = add i2 %i, 1", "  %more = icmp ne i2 %next, 0", "  br i1 %more, label %loop, label %done", "done:", "  ret i1 %b", "}")
    wide = lines("define void @wide_counter(ptr noalias %in, i128 %n) {", "entry:", "  br label %loop", "loop:", "  %i = phi i128 [ 0, %entry ], [ %next, %loop ]", "  %p = getelementptr inbounds i32, ptr %in, i128 %i", "  store i32 7, ptr %p",
                 "  %next = add i128 %i, 1", "  %more = icmp ult i128 %next, %n", "  br i1 %more, label %loop, label %done", "done:", "  ret void", "}")
    wide_shift = lines("declare void @grow_wide(ptr) cold noinline", "define void @wide_shift(ptr noalias %v, i64 %n, i128 %a) nounwind {", "entry:", "  %datap = getelementptr inbounds i8, ptr %v, i64 8", "  %lenp = getelementptr inbounds i8, ptr %v, i64 16",
                       "  %some = icmp ne i64 %n, 0", "  br i1 %some, label %loop, label %done", "loop:", "  %i = phi i64 [ 0, %entry ], [ %next, %put ]", "  %w = phi i128 [ %a, %entry ], [ %w1, %put ]",
                       "  %w1 = shl i128 %w, 18446744073709551616", "  %len = load i64, ptr %lenp", "  %cap = load i64, ptr %v", "  %full = icmp eq i64 %len, %cap", "  br i1 %full, label %grow, label %put", "grow:",
                       "  call void @grow_wide(ptr %v)", "  br label %put", "put:", "  %data = load ptr, ptr %datap", "  %q = getelementptr inbounds i8, ptr %data, i64 %len", "  %b = trunc i128 %w1 to i8", "  store i8 %b, ptr %q",
                       "  %len1 = add i64 %len, 1", "  store i64 %len1, ptr %lenp", "  %next = add nuw i64 %i, 1", "  %more = icmp ult i64 %next, %n", "  br i1 %more, label %loop, label %done", "done:", "  ret void", "}")
    return maps_and_folds([("i1", one), ("i7", w), ("i24", w), ("i48", w), ("i128", w), ("i256", w), ("i512", w)]) + count + small + wide + wide_shift


@case
def odd_floats():
    f = ["fadd T %x, %x", "fmul T %y0, %x", "fsub T %y1, %x", "fdiv T %y2, %x"]
    compare = "".join(loop(f"  %p = getelementptr inbounds {t}, ptr %in, i64 %i\n  %x = load {t}, ptr %p\n  %c = fcmp olt {t} %x, %m\n  %m1 = select i1 %c, {t} %x, {t} %m\n  %z = zext i1 %c to i64\n  %k1 = add i64 %k, %z",
                           args="ptr noalias %in, i64 %n", name=f"least_{t}", ret="i64", phis=[f"  %m = phi {t} [ zeroinitializer, %entry ], [ %m1, %loop ]", "  %k = phi i64 [ 0, %entry ], [ %k1, %loop ]"], result="%r",
                           done=["  %r = phi i64 [ 0, %entry ], [ %k1, %loop ]"]) for t in ("half", "bfloat", "float", "double", "fp128", "x86_fp80"))
    return maps_and_folds([(t, f) for t in ("half", "bfloat", "float", "double", "fp128", "x86_fp80")]) + compare


@case
def scalable_vectors(alone=True):
    v = ["add T %x, %x", "xor T %y0, %x"]
    f = ["fadd T %x, %x", "fmul T %y0, %x"]
    lone = lines("define void @vl(ptr noalias %p, i64 %n) {", "entry:", "  %vs = call i64 @llvm.vscale.i64()", "  %step = shl i64 %vs, 2", "  br label %loop", "loop:", "  %i = phi i64 [ 0, %entry ], [ %next, %loop ]",
                 "  %q = getelementptr inbounds <vscale x 4 x i32>, ptr %p, i64 %i", "  %x = load <vscale x 4 x i32>, ptr %q", "  %e = extractelement <vscale x 4 x i32> %x, i64 %i", "  %y = insertelement <vscale x 4 x i32> %x, i32 %e, i32 0",
                 "  %s = shufflevector <vscale x 4 x i32> %y, <vscale x 4 x i32> poison, <vscale x 4 x i32> zeroinitializer", "  store <vscale x 4 x i32> %s, ptr %q", "  %next = add i64 %i, %step", "  %more = icmp ult i64 %next, %n",
                 "  br i1 %more, label %loop, label %done", "done:", "  ret void", "}", "declare i64 @llvm.vscale.i64()")
    return maps_and_folds([("<vscale x 4 x i32>", v), ("<vscale x 2 x i64>", v), ("<vscale x 16 x i1>", v), ("<vscale x 2 x double>", f)]) + (lone if alone else "")


@case
def fixed_vectors():
    v = ["add T %x, %x", "xor T %y0, %x", "lshr T %y1, %x"]
    lane = "".join(loop(lines(f"  %p = getelementptr inbounds {t}, ptr %in, i64 %i", f"  %x = load {t}, ptr %p", f"  %e = extractelement {t} %x, i64 %i", f"  %y = insertelement {t} %x, {e} %e, i64 %i", f"  %f = extractelement {t} %y, i32 {n + 5}",
                              f"  %w = insertelement {t} %y, {e} %f, i32 {n + 9}", f"  %s = shufflevector {t} %w, {t} poison, <{n} x i32> <" + ", ".join(f"i32 {(n - 1 - k) if k % 3 else 'poison'}" if k % 3 == 0 else f"i32 {n - 1 - k}" for k in range(n)).replace("i32 poison", "i32 poison") + ">",
                              f"  %q = getelementptr inbounds {t}, ptr %out, i64 %i", f"  store {t} %s, ptr %q"), name=f"lanes_{k}") for k, (t, e, n) in enumerate([("<4 x i32>", "i32", 4), ("<3 x i24>", "i24", 3), ("<64 x i8>", "i8", 64), ("<2 x i128>", "i128", 2), ("<1 x i64>", "i64", 1)]))
    casts = loop(lines("  %p = getelementptr inbounds <3 x i16>, ptr %in, i64 %i", "  %x = load <3 x i16>, ptr %p", "  %a = bitcast <3 x i16> %x to <2 x i24>", "  %b = bitcast <2 x i24> %a to i48", "  %c = bitcast i48 %b to <6 x i8>",
                       "  %d = bitcast <6 x i8> %c to <48 x i1>", "  %e = bitcast <48 x i1> %d to <16 x i3>", "  %f = bitcast <16 x i3> %e to <2 x i24>", "  %q = getelementptr inbounds <2 x i24>, ptr %out, i64 %i", "  store <2 x i24> %f, ptr %q"), name="casts")
    pointers = loop(lines("  %p = getelementptr inbounds <2 x ptr>, ptr %in, i64 %i", "  %x = load <2 x ptr>, ptr %p", "  %g = getelementptr i8, <2 x ptr> %x, <2 x i64> <i64 1, i64 2>", "  %q = getelementptr inbounds <2 x ptr>, ptr %out, i64 %i",
                          "  store <2 x ptr> %g, ptr %q", "  %one = extractelement <2 x ptr> %g, i32 0", "  store i8 1, ptr %one"), name="pointers")
    return maps_and_folds([(t, v) for t in ("<4 x i32>", "<2 x i128>", "<3 x i24>", "<64 x i8>", "<256 x i1>", "<512 x i1>", "<128 x i64>")]) + lane + casts + pointers


@case
def other_address_spaces():
    body = lines("  %p = getelementptr inbounds i32, ptr addrspace(1) %in, i64 %i", "  %x = load i32, ptr addrspace(1) %p", "  %y = add i32 %x, 1", "  %q = getelementptr inbounds i32, ptr addrspace(1) %out, i64 %i", "  store i32 %y, ptr addrspace(1) %q")
    mixed = lines("  %p = getelementptr inbounds i32, ptr addrspace(270) %in, i32 5", "  %c = addrspacecast ptr addrspace(270) %p to ptr", "  %x = load i32, ptr %c", "  %g = getelementptr inbounds i32, ptr %c, i64 %i", "  %d = addrspacecast ptr %g to ptr addrspace(270)",
                  "  %e = ptrtoint ptr addrspace(270) %d to i32", "  %y = add i32 %x, %e", "  %q = getelementptr inbounds i32, ptr %out, i64 %i", "  store i32 %y, ptr %q", "  store ptr addrspace(270) %d, ptr %out")
    cell = lines("  %len = load i32, ptr addrspace(1) %in", "  %buf = load ptr addrspace(1), ptr %out", "  %q = getelementptr inbounds i32, ptr addrspace(1) %buf, i64 %i", "  store i32 %len, ptr addrspace(1) %q")
    table = "@t1 = addrspace(1) constant [4 x i8] c\"abcd\"\n@t0 = constant ptr addrspace(1) @t1\n"
    use = lines("  %k = and i64 %i, 3", "  %p = getelementptr inbounds [4 x i8], ptr addrspace(1) @t1, i64 0, i64 %k", "  %x = load i8, ptr addrspace(1) %p", "  %q = getelementptr inbounds i8, ptr %out, i64 %i", "  store i8 %x, ptr %q")
    copy = lines("  %p = getelementptr inbounds i8, ptr addrspace(1) %in, i64 %i", "  call void @llvm.memcpy.p0.p1.i64(ptr %out, ptr addrspace(1) %p, i64 16, i1 false)")
    guard_as270 = loop("  %len = load i32, ptr %s\n  %q = getelementptr inbounds i32, ptr %out, i64 %i\n  store i32 %len, ptr %q", args="ptr %s, ptr addrspace(270) %other, ptr %out, i64 %n", name="guard_as270",
                       before=["  %p270 = getelementptr inbounds i8, ptr addrspace(270) %other, i32 4", "  %prior = load i32, ptr addrspace(270) %p270"], ret="i32", result="%prior")
    return table + loop(body, args="ptr addrspace(1) noalias %in, ptr addrspace(1) noalias %out, i64 %n") + loop(mixed, args="ptr addrspace(270) %in, ptr %out, i64 %n", name="g") + loop(cell, args="ptr addrspace(1) %in, ptr %out, i64 %n", name="h") + loop(
        use, name="k") + loop(copy, args="ptr addrspace(1) %in, ptr %out, i64 %n", name="m") + guard_as270 + "declare void @llvm.memcpy.p0.p1.i64(ptr, ptr addrspace(1), i64, i1)\n"


@case
def empty_types():
    body = lines("  %p = getelementptr inbounds {}, ptr %in, i64 %i", "  %x = load {}, ptr %p", "  store {} %x, ptr %out", "  %a = load [0 x i32], ptr %in", "  store [0 x i32] %a, ptr %out", "  %s = load { i8, {}, [0 x i64], [4 x {}] }, ptr %p",
                 "  %t = insertvalue { i8, {}, [0 x i64], [4 x {}] } %s, i8 3, 0", "  store { i8, {}, [0 x i64], [4 x {}] } %t, ptr %out", "  call void @llvm.memcpy.p0.p0.i64(ptr %out, ptr %in, i64 0, i1 false)",
                 "  %e = extractvalue { i8, {}, [0 x i64], [4 x {}] } %s, 3", "  store [4 x {}] %e, ptr %in", "  %g = getelementptr inbounds [0 x i8], ptr %out, i64 0, i64 %i", "  store i8 1, ptr %g")
    return "@none = constant {} zeroinitializer\n@nothing = internal global [0 x i8] zeroinitializer\ndeclare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1)\n" + loop(body, before=["  %slot = alloca {}", "  %many = alloca [0 x i64], i64 %n", "  store {} zeroinitializer, ptr %slot", "  call void @keep(ptr %many)"]) + loop(
        "  %x = load {}, ptr @none\n  %q = getelementptr {}, ptr @nothing, i64 %i\n  store i8 1, ptr %q", name="g") + "declare void @keep(ptr)\n"


@case
def aggregates():
    """Structures of structures by value: 2^12 members, and as many levels as members."""
    out = ["%t0 = type { i64, i8 }"] + [f"%t{k} = type {{ %t{k - 1}, %t{k - 1} }}" for k in range(1, 13)] + ["%d0 = type { i8 }"] + [f"%d{k} = type {{ %d{k - 1}, i8 }}" for k in range(1, 60)]
    body = lines("  %x = load %t12, ptr %in", "  %y = insertvalue %t12 %x, i64 %i, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0", "  store %t12 %y, ptr %out", "  %u = load %d59, ptr %in", "  %v = insertvalue %d59 %u, i8 1, 1", "  store %d59 %v, ptr %out",
                 "  %w = load [3 x [3 x [3 x [3 x [3 x i8]]]]], ptr %in", "  store [3 x [3 x [3 x [3 x [3 x i8]]]]] %w, ptr %out", "  store [8 x [8 x [8 x [8 x [8 x i8]]]]] zeroinitializer, ptr %out")
    return lines(out) + loop(body)


@case
def volatile_and_atomic():
    body = lines("  %p = getelementptr inbounds i32, ptr %in, i64 %i", "  %x = load volatile i32, ptr %p", "  store volatile i32 %x, ptr %out", "  %a = load atomic i32, ptr %p seq_cst, align 4", "  store atomic i32 %a, ptr %out release, align 4",
                 "  %r = atomicrmw add ptr %out, i32 %x acq_rel", "  %f = atomicrmw uinc_wrap ptr %out, i32 %r monotonic", "  %c = cmpxchg weak ptr %out, i32 %f, i32 %x acq_rel monotonic", "  %v = extractvalue { i32, i1 } %c, 0", "  fence seq_cst",
                 "  %d = load atomic i64, ptr %in unordered, align 8", "  call void @llvm.memset.p0.i64(ptr %out, i8 0, i64 8, i1 true)")
    mixed = loop(lines("  %p = getelementptr inbounds i32, ptr %in, i64 %i", "  %x = load i32, ptr %p", "  %z = add i32 %x, 1", "  %q = getelementptr inbounds i32, ptr %out, i64 %i", "  store i32 %z, ptr %q", "  store atomic i32 %z, ptr %in monotonic, align 4"), name="g")
    spin = lines("define void @spin(ptr %p) {", "entry:", "  br label %h", "h:", "  %c = cmpxchg ptr %p, i32 0, i32 1 acquire monotonic", "  %ok = extractvalue { i32, i1 } %c, 1", "  br i1 %ok, label %done, label %h", "done:", "  ret void", "}")
    return "declare void @llvm.memset.p0.i64(ptr, i8, i64, i1)\n" + loop(body) + mixed + spin


@case
def undefined_values():
    phis = ["  %a = phi i32 [ undef, %entry ], [ %a1, %loop ]", "  %b = phi i32 [ poison, %entry ], [ undef, %loop ]", "  %c = phi ptr [ inttoptr (i64 4096 to ptr), %entry ], [ %c1, %loop ]", "  %d = phi ptr [ null, %entry ], [ poison, %loop ]",
            "  %e = phi i64 [ ptrtoint (ptr @g to i64), %entry ], [ %e1, %loop ]", "  %u = phi <4 x i32> [ <i32 1, i32 undef, i32 poison, i32 4>, %entry ], [ %u1, %loop ]"]
    body = lines("  %x = load i32, ptr %c", "  %a1 = add nsw i32 %a, %x", "  %y = xor i32 %b, undef", "  %fr = freeze i32 %y", "  store i32 %fr, ptr %c", "  %c1 = getelementptr inbounds i8, ptr %c, i64 poison", "  %s = select i1 undef, i32 %a1, i32 poison", "  store i32 %s, ptr %out",
                 "  store i32 poison, ptr getelementptr inbounds (i8, ptr @g, i64 4)", "  %z = zext i32 %a1 to i64", "  %e1 = add i64 %e, %z", "  %w = icmp eq ptr %d, @g", "  %wz = zext i1 %w to i8", "  store i8 %wz, ptr undef", "  %sh = shl i32 %x, 40",
                 "  store i32 %sh, ptr %out", "  %u1 = add <4 x i32> %u, <i32 poison, i32 1, i32 undef, i32 2>", "  %dv = udiv i32 %x, poison", "  store i32 %dv, ptr poison", "  %nz = sdiv i32 -2147483648, %a1", "  store i32 %nz, ptr %out")
    test = lines("define void @branches(ptr %p, i64 %n) {", "entry:", "  br label %h", "h:", "  %i = phi i64 [ undef, %entry ], [ %j, %l ]", "  store i64 %i, ptr %p", "  br i1 undef, label %l, label %m", "m:", "  switch i32 poison, label %l [ i32 1, label %done ]", "l:",
                 "  %j = add nuw nsw i64 %i, poison", "  br i1 poison, label %h, label %done", "done:", "  ret void", "}")
    return "@g = global [8 x i8] zeroinitializer\n" + loop(body, phis=phis) + test


@case
def ends_of_the_numbers(least=-2**63, most=2**63 - 1):
    return switched(ends(least, most))


def ends(least=-2**63, most=2**63 - 1):
    """Offsets, steps and distances of INT64_MIN and INT64_MAX: turning one around or adding the size of an access does not fit into int64_t."""
    out = []
    for k, d in enumerate((least, least + 1, most, most - 3, least // 2, 2**32)):
        out.append(loop(lines("  %p = getelementptr i32, ptr %in, i64 %i", "  store i32 7, ptr %p", f"  %q = getelementptr i8, ptr %p, i64 {d}", "  %x = load i32, ptr %q", "  store i32 %x, ptr %q", "  %y = load i32, ptr %p", "  %acc1 = add i32 %acc, %y"), args="ptr noalias %in, i64 %n",
                        name=f"apart{k}", ret="i32", phis=["  %acc = phi i32 [ 0, %entry ], [ %acc1, %loop ]"], result="%r", done=["  %r = phi i32 [ 0, %entry ], [ %acc1, %loop ]"]))
        out.append(loop(lines("  %p = getelementptr i32, ptr %in, i64 %i", "  %x = load i32, ptr %p", "  %q = getelementptr i32, ptr %out, i64 %o", f"  %q1 = getelementptr i8, ptr %q, i64 {d}", "  store i32 %x, ptr %q1", "  %c = icmp sgt i32 %x, 0", f"  %s = select i1 %c, i64 {d}, i64 0",
                              "  %o1 = add i64 %o, %s"), name=f"filter{k}", ret="i64", phis=["  %o = phi i64 [ 0, %entry ], [ %o1, %loop ]"], result="%r", done=["  %r = phi i64 [ 0, %entry ], [ %o1, %loop ]"]))
        out.append(loop(lines(f"  %lp = getelementptr i8, ptr %s, i64 {d}", "  %l0 = load i64, ptr %lp", f"  %lq = getelementptr i8, ptr %s, i64 {d - 8 if d > 0 else d + 8}", "  %l1 = load ptr, ptr %lq", "  %q = getelementptr i8, ptr %l1, i64 %i", "  %t = trunc i64 %l0 to i8", "  store i8 %t, ptr %q"),
                        args="ptr %s, i64 %n", name=f"cells{k}"))
        out.append(lines(f"define void @steps{k}(ptr noalias %p, i64 %n) {{", "entry:", "  br label %h", "h:", "  %i = phi i64 [ %n, %entry ], [ %j, %h ]", "  %q = getelementptr i8, ptr %p, i64 %i", "  store i8 1, ptr %q", f"  %j = add i64 %i, {d}", "  %more = icmp ne i64 %j, 0",
                         "  br i1 %more, label %h, label %done", "done:", "  ret void", "}"))
        out.append(lines(f"define void @grows{k}(ptr noalias %v, i64 %n) {{", "entry:", "  %lenp = getelementptr i8, ptr %v, i64 16", "  %datap = getelementptr i8, ptr %v, i64 8", "  br label %h", "h:", "  %i = phi i64 [ 0, %entry ], [ %j, %put ]", "  %len = load i64, ptr %lenp",
                         f"  %l1 = add i64 %len, {d}", "  %cap = load i64, ptr %v", "  %full = icmp ugt i64 %l1, %cap", "  br i1 %full, label %grow, label %put", "grow:", "  call void @grow(ptr %v)", "  br label %put", "put:", "  %data = load ptr, ptr %datap", "  %q = getelementptr i8, ptr %data, i64 %l1",
                         "  store i8 1, ptr %q", "  store i64 %l1, ptr %lenp", "  %j = add i64 %i, 1", "  %more = icmp ult i64 %j, %n", "  br i1 %more, label %h, label %done", "done:", "  ret void", "}"))
    return "declare void @grow(ptr) cold noinline\n" + "".join(out)


@case
def other_targets():
    """32-bit pointers. The plugin is loaded for every target of a build, wasm included."""
    return None  # see module()


# ---------------------------------------------------------------------------------------------------------------------
# Growing vectors, calls and sheer size


def pushes(count, name="f", vectors=1, extra=()):
    """A loop that pushes `count` bytes in each turn, each behind a test whether the vector is full and a call that lets it grow."""
    out = [f"define i64 @{name}(ptr noalias %in, i64 %n, {', '.join(f'ptr noalias %v{k}' for k in range(vectors))}) {{", "entry:"]
    for k in range(vectors):
        out += [f"  %datap{k} = getelementptr inbounds i8, ptr %v{k}, i64 8", f"  %lenp{k} = getelementptr inbounds i8, ptr %v{k}, i64 16", f"  %len{k}s = load i64, ptr %lenp{k}"]
    out += ["  br label %h", "h:", f"  %i = phi i64 [ 0, %entry ], [ %next, %p{count} ]"] + [f"  %s{k} = phi i64 [ 0, %entry ], [ %x{count}, %p{count} ]" for k in range(2)]
    out += ["  %q = getelementptr inbounds i8, ptr %in, i64 %i", "  %b = load i8, ptr %q", "  %x0 = add i64 %s0, %s1", "  br label %p0"]
    for k in range(count):
        v = k % vectors
        out += [f"p{k}:"] + ([f"  %x{k} = phi i64 [ %x{k - 1}, %w{k - 1} ]"] if k else [])
        out += [f"  %l{k} = load i64, ptr %lenp{v}", f"  %c{k} = load i64, ptr %v{v}", f"  %f{k} = icmp eq i64 %l{k}, %c{k}", f"  br i1 %f{k}, label %g{k}, label %w{k}", f"g{k}:", f"  %r{k} = call i64 @grow(ptr %v{v}, i64 %l{k})", f"  br label %w{k}", f"w{k}:",
                f"  %d{k} = load ptr, ptr %datap{v}", f"  %a{k} = getelementptr inbounds i8, ptr %d{k}, i64 %l{k}", f"  store i8 %b, ptr %a{k}", f"  %m{k} = add i64 %l{k}, 1", f"  store i64 %m{k}, ptr %lenp{v}", f"  br label %p{k + 1}"]
    out += [f"p{count}:", f"  %x{count} = phi i64 [ {'%x' + str(count - 1)}, %w{count - 1} ]", "  %next = add nuw i64 %i, 1", "  %more = icmp ult i64 %next, %n", "  br i1 %more, label %h, label %done", "done:", f"  ret i64 %x{count}", "}"]
    return lines(out)


@case
def two_growths_in_a_turn():
    return "declare i64 @grow(ptr, i64) cold noinline\n" + pushes(1, "one") + pushes(2, "two") + pushes(3, "three", vectors=2) + pushes(5, "five", vectors=3)


@case
def sixty_growths_in_a_turn():
    return "declare i64 @grow(ptr, i64) cold noinline\n" + pushes(60) + pushes(150, "g", vectors=2)


@case
def many_bytes_in_a_turn(count=100):
    """Hundreds of bytes read in one turn and each compared with something: a scan asks for each of them what happens for each of its 256 values."""
    body = ["  %z0 = add i64 %s, 0"]
    for k in range(count):
        body += [f"  %p{k} = getelementptr inbounds i8, ptr %cur, i64 {k}", f"  %b{k} = load i8, ptr %p{k}", f"  %e{k} = zext i8 %b{k} to i64", f"  %y{k} = xor i64 %e{k}, {k}", f"  %z{k + 1} = add i64 %z{k}, %y{k}"]
    body += [f"  %cur1 = getelementptr inbounds i8, ptr %cur, i64 {count}"]
    return loop(lines(body), args="ptr noalias %in, i64 %n", ret="i64", phis=["  %cur = phi ptr [ %in, %entry ], [ %cur1, %loop ]", f"  %s = phi i64 [ 0, %entry ], [ %z{count}, %loop ]"], result="%r", done=[f"  %r = phi i64 [ 0, %entry ], [ %z{count}, %loop ]"])


@case
def chain_of_calls(count=700):
    """A loop that calls a function that calls a function ..."""
    out = [f"define internal i64 @c{k}(i64 %x) noinline {{\n  %y = add i64 %x, {k}\n  %r = call i64 @c{k + 1}(i64 %y)\n  ret i64 %r\n}}\n" for k in range(count)]
    return f"define internal i64 @c{count}(i64 %x) noinline {{\n  %y = xor i64 %x, 5\n  ret i64 %y\n}}\n" + "".join(out) + loop("  %q = getelementptr inbounds i64, ptr %out, i64 %i\n  %x = call i64 @c0(i64 %i)\n  store i64 %x, ptr %q")


@case
def many_small_loops(count=100):
    """A hundred loops in one function that write: each guard is tried on a copy of the whole function first."""
    out = ["define void @f(ptr %s, i64 %n) {", "entry:", "  br label %h0"]
    for k in range(count):
        out += [f"h{k}:", f"  %i{k} = phi i64 [ 0, %{f'x{k - 1}' if k else 'entry'} ], [ %j{k}, %h{k} ]", f"  %d{k} = load ptr, ptr %s", f"  %q{k} = getelementptr inbounds i8, ptr %d{k}, i64 %i{k}", f"  store i8 {k % 100}, ptr %q{k}", f"  %j{k} = add nuw i64 %i{k}, 1", f"  %m{k} = icmp ult i64 %j{k}, %n",
                f"  br i1 %m{k}, label %h{k}, label %x{k}", f"x{k}:", f"  br label %{f'h{k + 1}' if k < count - 1 else 'done'}"]
    return lines(out, "done:", "  ret void", "}")


@case
def many_loops_that_cannot_be_guarded(count=600):
    """600 loops with a call or without a store, one after the other. Nothing is drafted, and it should not take a copy of the function to see that. And
    ScalarEvolution goes from a loop to all loops before it by recursion: asked about the last one first it needs more stack than a thread of rustc has."""
    out = ["declare i64 @other(i64)", "define i64 @f(ptr %s, ptr %ends) {", "entry:", "  %n0 = load i64, ptr %ends", "  br label %h0"]
    for k in range(count):
        before = f"x{k - 1}" if k else "entry"
        out += [f"h{k}:", f"  %i{k} = phi i64 [ 0, %{before} ], [ %j{k}, %h{k} ]", f"  %z{k} = phi i64 [ 0, %{before} ], [ %y{k}, %h{k} ]", f"  %q{k} = getelementptr inbounds i64, ptr %s, i64 %i{k}", f"  %v{k} = load i64, ptr %q{k}",
                f"  %y{k} = call i64 @other(i64 %z{k})" if k % 2 else f"  %y{k} = add i64 %z{k}, %v{k}", f"  %j{k} = add nuw i64 %i{k}, 1", f"  %m{k} = icmp ult i64 %j{k}, %n{k}", f"  br i1 %m{k}, label %h{k}, label %x{k}", f"x{k}:"]
        out += [f"  %e{k} = getelementptr inbounds i64, ptr %ends, i64 {k + 1}", f"  %n{k + 1} = load i64, ptr %e{k}", f"  br label %h{k + 1}"] if k < count - 1 else ["  br label %done"]
    return lines(out, "done:", f"  ret i64 %y{count - 1}", "}")


@case
def many_freezes(count=800):
    """800 `freeze` of values that may have none: each looks below its terms for what could have made poison."""
    body = ["  %p = getelementptr inbounds i32, ptr %in, i64 %i", "  %x0 = load i32, ptr %p"]
    for k in range(count):
        body += [f"  %y{k} = add nsw i32 %x{k}, {k + 1}", f"  %x{k + 1} = freeze i32 %y{k}"]
    return loop(lines(body, "  %q = getelementptr inbounds i32, ptr %out, i64 %i", f"  store i32 %x{count}, ptr %q"))


@case
def long_line_of_steps(count=600):
    """Each instruction needs the one before it, as in the rounds of a hash that are written out: whoever goes up by recursion needs a frame for each."""
    body = ["  %p = getelementptr inbounds i64, ptr %in, i64 %i", "  %x0 = load i64, ptr %p"]
    for k in range(count):
        body += [f"  %x{k + 1} = " + ("mul i64 %x{0}, {1}", "xor i64 %x{0}, {1}", "add nsw i64 %x{0}, {1}", "lshr i64 %x{0}, 1", "sub i64 {1}, %x{0}", "or i64 %x{0}, 1")[k % 6].format(k, 2 * k + 3)]
    return loop(lines(body, "  %q = getelementptr inbounds i64, ptr %out, i64 %i", f"  store i64 %x{count}, ptr %q"))


# ---------------------------------------------------------------------------------------------------------------------
# Part-2 hardening regressions (evis_vec_symbolic, evis_vec_walker, evis_vec_pixel, evis_common)


@case
def accumulators_again():
    """Unwrapped 45-level select accumulator diamond (exercises evis_vec_walker.cpp Walker::peel memoization)."""
    return accumulators()


@case
def steps_again():
    """3000 sequential steps in one turn (exercises iterative Reader::read and Trial::get in evis_vec_pixel.cpp on 2 MB stack)."""
    return long_line_of_steps(3000)


@case
def calls_again():
    """6000-deep call chain (exercises TransitiveIndex + SCC reachability + SHA-NI in evis_common.cpp)."""
    return chain_of_calls(6000)


@case
def conditions_again():
    """Unwrapped 45-level boolean condition diamond (exercises KnownMemo + Seen in evis_vec_coldexit.cpp & evis_vec_symbolic.cpp)."""
    return conditions()


@case
def lattice_again(levels=8):
    """Unwrapped 8-level boolean lattice (exercises KnownMemo + Seen in evis_vec_coldexit.cpp & evis_vec_symbolic.cpp)."""
    return lattice(levels)


@case
def ends_again(least=-2**63, most=2**63 - 1):
    """Unwrapped INT64_MIN/INT64_MAX offsets (exercises farOffset + wrap-safe unsigned offset arithmetic in evis_vec_coldexit.cpp)."""
    return ends(least, most)


@case
def coldexit_hardening(scalable=True):
    """Direct-store coldexit loops exercising Summary::Summary scalable loads, Walker::gep vector GEPs,
    Walker::arrive undef unsupported-type PHIs, Walker::run pointer/number INT64_MAX overlap, and far cell offsets."""
    panic = "declare void @cold_panic() cold noreturn\n"
    vec_gep_and_undef_phi = lines(
        "define void @coldexit_vec_gep_undef_phi(ptr noalias %in, ptr noalias %out, i64 %n) nounwind {",
        "entry:",
        "  %some = icmp ne i64 %n, 0",
        "  br i1 %some, label %loop, label %done",
        "loop:",
        "  %i = phi i64 [ 0, %entry ], [ %next, %merge ]",
        "  %p = getelementptr inbounds i8, ptr %in, i64 %i",
        "  %x = load i8, ptr %p",
        "  %bad = icmp eq i8 %x, 99",
        "  br i1 %bad, label %boom, label %ok",
        "boom:",
        "  call void @cold_panic()",
        "  unreachable",
        "ok:",
        "  %vg = getelementptr i8, ptr %in, <2 x i64> <i64 0, i64 1>",
        "  %vp = extractelement <2 x ptr> %vg, i32 0",
        "  %vx = load i8, ptr %vp",
        "  %cond = icmp ugt i8 %x, 5",
        "  br i1 %cond, label %left, label %right",
        "left:",
        "  br label %merge",
        "right:",
        "  br label %merge",
        "merge:",
        "  %u128 = phi i128 [ undef, %left ], [ undef, %right ]",
        "  %uas1 = phi ptr addrspace(1) [ undef, %left ], [ undef, %right ]",
        "  %y = add i8 %x, %vx",
        "  %q = getelementptr inbounds i8, ptr %out, i64 %i",
        "  store i8 %y, ptr %q",
        "  %next = add nuw i64 %i, 1",
        "  %more = icmp ult i64 %next, %n",
        "  br i1 %more, label %loop, label %done",
        "done:",
        "  ret void",
        "}",
    )
    ptr_num_far_overlap = lines(
        "define void @coldexit_ptr_num_far_overlap(ptr %base, ptr noalias %out, i64 %n) nounwind {",
        "entry:",
        "  %some = icmp ne i64 %n, 0",
        "  br i1 %some, label %loop, label %done",
        "loop:",
        "  %i = phi i64 [ 0, %entry ], [ %next, %ok ]",
        "  %pi = getelementptr i8, ptr %base, i64 %i",
        "  %pfar = getelementptr i8, ptr %pi, i64 9223372036854775807",
        "  %loaded_ptr = load ptr, ptr %pfar",
        "  %is_null = icmp eq ptr %loaded_ptr, null",
        "  br i1 %is_null, label %boom, label %ok",
        "boom:",
        "  call void @cold_panic()",
        "  unreachable",
        "ok:",
        "  %qfar = getelementptr i8, ptr %pi, i64 -9223372036854775808",
        "  store i64 42, ptr %qfar",
        "  %v = load i8, ptr %loaded_ptr",
        "  %qo = getelementptr inbounds i8, ptr %out, i64 %i",
        "  store i8 %v, ptr %qo",
        "  %next = add nuw i64 %i, 1",
        "  %more = icmp ult i64 %next, %n",
        "  br i1 %more, label %loop, label %done",
        "done:",
        "  ret void",
        "}",
    )
    far_cell = lines(
        "define void @coldexit_far_cell(ptr noalias %in, ptr noalias %out, i64 %n) nounwind {",
        "entry:",
        "  %slot = alloca i64",
        "  store i64 7, ptr %slot",
        "  %some = icmp ne i64 %n, 0",
        "  br i1 %some, label %loop, label %done",
        "loop:",
        "  %i = phi i64 [ 0, %entry ], [ %next, %ok ]",
        "  %ap = getelementptr i8, ptr %slot, i64 9223372036854775804",
        "  %av = load i64, ptr %ap",
        "  %bad = icmp eq i64 %av, 0",
        "  br i1 %bad, label %boom, label %ok",
        "boom:",
        "  call void @cold_panic()",
        "  unreachable",
        "ok:",
        "  store i64 %i, ptr %ap",
        "  %t = trunc i64 %av to i8",
        "  %q = getelementptr inbounds i8, ptr %out, i64 %i",
        "  store i8 %t, ptr %q",
        "  %next = add nuw i64 %i, 1",
        "  %more = icmp ult i64 %next, %n",
        "  br i1 %more, label %loop, label %done",
        "done:",
        "  ret void",
        "}",
    )
    if not scalable:
        return panic + vec_gep_and_undef_phi + ptr_num_far_overlap + far_cell
    scalable_cold = lines(
        "define void @coldexit_scalable_dead_load(ptr noalias %in, ptr noalias %out, ptr %cell, i64 %n) nounwind {",
        "entry:",
        "  %some = icmp ne i64 %n, 0",
        "  br i1 %some, label %loop, label %done",
        "loop:",
        "  %i = phi i64 [ 0, %entry ], [ %next, %latch ]",
        "  %p = getelementptr inbounds i8, ptr %in, i64 %i",
        "  %x = load i8, ptr %p",
        "  %bad = icmp eq i8 %x, 99",
        "  br i1 %bad, label %boom, label %check_sv",
        "boom:",
        "  call void @cold_panic()",
        "  unreachable",
        "check_sv:",
        "  br i1 false, label %dead_sv, label %latch",
        "dead_sv:",
        "  %sv = load <vscale x 4 x i8>, ptr %cell",
        "  store <vscale x 4 x i8> %sv, ptr %cell",
        "  br label %latch",
        "latch:",
        "  %y = add i8 %x, 1",
        "  %q = getelementptr inbounds i8, ptr %out, i64 %i",
        "  store i8 %y, ptr %q",
        "  %next = add nuw i64 %i, 1",
        "  %more = icmp ult i64 %next, %n",
        "  br i1 %more, label %loop, label %done",
        "done:",
        "  ret void",
        "}",
    )
    return panic + vec_gep_and_undef_phi + ptr_num_far_overlap + far_cell + scalable_cold


@case
def guess_mixed_widths(scalable=True):
    """Mixed-width, odd-width, non-default address-space, and scalable pre-loop stores read inside the loop.
    Reproduces the llvm-stress seeds 20 & 88 APInt::operator== bit-width mismatch crash in evis_vec_symbolic.cpp Walker::guess."""
    mixed_two = loop(
        lines("  %v = load i8, ptr %cell", "  %p = getelementptr inbounds i8, ptr %in, i64 %i", "  %x = load i8, ptr %p", "  %y = add i8 %x, %v",
              "  %q = getelementptr inbounds i8, ptr %out, i64 %i", "  store i8 %y, ptr %q"),
        args="ptr noalias %in, ptr noalias %out, ptr %cell, i64 %n", name="guess_i1_i8",
        before=["  store i1 true, ptr %cell", "  store i8 1, ptr %cell"])
    mixed_one = loop(
        lines("  %v = load i8, ptr %cell", "  %p = getelementptr inbounds i8, ptr %in, i64 %i", "  %x = load i8, ptr %p", "  %y = add i8 %x, %v",
              "  %q = getelementptr inbounds i8, ptr %out, i64 %i", "  store i8 %y, ptr %q"),
        args="ptr noalias %in, ptr noalias %out, ptr %cell, i64 %n", name="guess_only_i1",
        before=["  store i1 true, ptr %cell"])
    mixed_i7 = loop(
        lines("  %v = load i8, ptr %cell", "  %p = getelementptr inbounds i8, ptr %in, i64 %i", "  %x = load i8, ptr %p", "  %y = xor i8 %x, %v",
              "  %q = getelementptr inbounds i8, ptr %out, i64 %i", "  store i8 %y, ptr %q"),
        args="ptr noalias %in, ptr noalias %out, ptr %cell, i64 %n", name="guess_i7_i8",
        before=["  store i7 3, ptr %cell", "  store i8 3, ptr %cell"])
    as270 = loop(
        lines("  %v = load i8, ptr %slot", "  %p = getelementptr inbounds i8, ptr %in, i64 %i", "  %x = load i8, ptr %p", "  %y = add i8 %x, %v",
              "  %q = getelementptr inbounds i8, ptr %out, i64 %i", "  store i8 %y, ptr %q"),
        args="ptr noalias %in, ptr noalias %out, ptr addrspace(270) %p270, i64 %n", name="guess_as270",
        before=["  %slot = alloca i8", "  store i8 5, ptr %slot", "  %q270 = getelementptr inbounds i8, ptr addrspace(270) %p270, i32 4", "  store i8 1, ptr addrspace(270) %q270"])
    if not scalable:
        return mixed_two + mixed_one + mixed_i7 + as270
    scale_loop = lines(
        "define internal void @put_scale_i8(ptr %p, i8 %v) nounwind {",
        "  store i8 %v, ptr %p",
        "  ret void",
        "}",
        "define void @guess_scalable(ptr noalias %in, ptr noalias %out, ptr %cell, i64 %n) nounwind {",
        "entry:",
        "  store <vscale x 4 x i8> zeroinitializer, ptr %cell",
        "  store i8 1, ptr %cell",
        "  %some = icmp ne i64 %n, 0",
        "  br i1 %some, label %loop, label %done",
        "loop:",
        "  %i = phi i64 [ 0, %entry ], [ %next, %latch ]",
        "  %v = load i8, ptr %cell",
        "  br i1 false, label %dead_sv, label %latch",
        "dead_sv:",
        "  %sv = load <vscale x 4 x i8>, ptr %cell",
        "  store <vscale x 4 x i8> %sv, ptr %cell",
        "  br label %latch",
        "latch:",
        "  %p = getelementptr inbounds i8, ptr %in, i64 %i",
        "  %x = load i8, ptr %p",
        "  %y = add i8 %x, %v",
        "  %q = getelementptr inbounds i8, ptr %out, i64 %i",
        "  call void @put_scale_i8(ptr %q, i8 %y)",
        "  %next = add nuw i64 %i, 1",
        "  %more = icmp ult i64 %next, %n",
        "  br i1 %more, label %loop, label %done",
        "done:",
        "  ret void",
        "}",
    )
    return mixed_two + mixed_one + mixed_i7 + as270 + scale_loop


@case
def walker_cursor_and_reduction_diamonds():
    """45-level select cursor diamond (Walker::moved), 45-level umax/xor reduction diamond (Walker::reduction),
    undef unsupported-type inner PHIs (Walker::arrive), and scalar-ptr vector-index GEPs (Walker::gep)."""
    cur_body = ["  %p = getelementptr inbounds i32, ptr %in, i64 %i", "  %x = load i32, ptr %p", "  %q = getelementptr inbounds i32, ptr %out, i64 %o0", "  store i32 %x, ptr %q"]
    for k in range(45):
        cur_body += [f"  %c{k} = icmp sgt i32 %x, {k * 3 - 50}", f"  %u{k} = add i64 %o{k}, 1", f"  %v{k} = add i64 %o{k}, 2", f"  %o{k + 1} = select i1 %c{k}, i64 %u{k}, i64 %v{k}"]
    cur_fn = loop(lines(cur_body), name="cursor_select_diamond", ret="i64", phis=["  %o0 = phi i64 [ 0, %entry ], [ %o45, %loop ]"],
                  result="%r", done=["  %r = phi i64 [ 0, %entry ], [ %o45, %loop ]"])
    red_body = ["  %p = getelementptr inbounds i32, ptr %in, i64 %i", "  %x = load i32, ptr %p", "  %m0 = call i32 @llvm.umax.i32(i32 %acc, i32 %x)"]
    for k in range(45):
        red_body += [f"  %m{k + 1} = call i32 @llvm.umax.i32(i32 %m{k}, i32 %m{k})"]
    red_fn = "declare i32 @llvm.umax.i32(i32, i32)\n" + loop(
        lines(red_body, "  %q = getelementptr inbounds i32, ptr %out, i64 %i", "  store i32 %x, ptr %q"),
        name="reduction_umax_diamond", ret="i32", phis=["  %acc = phi i32 [ 0, %entry ], [ %m45, %loop ]"],
        result="%r", done=["  %r = phi i32 [ 0, %entry ], [ %m45, %loop ]"])
    arrive_fn = lines(
        "define void @arrive_undef_wide_and_vec_gep(ptr noalias %in, ptr noalias %out, i64 %n) nounwind {",
        "entry:",
        "  %some = icmp ne i64 %n, 0",
        "  br i1 %some, label %loop, label %done",
        "loop:",
        "  %i = phi i64 [ 0, %entry ], [ %next, %merge ]",
        "  %p = getelementptr inbounds i8, ptr %in, i64 %i",
        "  %x = load i8, ptr %p",
        "  %vg = getelementptr i8, ptr %in, <2 x i64> <i64 0, i64 1>",
        "  %vp = extractelement <2 x ptr> %vg, i32 0",
        "  %vx = load i8, ptr %vp",
        "  %cond = icmp ugt i8 %x, 5",
        "  br i1 %cond, label %left, label %right",
        "left:",
        "  br label %merge",
        "right:",
        "  br label %merge",
        "merge:",
        "  %u128 = phi i128 [ undef, %left ], [ undef, %right ]",
        "  %uas1 = phi ptr addrspace(1) [ undef, %left ], [ undef, %right ]",
        "  %y = add i8 %x, %vx",
        "  %q = getelementptr inbounds i8, ptr %out, i64 %i",
        "  store i8 %y, ptr %q",
        "  %next = add nuw i64 %i, 1",
        "  %more = icmp ult i64 %next, %n",
        "  br i1 %more, label %loop, label %done",
        "done:",
        "  ret void",
        "}",
    )
    return cur_fn + red_fn + arrive_fn


@case
def pixel_formula_extremes(scalable=True):
    """Pixel formula overflow/division/blowup/width/stack guards in evis_vec_pixel.cpp:
    chained lshr (__int128 floorOf overflow/SIGFPE), huge mul, 25-level udiv tree, i256 PHI pin,
    INT64_MAX alloca offset, scalable alloca access, and 3000-step pixel-eligible add chain."""
    lshr_body = ["  %p = getelementptr inbounds i64, ptr %in, i64 %i", "  %x0 = load i64, ptr %p"]
    for k in range(6):
        lshr_body += [f"  %s{k} = lshr i64 %x{k}, 32", f"  %x{k + 1} = add i64 %s{k}, 1"]
    lshr_body += ["  %m1 = mul i64 %x6, -4611686018427387904", "  %m2 = mul i64 %m1, 9223372036854775807",
                  "  %b = trunc i64 %m2 to i8", "  %q = getelementptr inbounds i8, ptr %out, i64 %i", "  store i8 %b, ptr %q"]
    lshr_fn = loop(lines(lshr_body), name="pixel_floor_mul_overflow")

    udiv_body = ["  %p = getelementptr inbounds i8, ptr %in, i64 %i", "  %b0 = load i8, ptr %p", "  %z0 = zext i8 %b0 to i32"]
    for k in range(25):
        udiv_body += [f"  %d{k}a = udiv i32 %z{k}, 3", f"  %d{k}b = udiv i32 %z{k}, 5", f"  %z{k + 1} = add i32 %d{k}a, %d{k}b"]
    udiv_body += ["  %res = trunc i32 %z25 to i8", "  %q = getelementptr inbounds i8, ptr %out, i64 %i", "  store i8 %res, ptr %q"]
    udiv_fn = loop(lines(udiv_body), name="pixel_udiv_blowup")

    wide_pin_fn = loop(
        lines("  %p = getelementptr inbounds i8, ptr %in, i64 %i", "  %b = load i8, ptr %p",
              "  %t = trunc i256 %big to i8", "  %y = add i8 %b, %t",
              "  %q = getelementptr inbounds i8, ptr %out, i64 %i", "  store i8 %y, ptr %q"),
        name="pixel_i256_pin", phis=["  %big = phi i256 [ 123456789012345678901234567890, %entry ], [ %big, %loop ]"])

    deep_valid_body = ["  %p = getelementptr inbounds i16, ptr %in, i64 %i", "  %w0 = load i16, ptr %p", "  %x0 = sext i16 %w0 to i32"]
    for k in range(3000):
        deep_valid_body += [f"  %x{k + 1} = add i32 %x{k}, 1"]
    deep_valid_body += ["  %shr = ashr i32 %x3000, 8", "  %res = trunc i32 %shr to i8",
                        "  %q = getelementptr inbounds i8, ptr %out, i64 %i", "  store i8 %res, ptr %q"]
    deep_valid_fn = loop(lines(deep_valid_body), name="pixel_3000_valid_steps")

    if not scalable:
        return lshr_fn + udiv_fn + wide_pin_fn + deep_valid_fn
    scalable_alloca_fn = loop(
        lines("  store <vscale x 4 x i8> zeroinitializer, ptr %slot", "  %sv = load <vscale x 4 x i8>, ptr %slot",
              "  %e = extractelement <vscale x 4 x i8> %sv, i32 0", "  %q = getelementptr inbounds i8, ptr %out, i64 %i", "  store i8 %e, ptr %q"),
        name="pixel_scalable_alloca", before=["  %slot = alloca <vscale x 4 x i8>"])
    return lshr_fn + udiv_fn + wide_pin_fn + deep_valid_fn + scalable_alloca_fn


# ---------------------------------------------------------------------------------------------------------------------


# What a case is made with, by pipeline, if not as it stands above. LLVM itself needs 2^60 steps for one of them and seconds for others, and does not take
# vectors of unknown length on x86, so -O3 gets less of those. `contracts` is for sizes that only src/ is made for.
ARGS = {
    "fibonacci_sums": {"O3": [26]},
    "fibonacci_growth": {"O3": [24]},
    "scalable_vectors": {"O3": [False]},
    "guess_mixed_widths": {"O3": [False]},
    "pixel_formula_extremes": {"O3": [False]},
    "coldexit_hardening": {"O3": [False]},
    "boolean_lattice": {"O3": [2]},                                 # O3 takes the switch away that keeps other engines out, see `switched`
    "ends_of_the_numbers": {"O3": [-2**61, 2**61 - 1]},
    "chain_of_calls": {"contracts": [4000]},
    "long_line_of_steps": {"contracts": [4000]},
    "long_chain_of_choices": {"contracts": [2000]},
    "many_freezes": {"O3": [400], "raw": [400], "contracts": [2000]},
}
# What is still open in unowned files outside Part-1 & Part-2 & coldexit follow-up. Not run unless EVIS_FUZZ_ALL=1.
ELSEWHERE = {
    "bytes_again": lambda: many_bytes_in_a_turn(600),               # evis_seq_parsers.cpp: each load against all others, for each byte (unowned)
}
if "EVIS_FUZZ_ALL" in os.environ:
    CASES |= ELSEWHERE


def module(name, pipeline="raw"):
    text = CASES[name](*ARGS.get(name, {}).get(pipeline, []))
    if name != "other_targets":
        return HEAD + re.sub(r"^(define .*?)(?= personality | \{$)", rf"\1 {CPU}", text, flags=re.M)
    body = "  %len = load i32, ptr %s\n  %d = load ptr, ptr %dp\n  %q = getelementptr inbounds i32, ptr %d, i32 %i\n  store i32 %len, ptr %q"
    return 'target datalayout = "e-m:e-p:32:32-p10:8:8-p20:8:8-i64:64-i128:128-n32:64-S128-ni:1:10:20"\ntarget triple = "wasm32-unknown-unknown"\n' + loop(
        body, args="ptr %s, i64 %n64, i32 %n", before=["  %dp = getelementptr inbounds i8, ptr %s, i32 4"]).replace("i64 [ 0", "i32 [ 0").replace("nuw i64 %i", "nuw i32 %i").replace("ult i64", "ult i32").replace("ne i64 %n", "ne i32 %n") + diamond_45_levels() + cursor_diamond().replace("@f(", "@filter(")


def runtimes():
    return " ".join(subprocess.run(["gcc", f"-print-file-name={x}"], capture_output=True, text=True, check=True).stdout.strip() for x in ("libasan.so", "libubsan.so"))


def libraries():
    """The library as it is used, and the one with the sanitizers."""
    if folder := os.environ.get("EVIS_FUZZ_PLUGIN"):
        return {"release": Path(folder) / "libevis.so", "asan": Path(folder) / "asan/libevis.so"}
    from evis_test_plugin import evis
    return {"release": evis(), "asan": evis(sanitize=True)}


PIPELINES = {"O3": "default<O3>", "raw": RAW}
ALONE = {"guard": "evis-clang-guard", "contracts": "evis-contract-module"}


def pipelines(name):
    return [*PIPELINES, *(p for p in ARGS.get(name, {}) if p not in PIPELINES)]


WRONG = re.compile(r"runtime error:|ERROR: AddressSanitizer|SUMMARY: \w*Sanitizer|PLEASE submit a bug report|broken IR|LLVM ERROR|Assertion")


def run(name, which, pipeline, library, limit=LIMIT, keep=None, text=None, extra_env=None):
    """One case through opt. Returns (seconds, what went wrong or an empty string, folder with what was written if `keep` is one)."""
    folder = Path(keep or tempfile.mkdtemp(prefix="evis-fuzz-"))
    try:
        ll = folder / "in.ll"
        ll.write_text(text or module(name, pipeline))
        env = {k: v for k, v in os.environ.items() if not k.startswith(("EVIS_", "PARE_"))}
        for f in ("survey", "contracts"):
            (folder / f).mkdir(exist_ok=True)
        env |= {"EVIS_SURVEY": str(folder / "survey"), "EVIS_SURVEY_ENGINES": "all", "EVIS_CONTRACT_MODE": "full", "EVIS_CONTRACT_OUT": str(folder / "contracts"), "EVIS_CONTRACT_FLAGS": FULL, "EVIS_CLANG_GUARD": "draft",
                "EVIS_CLANG_GUARD_ALL": "1", "EVIS_VEC_PREFIX": "1", "EVIS_ANTI_SLP": "auto", "EVIS_LOG": str(folder / "log.jsonl")}
        if extra_env:
            env |= extra_env
        if which == "asan":
            env |= {"LD_PRELOAD": runtimes(), "ASAN_OPTIONS": "detect_leaks=0:alloc_dealloc_mismatch=0:detect_container_overflow=0:halt_on_error=1:detect_stack_use_after_return=1", "UBSAN_OPTIONS": "halt_on_error=1:print_stacktrace=1"}
        # 2 MB of stack is what the threads of rustc have that run the passes. The sanitizers need many times as much for each call.
        stack = f"ulimit -s {2048 if which == 'release' else 65536}; "
        command = [str(kernels.LLVM / "opt"), f"-load-pass-plugin={library}", f"-passes={(PIPELINES | ALONE)[pipeline]}", str(ll), "-S", "-o", str(folder / "out.ll")]
        start = time.monotonic()
        try:
            r = subprocess.run(["bash", "-c", stack + 'exec "$@"', "-", *command], env=env, capture_output=True, text=True, timeout=limit, stdin=subprocess.DEVNULL)
        except subprocess.TimeoutExpired:
            return time.monotonic() - start, f"not done after {limit:g} s"
        took = time.monotonic() - start
        if r.returncode or WRONG.search(r.stderr):
            return took, f"exit code {r.returncode}\n{r.stderr[:3500]}"
        return took, ""
    finally:
        if not keep:
            shutil.rmtree(folder, ignore_errors=True)


def pool():
    return ThreadPoolExecutor(int(os.environ.get("EVIS_WORKERS", "2")))  # as many as the gate has given


class Hardening(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.libraries = libraries()

    def one(self, name):
        with pool() as workers:
            runs = {(w, p): workers.submit(run, name, w, p, library) for w, library in self.libraries.items() for p in pipelines(name)}
        for (which, pipeline), r in runs.items():
            with self.subTest(library=which, passes=pipeline):
                took, wrong = r.result()
                self.assertFalse(wrong, f"{name}, {which}, {pipeline}, {took:.2f} s: {wrong}")

    def test_the_guard_reads_a_cell_again_behind_a_store(self):
        """In front of the loop the C guard takes the value of a cell from an earlier load, if nothing can have written to it since. It looks back 100
        instructions. Behind the 100th it once went on in the block before, past a store that it had not looked at, and held the old value."""
        def text(padding, store):
            pads = [f"  %pad{k} = add i64 %{f'pad{k - 1}' if k else 'n'}, {k + 3}" for k in range(padding)]
            return HEAD + lines("define i64 @f(ptr %s, ptr %other, i64 %n) nounwind {", "entry:", "  %lenp = getelementptr inbounds i8, ptr %s, i64 8", "  %old = load i64, ptr %lenp", "  br label %front", "front:",
                                "  store i64 %n, ptr %lenp" if store else [], pads, "  br label %loop", "loop:", "  %i = phi i64 [ 0, %front ], [ %next, %loop ]", "  %len = load i64, ptr %lenp", "  %q = getelementptr inbounds i64, ptr %other, i64 %i",
                                "  store i64 %len, ptr %q", "  %next = add nuw i64 %i, 1", "  %more = icmp ult i64 %next, %n", "  br i1 %more, label %loop, label %done", "done:", f"  %r = add i64 %old, %{f'pad{padding - 1}' if padding else 'n'}", "  ret i64 %r", "}")
        for which, library in self.libraries.items():
            for padding in (0, 50, 98, 99, 100, 101, 150, 300):
                for store in (False, True):
                    with self.subTest(library=which, padding=padding, store=store), tempfile.TemporaryDirectory() as d:
                        took, wrong = run("the guard", which, "guard", library, keep=d, text=text(padding, store))
                        self.assertFalse(wrong)
                        out = (Path(d) / "out.ll").read_text()
                        held = re.search(r"%pare\.held\S* = freeze i64 (%\S+)", out) or re.search(r"call i1 @f\.pare\.guard\.0\(.*?i64 (%\S+?)[,)]", out)
                        self.assertTrue(held, out)
                        if store:
                            self.assertIn("pare.cell", held[1], "the value from before the store")
                        elif padding < 90:
                            self.assertEqual(held[1], "%old")

    def test_symbolic_walker_and_pixel_hardening(self):
        """Directly exercise conditions(), lattice(), and ends() through evis_vec_symbolic.cpp, evis_vec_walker.cpp, and evis_vec_pixel.cpp
        without hitting unowned evis_vec_coldexit.cpp."""
        def with_cpu(ir):
            return HEAD + re.sub(r"^(define .*?)(?= personality | \{$)", rf"\1 {CPU}", ir, flags=re.M)

        def via_helper_store(ir):
            # Rewrite simple stores into a 1-block internal helper call: evis_vec_symbolic & evis_vec_walker inline it via writesThrough,
            # while unowned evis_vec_coldexit.cpp skips calls in the loop body.
            helper = (
                f"define internal void @put_i8(ptr %p, i8 %v) {CPU} {{\n  store i8 %v, ptr %p\n  ret void\n}}\n"
                f"define internal void @put_i32(ptr %p, i32 %v) {CPU} {{\n  store i32 %v, ptr %p\n  ret void\n}}\n"
            )
            rewritten = re.sub(r"store (i8|i32) ([^,\n]+), ptr (%\S+)", r"call void @put_\1(ptr \3, \1 \2)", ir)
            return helper + rewritten

        def pixel_alloca_far():
            return loop(
                lines("  %ap = getelementptr i8, ptr %slot, i64 9223372036854775804", "  %av = load i64, ptr %ap",
                      "  %t = trunc i64 %av to i8", "  %q = getelementptr inbounds i8, ptr %out, i64 %i", "  store i8 %t, ptr %q"),
                name="pixel_alloca_far", before=["  %slot = alloca i64", "  store i64 7, ptr %slot"])

        # 1. evis_vec_pixel.cpp alone (EVIS_SURVEY_ENGINES=pixel) and
        # 2. Both evis_vec_symbolic.cpp AND evis_vec_walker.cpp via internal helper store (full survey engines=all)
        for name, gen in (("conditions", conditions), ("lattice", lattice), ("ends", ends), ("pixel_alloca_far", pixel_alloca_far)):
            text = with_cpu(gen())
            for which, library in self.libraries.items():
                with self.subTest(case=name, library=which, mode="pixel_only"), tempfile.TemporaryDirectory() as d:
                    took, wrong = run(name, which, "raw", library, keep=d, text=text, extra_env={"EVIS_SURVEY_ENGINES": "pixel"})
                    self.assertFalse(wrong, f"{name} {which} pixel_only ({took:.2f}s): {wrong}")
            helper_text = with_cpu(via_helper_store(gen()))
            for which, library in self.libraries.items():
                with self.subTest(case=name, library=which, mode="symbolic_and_walker_helper"):
                    took, wrong = run(name + "_helper", which, "raw", library, text=helper_text)
                    self.assertFalse(wrong, f"{name}_helper {which} ({took:.2f}s): {wrong}")

    def test_transitive_fingerprint_equivalence(self):
        """FunctionFingerprint::transitive must produce bit-for-bit identical SHA-256 digests between HashSlow (<= 128 functions)
        and TransitiveIndex + SCC reachability (> 128 functions), including chains, diamonds, 2-cycles, 5-cycles, self-loops, and decls."""
        sub_n = 100
        edges = {i: [] for i in range(sub_n)}
        for i in range(79):
            edges[i].append(i + 1)
        edges[5].append(40)
        edges[10].append(70)
        edges[0].append(80)
        for i in range(80, 84):
            edges[i].append(i + 1)
        edges[84].append(80)
        edges[82].append(85)
        edges[90].append(91)
        edges[91].extend([90, 92])
        edges[95].extend([95, 96])

        def build_mod(pad):
            parts = [HEAD, "declare i64 @ext_a(i64)\n"]
            for i in range(sub_n):
                body = [f"  %a0 = add i64 %x, {i + 7}"]
                cur = "%a0"
                for j, to in enumerate(edges[i]):
                    nxt = f"%c{j}"
                    body.append(f"  {nxt} = call i64 @fn_{to}(i64 {cur})")
                    cur = nxt
                if i in (0, 82, 95):
                    body.append(f"  %ea = call i64 @ext_a(i64 {cur})")
                    cur = "%ea"
                body.append(f"  ret i64 {cur}")
                parts.append(f"define internal i64 @fn_{i}(i64 %x) noinline {CPU} {{\n" + "\n".join(body) + "\n}\n")
            for k in range(pad):
                parts.append(f"define internal i64 @pad_{k}(i64 %x) noinline {CPU} {{\n  %y = add i64 %x, {k}\n  ret i64 %y\n}}\n")
            return "".join(parts)

        small_ir, large_ir = build_mod(0), build_mod(200)
        for which, library in self.libraries.items():
            with self.subTest(library=which), tempfile.TemporaryDirectory() as d_small, tempfile.TemporaryDirectory() as d_large:
                for label, ir, d in (("small", small_ir, d_small), ("large", large_ir, d_large)):
                    took, wrong = run("fp_" + label, which, "raw", library, keep=d, text=ir, extra_env={"EVIS_SURVEY_ENGINES": "hints", "EVIS_CONTRACT_MODE": "off"})
                    self.assertFalse(wrong, f"fp_{label} {which} ({took:.2f}s): {wrong}")
                recs_small = list((Path(d_small) / "survey").rglob("*.jsonl"))
                recs_large = list((Path(d_large) / "survey").rglob("*.jsonl"))
                self.assertEqual(len(recs_small), 1)
                self.assertEqual(len(recs_large), 1)
                fp_small = {o["function"]: o["fingerprint"] for o in map(json.loads, recs_small[0].read_text().splitlines())}
                fp_large = {o["function"]: o["fingerprint"] for o in map(json.loads, recs_large[0].read_text().splitlines())}
                self.assertEqual(len(fp_small), sub_n)
                for i in range(sub_n):
                    fn = f"fn_{i}"
                    self.assertEqual(fp_small[fn], fp_large[fn], f"fingerprint mismatch for {fn} on {which}")


for _name in CASES:
    setattr(Hardening, f"test_{_name}", lambda self, n=_name: self.one(n))


def table(names):
    bad = 0
    limit = float(os.environ.get("EVIS_FUZZ_LIMIT", "30"))
    workers = pool()
    runs = {(n, w, p): workers.submit(run, n, w, p, library, limit) for n in names or CASES for w, library in libraries().items() for p in pipelines(n)}
    for name in names or CASES:
        row = []
        for which in ("release", "asan"):
            for pipeline in pipelines(name):
                took, wrong = runs[name, which, pipeline].result()
                bad += bool(wrong)
                row.append(f"{took:7.2f} {(wrong.splitlines()[0][:16] if wrong else 'ok'):16}")
                if wrong and os.environ.get("EVIS_FUZZ_SAY"):
                    print(f"--- {name} {which} {pipeline}\n{wrong}", flush=True)
        print(f"{name:36}" + " ".join(row), flush=True)
    return bad


if __name__ == "__main__":
    if sys.argv[1:2] == ["--time"]:
        print(f"{'':36}{'release O3':25}{'release raw':25}{'asan O3':25}{'asan raw'}")
        sys.exit(bool(table(sys.argv[2:])))
    unittest.main(verbosity=2)

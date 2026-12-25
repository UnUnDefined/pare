#!/usr/bin/env python3
"""Tests of the prover for loops that need several engines at once: `walker_turn.py`, `walker_proofs.py`, `walker_planner.py`, and of what every key of a proof depends on.

    /home/micah/work/pare-ood/pare_slot.py --slots 2 -- python3 -B tools/test_evis_walker_proofs.py [Class ...]

The turns are those of tools/fixtures/walker_turns.json, and `Sample` writes a block for each: the five phases as LLVM IR, compiled like the blocks of the plugin. So a block can be wrong in
one place without another plugin. `Real` takes what libevis.so writes, and `Proved` in test_evis_vec_walker.py goes the whole way. The contracts are real ones, of the loops in LOOPS.

  Rules         what goes together and what does not, with the words of the fixture
  Turns         a turn is one turn of its contract; turns that are wrong in one way
  Blocks        all other proofs, for each turn that is allowed and several numbers of lanes
  Mutants       for each of the eleven obligations something that breaks it, and both solvers have to say so
  Digest        what the instructions mean is in the name of each proof
  Real          surveys that libevis.so has written: numbers in memory, cursors with different masks, tables, and each of these wrong in one place
  Entrances     areas that are read backwards (`reversed8`), which Bitwuzla did not finish in 200 s
  Upgrades      the stack that a proof knows, and the inverse of a 4x4 matrix of f64 within seconds
  Planner       from a survey to candidates, and what vec.py makes of them
"""
import copy
import dataclasses
import functools
import hashlib
import itertools
import json
import os
import re
import shutil
import subprocess
import sys
import time
import unittest
from pathlib import Path
from unittest import mock

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))

BASE = ROOT / "target/wh-h2b-test"

import test_evis_vec_walker as walker  # noqa: E402  its loops
from evis_opt import _context, adapters, vec  # noqa: E402
from evis_test_plugin import evis  # noqa: E402
from pare_contract import schema  # noqa: E402
from pare_opt_x86_ext import kernels, machine, planner, proofs, turns, walker_planner, walker_proofs, walker_turn  # noqa: E402
from pare_x86_core import solver  # noqa: E402

FIXTURE = {x["name"]: x for x in json.loads((TOOLS / "fixtures/walker_turns.json").read_text())["turns"]}
ALLOWED = [n for n, x in FIXTURE.items() if x["refused"] is None]
SYSROOT = subprocess.run(["rustc", "--print", "sysroot"], capture_output=True, text=True).stdout.strip()
FLAGS = "calls,undef,float,blocks"  # as the plugin has it in a build
PROVED, SPOILED = ("unsat", "unsat"), ("sat", "sat")
once = functools.lru_cache(None)
count = itertools.count()
WORK = None


def llvm(name, *args, env=None):
    clean = {k: v for k, v in os.environ.items() if not k.startswith(("PARE_", "EVIS_")) and k != "RUSTFLAGS"}
    r = subprocess.run([str(x) for x in (kernels.LLVM / name, *args)], env={**clean, "LD_LIBRARY_PATH": f"{SYSROOT}/lib", **{k: str(v) for k, v in (env or {}).items()}}, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=300)
    if r.returncode:
        raise AssertionError(f"{name}: {r.stderr[-3000:]}")
    return r


def fresh(name):
    d = WORK / f"{next(count)}-{name}"
    d.mkdir(parents=True)
    return d


# -- the loops of the fixture, for their contracts -----------------------------------------------------------------------------------------

HEAD = 'target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"\ntarget triple = "x86_64-unknown-linux-gnu"\n'
TAIL = """
declare void @quux(i64 noundef) cold noinline noreturn
declare void @frob() noinline
declare i8 @llvm.ctlz.i8(i8, i1)
declare i8 @llvm.uadd.sat.i8(i8, i8)
define internal noundef zeroext i1 @ok(i8 noundef %x, i8 noundef %k) noinline nounwind willreturn memory(none) {
  %y = xor i8 %x, %k
  %r = icmp ult i8 %y, 100
  ret i1 %r
}
"""
N, A, K, OUT = "i64 noundef %n", "ptr noalias noundef %a", "i8 noundef %k", "ptr noalias noundef %out"
LEN, CAP = "i64 noundef %len0", "i64 noundef %cap"


def loop(name, arguments, body, carried=(), ends="void", back="loop"):
    """for i in 0..n { x = a[i]; body }. `carried`: (phi, type, what it begins with, what it is in the next turn)"""
    phis = "".join(f"  %{p} = phi {t} [ {first}, %start ], [ {then}, %{back} ]\n" for p, t, first, then in carried)
    outs = "".join(f"  %{p}.out = phi {t} [ {first}, %start ], [ {then}, %{back} ]\n" for p, t, first, then in carried if ends == p)
    kind = next((t for p, t, *_ in carried if p == ends), "void")
    return f"""define {kind} @{name}({', '.join(arguments)}) nounwind "target-cpu"="x86-64-v3" {{
start:
  %none = icmp eq i64 %n, 0
  br i1 %none, label %out.block, label %{"loop" if back == "loop" else "loop"}
loop:
  %i = phi i64 [ 0, %start ], [ %next, %{back} ]
{phis}  %x.at = getelementptr inbounds nuw i8, ptr %a, i64 %i
  %x = load i8, ptr %x.at, align 1, !noundef !0
{body}  %next = add nuw i64 %i, 1
  %done = icmp eq i64 %next, %n
  br i1 %done, label %out.block, label %loop
out.block:
{outs}  ret {f"{kind} %{ends}.out" if outs else "void"}
}}
"""


PANIC = lambda on: f"  br i1 %bad, label %panic, label %{on}\npanic:\n  call void @quux(i64 noundef %i)\n  unreachable\n{on}:\n"  # noqa: E731
STORE = "  %to = getelementptr inbounds nuw i8, ptr %out, i64 {at}\n  store i8 {what}, ptr %to, align 1\n"
KEEP = "  br i1 %keep, label %put, label %back\nput:\n" + STORE.format(at="%len", what="%x") + "  %len1 = add nuw i64 %len, 1\n{more}  br label %back\nback:\n  %len2 = phi i64 [ %len, %{before} ], [ %len1, %put ]\n"
MOVES = ("len", "i64", "%len0", "%len2")
LOOPS = {
    "push": loop("push", (N, A, K, LEN, CAP, OUT), "  %bad = icmp eq i8 %x, -1\n" + PANIC("body") + "  %keep = icmp ult i8 %x, %k\n  br i1 %keep, label %room, label %back\nroom:\n  %full = icmp eq i64 %len, %cap\n  br i1 %full, label %grow, label %put\n"
                 "grow:\n  call void @frob()\n  br label %put\nput:\n" + STORE.format(at="%len", what="%x") + "  %len1 = add nuw i64 %len, 1\n  br label %back\nback:\n  %len2 = phi i64 [ %len, %body ], [ %len1, %put ]\n", [MOVES], "len", "back"),
    "checked_sum": loop("checked_sum", (N, A, "i8 noundef %most"), "  %bad = icmp ugt i8 %x, %most\n" + PANIC("body") + "  %wide = zext i8 %x to i32\n  %sum1 = add i32 %sum, %wide\n", [("sum", "i32", "0", "%sum1")], "sum", "body"),
    "kept_sum": loop("kept_sum", (N, A, K, OUT, LEN), "  %keep = icmp ult i8 %x, %k\n" + KEEP.format(before="loop", more="  %wide = zext i8 %x to i32\n  %sum1 = add i32 %sum, %wide\n") + "  %sum2 = phi i32 [ %sum, %loop ], [ %sum1, %put ]\n",
                     [MOVES, ("sum", "i32", "0", "%sum2")], "sum", "back"),
    "zeros": loop("zeros", (N, A), "  %z = call i8 @llvm.ctlz.i8(i8 %x, i1 false)\n  %wide = zext i8 %z to i32\n  %sum1 = add i32 %sum, %wide\n", [("sum", "i32", "0", "%sum1")], "sum"),
    "one_of_two": loop("one_of_two", (N, A, K, "i8 noundef %other", OUT), "  %bad = icmp eq i8 %x, -1\n" + PANIC("body") + "  %less = icmp ult i8 %x, %k\n  %y = add i8 %x, 1\n  %f = freeze i8 %y\n  %z = select i1 %less, i8 %f, i8 %other\n" + STORE.format(at="%i", what="%z"), back="body"),
    "called": loop("called", (N, A, K, OUT, LEN), "  %keep = call noundef zeroext i1 @ok(i8 noundef %x, i8 noundef %k)\n" + KEEP.format(before="loop", more=""), [MOVES], "len", "back"),
    "asked_first": loop("asked_first", (N, A, K, OUT), "  %y = call i8 @llvm.uadd.sat.i8(i8 %x, i8 %k)\n  %bad = icmp eq i8 %y, -1\n" + PANIC("body") + STORE.format(at="%i", what="%y"), back="body"),
    "until_zero": loop("until_zero", (N, A, OUT, K), "  %bad = icmp eq i8 %x, 0\n  br i1 %bad, label %out.block, label %body\nbody:\n  %y = xor i8 %x, %k\n" + STORE.format(at="%i", what="%y"), back="body"),
    "looks_ahead": loop("looks_ahead", (N, "ptr noalias noundef dereferenceable(1) %a", K, OUT), "  %i1 = add nuw i64 %i, 1\n  %less = icmp ult i8 %x, %k\n  br i1 %less, label %far, label %back\nfar:\n  %q = getelementptr inbounds nuw i8, ptr %a, i64 %i1\n  %z = load i8, ptr %q, align 1, !noundef !0\n"
                        "  br label %back\nback:\n  %v = phi i8 [ %x, %loop ], [ %z, %far ]\n" + STORE.format(at="%i", what="%v"), back="back"),
    # not in the fixture
    "floats": loop("floats", (N, A, K, "ptr noalias noundef %v"), "  %v.at = getelementptr inbounds nuw float, ptr %v, i64 %i\n  %e = load float, ptr %v.at, align 4, !noundef !0\n  %keep = icmp ult i8 %x, %k\n  %more = fadd reassoc nsz float %sum, %e\n"
                   "  %sum1 = select i1 %keep, float %more, float %sum\n", [("sum", "float", "0.0", "%sum1")], "sum"),
    "tabled": loop("tabled", (N, A, K, OUT, LEN, "ptr noalias noundef readonly dereferenceable(256) %t"), "  %keep = icmp ult i8 %x, %k\n  %far = zext i8 %x to i64\n  %t.at = getelementptr inbounds nuw i8, ptr %t, i64 %far\n  %y = load i8, ptr %t.at, align 1, !noundef !0\n"
                   + KEEP.format(before="loop", more="").replace("store i8 %x", "store i8 %y"), [MOVES], "len", "back"),
    "filter": loop("filter", (N, A, K, OUT, LEN), "  %keep = icmp ult i8 %x, %k\n" + KEEP.format(before="loop", more=""), [MOVES], "len", "back"),
}


MIX = 100  # so many steps have two operations each, and that is more than layer 1 writes into the contract of a loop


def far_away():
    """`called` with a function that has a contract of its own: (the module, the turn)"""
    lines, x = [], "%x"
    for i in range(MIX):
        lines += [f"  %a{i} = add i8 {x}, {i * 7 % 100 + 1}", f"  %b{i} = xor i8 %a{i}, %k"]
        x = f"%b{i}"
    ok = "define internal noundef zeroext i1 @far(i8 noundef %x, i8 noundef %k) noinline nounwind willreturn memory(none) {\n" + "\n".join(lines) + f"\n  %r = icmp ult i8 {x}, 100\n  ret i1 %r\n}}\n"
    odd = LOOPS["until_zero"].replace("@until_zero(", "@odd(").replace("load i8", "load volatile i8")  # layer 1 gives up on this one, and says so in a contract without effects
    text = HEAD + LOOPS["called"].replace("@called(", "@runs(").replace("@ok(", "@far(") + odd + ok + "!0 = !{}\n"
    d = copy.deepcopy(FIXTURE["called"]["turn"])
    nodes, tail = d["nodes"][:9], d["nodes"][12:]
    x = 6
    for i in range(MIX):
        nodes += [{"a": [x], "c": [str(i * 7 % 100 + 1), "1"], "op": "sum", "w": 8}, {"a": [len(nodes), 8], "c": [], "op": "xor", "w": 8}]
        x = len(nodes) - 1
    nodes += [{"a": [], "c": ["100"], "op": "const", "w": 8}, {"a": [x, len(nodes)], "c": [], "op": "ult", "w": 1}]
    mask, more = len(nodes) - 1, len(nodes) - 12
    nodes += [{**n, "a": [a + more for a in n["a"]]} for n in tail]
    return text, {**d, "nodes": nodes, "callees": [{"function": "far", "fingerprint": ""}], "cursors": [{**d["cursors"][0], "mask": mask}], "streams": [d["streams"][0], {**d["streams"][1], "root": len(nodes) - 1}]}


def contracts_in(text, name, flags=FLAGS):
    d = fresh(name)
    (d / "in.ll").write_text(text)
    (d / "contracts").mkdir()
    llvm("opt", f"-load-pass-plugin={evis()}", "-passes=evis-contract", "-disable-output", d / "in.ll", env={"EVIS_CONTRACT_OUT": d / "contracts", "EVIS_CONTRACT_MODE": "full", "EVIS_CONTRACT_FLAGS": flags})
    return d / "contracts"


@once
def contracts():
    return contracts_in(HEAD + "\n".join(LOOPS.values()) + TAIL + "!0 = !{}\n", "loops")


@once
def loops():
    """{function: the contract of its loop}"""
    return {c["metadata"]["function"]: c for c in schema.load(contracts(), check=False).contracts if c["kind"] == "loop"}


def described(turn, **change):
    """(about, text) of a turn of the fixture: its symbols are the arguments of the loop"""
    d = {**copy.deepcopy(turn), **change}
    about = {**d, "nodes": [{**n, "of": {"arg": n["of"]}} if n["op"] == "sym" else n for n in d["nodes"]], "live": []}
    text = {**d, "nodes": []}
    k = 0
    for n in d["nodes"]:  # numbered as they come
        text["nodes"].append({**n, "of": k} if n["op"] == "sym" else n)
        k += n["op"] == "sym"
    return about, json.dumps(text, sort_keys=True)


def derived(name, **change):
    """A turn of the fixture with other fields"""
    return {**copy.deepcopy(FIXTURE[name]["turn"]), **change}


@once
def turns_of_ours():
    """{name: turn} of all that a block may do: those of the fixture, and two that it has no example for"""
    out = {n: FIXTURE[n]["turn"] for n in ALLOWED}
    node = lambda op, w, a=(), c=(), **more: {"a": list(a), "c": [str(x) for x in c], "op": op, "w": w, **more}  # noqa: E731
    begin = [node("turn", 64), node("sum", 64, [0], [1, 1]), node("sym", 64, of=0), node("ult", 1, [1, 2]), node("sym", 64, of=1), node("sum", 64, [4, 0], [0, 1, 1]), node("load", 8, [5]), node("const", 64, c=[0]), node("sym", 8, of=2),
             node("ult", 1, [6, 8])]
    out["floats"] = derived("zeros", nodes=[*begin, node("sym", 64, of=3), node("sum", 64, [10, 0], [0, 1, 4]), node("load", 32, [11])], folds=[{"mask": 9, "node": 12, "op": walker_turn.REASSOC, "phi": 1, "width": 32}],
                            streams=[*FIXTURE["zeros"]["turn"]["streams"], {"hi": 4, "lo": 0, "reads": True, "root": 10, "stride": 4, "writes": False}])
    out["tabled"] = derived("called", nodes=[*begin, node("sym", 64, of=3), node("sym", 64, of=4), node("sum", 64, [10, 11], [0, 1, 1]), node("sym", 64, of=5), node("zext", 64, [6]), node("sum", 64, [13, 14], [0, 1, 1]), node("load", 8, [15])],
                            callees=[], cursors=[{"fresh": False, "in_place": False, "mask": 9, "phi": 1, "unit": 1}], looks=[{"bound": None, "bytes": 1, "index": 14, "load": 16, "root": 13, "scale": 1}], beside=[[0, 1, False]],
                            outs=[{"cursor": 0, "elements": [[0, 16]], "stream": 1}], streams=[FIXTURE["called"]["turn"]["streams"][0], {**FIXTURE["called"]["turn"]["streams"][1], "root": 12}])
    return out


# -- the blocks, as a plugin would write them ------------------------------------------------------------------------------------------------

@once
def units():
    """The functions of evis_vec_dynout.cpp that put eight bytes next to each other, with their table: (text, names)"""
    d = fresh("units")
    (d / "in.ll").write_text(HEAD + LOOPS["filter"] + "!0 = !{}\n")
    llvm("opt", f"-load-pass-plugin={evis()}", "-passes=evis-survey", "-disable-output", d / "in.ll", env={"EVIS_SURVEY": d / "survey", "EVIS_SURVEY_ENGINES": "vec"})
    (path,) = (d / "survey/vec/dynout").glob("*.ll")
    text = path.read_text()
    return text, [n for n in re.findall(r"^define [^@\n]*@(pare_dynout_compact_1_\w+)\(", text, re.M)]


class Sample:
    """What evis_vec_walker.cpp has to put into <survey>/vec/walker for a turn: the blocks for `lanes` turns at once. `wrong`: what is not right about it."""

    def __init__(self, name, turn, lanes, wrong=""):
        self.d, self.t, self.w, self.wrong, self.lines, self.made, self.n = turn, walker_turn.Turn(turn), lanes, wrong, [], {}, 0
        self.name = f"{hashlib.sha256((name + wrong).encode()).hexdigest()[:12]}_{lanes}"
        self.text = self.whole()

    # one line after the other
    def do(self, rhs, name=None):
        self.n += 1
        name = name or f"%x{self.n}"
        self.lines.append(f"  {name} = {rhs}")
        return name

    def at(self, base, off):
        return self.do(f"getelementptr i8, ptr {base}, i64 {off}")

    def ty(self, w, real=False):
        return f"<{self.w} x {'float' if real else f'i{w}'}>"

    def splat(self, x, w, real=False):
        one = "float" if real else f"i{w}"
        a = self.do(f"insertelement {self.ty(w, real)} poison, {one} {x}, i64 0")
        return self.do(f"shufflevector {self.ty(w, real)} {a}, {self.ty(w, real)} poison, <{self.w} x i32> zeroinitializer")

    def same(self, v, w):
        return "splat (i%d %d)" % (w, turns.signed(int(v) % (1 << w), w))

    # the values of all turns
    def value(self, i):
        if i not in self.made:
            self.made[i] = self.calculated(i, self.t.nodes[i])
        return self.made[i]

    def loaded(self, i, w):
        kind, k, off = self.t.place(i)
        if kind == "look":
            look, all_ = self.t.looks[k], "poison"
            index = self.value(look["index"])
            for lane in range(self.w):
                far = self.do(f"extractelement {self.ty(64)} {index}, i64 {lane}")
                x = self.do(f"load i{w}, ptr {self.at(f'%table{k}', far)}, align 1")
                all_ = self.do(f"insertelement {self.ty(w)} {all_}, i{w} {x}, i64 {lane}")
        else:
            assert abs(self.t.streams[k]["stride"]) == w // 8
            all_ = self.do(f"load {self.ty(w)}, ptr {self.at(f'%stream{k}', off)}, align 1")
        return all_ if self.wrong == "unfrozen" else self.do(f"freeze {self.ty(w)} {all_}")

    def calculated(self, i, n):
        w, a, op = n["w"], n["a"], n["op"]
        T, of = self.ty(w), lambda k: self.ty(self.t.nodes[a[k]]["w"])  # noqa: E731
        if op == "load":
            return self.loaded(i, w)
        if op == "sym":
            x = self.do(f"load i64, ptr {self.at('%numbers', 8 * self.numbers.index(i))}, align 1")
            return self.splat(self.do(f"trunc i64 {x} to i{w}") if w < 64 else x, w)
        if op == "const":
            return self.same(n["c"][0], w)
        if op == "sum":
            x = self.same(n["c"][0], w)
            for c, k in zip(n["c"][1:], a):
                x = self.do(f"add {T} {x}, {self.do(f'mul {T} {self.value(k)}, {self.same(c, w)}')}")
            return x
        v = [self.value(k) for k in a]
        if op in ("eq", "ult"):
            return self.do(f"icmp {op} {of(0)} {v[0]}, {v[1]}")
        if op == "zext":
            return self.do(f"zext {of(0)} {v[0]} to {T}")
        if op == "select":
            return self.do(f"select {of(0)} {v[0]}, {T} {v[1]}, {T} {v[2]}")
        if op == "ctlz":
            return self.do(f"call {T} @llvm.ctlz.v{self.w}i{w}({T} {v[0]}, i1 false)")
        if op == "uadd_sat":
            return self.do(f"call {T} @llvm.uadd.sat.v{self.w}i{w}({T} {v[0]}, {T} {v[1]})")
        return self.do(f"{op} {T} {v[0]}, {v[1]}")

    def needed(self):
        """Values from outside that a block is given"""
        out, todo, seen = [], list(self.t.results()) + [x["index"] for x in self.t.looks], set()
        while todo:
            i = todo.pop()
            if i in seen:
                continue
            seen.add(i)
            n = self.t.nodes[i]
            if n["op"] == "sym":
                out.append(i)
            if n["op"] not in ("load", "turn"):
                todo += n["a"]
        return sorted(i for i in out if i not in {s["now"] for s in self.t.slots})

    # the five phases
    def block(self):
        t, w, wrong = self.t, self.w, self.wrong
        self.numbers = [i for i in self.needed()]
        self.lines, self.made = ["entry:"], {}
        places, _, _ = walker_proofs.places(t, w)
        real = [f["op"] == walker_turn.REASSOC for f in t.folds]
        acc = [self.do(f"load {self.ty(f['width'], r)}, ptr {self.at('%acc_in', at)}, align 1") for f, at, r in zip(t.folds, places, real)]
        kept = [self.do(f"load i64, ptr {self.at('%kept_in', 8 * c)}, align 1") for c in range(len(t.cursors))]
        if wrong == "stores first":
            self.stores()
        fires = None
        for g in t.d["stop"]:
            x = self.value(g["node"])
            x = self.do(f"xor {self.ty(1)} {x}, splat (i1 true)") if g["is"] else x
            fires = x if fires is None else self.do(f"or {self.ty(1)} {fires}, {x}")
        if fires is not None:
            bits = self.do(f"bitcast {self.ty(1)} {fires} to i{w}")
            if wrong == "leaves for nothing":
                x = self.do(f"icmp eq {self.ty(8)} {self.value(t.d['first'][0])}, splat (i8 7)")
                bits = self.do(f"or i{w} {bits}, {self.do(f'bitcast {self.ty(1)} {x} to i{w}')}")
            if wrong == "forgets a turn":
                bits = self.do(f"and i{w} {bits}, {(1 << w - 1) - 1}")
            self.do(f"icmp ne i{w} {bits}, 0", "%leaves")
        early = {}
        if wrong == "folds first":
            early = {i: self.folded(i, x) for i, x in enumerate(acc)}
        moved = {c: self.moved(c, x) for c, x in enumerate(kept)} if wrong == "moves first" else {}
        self.lines += ["  br i1 %leaves, label %leave, label %go", "go:"] if fires is not None else ["  br label %go", "go:"]
        if wrong != "stores first":
            self.stores()
        for i, x in enumerate(acc):
            self.lines.append(f"  store {self.ty(t.folds[i]['width'], real[i])} {early.get(i) or self.folded(i, x)}, ptr {self.at('%acc_out', places[i])}, align 1")
        for c, x in enumerate(kept):
            mask = self.mask(c)
            self.lines.append(f"  store i64 {mask}, ptr {self.at('%masks', 8 * c)}, align 1")
            self.lines.append(f"  store i64 {moved.get(c) or self.moved(c, x)}, ptr {self.at('%kept_out', 8 * c)}, align 1")
        for i, o in enumerate(t.moved):
            ((_, n),) = o["elements"]
            v = self.value(n)
            if wrong == "keeps another value":
                v = self.do(f"add {self.ty(t.nodes[n]['w'])} {v}, {self.same(1, t.nodes[n]['w'])}")
            self.lines.append(f"  store {self.ty(t.nodes[n]['w'])} {v}, ptr {self.at('%vals', 32 * i)}, align 1")
        self.lines.append("  ret i32 0")
        if fires is not None:
            self.lines.append("leave:")
            for i, x in enumerate(acc):
                self.lines.append(f"  store {self.ty(t.folds[i]['width'], real[i])} {early.get(i, x)}, ptr {self.at('%acc_out', places[i])}, align 1")
            for c, x in enumerate(kept):
                self.lines.append(f"  store i64 {moved.get(c, x)}, ptr {self.at('%kept_out', 8 * c)}, align 1")
            self.lines.append("  ret i32 1")
        self.args = ["numbers"] + ["acc_in", "acc_out"] * bool(acc) + ["kept_in", "kept_out"] * bool(kept) + ["vals"] * bool(t.moved) + ["masks"] * bool(kept)
        self.args += [f"stream{k}" for k in range(len(t.streams)) if k not in t.cursor_of] + [f"table{k}" for k in range(len(t.looks))]
        return self.function("i32", f"pare_walker_{self.name}", self.args)

    def stores(self):
        for o in self.t.d["outs"]:
            if "cursor" not in o:
                for off, n in o["elements"]:
                    w, v = self.t.nodes[n]["w"], self.value(n)
                    if self.wrong == "stores another value":
                        v = self.do(f"insertelement {self.ty(w)} {v}, i{w} 7, i64 {self.w - 1}")
                    self.lines.append(f"  store {self.ty(w)} {v}, ptr {self.at('%stream' + str(o['stream']), off)}, align 1")

    def folded(self, i, acc):
        f = self.t.folds[i]
        w, real = f["width"], f["op"] == walker_turn.REASSOC
        T, x = self.ty(w, real), self.value(f["node"])
        if real:
            x = self.do(f"bitcast {self.ty(w)} {x} to {T}")
        if f["mask"] is not None:
            one = self.same(1 if self.wrong == "another identity" else walker_proofs.neutral(f["op"], w), w)
            if real:
                one = "splat (float %s)" % ("0.0" if self.wrong == "another identity" else "-0.0")
            x = self.do(f"select {self.ty(1)} {self.value(f['mask'])}, {T} {x}, {T} {one}")
        return self.do(f"{'fadd' if real else f['op']} {T} {acc}, {x}")

    def mask(self, c):
        x = self.do(f"bitcast {self.ty(1)} {self.value(self.t.cursors[c]['mask'])} to i{self.w}")
        if self.wrong == "another mask":
            x = self.do(f"call i{self.w} @llvm.bitreverse.i{self.w}(i{self.w} {x})")
        return self.do(f"zext i{self.w} {x} to i64")

    def moved(self, c, kept):
        n = self.w if self.wrong == "counts all turns" else self.do(f"call i64 @llvm.ctpop.i64(i64 {self.mask(c)})")
        return self.do(f"add i64 {kept}, {n}")

    def fold(self):
        t, w = self.t, self.w
        self.lines = []
        for i, (f, at) in enumerate(zip(t.folds, walker_proofs.places(t, w)[0])):
            real, one = f["op"] == walker_turn.REASSOC, "float" if f["op"] == walker_turn.REASSOC else f"i{f['width']}"
            T = self.ty(f["width"], real)
            x, first = self.do(f"load {T}, ptr {self.at('%acc_in', at)}, align 1"), self.do(f"load {one}, ptr {self.at('%init_in', 8 * i)}, align 1")
            if self.wrong == "folds a lane twice":
                x = self.do(f"shufflevector {T} {x}, {T} poison, <{w} x i32> <{', '.join(f'i32 {max(1, k)}' for k in range(w))}>")
            name = f"{'f' if real else ''}add.v{w}{'f' if real else 'i'}{f['width']}"
            r = self.do(f"call reassoc float @llvm.vector.reduce.{name}(float {first}, {T} {x})") if real else self.do(f"add {one} {first}, {self.do(f'call {one} @llvm.vector.reduce.{name}({T} {x})')}")
            self.lines.append(f"  store {one} {r}, ptr {self.at('%scalar_out', 8 * i)}, align 1")
        return self.function("void", f"pare_walker_fold_{self.name}", ["acc_in", "init_in", "scalar_out"], "  ret void")

    def function(self, back, name, args, end=None, flags='nounwind "target-cpu"="x86-64-v3"'):
        body = "\n".join(self.lines + ([end] if end else []))
        head = ", ".join("ptr %0" if a is None else f"ptr noalias %{a}" for a in args)
        return f"define {back} @{name}({head}) {flags} {{\n{body}\n}}\n"

    # those that are read
    def given(self, numbers):
        """Every number of a function that is read, in front"""
        self.lines = []
        return {json.dumps(n): self.do(f"load i64, ptr {self.at('%0', 8 * k)}, align 1") for k, n in enumerate(numbers)}

    def scalar(self, i, known):
        n = self.t.nodes[i]
        if n["op"] == "sym":
            return known[str(i)]
        assert n["op"] == "sum" and n["w"] == 64
        x = n["c"][0]
        for c, k in zip(n["c"][1:], n["a"]):
            x = self.do(f"add i64 {x}, {self.do(f'mul i64 {self.scalar(k, known)}, {turns.signed(int(c), 64)}')}")
        return x

    def enter(self):
        t, w, two = self.t, self.w, lambda f, a, b: self.do(f"call i64 @llvm.{f}.i64(i64 {a}, i64 {b})")  # noqa: E731
        self.outside = [i for i, n in enumerate(t.nodes) if n["op"] == "sym" and n["w"] == 64]
        known = self.given(self.outside)
        least = str(1 << 56)
        for g in t.d["count"]:
            n = t.nodes[g["node"]]
            if g["kind"] == "signed":
                b = str(-(1 << 63))
            elif n["op"] == "ult":  # turn + 1 < n
                b = two("usub.sat", self.scalar(n["a"][1], known), "1")
            else:  # len + turn - cap != 0
                (_, parts) = t.lin(n["a"][0])
                (up, down) = (next(i for i, f in parts.items() if t.nodes[i]["op"] == "sym" and turns.signed(f, 64) == s) for s in (1, -1))
                b = self.do(f"sub i64 {known[str(down)]}, {known[str(up)]}")
            least = two("umin", least, b)
        ahead = t.ahead + 1 - (self.wrong == "leaves one turn less")
        left = two("usub.sat", least, ahead) if ahead else least
        ok = self.do(f"icmp uge i64 {left}, {w}")
        last = self.do(f"sub i64 {left}, 1")
        for a, b, ask in t.d["apart"]:
            if ask and self.wrong != "asks nothing":
                x, y = t.streams[a], t.streams[b]
                size = [self.do(f"add i64 {self.do(f'mul i64 {last}, {s["stride"]}')}, {s['hi'] - s['lo']}") for s in (x, y)]
                at = [self.do(f"add i64 {self.scalar(s['root'], known)}, {s['lo']}") for s in (x, y)]
                far = self.do(f"sub i64 {at[1]}, {at[0]}")
                back = self.do(f"sub i64 0, {far}")
                both = self.do(f"and i1 {self.do(f'icmp uge i64 {back}, {size[1]}')}, {self.do(f'icmp uge i64 {far}, {size[0]}')}")
                ok = self.do(f"and i1 {ok}, {both}")
        end = self.do(f"select i1 {ok}, i64 {left}, i64 0")
        return self.function("i64", f"pare_walker_enter_{self.name}", [None], f"  ret i64 {end}")

    def page(self):
        """The first turn reads `sure` for certain. If the block goes on into the next page it begins earlier, or not at all."""
        t, w = self.t, self.w
        self.pages = [-1, *(a["stream"] for a in t.d["asks"])]
        known = self.given(self.pages)
        back = "0"
        for a in t.d["asks"]:
            s, step = known[str(a["stream"])], t.streams[a["stream"]]["stride"]
            sure = self.do(f"add i64 {s}, {a['sure']}")
            last = self.do(f"add i64 {s}, {a['high'] + (w - 1) * step - 1}")
            if self.wrong == "one page further":
                sure = self.do(f"or i64 {sure}, 4096")
                last = self.do(f"or i64 {last}, 4096")
            over = self.do(f"icmp ne i64 {self.do(f'lshr i64 {self.do(f"xor i64 {sure}, {last}")}, 12')}, 0")
            by = str(w)
            if t.d["rewind"] != "none" or self.wrong == "goes back":
                turns_ = self.do(f"add i64 {self.do(f'lshr i64 {self.do(f"and i64 {last}, 4095")}, {step.bit_length() - 1}')}, 1")
                there = "true" if self.wrong == "goes back too far" else self.do(f"icmp ule i64 {turns_}, {known['-1']}")
                by = self.do(f"select i1 {there}, i64 {turns_}, i64 {w}")
            by = self.do(f"select i1 {over}, i64 {by}, i64 0")
            back = self.do(f"call i64 @llvm.umax.i64(i64 {back}, i64 {by})")
        return self.function("i64", f"pare_walker_page_{self.name}", [None], f"  ret i64 {back}")

    def done(self):
        out = []
        for s in self.t.slots:  # the number of the turn
            known = self.given([-1])
            x = known["-1"]
            if self.wrong == "goes on one turn later":
                x = self.do(f"add i64 {x}, 1")
            out.append((s["phi"], [-1], x))
            out[-1] += (self.function("i64", f"pare_walker_done_{self.name}_{s['phi']}", [None], f"  ret i64 {x}"),)
        for c, x in enumerate(self.t.cursors):
            numbers = [{"first": c}, {"kept": c}]
            known = self.given(numbers)
            unit = 2 * x["unit"] if self.wrong == "a cursor of another unit" else x["unit"]
            v = self.do(f"add i64 {known[json.dumps(numbers[0])]}, {self.do(f'mul i64 {known[json.dumps(numbers[1])]}, {unit}')}")
            out.append((x["phi"], numbers, v, self.function("i64", f"pare_walker_done_{self.name}_{x['phi']}", [None], f"  ret i64 {v}")))
        return out

    def whole(self):
        t, w, n = self.t, self.w, self.name
        parts = [self.block()]
        self.spec = {"name": f"pare_walker_{n}", "lanes": w, "numbers": self.numbers, "args": self.args, "asks": [[a["stream"], a["low"], a["high"] + (w - 1) * t.streams[a["stream"]]["stride"]] for a in t.d["asks"]], "fold": None, "page": None, "units": []}
        if t.folds:
            parts.append(self.fold())
            self.spec["fold"] = f"pare_walker_fold_{n}"
        parts.append(self.enter())
        self.spec["enter"] = {"name": f"pare_walker_enter_{n}", "numbers": self.outside}
        if t.d["asks"]:
            parts.append(self.page())
            self.spec["page"] = {"name": f"pare_walker_page_{n}", "numbers": self.pages}
        rows = self.done()
        parts += [r[3] for r in rows]
        self.spec["done"] = [{"phi": phi, "name": f"pare_walker_done_{n}_{phi}", "numbers": numbers} for phi, numbers, *_ in rows]
        if t.moved:
            self.spec["units"] = [u for u in units()[1] if walker_proofs.unit_of(u) in walker_proofs.units_of(t, w)]
        return "\n".join(parts)


def declared(name):
    """The declaration of one of LLVM's own functions"""
    *_, last = parts = name.split(".")
    kind, sizes = parts[1] if parts[1] != "vector" else parts[3], re.fullmatch(r"(?:v(\d+))?([if])(\d+)", last)
    one = "float" if sizes[2] == "f" else f"i{sizes[3]}"
    T = f"<{sizes[1]} x {one}>" if sizes[1] else one
    if parts[1] == "vector":
        return f"declare {one} @{name}({'float, ' if kind == 'fadd' else ''}{T})"
    return f"declare {T} @{name}({T}{', i1' if kind == 'ctlz' else '' if kind in ('ctpop', 'bitreverse') else f', {T}'})"


def module(samples):
    """One .ll of <survey>/vec/walker"""
    text = "\n".join(s.text for s in samples)
    unit = "\n".join(x for x in units()[0].splitlines() if not x.startswith(("target ", "source_filename"))) if any(s.spec["units"] for s in samples) else ""
    there = set(re.findall(r"^declare [^@]*@([\w.]+)", unit, re.M))
    return HEAD + text + "\n" + "\n".join(declared(n) for n in sorted(set(re.findall(r"@(llvm[\w.]+)", text)) - there)) + "\n" + unit


def written(name, samples):
    d = fresh(name)
    (d / "blocks.ll").write_text(module(samples))
    return d / "blocks.ll"


def main():
    machine.quiet()
    global WORK
    WORK = BASE / str(os.getpid())
    WORK.mkdir(parents=True)


def setUpModule():
    main()


def tearDownModule():
    solver.close_workers()
    if not os.environ.get("KEEP"):
        shutil.rmtree(WORK, ignore_errors=True)


# -- what the solvers say ------------------------------------------------------------------------------------------------------------------------

def asked(queries):
    """{the last part of the name: what Bitwuzla and Z3 say}. As text, so that `fast_reject` does not answer in place of them."""
    texts = solver.as_text(list(queries))
    got = solver.decide(texts, stop_early=False, budget_ms=60000)
    assert not got["missing"], got["missing"]
    return {n: got["failed"].get(n, PROVED) for n, _ in texts}


def says(queries):
    """{part of the name behind the function and the path: answers} of all that is not proved"""
    return {re.sub(r"\.\d+$", "", n.split("/")[-1]): a for n, a in asked(queries).items() if a != PROVED}


@once
def sample(name, lanes, wrong=""):
    """(turn, spec, machine code, functions that are read, whole texts)"""
    turn = turns_of_ours()[name]
    s = Sample(name, turn, lanes, wrong)
    path = written(name, [s])
    return walker_turn.Turn(turn), s.spec, walker_proofs.compiled(path), walker_proofs.functions(path), walker_proofs.texts(path)


def block_of(name, lanes, wrong=""):
    t, spec, codes, *_ = sample(name, lanes, wrong)
    with machine.Z3.being(name == "floats"):
        return solver.as_text(walker_proofs.block_queries(t, spec, codes[spec["name"]]))


def checked(name, turn, contract=None):
    return walker_proofs.check(contract or loops()[name], *described(turn))


class Rules(unittest.TestCase):
    def test_each_turn_of_the_fixture(self):
        for n, x in FIXTURE.items():
            with self.subTest(name=n):
                self.assertEqual(walker_turn.refused(walker_turn.Turn(x["turn"])), x["refused"])

    def test_the_numbers_of_a_text_have_to_fit_together(self):
        wrong = [("push", {"v": 1}), ("push", {"more": 1}), ("push", {"cursors": []}), ("push", {"rewind": "always"}), ("looks_ahead", {"lookahead": 4}),
                 ("push", {"asks": [{"first_min": 1, "high": 1, "low": 0, "stream": 0, "sure": 0}]}), ("push", {"asks": 2 * FIXTURE["push"]["turn"]["asks"]}), ("checked_sum", {"folds": [{"mask": None, "node": 6, "op": "add", "phi": 1, "width": 32}]}),
                 ("kept_sum", {"folds": [{"mask": 9, "node": 13, "op": "add", "phi": 1, "width": 32}]}), ("checked_sum", {"count": [{"is": True, "kind": "fact", "node": 9}]})]
        for name, change in wrong:
            with self.subTest(name=name, change=change), self.assertRaises(ValueError):
                walker_turn.Turn(derived(name, **change))

    def test_how_many_turns_go_into_a_block(self):
        t = {n: walker_turn.lanes_of(walker_turn.Turn(x)) for n, x in turns_of_ours().items()}
        self.assertEqual({t[n] for n in ("push", "kept_sum", "called", "tabled")}, {(8, 16)})
        self.assertEqual({t[n] for n in ("checked_sum", "zeros", "one_of_two", "until_zero")}, {(4, 8, 16, 32)})


class Turns(unittest.TestCase):
    """The obligations `turn` and `undefined`"""

    def test_every_turn_is_a_turn_of_its_contract(self):
        for n, t in turns_of_ours().items():
            with self.subTest(name=n):
                facts, why, _ = checked(n, t)
                self.assertIsNone(why)
                self.assertEqual(facts["runs"], ["ok"] if n == "called" else [])

    def test_a_refused_turn_gets_no_proof(self):
        for n, x in FIXTURE.items():
            if x["refused"]:
                with self.subTest(name=n):
                    self.assertEqual(checked("push", x["turn"])[:2], (None, x["refused"]))

    def test_a_turn_that_is_wrong_in_one_place(self):
        """Obligation 1: each of these is found by both solvers"""
        def node(name, i, **change):
            nodes = copy.deepcopy(FIXTURE[name]["turn"]["nodes"])
            nodes[i].update(change)
            return {"nodes": nodes}
        wrong = {"the guard about data": ("push", node("push", 8, c=["254"])), "who is kept": ("called", node("called", 10, c=["101"])), "the guard about the room": ("push", node("push", 14, c=["1", "1", "18446744073709551615", "1"])),
                 "a sum over all turns": ("kept_sum", {"folds": [{"mask": None, "node": 13, "op": "add", "phi": 2, "width": 32}]}), "another operation": ("zeros", {"folds": [{"mask": None, "node": 9, "op": "xor", "phi": 1, "width": 32}]}),
                 "what is written": ("until_zero", node("until_zero", 12, op="and")),
                 "what a cursor writes": ("called", {"outs": [{"cursor": 0, "elements": [[0, 9]], "stream": 1}]}), "where the loop goes on": ("zeros", node("zeros", 7, c=["1"])),
                 "the number that is added": ("checked_sum", node("checked_sum", 10, op="sext"))}
        for what, (name, change) in wrong.items():
            with self.subTest(what=what):
                facts, why, answers = checked(name, derived(name, **change))
                self.assertIsNone(facts)
                self.assertEqual(answers and tuple(answers), SPOILED, why)

    def test_what_a_turn_leaves_out(self):
        for name, change, why in (("push", {"count": FIXTURE["push"]["turn"]["count"][:2]}, None), ("until_zero", {"apart": []}, "nobody asks whether two areas are apart"),
                                  ("called", {"callees": [{"function": "other", "fingerprint": ""}]}, "a turn runs other, and the contract does not know that function"),
                                  ("until_zero", {"asks": [{"first_min": 0, "high": 2, "low": 0, "stream": 0, "sure": 1}]}, "the byte that makes a page safe is not read for certain"),
                                  ("called", {"cursors": [{"fresh": False, "in_place": False, "mask": 11, "phi": 1, "unit": 2}]}, "a turn uses memory that the plugin does not mention"),
                                  ("looks_ahead", {"lookahead": 0}, "the fast loop looks at a byte that the loop may not read")):
            with self.subTest(name=name, change=change):
                facts, said, _ = checked(name, derived(name, **change))
                self.assertIsNone(facts)
                self.assertTrue(said == why if why else said, said)

    def test_a_first_byte_that_is_a_page_away(self):
        """Obligation 5, as the plugin would say it"""
        for low in (-4096, 4096):
            with self.subTest(low=low):
                ask = {"first_min": low, "high": 1 + max(0, low), "low": max(0, low), "stream": 0, "sure": max(0, low)}
                self.assertIsNone(checked("push", derived("push", asks=[ask]))[0])

    def test_a_sum_of_floats_needs_the_permission_of_the_program(self):
        """Without `reassoc` the order of the turns decides how it is rounded"""
        bad = contracts_in(HEAD + LOOPS["floats"].replace("reassoc nsz", "nsz") + TAIL + "!0 = !{}\n", "in-order")
        (c,) = [c for c in schema.load(bad, check=False).contracts if c["kind"] == "loop"]
        self.assertEqual(checked("floats", turns_of_ours()["floats"], c)[:2], (None, "a sum of floating-point numbers, whose order decides how it is rounded"))

    def test_undefined_values(self):
        """Obligation 10: for the loop, for a function that is part of its contract, and for one that has a contract of its own. Layer 1 leaves such promises out, so the contracts are
        changed: a range without `noundef` only makes poison, and a freeze of what may have no value has to say so."""
        for name in ("push", "checked_sum", "called", "until_zero", "one_of_two"):
            self.assertEqual(walker_proofs.undefined(loops()[name]), [])
        caller = copy.deepcopy(loops()["called"])
        (k,) = [x for x in caller["live_ins"] if x["kind"] == "argument" and x["arg"] == 2]
        k.update(noundef=False, range=["0", "100"])
        text = LOOPS["called"].replace(", !noundef !0", "").replace("noundef ", "")
        ok = TAIL.replace("i8 noundef %x, i8 noundef %k", "i8 %x, i8 %k").replace("noundef zeroext", "zeroext").replace("  %y = xor i8 %x, %k\n", "  %some = freeze i8 %x\n  %y = xor i8 %some, %k\n")
        (callee,) = [c for c in schema.load(contracts_in(HEAD + text + ok + "!0 = !{}\n", "callee"), check=False).contracts if c["kind"] == "loop"]
        self.assertEqual((walker_proofs.undefined(callee), [x["callee"] for x in callee["metadata"]["inlined_calls"]]), ([], ["ok"]))
        marked = [n for n in callee["body"]["nodes"] if "maybe_undef" in n.get("f", ())]
        self.assertTrue(marked)
        for n in marked:
            n["f"] = [f for f in n["f"] if f != "maybe_undef"]
        for what, c, why in (("caller", caller, "has range without noundef"), ("callee", callee, "is not marked")):
            with self.subTest(what=what):
                facts, said, _ = checked("called", FIXTURE["called"]["turn"], c)
                self.assertIsNone(facts)
                self.assertRegex(said, f"^undef or poison: .*{why}")
                self.assertRegex(walker_proofs.undefined(loops()["push"], [c])[0], f"^in called: .*{why}")


class Blocks(unittest.TestCase):
    """All that is asked about a block, for every turn and every number of lanes, as the planner does it"""

    def every(self, prove, some=lambda t: True):
        for n, turn in turns_of_ours().items():
            t = walker_turn.Turn(turn)
            for w in walker_turn.lanes_of(t) if some(t) else ():
                with self.subTest(name=n, lanes=w):
                    t, spec, codes, bodies, texts = sample(n, w)
                    r = prove(described(turn)[1], t, spec, codes, bodies, texts)
                    self.assertTrue(r["proved"], r)

    def test_early_rollback_seen_done_fold(self):
        self.every(lambda text, t, spec, codes, *_: walker_proofs.block(text, spec, codes[spec["name"]]))

    def test_fold(self):
        self.every(lambda text, t, spec, codes, *_: walker_proofs.fold([(f["op"], f["width"]) for f in t.folds], spec["lanes"], spec["fold"], codes[spec["fold"]]), lambda t: t.folds)

    def test_compact(self):
        (name, *_) = names = units()[1]
        self.assertEqual({walker_proofs.unit_of(n) for n in names}, {(1, 0), (1, 1)})
        codes = sample("push", 16)[2]
        for n in names:
            self.assertTrue(walker_proofs.compact(n, codes[n])["proved"])
        self.assertEqual(len({n.split("mask ")[1][:8] for n, _ in walker_proofs.compact_queries(name, codes[name])}), 256)

    def test_entrance(self):
        self.every(lambda text, t, spec, codes, bodies, _: walker_proofs.entrance(text, spec, bodies[spec["enter"]["name"]], spec["lanes"]))

    def test_page(self):
        self.every(lambda text, t, spec, codes, bodies, _: walker_proofs.page(text, spec, bodies[spec["page"]["name"]]), lambda t: t.d["asks"])

    def test_done(self):
        self.every(lambda text, t, spec, codes, bodies, _: walker_proofs.done(text, spec, bodies))

    def test_order(self):
        self.every(lambda text, *_: walker_proofs.order(text), lambda t: any("cursor" not in o for o in t.d["outs"]))
        self.assertIsNone(walker_proofs.order(described(FIXTURE["push"]["turn"])[1]))

    def test_frozen(self):
        self.every(lambda text, t, spec, codes, bodies, texts: walker_proofs.frozen(text, spec, texts[spec["name"]]))


class Mutants(unittest.TestCase):
    """Obligations 2 to 9 and 11. Each sample is wrong in one place. Only the obligation that it breaks may notice, and both solvers have to find the case. 1 and 10 are in `Turns`."""

    def only(self, got, *names):
        """All that is not proved has one of these names, each of them is there, and Bitwuzla and Z3 have both found a case"""
        self.assertEqual({n: a for n, a in got.items() if a != SPOILED}, {})
        self.assertEqual({n for n in got if not n.startswith(names)}, set())
        self.assertEqual({k for k in names if not any(n.startswith(k) for n in got)}, set())

    def blocks(self, *wrong):
        for name, lanes, what, *names in wrong:
            with self.subTest(name=name, lanes=lanes, wrong=what):
                self.only(says(block_of(name, lanes, what)), *names)

    def test_2_seen(self):
        self.blocks(("until_zero", 8, "stores another value", "seen stream1"), ("push", 8, "keeps another value", "seen kept 0"), ("one_of_two", 16, "stores another value", "seen stream1"))

    def test_2_seen_by_an_earlier_turn(self):
        nodes = copy.deepcopy(FIXTURE["looks_ahead"]["turn"]["nodes"])
        nodes[8]["c"][0] = str(2**64 - 1)
        t = derived("looks_ahead", nodes=nodes, lookahead=0, outs=[{"elements": [[0, 13]], "stream": 0}], streams=[{"hi": 1, "lo": -1, "reads": True, "root": 4, "stride": 1, "writes": True}], apart=[])
        self.only(says(walker_proofs.order_queries(walker_turn.Turn(t))), "seen load 9")

    def test_3_rollback(self):
        self.blocks(("checked_sum", 8, "folds first", "rollback fold 0"), ("push", 8, "moves first", "rollback cursor 0"), ("until_zero", 8, "stores first", "rollback stores"))

    def test_4_early(self):
        self.blocks(("push", 8, "forgets a turn", "early 7 0"), ("checked_sum", 16, "forgets a turn", "early 15 0"), ("until_zero", 8, "leaves for nothing", "early none"))

    def test_5_page(self):
        for name, what, *names in (("push", "one page further", "page stream 0"), ("until_zero", "one page further", "page stream 0"), ("push", "goes back", "page no way back"), ("until_zero", "goes back too far", "page turns that are not there")):
            for w in (8, 16):
                with self.subTest(name=name, lanes=w, wrong=what):
                    t, spec, _, bodies, _ = sample(name, w, what)
                    self.only(says(walker_proofs.page_queries(t, spec, bodies[spec["page"]["name"]])), *names)

    def test_5_page_of_two_bytes(self):
        """`first_min` and `sure` both count: with either of them a page further, or with one of them alone, a byte is in a page that nobody has read"""
        t, spec, _, bodies, _ = sample("push", 8)
        wide = derived("push", asks=[{"first_min": 0, "high": 3, "low": 1, "stream": 0, "sure": 2}])
        spec = {**spec, "asks": [[0, 1, 10]]}
        body = lambda sure, last: f"  %a = getelementptr i8, ptr %0, i64 8\n  %s = load i64, ptr %a, align 1\n  %x = add i64 %s, {sure}\n  %y = add i64 %s, {last}\n  %z = xor i64 %x, %y\n  %p = lshr i64 %z, 12\n  %c = icmp ne i64 %p, 0\n  %r = select i1 %c, i64 8, i64 0\n  ret i64 %r\n"  # noqa: E731
        ask = lambda turn, text: says(walker_proofs.page_queries(walker_turn.Turn(turn), spec, text))  # noqa: E731
        self.assertEqual(ask(wide, body(2, 9)), {})
        self.only(ask(wide, body(2, 8)), "page stream 0")
        self.only(ask(derived("push", asks=[{"first_min": -4096, "high": 3, "low": 1, "stream": 0, "sure": 2}]), body(2 - 4096, 9 - 4096)), "page stream 0")

    def test_6_done(self):
        self.blocks(("push", 8, "another mask", "done cursor 0"), ("called", 16, "counts all turns", "done cursor 0"))
        for name, what, *names in (("push", "a cursor of another unit", "done phi 1"), ("until_zero", "goes on one turn later", "done phi 0"), ("kept_sum", "goes on one turn later", "done phi 0")):
            with self.subTest(name=name, wrong=what):
                t, spec, _, bodies, _ = sample(name, 8, what)
                self.only(says(walker_proofs.done_queries(t, spec, bodies)), *names)

    def test_6_done_leaves_a_phi_out(self):
        t, spec, _, bodies, _ = sample("push", 8)
        for rows in (spec["done"][:1], spec["done"] + spec["done"][:1], []):
            with self.assertRaises(solver.Reject):
                list(walker_proofs.done_queries(t, {**spec, "done": rows}, bodies))

    def test_7_fold(self):
        self.blocks(("kept_sum", 8, "another identity", "fold 0 lane"), ("floats", 8, "another identity", "fold 0 lane"))
        for name in ("checked_sum", "floats"):
            with self.subTest(name=name):
                t, spec, codes, *_ = sample(name, 8, "folds a lane twice")
                self.only(says(walker_proofs.fold_queries([(f["op"], f["width"]) for f in t.folds], 8, spec["fold"], codes[spec["fold"]])), "fold 0")

    def test_7_the_identity_of_a_sum_of_floats(self):
        """With real IEEE numbers: x + +0.0 is not x if x is -0.0, so a turn that keeps nothing would change its lane"""
        for w in (32, 64):
            name = f"fold {walker_turn.REASSOC} {w}"
            self.assertEqual(set(asked(walker_proofs.fp_laws(w)).values()), {PROVED})
            self.assertEqual(says(walker_proofs.fp_laws(w, "+zero")), {f"{name} identity": SPOILED, f"{name} masked, left alone": SPOILED})

    def test_8_compact(self):
        codes = sample("push", 16)[2]
        low, high = sorted(units()[1])
        with self.subTest("the other half"), self.assertRaises(solver.Reject):  # it looks at bits of the mask that are not those of its turns
            walker_proofs.compact_queries(low, codes[high], [0x5A])
        text = units()[0]
        body = re.search(rf"^define \w+ @{low}\(.*?^}}", text, re.M | re.S)[0]
        for what, new, names in (("one too many", r"  %more = add i64 \1, 1\n  ret i64 %more", "count"), ("a byte behind the last", r"  %spoil = getelementptr i8, ptr %1, i64 \1\n  store i8 0, ptr %spoil, align 1\n  ret i64 \1", "nothing else")):
            with self.subTest(what):
                bad = walker_proofs.dynout_proofs.assembled(text.replace(body, re.sub(r"^  ret i64 (%\d+)$", new, body, flags=re.M)).encode(), [low])[low]
                self.only(says(walker_proofs.compact_queries(low, bad, [0x5A])), names)
        at = codes[low].index(walker_proofs.dynout_proofs.table(1)) + 8 * 0x5A
        bad = codes[low][:at] + codes[low][at + 1:at + 2] + codes[low][at:at + 1] + codes[low][at + 2:]
        with self.subTest("two numbers of the table"):
            self.only({re.sub("^mask \\d+ ", "", n): a for n, a in says(walker_proofs.dynout_proofs.unit_queries(1, 0, bad, False, [0x5A])).items()}, "element 0", "element 1")
            with self.assertRaises(solver.Reject):
                walker_proofs.compact_queries(low, bad)

    def test_9_entrance(self):
        for name in ("push", "looks_ahead", "until_zero"):
            with self.subTest(name=name, wrong="leaves one turn less"):
                t, spec, _, bodies, _ = sample(name, 8, "leaves one turn less")
                self.only(says(walker_proofs.entrance_queries(t, spec, bodies[spec["enter"]["name"]], 8)), "count 0", "count 1", *["count 2"] * (name == "push"))
        with self.subTest("asks nothing"):
            t, spec, _, bodies, _ = sample("push", 8, "asks nothing")
            self.only(says(walker_proofs.entrance_queries(t, spec, bodies[spec["enter"]["name"]], 8)), "apart 0 1")

    def test_9_more_turns_than_a_block_has(self):
        t, spec, _, bodies, _ = sample("push", 8)
        self.only(says(walker_proofs.entrance_queries(t, spec, bodies[spec["enter"]["name"]], 16)), "a whole block")

    def test_11_frozen(self):
        for name in ("push", "looks_ahead", "tabled"):
            with self.subTest(name=name):
                turn = turns_of_ours()[name]
                t, spec, codes, _, texts = sample(name, 8, "unfrozen")
                self.assertEqual(says(block_of(name, 8, "unfrozen")), {})  # no solver can see it: in machine code every byte has a value
                r = walker_proofs.frozen(described(turn)[1], spec, texts[spec["name"]])
                self.assertFalse(r["proved"])
                self.assertIn("a load that is not frozen", r["why"])

    def test_11_a_load_that_somebody_sees_before_the_freeze(self):
        t, spec, _, _, texts = sample("until_zero", 8)
        body = texts[spec["name"]]
        (line, name) = re.search(r"^(  (%\w+) = load <8 x i8>, ptr %\w+, align 1)$", body, re.M).groups()
        self.assertEqual(walker_proofs.unfrozen(body, t, spec["args"]), [])
        for more in (f"  %seen = icmp eq <8 x i8> {name}, zeroinitializer", f"  %seen = extractelement <8 x i8> {name}, i64 0"):
            with self.subTest(more=more):
                self.assertEqual(len(walker_proofs.unfrozen(body.replace(line, f"{line}\n{more}"), t, spec["args"])), 1)
        wide = body.replace(line, line.replace(f"{name} = load <8 x i8>", "%all = load i64") + f"\n  %still = freeze i64 %all\n  {name} = bitcast i64 %still to <8 x i8>")
        self.assertEqual(len(walker_proofs.unfrozen(wide, t, spec["args"])), 1)  # one byte without a value would spoil all eight


BACKWARDS = HEAD + """define void @reversed8(ptr noundef %d, ptr noundef %s, i64 noundef %n, double noundef %k) nounwind "target-cpu"="x86-64-v3" {
start:
  %none = icmp eq i64 %n, 0
  br i1 %none, label %out.block, label %loop
loop:
  %i = phi i64 [ 0, %start ], [ %next, %loop ]
  %next = add nuw i64 %i, 1
  %from = sub nuw i64 %n, %next
  %at = getelementptr inbounds nuw double, ptr %s, i64 %from
  %x = load double, ptr %at, align 8, !noundef !0
  %y = fmul double %x, %k
  %to = getelementptr inbounds nuw double, ptr %d, i64 %i
  store double %y, ptr %to, align 8
  %done = icmp eq i64 %next, %n
  br i1 %done, label %out.block, label %loop
out.block:
  ret void
}
!0 = !{}
"""


PIXELS = HEAD + """define void @pixels3(ptr noundef %d, ptr noundef %s, i64 noundef %from, i64 noundef %n, i8 noundef %k) nounwind "target-cpu"="x86-64-v3" {
start:
  %none = icmp ult i64 %from, %n
  br i1 %none, label %loop, label %out.block
loop:
  %i = phi i64 [ %from, %start ], [ %next, %loop ]
  %three = mul nuw nsw i64 %i, 3
""" + "".join(f"""  %s{c} = getelementptr inbounds nuw i8, ptr %s, i64 %three
  %p{c} = getelementptr inbounds nuw i8, ptr %s{c}, i64 {c}
  %x{c} = load i8, ptr %p{c}, align 1, !noundef !0
  %y{c} = xor i8 %x{c}, %k
  %d{c} = getelementptr inbounds nuw i8, ptr %d, i64 %three
  %q{c} = getelementptr inbounds nuw i8, ptr %d{c}, i64 {2 - c}
""" for c in range(3)) + "".join(f"  store i8 %y{c}, ptr %q{c}, align 1\n" for c in range(3)) + """  %next = add nuw i64 %i, 1
  %done = icmp eq i64 %next, %n
  br i1 %done, label %out.block, label %loop
out.block:
  ret void
}
!0 = !{}
"""


# -- what the plugin writes ------------------------------------------------------------------------------------------------------------------------------

@once
def real():
    """{function: what `walker_planner.gather` finds for it} of a survey by libevis.so: state in memory, two cursors, a slot, a table, elements of 2 bytes, and a turn that ends with what it loaded"""
    loops_ = {**walker.every(), "last_seen": walker.loop("last_seen", "a n k out", [("l", "i8", "0", "%x")], walker.get() + walker.ASK.replace("ok", "back") + "  %v = xor i8 %x, %k\n" + walker.put("%v", at="%i"), blocks=walker.bad(("i8", "%l")), end=[("i8", "%x")])}
    d = fresh("real")
    (d / "in.ll").write_text(walker.module(*(loops_[n] for n in ("grown", "parted", "slot_ask", "looked_up", "push16", "kept_sum", "last_seen"))))
    for name, passes, env in (("c", "evis-contract", {"EVIS_CONTRACT_OUT": d / "c", **walker.CONTRACTS}), ("s", "evis-survey", {"EVIS_SURVEY": d / "s", "EVIS_SURVEY_ENGINES": "vec"})):
        (d / name).mkdir()
        llvm("opt", f"-load-pass-plugin={evis()}", f"-passes={passes}", "-disable-output", d / "in.ll", env=env)
    return {x[1]["function"]: x for x in walker_planner.gather(d / "c", d / "s/vec")}


class Real(unittest.TestCase):
    """Turns and samples as libevis.so writes them, with one thing changed. What both sides have agreed on in Wave H2.1: numbers in memory, one count for each mask, `done` for each number that
    goes back, and an entrance that leaves the last turns to the loop"""

    def turn(self, name, change=lambda t: None):
        """(evidence, why not, what the solvers said) if the plugin had said this about the turn"""
        (found, x, turn, *_) = real()[name]
        about, text = copy.deepcopy(x["about"]), json.loads(turn["text"])
        change(about), change(text)
        return walker_proofs.check(found[0], about, json.dumps(text, sort_keys=True))

    def spec(self, name, lanes=8):
        (_, _, turn, _, bodies, _, _) = real()[name]
        return walker_turn.Turn(turn["text"]), next(b for b in turn["blocks"] if not isinstance(b, str) and b["lanes"] == lanes), dict(bodies)

    def test_a_turn_as_it_is(self):
        for name in real():
            with self.subTest(name):
                self.assertEqual(self.turn(name)[1], None if name != "last_seen" else "the loop goes on with something that its last turn has loaded, and behind the fast loop it would be loaded again")

    def test_state_in_memory(self):
        """`grown` loads its room and its place in each turn, and some turns write a new length"""
        def node(i, **change):
            return lambda t: t["nodes"][i].update(change)

        def kept(**change):
            return lambda t: t["kept"][0].update(change)
        t = json.loads(real()["grown"][2]["text"])
        ((k,), slots, (cursor,)) = t["kept"], [x for x in t["slots"] if "at" in x], t["cursors"]
        self.assertEqual((k["cursor"], len(slots), k["off"], cursor["phi"]), (0, 2, 16, 1))
        cap = next(i for i, n in enumerate(t["nodes"]) if n["op"] == "init")
        found = {"another number": node(k["now"], c=["1", "1", "1"]), "twice as far": node(k["now"], c=["0", "2", "1"]), "in every turn": lambda t: t.update(kept=[{**{x: y for x, y in k.items() if x != "cursor"}, "now": cap}])}
        for what, change in found.items():
            with self.subTest(what):
                facts, why, answers = self.turn("grown", change)
                self.assertIsNone(facts)
                self.assertEqual(answers and tuple(answers), SPOILED, why)
        for what, change, why in (("nobody puts it back", lambda t: t.update(kept=[]), "a turn changes state that the plugin does not mention"), ("where the place lies", kept(off=8), "a turn writes less than the plugin says")):
            with self.subTest(what):
                self.assertEqual(self.turn("grown", change), (None, why, None))
        begin = "state that begins with something else than what is in memory"
        for what, change, why in (("nowhere", kept(off=24), "state that is nowhere"), ("twice", lambda t: t.update(kept=2 * t["kept"]), "state that is put back twice, or where nothing is written"),
                                  ("where nothing is written", lambda t: t["blocks"][0].update(writes=False), "state that is put back twice, or where nothing is written"), ("of a turn", kept(now=0), "state of a cursor that depends on the turn"),
                                  ("a slot that begins with something else", lambda t: next(x for x in t["slots"] if "at" in x).update(first=t["slots"][0]["first"]), begin), ("state that moves", lambda t: t["blocks"][0].update(root=0), "state that moves"),
                                  ("a count in a slot", lambda t: t["slots"][0].update(now=k["now"]), "how many turns have moved a cursor, where nobody knows it")):
            with self.subTest(what):
                self.assertEqual(self.turn("grown", change), (None, f"error {ValueError(why)!r}", None))

    def test_a_slot_of_one_turn(self):
        self.assertEqual(self.turn("slot_ask", lambda t: t.update(scratch=[], apart=[x for x in t["apart"] if max(x[:2]) < 2]))[:2], (None, "a turn uses memory that the plugin does not mention"))

    def test_two_cursors(self):
        """Each has a mask of its own, and what one of them keeps the other one does not"""
        t = json.loads(real()["parted"][2]["text"])
        self.assertEqual(len({c["mask"] for c in t["cursors"]}), 2)

        def swap(t):
            a, b = t["cursors"]
            a["mask"], b["mask"] = b["mask"], a["mask"]
        facts, why, answers = self.turn("parted", swap)
        self.assertIsNone(facts)
        self.assertEqual(answers and tuple(answers), SPOILED, why)

    def done(self, name, change=lambda rows, bodies: None):
        t, spec, bodies = self.spec(name)
        spec = {**spec, "done": copy.deepcopy(spec["done"])}
        change(spec["done"], bodies)
        return says(walker_proofs.done_queries(t, spec, bodies))

    def test_what_the_loop_goes_on_with(self):
        """Obligation 6, for numbers in memory and for cursors with different masks"""
        def plus_one(row):
            return lambda rows, bodies: bodies.update({rows[row]["name"]: re.sub(r"ret i64 (\S+)", r"%more = add i64 \1, 1\n  ret i64 %more", bodies[rows[row]["name"]])})

        def other(rows, _):
            (x,) = [x for x in rows if x.get("phi") == json.loads(real()["parted"][2]["text"])["cursors"][0]["phi"]]
            (n,) = [n for n in x["numbers"] if isinstance(n, dict) and "kept" in n]
            n["kept"] = 1
        self.assertEqual((self.done("grown"), self.done("parted")), ({}, {}))
        rows = self.spec("grown")[1]["done"]
        cell = next(i for i, x in enumerate(rows) if "cell" in x)
        self.assertEqual(self.done("grown", plus_one(cell)), {"done cell 0": SPOILED})
        self.assertEqual(self.done("parted", other), {f"done phi {json.loads(real()['parted'][2]['text'])['cursors'][0]['phi']}": SPOILED})
        for change in (lambda rows, _: rows.pop(cell), lambda rows, _: rows.append(rows[cell]), lambda rows, _: rows[cell].update(cell=1)):
            with self.assertRaisesRegex(solver.Reject, "nobody says what the loop goes on with"):
                self.done("grown", change)

    def entrance(self, name, change=lambda body: body, lanes=8):
        t, spec, bodies = self.spec(name, lanes)
        return says(walker_proofs.entrance_queries(t, spec, change(bodies[spec["enter"]["name"]]), lanes))

    def test_the_way_in(self):
        """Obligation 9. The distance of the table is asked with the turns that the loop keeps, and elements of 2 bytes do not keep a solver busy"""
        for name in ("looked_up", "push16", "parted", "grown"):
            with self.subTest(name):
                self.assertEqual(self.entrance(name), {})
        self.assertEqual(self.entrance("looked_up", lambda b: re.sub(r"(icmp uge i64 %\d+), 257", r"\1, 1", b)), {"beside 0 1": SPOILED})
        for name in ("push16", "looked_up"):  # one of the two distances between what is read and what is written
            body = self.spec(name)[2][self.spec(name)[1]["enter"]["name"]]
            first = re.search(r"icmp uge i64 (%\d+), (%\d+)", body)[0]
            self.assertIn("apart 0 1", self.entrance(name, lambda b: b.replace(first, first.replace("uge", "ne"), 1)))  # noqa: B023

    def test_no_turn_is_left_for_the_loop(self):
        """The last turn is the loop's own: without the subtraction the proof cannot even be stated"""
        with self.assertRaises(solver.Reject):
            self.entrance("push16", lambda b: re.sub(r"= call i64 @llvm\.usub\.sat\.i64\(i64 (%\d+), i64 1\)", r"= add i64 \1, 0", b))

    def test_the_conditions_of_a_guard(self):
        """`x == 1` is `1 == x` for z3, and each condition has to be found on its own"""
        x, y = solver.z.BitVecs("x y", 64)
        bit = lambda c: solver.z.If(c, solver.bv(1, 1), solver.bv(0, 1))  # noqa: E731
        both = bit(x == 5) & bit(solver.z.ULT(y, 7)) & solver.bv(1, 1)
        for q in (both == solver.bv(1, 1), solver.conj(both == solver.bv(1, 1), y != x)):
            self.assertIn(str(x == 5), [str(c) for c in walker_proofs.conditions(q)])
            self.assertEqual(asked([("same", solver.z.Not(solver.conj(*walker_proofs.conditions(q)) == q))]), {"same": PROVED})
        self.assertEqual(walker_proofs.unshifted("  %1 = shl i64 %0, 3\n  %2 = shl nuw nsw i64 %1, 1\n  %3 = shl i64 %2, %1\n  %4 = shl i8 %x, 9\n"),
                         "  %1 = mul i64 %0, 8\n  %2 = mul i64 %1, 2\n  %3 = shl i64 %2, %1\n  %4 = shl i8 %x, 9\n")


class Entrances(unittest.TestCase):
    """The question whether two areas are apart, if one of them is read backwards. `Pixels` asks the same for three bytes in each turn"""
    SOURCE, STRIDES = BACKWARDS, {8, -8}

    @classmethod
    def setUpClass(cls):
        d = fresh(cls.__name__)
        (d / "in.ll").write_text(cls.SOURCE)
        llvm("opt", f"-load-pass-plugin={evis()}", "-passes=evis-survey", "-disable-output", d / "in.ll", env={"EVIS_SURVEY": d / "survey", "EVIS_SURVEY_ENGINES": "vec"})
        ((_, _, turn, _, enter, _),) = planner.gather(contracts_in(cls.SOURCE, f"{cls.__name__}-contract"), d / "survey/vec")
        cls.turn, cls.head = turns.Turn(turn["text"]), turn["lanes"]
        cls.body = enter[cls.head["name"]]

    def queries(self, body=None):
        return list(proofs.entrance_queries(self.turn, self.head, body or self.body, True))

    def test_both_solvers_finish(self):
        self.assertEqual({s["stride"] for s in self.turn.streams}, self.STRIDES)
        self.assertEqual([ask for *_, ask in self.turn.d["apart"]], [True])
        names = [n for n, _ in self.queries()]
        self.assertTrue({"offsets", "intervals", "pointer 0 1", "apart 0 1"} <= set(names), names)
        with mock.patch.dict(os.environ, {"EVIS_NO_PROOF_CACHE": "1"}):  # both have to think about it now
            self.assertEqual(set(asked(self.queries()).values()), {PROVED})
            began = time.monotonic()
            self.assertEqual(set(asked([q for q in self.queries() if q[0].split()[0] in ("offsets", "intervals", "pointer", "apart")]).values()), {PROVED})
        self.assertLess(time.monotonic() - began, 5)

    def test_a_distance_that_is_too_short(self):
        """The condition in front of the loop still has to be the right one, for either area"""
        bounds = re.findall(r"^  %\w+ = icmp uge i64 %\w+, %\w+$", self.body, re.M)
        self.assertGreaterEqual(len(bounds), 2, self.body)
        found = 0
        for line in bounds:
            wrong = says(self.queries(self.body.replace(line, re.sub(r"icmp uge i64 (%\w+), %\w+", r"icmp uge i64 \1, 8", line))))
            found += wrong.get("apart 0 1") == SPOILED
        self.assertEqual(found, 2)

    def test_the_place_of_a_pointer_is_proved_and_not_believed(self):
        """`solved` says what a pointer has to be if two addresses are the same. If it says something else that is found"""
        real = proofs.solved

        def other(*a):
            at = real(*a)
            return at and (at[0], at[1] + solver.bv(1))
        with mock.patch.object(proofs, "solved", other):
            self.assertEqual(says(self.queries()).get("pointer 0 1"), SPOILED)

    def test_every_condition_stands_alone(self):
        """`Count.pieces` takes `1 == a & b & ..` apart as well as `a & b & .. == 1`. In one piece the condition about two areas was hidden among all others"""
        known = proofs.Outside(self.turn, self.head["numbers"])
        x = solver.z.BitVec("t", 64)
        given = proofs.Count(*proofs.read_ir(self.body, lambda at: known.atoms[self.head["numbers"][at // 8]]), x).given
        self.assertFalse([str(g) for g in given if solver.z.is_eq(g) and g.arg(0).sort() == solver.z.BitVecSort(1)])
        self.assertGreaterEqual(sum(g.decl().kind() == solver.z.Z3_OP_ULEQ or g.decl().kind() == solver.z.Z3_OP_UGEQ for g in given), 4)

    def test_what_a_distance_says(self):
        """`apart` asks for two distances. `intervals` says that they are enough, and here is why no smaller ones are"""
        z, bv = solver.z, solver.bv
        a, b, m, n, o, p = z.BitVecs("a b m n o p", 64)
        same = solver.conj(z.ULT(o, m), z.ULT(p, n), a + o == b + p)
        for less, more in ((z.UGE(b - a, m - bv(1)), z.UGE(a - b, n)), (z.UGE(b - a, m), z.UGE(a - b, n - bv(1)))):
            self.assertEqual(asked([("too near", solver.conj(z.UGT(m, bv(1)), z.UGT(n, bv(1)), less, more, same))]), {"too near": SPOILED})


class Pixels(Entrances):
    """Positive strides that are no power of two, and areas that begin at 3 * from. The first way to do without a pointer took 38 s here and had no answer: `jpeg_decoder` and `bmp` lost their loops"""
    SOURCE, STRIDES = PIXELS, {3}


TALLY = HEAD + """define void @tally(ptr noalias noundef %d, ptr noalias noundef %s, ptr noalias noundef align 8 dereferenceable(8) %c, i8 noundef %k, i64 noundef %n) nounwind "target-cpu"="x86-64-v3" {
start:
  %none = icmp eq i64 %n, 0
  br i1 %none, label %out.block, label %loop
loop:
  %i = phi i64 [ 0, %start ], [ %next, %loop ]
  %from = getelementptr inbounds nuw i8, ptr %s, i64 %i
  %x = load i8, ptr %from, align 1, !noundef !0
  %y = add i8 %x, %k
  %to = getelementptr inbounds nuw i8, ptr %d, i64 %i
  store i8 %y, ptr %to, align 1
  %old = load i64, ptr %c, align 8, !noundef !0
  %new = add i64 %old, 1
  store i64 %new, ptr %c, align 8
  %next = add nuw i64 %i, 1
  %done = icmp eq i64 %next, %n
  br i1 %done, label %out.block, label %loop
out.block:
  ret void
}
!0 = !{}
"""


class Memory(unittest.TestCase):
    def test_state_that_nobody_puts_back(self):
        """`planner.Check.run` for a loop that counts in memory. The fast loop puts back what is `kept` and nothing else: with that emptied the count would stay as it was, and the turn was accepted"""
        d = fresh("tally")
        (d / "in.ll").write_text(TALLY)
        llvm("opt", f"-load-pass-plugin={evis()}", "-passes=evis-survey", "-disable-output", d / "in.ll", env={"EVIS_SURVEY": d / "survey", "EVIS_SURVEY_ENGINES": "vec"})
        ((found, x, turn, *_),) = planner.gather(contracts_in(TALLY, "tally-contract"), d / "survey/vec")
        about, text = x["about"], json.loads(turn["text"])
        ((slot,), (kept,)) = [s for s in text["slots"] if "at" in s], text["kept"]

        def says(node={}, **change):  # both say the same, but the names of what comes from outside stand in one of them only
            some = [{**d, **change, "nodes": [dict(n, **node) if i == slot["first"] else n for i, n in enumerate(d["nodes"])]} for d in (about, text)]
            return planner.check(found[0], some[0], json.dumps(some[1], sort_keys=True))
        self.assertIsNone(says()[1])
        self.assertEqual(says(kept=[]), (None, "a turn leaves other state behind"))
        self.assertIsNone(says(kept=[{**kept, "now": slot["form"]}])[0])  # it is put back as it was
        for change, why in (({"node": {"op": "const", "a": [], "c": ["0"]}}, "begins with something else than what is in memory"), ({"slots": [*text["slots"], dict(slot)]}, "mentioned twice")):
            with self.subTest(why):  # it begins with 0 whatever is there; the same number twice
                facts, said = says(**change)
                self.assertIsNone(facts)
                self.assertIn(why, said)


class Upgrades(unittest.TestCase):
    def test_the_inverse_of_a_4x4_matrix(self):
        """16 numbers in, 16 out, and LLVM has put factors in another order than the function has them. With operands in one order and the lemmas about a NaN both solvers need two seconds"""
        import test_evis_summary_engine_wiring as loops_that_call
        from pare_opt_x86_ext import strided_planner
        with mock.patch.object(loops_that_call.T, "WORK", fresh("inverse")):
            _, turn, _, m = loops_that_call.seen()["mat_inv4"]
            (spec,) = [b for b in turn["blocks"] if isinstance(b, dict) and b["lanes"] == 4]
            code = machine.compiled(m["blocks"], [spec["name"]])[spec["name"]]
        with mock.patch.dict(os.environ, {"EVIS_NO_PROOF_CACHE": "1", "EVIS_FRESH_PROOFS": "1"}), mock.patch.object(machine, "OUT", fresh("nothing-known")):
            began = time.monotonic()
            r = strided_planner.one_proof(("block", (turn["text"], spec, code)))
            took = time.monotonic() - began
        self.assertTrue(r["proved"], r)
        self.assertIn("x * y is y * x", r["fp"]["lemmas"])
        self.assertLess(took, 10)

    def test_the_stack_that_a_proof_knows(self):
        self.assertEqual(proofs.STACK, 4088)

    def test_planners_take_what_layer_1_knows(self):
        for make in (planner.make, walker_planner.make):
            self.assertEqual(set(_context.knowing(make, _context.load(contracts()))), {"summaries", "blackboards"})
        self.assertFalse(hasattr(vec, "following"))

    def test_a_blackboard_can_only_say_no(self):
        (c,) = [c for c in schema.load(contracts(), check=False).contracts if c["kind"] == "loop" and c["metadata"]["function"] == "push"]
        ctx = _context.load(contracts())
        key = c["metadata"].get("module", ""), c["metadata"]["region_id"]
        bb = ctx.blackboards[key]
        self.assertEqual(planner.promised(c, ctx.blackboards), "")
        no = dataclasses.replace(bb, noundef=dataclasses.replace(bb.noundef, refused=("something",)))
        self.assertTrue(planner.promised(c, {key: no}))
        self.assertEqual(planner.promised({**c, "body": {**c["body"], "back": 0}}, {key: no}), "")  # another contract


class Digest(unittest.TestCase):
    """What an instruction means is part of every question, as it is in this process and at this moment"""

    def keys(self):
        """The name of an answer, for each way to ask: a proof, a refusal, a turn of `planner`, a turn of the walker"""
        text = described(FIXTURE["push"]["turn"])[1]
        out = {"path": str(proofs._path("block x", ["x"], proofs.HERE)), "question": proofs._question("block x", ["x"], proofs.HERE), "refusal": proofs.doubt("block x", ["x"], proofs.HERE)}
        for what, ask in (("turn", planner.one_turn), ("walker turn", walker_proofs.turn)):
            seen = []
            job = loops()["push"], *described(FIXTURE["push"]["turn"])
            with mock.patch.object(proofs, "reread", lambda path: seen.append(str(path)) or {"goals": 0}):
                ask(job) if what == "turn" else ask(*job)
            out[what] = seen[0]
        t, spec, codes, bodies, _ = sample("push", 8)
        for kind, args in (("block", (text, spec, codes[spec["name"]])), ("compact", (spec["units"][0], codes[spec["units"][0]])), ("entrance", (text, spec, bodies[spec["enter"]["name"]], 8)),
                           ("page", (text, spec, bodies[spec["page"]["name"]])), ("done", (text, spec, bodies)), ("fold", ([("add", 32)], 8, "f", b"")), ("order", (described(FIXTURE["until_zero"]["turn"])[1],))):
            seen = []
            with mock.patch.object(proofs, "known", lambda *a: seen.append(str(proofs._path(*a))) or {"proved": True}):
                getattr(walker_proofs, kind)(*args)
            out[kind] = seen[0]
        return out

    def test_one_rule_changes_every_key(self):
        before, digest = self.keys(), machine.rules_digest()
        rules = machine.X._EXEC
        which = next(k for k in rules if k == machine.M.VPADDD)
        old = rules[which]

        def other(st, ins):
            return old(st, ins)
        with mock.patch.dict(rules, {which: other}):
            self.assertNotEqual(machine.rules_digest(), digest)
            after = self.keys()
        self.assertEqual({k for k in before if before[k] == after[k]}, set())
        self.assertEqual((self.keys(), machine.rules_digest()), (before, digest))

    def test_what_a_rule_carries_along(self):
        """The same code with another number in it, one rule less, and a file of rules with another text"""
        digest, rules, which = machine.rules_digest(), machine.X._EXEC, machine.M.VPADDD
        make = lambda n: lambda st, ins: n  # noqa: E731
        got = [digest]
        for n in (1, 2):
            with mock.patch.dict(rules, {which: make(n)}):
                got.append(machine.rules_digest())
        with mock.patch.dict(rules):
            del rules[which]
            got.append(machine.rules_digest())
        self.assertEqual(len(set(got)), len(got))

    def test_a_proof_from_before_is_not_found(self):
        name, subject = f"digest {os.getpid()}", [str(WORK)]
        row = proofs.remembered(name, subject, lambda: solver.conclude(name, lambda: [("x", solver.bv(1) == solver.bv(2))]))
        self.assertTrue(row["proved"])
        self.assertIsNotNone(proofs.known(name, subject))
        with mock.patch.dict(machine.X._EXEC, {machine.M.VPADDD: lambda st, ins: None}):
            self.assertIsNone(proofs.known(name, subject))
        with mock.patch.object(proofs, "solvers", lambda: "another version"):
            self.assertIsNone(proofs.known(name, subject))
        self.assertIsNotNone(proofs.known(name, subject))

    def test_the_order_of_imports_does_not_matter(self):
        say = lambda *some: subprocess.run([sys.executable, "-B", "-c", f"import sys\nsys.path.insert(0, {str(TOOLS)!r})\nfrom pare_opt_x86_ext import {', '.join(some)}, machine, walker_planner\nprint(machine.rules_digest())"], capture_output=True, text=True, check=True).stdout  # noqa: E731
        self.assertEqual(len({say("dynout_isa", "reduce_isa"), say("strided_proofs", "coldexit_proofs"), say("walker_proofs"), machine.rules_digest() + "\n"}), 1)


def module_of(name, some, contracts, version=None):
    """<survey>/vec/walker of a module. `some`: {function: turn}"""
    survey = fresh(name)
    where = survey / "vec/walker"
    where.mkdir(parents=True)
    m = {"module": "sample", "hook": "optimizer_early", "kernels": version or kernels.evis_digest(), "functions": {}, "loops": [], "turns": {}}
    samples = []
    for c in schema.load(contracts, check=False).contracts:
        f = c["metadata"].get("function")
        if c["kind"] != "loop" or f not in some:
            continue
        about, text = described(some[f])
        sha, mine = hashlib.sha256(text.encode()).hexdigest(), [Sample(f, some[f], w) for w in walker_turn.lanes_of(walker_turn.Turn(some[f]))]
        samples += mine
        m["functions"][f] = hashlib.sha256(f.encode()).hexdigest()
        m["loops"].append({"function": f, "header": c["metadata"]["header_block"], "turn": sha, "steps": 40, "about": about, "usual": f == "until_zero", "again": False, "vectorized": False, "source": f"{f}.rs:1"})
        m["turns"][sha] = {"text": text, "blocks": [s.spec for s in mine]}
    (where / "m.json").write_text(json.dumps(m))
    (where / "m.ll").write_text(module(samples))
    return survey


class Planner(unittest.TestCase):
    """From a survey to candidates"""
    SOME = "push", "checked_sum", "kept_sum", "until_zero", "called"

    @classmethod
    def setUpClass(cls):
        cls.survey = module_of("survey", {n: turns_of_ours()[n] for n in cls.SOME}, contracts())

    def make(self, survey=None, where=None, **more):
        return walker_planner.make(where or contracts(), (survey or self.survey) / "vec", workers=2, **more)

    def changed(self, change):
        """The same survey, and `change(m)` has something else to say"""
        d = fresh("changed") / "s"
        shutil.copytree(self.survey, d)
        m = json.loads((d / "vec/walker/m.json").read_text())
        change(m)
        (d / "vec/walker/m.json").write_text(json.dumps(m))
        return d

    def test_every_loop_is_planned_with_all_its_proofs(self):
        candidates, evidence, rows = self.make()
        self.assertEqual({r["function"]: r["why"] for r in rows}, dict.fromkeys(self.SOME, ""))
        asked = lambda f: sorted({p["name"].split()[0] for p in next(r for r in rows if r["function"] == f)["proofs"]})  # noqa: E731
        self.assertEqual(asked("push"), ["block", "compact", "done", "entrance", "frozen", "page"])
        self.assertEqual(asked("kept_sum"), ["block", "compact", "done", "entrance", "fold", "frozen"])
        self.assertEqual(asked("until_zero"), ["block", "done", "entrance", "frozen", "order", "page"])
        for c in candidates:
            self.assertEqual((c.engine, c.plan_kind, c.params["walker"], c.params["again"]), ("evis_vec", "vec_lanes", 2, 0))
            self.assertTrue(evidence[c.proof_id]["proofs"])
            self.assertGreaterEqual(c.params["min"], max(16, 2 * c.params["lanes"] + 1))
            self.assertFalse({"cold", "dynout", "reductions"} & set(c.params))
            if c.function in ("kept_sum", "called"):  # filters that nobody comes back to: `Backoff` in evis_vec_lower.cpp looks at 64 turns before the first block
                self.assertGreaterEqual(c.params["min"], walker_planner.TRIAL)
        self.assertEqual(walker_planner.TRIAL, int(re.search(r"constexpr unsigned Trial = (\d+)", (ROOT / "llvm-plugin/evis/evis_vec_lower.cpp").read_text())[1]))
        self.assertEqual({c.function: c.loop.data_dependent_exit for c in candidates}["until_zero"], True)
        plan = walker_planner.write_plan(fresh("plan") / "p.json", candidates, kernels.evis_digest())
        self.assertEqual(len(plan["stage2_lowering"]), len(self.SOME))

    def asked_for(self, survey, turned=lambda function: ({"region": "r", "contract": "c", "again": False}, None)):
        """({function: the proofs that other processes are asked for}, {function: its row}) with turns that nobody checks and proofs that nobody makes"""
        jobs = {}

        def each(task, some, workers, names=()):
            if task is not walker_planner.one_proof:
                return [turned(n.split()[1]) for n in names]
            for (kind, _), n in zip(some, names, strict=True):
                jobs.setdefault(n.split()[1], set()).add(kind)
            return [{"name": kind, "proved": True, "queries": 1, "seconds": 0, "why": ""} for kind, _ in some]
        with mock.patch.object(planner, "each", each):
            rows = self.make(survey)[2]
        return jobs, {r["function"]: r for r in rows}

    def test_what_needs_no_solver_comes_first(self):
        """A loop that fails there never gets as far as `block` and `entrance`, which may take 90 s and 40 s"""
        heavy = {"block", "entrance"}
        jobs, rows = self.asked_for(None)
        self.assertEqual({f for f, kinds in jobs.items() if heavy <= kinds}, set(self.SOME))
        self.assertEqual({r["why"] for r in rows.values()}, {""})

        def refused(survey, who, why, **more):
            jobs, rows = self.asked_for(survey, **more)
            self.assertEqual(set(jobs), set(self.SOME) - who)
            self.assertEqual({f for f, r in rows.items() if r["why"]}, who)
            for f in who:
                self.assertRegex(rows[f]["why"], why)
            return rows
        with self.subTest("frozen"):
            d = self.changed(lambda m: None)
            ll = d / "vec/walker/m.ll"
            ll.write_text(re.sub(r"= freeze (<\d+ x \w+>) (%[\w.]+)", r"= bitcast \1 \2 to \1", ll.read_text()))
            for r in refused(d, set(self.SOME), "a load that is not frozen").values():
                self.assertEqual([(p["proved"], p["queries"]) for p in r["proofs"]], [(False, 0)])
        with self.subTest("order"):
            def gaps(m):
                (x,) = [x for x in m["loops"] if x["function"] == "until_zero"]
                t = json.loads(m["turns"][x["turn"]]["text"])
                t["streams"][t["outs"][0]["stream"]]["stride"] = 2
                m["turns"][x["turn"]]["text"] = json.dumps(t, sort_keys=True)
            refused(self.changed(gaps), {"until_zero"}, "elements with gaps")
        with self.subTest("undefined"):
            refused(None, {"push"}, "undef or poison", turned=lambda f: (None, "undef or poison: something") if f == "push" else ({"region": "r", "contract": "c", "again": False}, None))
        with self.subTest("aligned"):
            with mock.patch.object(walker_planner, "unaligned", lambda code: 0x47):
                refused(None, set(self.SOME), "an aligned access at 0x47")

    def test_an_aligned_access(self):
        """The same answer as from `RegionEnv`, before the block is followed"""
        for code, at in (("c5fd6f06c3", 0), ("90c5f96f06c3", 1), ("c5fe6f06c3", None), ("c5fd6fc1c3", None), ("c5fd6f0500000000c3", None), ("488d0500000000c5fd6f00c3", None), ("c5fc294424e0c3", 0)):
            self.assertEqual(walker_planner.unaligned(bytes.fromhex(code)), at, code)

    def test_what_a_block_costs(self):
        """More turns at once are cheaper for each of them. What only brings the sums of a block into registers is not counted: in the loop they are there"""
        for n in ("push", "kept_sum", "checked_sum"):
            t = turns_of_ours()[n]
            each = {}
            for w in (8, 16):
                turn, spec, codes, *_ = sample(n, w)
                each[w] = walker_planner.price(turn, 40, spec, codes)
                self.assertLess(walker_planner.cost(codes[spec["name"]], spec, walker_proofs.pointers(turn, spec)), sum(1 for _ in walker_proofs.dynout_proofs.I.Program(codes[spec["name"]]).reachable))
            self.assertLess(each[16].kernel_uops_per_turn, each[8].kernel_uops_per_turn, t)

    def test_a_survey_that_says_something_else(self):
        """Each time one loop is not planned, with a reason, and all others are"""
        def of(m, f):
            (x,) = [x for x in m["loops"] if x["function"] == f]
            return x, m["turns"][x["turn"]]

        def each(m, f, change):
            for b in of(m, f)[1]["blocks"]:
                change(b)
        wrong = {"push": (lambda m: each(m, "push", lambda b: b.update(units=[])), "nobody puts what is kept next to each other"), "kept_sum": (lambda m: each(m, "kept_sum", lambda b: b.update(fold=None)), "error"),
                 "until_zero": (lambda m: each(m, "until_zero", lambda b: b.update(page=None)), "error"), "checked_sum": (lambda m: of(m, "checked_sum")[0].update(again=True), "comes back"),
                 "called": (lambda m: of(m, "called")[0].update(vectorized=True), "LLVM vectorizes")}
        for f, (change, why) in wrong.items():
            with self.subTest(function=f):
                rows = {r["function"]: r["why"] for r in self.make(self.changed(change))[2]}
                self.assertIn(why, rows.pop(f))
                self.assertEqual(set(rows.values()), {""})
        with self.assertRaises(SystemExit):  # written by another plugin
            self.make(self.changed(lambda m: m.update(kernels="0" * 64)))

    def test_a_block_that_is_wrong_is_not_planned(self):
        turn = turns_of_ours()["checked_sum"]
        with mock.patch.object(sys.modules[__name__], "Sample", functools.partial(Sample, wrong="folds first")):
            survey = module_of("wrong", {"checked_sum": turn}, contracts())
        candidates, _, (row,) = self.make(survey)
        self.assertEqual(candidates, [])
        self.assertRegex(row["why"], "^not proved: block .*rollback fold 0")

    def planned(self, others=(), survey=None, where=None, **env):
        ctx = _context.load(where or contracts())
        with _context.environment(**env):
            return {(c.function, tuple(sorted(c.params))): c for c in vec.walked(ctx, survey or self.survey, list(others), 2)}

    def test_what_vec_makes_of_it(self):
        ours = tuple(sorted(("lanes", "turn_sha256", "min", "walker", "again")))
        got = self.planned()
        self.assertEqual(set(got), {(f, ours) for f in self.SOME})
        self.assertEqual(self.planned(EVIS_WALKER="0"), {})
        self.assertEqual(set(self.planned(EVIS_WALKER="1")), set(got))
        with self.assertRaises(SystemExit):
            self.planned(EVIS_WALKER="yes")
        self.assertEqual(self.planned(survey=fresh("empty")), {})  # a plugin without this pass

    def test_a_loop_that_another_pass_takes_stays_there(self):
        (mine,) = [c for (f, _), c in self.planned().items() if f == "until_zero"]
        cold = dataclasses.replace(mine, params={"lanes": 8, "turn_sha256": "0" * 64, "min": 16, "cold": 1, "again": 0})
        got = self.planned([cold])
        self.assertEqual([k for f, k in got if f == "until_zero"], [tuple(sorted(cold.params))])
        self.assertEqual(len(got), len(self.SOME))

    def test_the_words_of_the_arbiter(self):
        some = list(self.planned().values())
        for change in ({"cold": 1}, {"dynout": 1}, {"reductions": []}):
            with self.assertRaises(adapters.AdapterError):
                adapters.from_walker([dataclasses.replace(some[0], params={**some[0].params, **change})])
        for k in ("lanes", "min", "turn_sha256", "walker"):
            with self.assertRaises(adapters.AdapterError):
                adapters.from_walker([dataclasses.replace(some[0], params={x: v for x, v in some[0].params.items() if x != k})])

    def test_a_turn_that_runs_a_function(self):
        """The function has a contract of its own, and `inside` goes on in there with the turn of the walker"""
        text, turn = far_away()
        where = contracts_in(text, "far", FLAGS + ",function,acyclic=400")
        some = {c["metadata"]["function"]: c for c in schema.load(where, check=False).contracts if c["kind"] == "loop"}
        c = some["runs"]
        self.assertNotIn("effects", some["odd"])
        self.assertEqual([e["callee"] for e in c["effects"] if e["kind"] == "fn_call"], ["far#fn"])
        got = self.planned(survey=module_of("far", {"runs": turn}, where), where=where)
        self.assertEqual([f for f, _ in got], ["runs"])
        (x,) = got.values()
        self.assertEqual([(y["function"], y["in"]) for y in x.evidence["turn_proof"]["callees"]], [("far", "its own contract")])
        ctx = _context.load(where)
        self.assertEqual(planner.make(where, fresh("nothing"), summaries=ctx.summaries, blackboards=ctx.blackboards), ([], {}, []))
        self.assertEqual(len(planner.following(where, ctx.summaries).args[0]), 1)  # the shared planner gets the same contracts
        for what, change in (("another number in the function", lambda d: d["nodes"][9].update(c=["2", "1"])), ("another function", lambda d: d.update(callees=[{"function": "near", "fingerprint": ""}]))):
            with self.subTest(what=what):
                d = copy.deepcopy(turn)
                change(d)
                facts, why = vec.inside(ctx.region(c), c, *described(d), checker=walker_proofs)
                self.assertIsNone(facts)
                self.assertRegex(why, "mask|else|moves|does not know")


if __name__ == "__main__":
    unittest.main(verbosity=2)

#!/usr/bin/env python3
"""Tests for sparse-stride order & gap proofs in `walker` and `coldexit`.

Covers:
  1. Positive sparse-stride `walker` & `coldexit` loops (struct fields with gaps,
     in-place & out-of-place, data-guarded dense input + sparse read/write,
     walker with both cursor + sparse output, negative stride, and far stride > 64):
       - Real `opt -load-pass-plugin=libevis.so` contracts + survey
       - Real `walker_planner.make` / `coldexit_planner.make` with `force=None`
         (dual-solver Bitwuzla + Z3 `unsat` on every query; profitability & WD-01 gates intact)
       - Compiled execution vs scalar LLVM with `PROT_NONE` guard pages before
         and after buffers and sentinel inter-element gap bytes verified untouched
  2. Adversarial mutant tests (BOTH `walker` and `coldexit`):
       - 1-byte gap overwrite (constant write) -> `sat` in BOTH Bitwuzla and Z3
       - 1-byte silent-race gap overwrite (read + write-back) -> `sat` in BOTH
       - 1-byte gap overwrite inside guarded `act:` path -> `sat` in BOTH
       - 1-byte shifted output field -> `sat` in BOTH Bitwuzla and Z3
       - Out-of-order writes (lane 0 <-> lane 1 swap) -> `sat` in BOTH Bitwuzla and Z3
       - Sparse order hazards (overlapping writes, RAW/WAR, duplicate write) -> `sat` / Reject
       - Refusal diagnostics integration -> refuted mutant classifies as `"refuted"`
"""
import copy
import ctypes
import functools
import itertools
import json
import os
import random
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))

import test_evis_vec_coldexit as cold  # noqa: E402
import test_evis_vec_plugin as T  # noqa: E402
import test_evis_vec_walker as walker  # noqa: E402
from evis_opt import _context, plan_schema, vec  # noqa: E402
from evis_test_plugin import evis  # noqa: E402
from pare_opt_x86_ext import (  # noqa: E402
    coldexit_planner,
    coldexit_proofs,
    kernels,
    machine,
    strided_proofs,
    walker_planner,
    walker_proofs,
    walker_turn,
)
from pare_x86_core import elf, model_check, solver  # noqa: E402

BASE = ROOT / "target/w1-walker-gaps-test"
WORK = BASE / f"work-{os.getpid()}"
BOTH = ("sat", "sat")
ARGS_REG = ("rdi", "rsi", "rdx", "rcx", "r8", "r9")
once = functools.lru_cache(None)
_counter = itertools.count()


def fresh(name):
    d = WORK / f"{next(_counter)}-{name}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def short_name(name):
    """Strip block/path prefix and `I.Bounded.claim` trailing `.N` index."""
    return re.sub(r"\.\d+$", "", name.split("/")[-1])


def failed(queries):
    """{query: (Bitwuzla, Z3)} for every query that is not (`unsat`, `unsat`)."""
    r = solver.decide(list(queries), stop_early=False, budget_ms=30000)
    return {short_name(name): verdicts for name, verdicts in r["failed"].items()}


def in_front(code, *asm):
    """Prepend x86-64 instructions while preserving 32-byte alignment of the body."""
    more, _ = elf.assemble("front", "\n".join(asm))
    return more + b"\x90" * (-len(more) % 32) + code


def restepped(text, old, new):
    """Return turn JSON with stream stride `old` replaced by `new` (updating turn sum terms)."""
    d = json.loads(text)
    for s in d["streams"]:
        if s["stride"] == old:
            s["stride"] = new
    for n in d["nodes"]:
        if n["op"] == "sum":
            n["c"] = [n["c"][0]] + [
                str(new % (1 << 64)) if d["nodes"][a]["op"] == "turn" and int(k) == old % (1 << 64) else k
                for a, k in zip(n["a"], n["c"][1:])
            ]
    return json.dumps(d)


def body_of(text, name):
    at = text.index(f"@{name}(")
    begin = text.rindex("define ", 0, at)
    return begin, text.index("\n}\n", begin) + 3


def compile_mutated_block(blocks_path, name, mutate, compiler_fn, tag):
    text = blocks_path.read_text()
    a, b = body_of(text, name)
    orig = text[a:b]
    new = mutate(orig)
    assert new != orig, f"mutation {tag} made no change to {name}"
    path = fresh(f"mut-{tag}-{name}") / "k.ll"
    path.write_text(text[:a] + new + text[b:])
    return compiler_fn(path, [name])[name]


def mix(w, a, b, tag=""):
    """Clean, fast-solving bitwise/arithmetic mixing (beats >=1.5x profitability without deep carry chains)."""
    return (
        f"  %t0{tag} = xor i{w} {a}, 85\n"
        f"  %t1{tag} = xor i{w} {b}, 170\n"
        f"  %t2{tag} = add i{w} %t0{tag}, %t1{tag}\n"
        f"  %s1{tag} = xor i{w} %t2{tag}, {a}\n"
        f"  %t3{tag} = sub i{w} %t1{tag}, %t0{tag}\n"
        f"  %t4{tag} = and i{w} %t3{tag}, {b}\n"
        f"  %t5{tag} = or i{w} %s1{tag}, 15\n"
        f"  %y2{tag} = xor i{w} %t4{tag}, %t5{tag}\n"
    )


def gep_load(name, w, base, byte_idx, noundef=True):
    nd = ", !noundef !0" if noundef else ""
    return (
        f"  %{name}.p = getelementptr inbounds i8, ptr {base}, i64 {byte_idx}\n"
        f"  %{name} = load i{w}, ptr %{name}.p, align 1{nd}\n"
    )


def gep_store(val, w, base, byte_idx, tag):
    return (
        f"  %st.{tag}.p = getelementptr inbounds i8, ptr {base}, i64 {byte_idx}\n"
        f"  store i{w} {val}, ptr %st.{tag}.p, align 1\n"
    )


# -- LLVM IR for sparse-stride coldexit loops -------------------------------------------------------------------------------

# 1. Data-guarded (stop) dense input + sparse output (stride 12):
#    guard checks dense s[i] == 0xFF (exercises `page` + `stop`), writes i16 at d+12*i+2 and d+12*i+8,
#    leaving gaps [0,2), [4,8), [10,12) untouched.
C_DATA_SPARSE_OUT = cold.filled(
    "c_data_sparse_out",
    "ptr noalias noundef %d, ptr noalias noundef %s, i8 noundef %k",
    cold.load("x", 8, "%s")
    + "  %isbad = icmp eq i8 %x, -1\n"
    + cold.leave("%isbad", "bad", 1)
    + "  %xz = zext i8 %x to i16\n"
    + "  %kz = zext i8 %k to i16\n"
    + mix(16, "%xz", "%kz")
    + "  %off = mul nuw i64 %i, 12\n"
    + "  %off2 = add nuw i64 %off, 2\n"
    + "  %off8 = add nuw i64 %off, 8\n"
    + gep_store("%y2", 16, "%d", "%off2", "d1")
    + gep_store("%s1", 16, "%d", "%off8", "d2"),
)

# 2. Data-guarded dense guard + sparse struct read & write (stride 16, exercises `loaded` + exact gap preservation):
#    reads +0,+8 (i32) from %src, writes +4,+12 (i32) to %dst, leaving gaps [0,4) & [8,12) untouched.
C_STRUCT_RW = cold.filled(
    "c_struct_rw",
    "ptr noalias noundef %d, ptr noalias noundef %g, ptr noalias noundef %s",
    cold.load("gv", 8, "%g")
    + "  %isbad = icmp eq i8 %gv, -1\n"
    + cold.leave("%isbad", "bad", 2)
    + "  %off = mul nuw i64 %i, 16\n"
    + "  %off4 = add nuw i64 %off, 4\n"
    + "  %off8 = add nuw i64 %off, 8\n"
    + "  %off12 = add nuw i64 %off, 12\n"
    + gep_load("a", 32, "%s", "%off")
    + gep_load("b", 32, "%s", "%off8")
    + "  %gz = zext i8 %gv to i32\n"
    + "  %ag = xor i32 %a, %gz\n"
    + mix(32, "%ag", "%b")
    + gep_store("%y2", 32, "%d", "%off4", "w1")
    + gep_store("%s1", 32, "%d", "%off12", "w2"),
)

# 3. Data-guarded dense guard + negative-stride sparse read & write (stride -16):
#    reads +0,+8 (i32) from %src, writes +4 (i32) to %dst, gaps [0,4) & [8,16) untouched.
C_NEG_STRIDE = cold.filled(
    "c_neg_stride",
    "ptr noalias noundef %d, ptr noalias noundef %g, ptr noalias noundef %s",
    cold.load("gv", 8, "%g")
    + "  %isbad = icmp eq i8 %gv, -1\n"
    + cold.leave("%isbad", "bad", 3)
    + "  %off = mul i64 %i, -16\n"
    + "  %off4 = add i64 %off, 4\n"
    + "  %off8 = add i64 %off, 8\n"
    + gep_load("a", 32, "%s", "%off")
    + gep_load("b", 32, "%s", "%off8")
    + "  %gz = zext i8 %gv to i32\n"
    + "  %ag = xor i32 %a, %gz\n"
    + mix(32, "%ag", "%b")
    + gep_store("%y2", 32, "%d", "%off4", "neg"),
)

# 4. Data-guarded dense guard + far-stride (>64, stride 128 -> exercises FAR = 1 << 50):
#    reads +0,+64 (i32) from %src, writes +8 (i32) to %dst, gaps [0,8) & [12,128) untouched.
C_FAR_STRIDE = cold.filled(
    "c_far_stride",
    "ptr noalias noundef %d, ptr noalias noundef %g, ptr noalias noundef %s",
    cold.load("gv", 8, "%g")
    + "  %isbad = icmp eq i8 %gv, -1\n"
    + cold.leave("%isbad", "bad", 4)
    + "  %off = mul nuw i64 %i, 128\n"
    + "  %off8 = add nuw i64 %off, 8\n"
    + "  %off64 = add nuw i64 %off, 64\n"
    + gep_load("a", 32, "%s", "%off")
    + gep_load("b", 32, "%s", "%off64")
    + "  %gz = zext i8 %gv to i32\n"
    + "  %ag = xor i32 %a, %gz\n"
    + mix(32, "%ag", "%b")
    + gep_store("%y2", 32, "%d", "%off8", "far"),
)

# 5. Unprofitable sparse table lookup into sparse output (MUST be refused by profitability gate `>= 1.5x`).
C_UNPROFITABLE = cold.filled(
    "c_unprofitable",
    "ptr noalias noundef %d, ptr noalias noundef %s, ptr noalias noundef %t, i64 noundef %tn",
    cold.load("x", 32, "%s")
    + "  %j = zext i32 %x to i64\n"
    "  %c = icmp ult i64 %j, %tn\n"
    "  %nc = xor i1 %c, true\n"
    + cold.leave("%nc", "bad", 5, "%j")
    + cold.load("y", 32, "%t", "%j")
    + "  %off = mul nuw i64 %i, 16\n"
    + "  %off4 = add nuw i64 %off, 4\n"
    + gep_store("%y", 32, "%d", "%off4", "cheap"),
)

# 6. WD-01 violation on sparse loop: missing !noundef sparse load used twice (MUST be vetoed by WD-01).
C_WD01_UNDEF = cold.filled(
    "c_wd01_undef",
    "ptr noalias noundef %d, ptr noalias noundef %g, ptr noalias noundef %s",
    cold.load("gv", 8, "%g")
    + "  %isbad = icmp eq i8 %gv, -1\n"
    + cold.leave("%isbad", "bad", 6)
    + "  %off = mul nuw i64 %i, 16\n"
    + "  %off4 = add nuw i64 %off, 4\n"
    + gep_load("a", 32, "%s", "%off", noundef=False)
    + mix(32, "%a", "%a")
    + gep_store("%y2", 32, "%d", "%off4", "wd01"),
)

# 7. Bounds-checked IN-PLACE sparse struct (single read+write stream, stride 16; tested via `force="any"` for in-place order/block/mutant coverage).
C_INPLACE_CHECKED = cold.filled(
    "c_inplace_checked",
    "ptr noalias noundef %d, i64 noundef %dn",
    "  %oob = icmp uge i64 %i, %dn\n"
    + cold.leave("%oob", "bad", 7)
    + "  %off = mul nuw i64 %i, 16\n"
    + "  %off4 = add nuw i64 %off, 4\n"
    + "  %off8 = add nuw i64 %off, 8\n"
    + "  %off12 = add nuw i64 %off, 12\n"
    + gep_load("a", 32, "%d", "%off")
    + gep_load("b", 32, "%d", "%off8")
    + mix(32, "%a", "%b")
    + gep_store("%y2", 32, "%d", "%off4", "ip1")
    + gep_store("%s1", 32, "%d", "%off12", "ip2"),
)

COLD_POSITIVE = {
    "c_data_sparse_out": C_DATA_SPARSE_OUT,
    "c_struct_rw": C_STRUCT_RW,
    "c_neg_stride": C_NEG_STRIDE,
    "c_far_stride": C_FAR_STRIDE,
}
COLD_ALL = {**COLD_POSITIVE, "c_unprofitable": C_UNPROFITABLE, "c_wd01_undef": C_WD01_UNDEF}


def cold_module(*funcs):
    return cold.HEAD + "\n".join(funcs) + cold.TAIL


# -- LLVM IR for sparse-stride walker loops ---------------------------------------------------------------------------------

WALKER_HEAD = """target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"
@seen = global [16 x i64] zeroinitializer
attributes #0 = { nounwind "target-cpu"="x86-64-v3" }
!0 = !{}
"""


def w_loop(name, sig, phis, body, back="back", blocks="", end=()):
    phi_lines = "".join(f"  %{p} = phi {t} [ {init}, %entry ], [ {nxt}, %{back} ]\n" for p, t, init, nxt in phis)
    return f"""define i64 @{name}({sig}) #0 {{
entry:
  %some = icmp ne i64 %n, 0
  br i1 %some, label %loop, label %none
none:
  ret i64 0
loop:
  %i = phi i64 [ 0, %entry ], [ %next, %{back} ]
{phi_lines}{body}
  %next = add nuw i64 %i, 1
  %more = icmp ult i64 %next, %n
  br i1 %more, label %loop, label %end
{blocks}{walker.left("end", 1, ("i64", "%i"), *end)}}}
"""


# 1. Walker in-place sparse struct (stride 16, exercises `loaded` + in-place order/gap proofs) + fold + bounds exit:
W_STRUCT_FOLD = w_loop(
    "w_struct_fold",
    "ptr noalias noundef %d, i64 noundef %n, i64 noundef %dn",
    [("s", "i32", "0", "%sn")],
    "  %oob = icmp uge i64 %i, %dn\n"
    "  br i1 %oob, label %bad, label %back\n"
    "back:\n"
    "  %off = mul nuw i64 %i, 16\n"
    "  %off4 = add nuw i64 %off, 4\n"
    "  %off8 = add nuw i64 %off, 8\n"
    "  %off12 = add nuw i64 %off, 12\n"
    + gep_load("a", 32, "%d", "%off")
    + gep_load("b", 32, "%d", "%off8")
    + mix(32, "%a", "%b")
    + gep_store("%y2", 32, "%d", "%off4", "wf1")
    + gep_store("%s1", 32, "%d", "%off12", "wf2")
    + "  %sn = add i32 %s, %y2",
    blocks=walker.bad(("i32", "%s")),
    end=[("i32", "%sn")],
)

# 2. Walker data-guarded dense input (`stop`) + sparse read (stride 12) + sparse write (stride 16) + fold:
W_DATA_SPARSE = w_loop(
    "w_data_sparse",
    "ptr noalias noundef %g, ptr noalias noundef %src, ptr noalias noundef %dst, i64 noundef %n",
    [("s", "i32", "0", "%sn")],
    "  %pg = getelementptr inbounds i8, ptr %g, i64 %i\n"
    "  %gv = load i8, ptr %pg, align 1, !noundef !0\n"
    "  %isbad = icmp eq i8 %gv, -1\n"
    "  br i1 %isbad, label %bad, label %back\n"
    "back:\n"
    "  %soff = mul nuw i64 %i, 12\n"
    "  %soff2 = add nuw i64 %soff, 2\n"
    + gep_load("sv", 16, "%src", "%soff2")
    + "  %a = zext i16 %sv to i32\n"
    "  %b = zext i8 %gv to i32\n"
    + mix(32, "%a", "%b")
    + "  %doff = mul nuw i64 %i, 16\n"
    "  %doff4 = add nuw i64 %doff, 4\n"
    + gep_store("%y2", 32, "%dst", "%doff4", "wd1")
    + "  %sn = add i32 %s, %y2",
    blocks=walker.bad(("i32", "%s")),
    end=[("i32", "%sn")],
)

# 3. Walker with BOTH a filtered cursor output AND a sparse non-cursor output (exercises `_without_cursors`!).
W_CURSOR_AND_SPARSE = w_loop(
    "w_cursor_and_sparse",
    "ptr noalias noundef %g, ptr noalias noundef %dst, ptr noalias noundef %kept, i64 noundef %n, i64 noundef %len, i8 noundef %k",
    [("c", "i64", "%len", "%cn")],
    "  %pg = getelementptr inbounds i8, ptr %g, i64 %i\n"
    "  %gv = load i8, ptr %pg, align 1, !noundef !0\n"
    "  %isbad = icmp eq i8 %gv, -1\n"
    "  br i1 %isbad, label %bad, label %ok\n"
    "ok:\n"
    "  %a = zext i8 %gv to i32\n"
    "  %b = zext i8 %k to i32\n"
    + mix(32, "%a", "%b")
    + "  %doff = mul nuw i64 %i, 16\n"
    "  %doff4 = add nuw i64 %doff, 4\n"
    + gep_store("%y2", 32, "%dst", "%doff4", "wc1")
    + "  %keep = icmp ult i8 %gv, %k\n"
    "  br i1 %keep, label %yes, label %back\n"
    "yes:\n"
    "  %pk = getelementptr inbounds i8, ptr %kept, i64 %c\n"
    "  store i8 %gv, ptr %pk, align 1\n"
    "  %c1 = add nuw i64 %c, 1\n"
    "  br label %back\n"
    "back:\n"
    "  %cn = phi i64 [ %c, %ok ], [ %c1, %yes ]",
    blocks=walker.bad(("i64", "%c")),
    end=[("i64", "%cn")],
)

# 4. Walker negative stride (-16) + fold + bounds check:
W_NEG_STRIDE = w_loop(
    "w_neg_stride",
    "ptr noalias noundef %d, i64 noundef %n, i64 noundef %dn",
    [("s", "i32", "0", "%sn")],
    "  %oob = icmp uge i64 %i, %dn\n"
    "  br i1 %oob, label %bad, label %back\n"
    "back:\n"
    "  %off = mul i64 %i, -16\n"
    "  %off4 = add i64 %off, 4\n"
    "  %off8 = add i64 %off, 8\n"
    + gep_load("a", 32, "%d", "%off")
    + gep_load("b", 32, "%d", "%off8")
    + mix(32, "%a", "%b")
    + gep_store("%y2", 32, "%d", "%off4", "wn1")
    + "  %sn = add i32 %s, %y2",
    blocks=walker.bad(("i32", "%s")),
    end=[("i32", "%sn")],
)

# 5. Walker far stride (128 > 64 -> FAR = 1 << 50) + fold + bounds check:
W_FAR_STRIDE = w_loop(
    "w_far_stride",
    "ptr noalias noundef %d, i64 noundef %n, i64 noundef %dn",
    [("s", "i32", "0", "%sn")],
    "  %oob = icmp uge i64 %i, %dn\n"
    "  br i1 %oob, label %bad, label %back\n"
    "back:\n"
    "  %off = mul nuw i64 %i, 128\n"
    "  %off8 = add nuw i64 %off, 8\n"
    "  %off64 = add nuw i64 %off, 64\n"
    + gep_load("a", 32, "%d", "%off")
    + gep_load("b", 32, "%d", "%off64")
    + mix(32, "%a", "%b")
    + gep_store("%y2", 32, "%d", "%off8", "wfar1")
    + "  %sn = add i32 %s, %y2",
    blocks=walker.bad(("i32", "%s")),
    end=[("i32", "%sn")],
)

# 6. Walker unprofitable sparse table-lookup loop (MUST be refused as "not cheaper"):
W_UNPROFITABLE = w_loop(
    "w_unprofitable",
    "ptr noalias noundef %g, ptr noalias noundef dereferenceable(256) %table, ptr noalias noundef %d, i64 noundef %n",
    [("s", "i32", "0", "%sn")],
    "  %pg = getelementptr inbounds i8, ptr %g, i64 %i\n"
    "  %gv = load i8, ptr %pg, align 1, !noundef !0\n"
    "  %isbad = icmp eq i8 %gv, -1\n"
    "  br i1 %isbad, label %bad, label %back\n"
    "back:\n"
    "  %at = zext i8 %gv to i64\n"
    "  %pt = getelementptr inbounds i8, ptr %table, i64 %at\n"
    "  %y = load i8, ptr %pt, align 1, !noundef !0\n"
    "  %z = zext i8 %y to i32\n"
    "  %sn = add i32 %s, %z\n"
    "  %off = mul nuw i64 %i, 16\n"
    "  %off4 = add nuw i64 %off, 4\n"
    + gep_store("%y", 8, "%d", "%off4", "wu1"),
    blocks=walker.bad(("i32", "%s")),
    end=[("i32", "%sn")],
)

WALKER_POSITIVE = {
    "w_struct_fold": W_STRUCT_FOLD,
    "w_data_sparse": W_DATA_SPARSE,
    "w_cursor_and_sparse": W_CURSOR_AND_SPARSE,
    "w_neg_stride": W_NEG_STRIDE,
    "w_far_stride": W_FAR_STRIDE,
}
WALKER_ALL = {**WALKER_POSITIVE, "w_unprofitable": W_UNPROFITABLE}


def walker_module(*funcs):
    return WALKER_HEAD + "\n".join(funcs)


# -- Survey, plan & build caches --------------------------------------------------------------------------------------------

@once
def cold_survey_and_plan():
    text = cold_module(*COLD_ALL.values())
    contracts, survey = cold.look("cold_gaps", text)
    # Run with real profitability gate (force=None!)
    found, evidence, rows = coldexit_planner.make(contracts, survey, workers=2, force=None)
    gathered = {x["function"]: (c, x, t, codes, read, m) for c, x, t, codes, read, m in coldexit_planner.gather(contracts, survey)}
    return contracts.parent, text, found, evidence, rows, gathered


@once
def cold_inplace_plan():
    text = cold_module(C_INPLACE_CHECKED)
    contracts, survey = cold.look("cold_inplace", text)
    found, evidence, rows = coldexit_planner.make(contracts, survey, workers=2, force="any")
    gathered = {x["function"]: (c, x, t, codes, read, m) for c, x, t, codes, read, m in coldexit_planner.gather(contracts, survey, force="any")}
    return contracts.parent, text, found, evidence, rows, gathered


@once
def walker_survey_and_plan():
    text = walker_module(*WALKER_ALL.values())
    d = fresh("walker_gaps")
    (d / "in.ll").write_text(text)
    (d / "contracts").mkdir()
    (d / "survey").mkdir()
    for passes, env in (
        ("evis-contract", {"EVIS_CONTRACT_OUT": d / "contracts", "EVIS_CONTRACT_MODE": "full", "EVIS_CONTRACT_FLAGS": "calls,undef,float,blocks"}),
        ("evis-survey", {"EVIS_SURVEY": d / "survey", "EVIS_SURVEY_ENGINES": "vec"}),
    ):
        T.llvm("opt", f"-load-pass-plugin={evis()}", f"-passes={passes}", "-disable-output", d / "in.ll", env=env)
    ctx = _context.load(d / "contracts")
    # Run with real profitability gate (force=None!)
    found, evidence, rows = walker_planner.make(
        d / "contracts", d / "survey/vec", workers=2, force=None, summaries=ctx.summaries, blackboards=ctx.blackboards
    )
    gathered = {x["function"]: (c, x, t, codes, read, texts, m) for c, x, t, codes, read, texts, m in walker_planner.gather(d / "contracts", d / "survey/vec")}
    return d, text, found, evidence, rows, gathered


@once
def cold_libraries():
    folder, text, found, _, _, _ = cold_survey_and_plan()
    now, log = cold.lowered(folder, found, cold.least)
    return (
        cold.library(folder, "scalar", text, "verify"),
        cold.library(folder, "fast", cold.counted(now), "default<O3>"),
        log,
    )


@once
def walker_libraries():
    folder, text, found, _, _, _ = walker_survey_and_plan()
    entries = walker_planner.entries(found)
    for e in entries:
        e["params"]["min"] = e["params"]["lanes"]
    plan_path = folder / "plan.json"
    plan_schema.write_plan(plan_path, plan_schema.build_plan({"stage2_lowering": entries}, kernels.evis_digest(), "0" * 64))
    out_ll, log_path = folder / "lowered.ll", folder / "lowered.log"
    T.llvm("opt", f"-load-pass-plugin={evis()}", "-passes=evis-lower,verify", "-S", folder / "in.ll", "-o", out_ll, env={"EVIS_PLAN": plan_path, "EVIS_LOG": log_path})
    log = [json.loads(line) for line in log_path.read_text().splitlines()] if log_path.exists() else []
    now = out_ll.read_text()
    return (
        walker.library(folder, "scalar", text),
        walker.library(folder, "fast", walker.counted(now)),
        log,
    )


def sentinel(size, seed=0):
    return bytes((0xA5 ^ ((i + seed) * 37)) & 0xFF for i in range(size))


# -- 1. Positive tests: dual-solver proofs & profitability / WD-01 gates ----------------------------------------------------

class PositiveProofs(unittest.TestCase):
    def test_coldexit_sparse_loops_proved_and_gates_intact(self):
        _, _, found, evidence, rows, gathered = cold_survey_and_plan()
        by_fn = {r["function"]: r for r in rows}
        self.assertEqual({c.function for c in found}, set(COLD_POSITIVE), {k: v["why"] for k, v in by_fn.items()})
        # Profitability gate & WD-01 gate remain strictly enforced on sparse loops.
        self.assertEqual(by_fn["c_unprofitable"]["why"], "not cheaper")
        self.assertIn("undef or poison", by_fn["c_wd01_undef"]["why"])
        for c in found:
            e = evidence[c.proof_id]
            t = coldexit_proofs.Turn(gathered[c.function][2]["text"])
            self.assertTrue(coldexit_proofs.is_sparse(t), c.function)
            kinds = {p["name"].split()[0] for p in e["proofs"]}
            self.assertEqual(kinds, {"block", "entrance", "order", "page"}, c.function)
            self.assertTrue(all(p["proved"] is True and p["why"] == "" and p["queries"] > 0 for p in e["proofs"]), e["proofs"])
            spec = next(b for b in gathered[c.function][2]["blocks"] if isinstance(b, dict) and b["lanes"] == c.params["lanes"])
            code = gathered[c.function][3][spec["name"]]
            bq = coldexit_proofs.block_queries(t, spec, code)
            bnames = {short_name(n) for n, _ in bq}
            for k, s in enumerate(t.streams):
                if s["writes"]:
                    self.assertIn(f"writes of stream {k}", bnames, c.function)
                    self.assertIn(f"gaps of stream {k}", bnames, c.function)
            self.assertEqual(failed(coldexit_proofs.order_queries(t)), {}, c.function)
            self.assertEqual(failed(bq), {}, c.function)
        self.assertEqual(strided_proofs.most(coldexit_proofs.Turn(gathered["c_far_stride"][2]["text"])), 1 << 50)
        self.assertEqual(strided_proofs.most(coldexit_proofs.Turn(gathered["c_struct_rw"][2]["text"])), 1 << 56)

        # Also prove in-place bounds-checked sparse struct (read+write on the SAME stream!).
        _, _, ip_found, ip_ev, ip_rows, ip_gath = cold_inplace_plan()
        self.assertEqual([c.function for c in ip_found], ["c_inplace_checked"], ip_rows)
        ip_e = ip_ev[ip_found[0].proof_id]
        self.assertEqual({p["name"].split()[0] for p in ip_e["proofs"]}, {"block", "entrance", "order"})
        self.assertTrue(all(p["proved"] is True and p["why"] == "" for p in ip_e["proofs"]))

    def test_walker_sparse_loops_proved_and_gates_intact(self):
        _, _, found, evidence, rows, gathered = walker_survey_and_plan()
        by_fn = {r["function"]: r for r in rows}
        self.assertEqual({c.function for c in found}, set(WALKER_POSITIVE), {k: v["why"] for k, v in by_fn.items()})
        # Profitability gate strictly enforced on sparse walker loops.
        self.assertEqual(by_fn["w_unprofitable"]["why"], "not cheaper")
        # WD-01 gate strictly enforced on sparse walker contracts (range without noundef).
        c_list, x, turn, *_ = gathered["w_cursor_and_sparse"]
        bad_contract = copy.deepcopy(c_list[0])
        (k_arg,) = [li for li in bad_contract["live_ins"] if li["kind"] == "argument" and li["arg"] == 5]
        k_arg.update(noundef=False, range=["0", "100"])
        facts, why, _ = walker_proofs.check(bad_contract, x["about"], turn["text"])
        self.assertIsNone(facts)
        self.assertRegex(why, r"^undef or poison: .*has range without noundef")

        for c in found:
            e = evidence[c.proof_id]
            t = walker_turn.Turn(gathered[c.function][2]["text"])
            self.assertTrue(walker_proofs.is_sparse(t), c.function)
            kinds = {p["name"].split()[0] for p in e["proofs"]}
            want = {"block", "entrance", "done", "frozen", "order"}
            if t.folds:
                want.add("fold")
            if t.cursors:
                want.add("compact")
            if t.d["asks"]:
                want.add("page")
            self.assertEqual(kinds, want, c.function)
            self.assertTrue(all(p["proved"] is True and p["why"] == "" for p in e["proofs"]), e["proofs"])
            spec = next(b for b in gathered[c.function][2]["blocks"] if isinstance(b, dict) and b["lanes"] == c.params["lanes"])
            code = gathered[c.function][3][spec["name"]]
            bq = walker_proofs.block_queries(t, spec, code)
            bnames = {short_name(n) for n, _ in bq}
            for k, s in enumerate(t.streams):
                if k not in t.cursor_of and s["writes"]:
                    self.assertIn(f"writes of stream {k}", bnames, c.function)
                    self.assertIn(f"gaps of stream {k}", bnames, c.function)
            self.assertEqual(failed(walker_proofs.order_queries(t)), {}, c.function)
            self.assertEqual(failed(bq), {}, c.function)
        self.assertEqual(strided_proofs.most(walker_turn.Turn(gathered["w_far_stride"][2]["text"])), 1 << 50)


# -- 2. Execution tests with PROT_NONE guard pages & untouched sentinel gaps ------------------------------------------------

class GuardedExecution(unittest.TestCase):
    def test_coldexit_guarded_and_sentinel_gaps_untouched(self):
        scalar, fast, log = cold_libraries()
        self.assertEqual({x["action"] for x in log}, {"lowered"})
        self.assertEqual(len(log), len(COLD_POSITIVE))
        rng = random.Random(101)
        # Arena with PROT_NONE guard pages on BOTH sides (before lo and after hi).
        a_d, a_g, a_s = (model_check.Arena(4) for _ in range(3))
        for a in (a_d, a_g, a_s):
            self.addCleanup(a.close)
        blocks_fast = ctypes.c_uint64.in_dll(fast, "blocks")
        size = 4 * 4096

        def run_pair(name, bufs, args_fn):
            results = []
            for lib in (scalar, fast):
                for arena, data in bufs:
                    arena.write(arena.lo, data)
                args = args_fn()
                fn = getattr(lib, name)
                argv = (ctypes.c_uint64 * 6)(*args, *([0] * (6 - len(args))))
                run_w = lib.go
                run_w.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
                run_w.restype = ctypes.c_int
                seen = (ctypes.c_uint64 * 2).in_dll(lib, "seen")
                panicked = run_w(ctypes.cast(fn, ctypes.c_void_p), argv)
                results.append((panicked, tuple(seen), a_d.read(a_d.lo, size)))
            self.assertEqual(results[0], results[1], name)
            return results[1]

        # 1. c_data_sparse_out (dense guard stream + stride-12 sparse output, gaps [0,2), [4,8), [10,12))
        blocks_fast.value = 0
        for n in (0, 1, 4, 7, 8, 9, 16, 17, 33, 65):
            for bad in (None, 0, n // 2, n - 1) if n else (None,):
                init_d = sentinel(size, n + 11)
                g_buf = bytearray(rng.randrange(255) for _ in range(size))
                g_off = size - n
                if bad is not None:
                    g_buf[g_off + bad] = 0xFF
                d_off = size - n * 12
                panicked, _, after = run_pair("c_data_sparse_out", [(a_d, init_d), (a_g, bytes(g_buf))],
                                              lambda: [a_d.lo + d_off, a_g.lo + g_off, 0x37, n])
                done = n if bad is None else bad
                self.assertEqual(bool(panicked), bad is not None)
                written = {d_off + i * 12 + o for i in range(done) for o in (*range(2, 4), *range(8, 10))}
                self.assertTrue(all(after[k] == init_d[k] for k in range(size) if k not in written))
        self.assertGreater(blocks_fast.value, 10)

        # 2. c_struct_rw (dense guard + stride-16 sparse read & write, exact ends against PROT_NONE guard pages!)
        blocks_fast.value = 0
        for n in (0, 1, 4, 8, 9, 16, 17, 33, 65):
            for bad in (None, 0, n // 2, n - 1) if n else (None,):
                init_d, init_s = sentinel(size, n + 1), sentinel(size, n + 2)
                g_buf = bytearray(rng.randrange(255) for _ in range(size))
                g_off = size - n
                if bad is not None:
                    g_buf[g_off + bad] = 0xFF
                for off in (0, size - n * 16):
                    panicked, _, after = run_pair("c_struct_rw", [(a_d, init_d), (a_g, bytes(g_buf)), (a_s, init_s)],
                                                  lambda: [a_d.lo + off, a_g.lo + g_off, a_s.lo + off, n])
                    done = n if bad is None else bad
                    self.assertEqual(bool(panicked), bad is not None)
                    written = {off + i * 16 + o for i in range(done) for o in (*range(4, 8), *range(12, 16))}
                    self.assertTrue(all(after[k] == init_d[k] for k in range(size) if k not in written))
        self.assertGreater(blocks_fast.value, 10)

        # 3. c_neg_stride (stride -16, exact lowest byte at lower PROT_NONE page AND highest byte at upper PROT_NONE page!)
        blocks_fast.value = 0
        for n in (0, 1, 4, 8, 9, 16, 33, 65):
            for bad in (None, 0, n - 1) if n else (None,):
                init_d, init_s = sentinel(size, n + 21), sentinel(size, n + 22)
                g_buf = bytearray(rng.randrange(255) for _ in range(size))
                g_off = size - n
                if bad is not None:
                    g_buf[g_off + bad] = 0xFF
                for off in ((n - 1) * 16 if n else 64, size - 16):
                    panicked, _, after = run_pair("c_neg_stride", [(a_d, init_d), (a_g, bytes(g_buf)), (a_s, init_s)],
                                                  lambda: [a_d.lo + off, a_g.lo + g_off, a_s.lo + off, n])
                    done = n if bad is None else bad
                    self.assertEqual(bool(panicked), bad is not None)
                    written = {off - i * 16 + o for i in range(done) for o in range(4, 8)}
                    self.assertTrue(all(after[k] == init_d[k] for k in range(size) if k not in written))
        self.assertGreater(blocks_fast.value, 10)

        # 4. c_far_stride (stride 128 -> FAR = 1 << 50, gaps [0,8) & [12,128))
        blocks_fast.value = 0
        for n in (0, 1, 4, 8, 9, 16, 33, 65):
            init_d, init_s = sentinel(size, n + 31), sentinel(size, n + 32)
            g_buf = bytearray(rng.randrange(255) for _ in range(size))
            g_off = size - n
            for off in (0, size - n * 128):
                panicked, _, after = run_pair("c_far_stride", [(a_d, init_d), (a_g, bytes(g_buf)), (a_s, init_s)],
                                              lambda: [a_d.lo + off, a_g.lo + g_off, a_s.lo + off, n])
                self.assertEqual(panicked, 0)
                written = {off + i * 128 + o for i in range(n) for o in range(8, 12)}
                self.assertTrue(all(after[k] == init_d[k] for k in range(size) if k not in written))
        self.assertGreater(blocks_fast.value, 10)

    def test_walker_guarded_and_sentinel_gaps_untouched(self):
        scalar, fast, log = walker_libraries()
        self.assertEqual({x["action"] for x in log}, {"lowered"})
        self.assertEqual(len(log), len(WALKER_POSITIVE))
        rng = random.Random(202)
        a_d, a_g, a_s, a_k = (model_check.Arena(4) for _ in range(4))
        for a in (a_d, a_g, a_s, a_k):
            self.addCleanup(a.close)
        ran = (ctypes.c_uint64 * 8).in_dll(fast, "ran")
        size = 4 * 4096

        def run_pair(name, bufs, args_fn):
            got = []
            for lib in (scalar, fast):
                for arena, data in bufs:
                    arena.write(arena.lo, data)
                seen = (ctypes.c_uint64 * 16).in_dll(lib, "seen")
                seen[:] = [0] * 16
                args = args_fn()
                fn = getattr(lib, name)
                fn.argtypes = [ctypes.c_uint64] * len(args)
                fn.restype = ctypes.c_int64
                rc = fn(*args)
                got.append((rc, tuple(seen), tuple(arena.read(arena.lo, len(data)) for arena, data in bufs)))
            self.assertEqual(got[0], got[1], name)
            return got[1]

        # 1. w_struct_fold (stride 16 in-place + fold)
        ran[:] = [0] * 8
        for n in (0, 1, 7, 8, 9, 16, 17, 33, 65):
            for bad in (None, 0, n // 2, n - 1) if n else (None,):
                dn = n if bad is None else bad
                init_d = sentinel(size, n + 1)
                for d_off in (0, size - n * 16):
                    rc, _, (after_d,) = run_pair("w_struct_fold", [(a_d, init_d)], lambda: [a_d.lo + d_off, n, dn])
                    done = n if bad is None else bad
                    self.assertEqual(rc, -1 if bad is not None else (1 if n else 0))
                    written = {d_off + i * 16 + o for i in range(done) for o in (*range(4, 8), *range(12, 16))}
                    self.assertTrue(all(after_d[k] == init_d[k] for k in range(size) if k not in written))
        self.assertGreater(ran[0], 10)

        # 2. w_data_sparse (dense guard + stride-12 read + stride-16 write + fold)
        ran[:] = [0] * 8
        for n in (0, 1, 8, 9, 17, 33, 65):
            for bad in (None, 0, n // 2, n - 1) if n else (None,):
                init_d, init_s = sentinel(size, n + 5), sentinel(size, n + 9)
                g_buf = bytearray(rng.randrange(255) for _ in range(size))
                g_off = size - n
                if bad is not None:
                    g_buf[g_off + bad] = 0xFF
                s_off, d_off = size - n * 12, size - n * 16
                rc, _, (after_d, _, _) = run_pair(
                    "w_data_sparse",
                    [(a_d, init_d), (a_s, init_s), (a_g, bytes(g_buf))],
                    lambda: [a_g.lo + g_off, a_s.lo + s_off, a_d.lo + d_off, n],
                )
                done = n if bad is None else bad
                self.assertEqual(rc, -1 if bad is not None else (1 if n else 0))
                written = {d_off + i * 16 + o for i in range(done) for o in range(4, 8)}
                self.assertTrue(all(after_d[k] == init_d[k] for k in range(size) if k not in written))
        self.assertGreater(ran[0], 5)

        # 3. w_cursor_and_sparse (cursor output + stride-16 sparse non-cursor output!)
        ran[:] = [0] * 8
        for n in (0, 1, 8, 16, 33, 65, 100):
            for bad in (None, 0, n // 2, n - 1) if n else (None,):
                init_d, init_k = sentinel(size, n + 13), sentinel(size, n + 17)
                g_buf = bytearray(rng.randrange(255) for _ in range(size))
                g_off = size - n
                if bad is not None:
                    g_buf[g_off + bad] = 0xFF
                d_off, k_off = size - n * 16, size - (n + 4)
                rc, _, (after_d, _, _) = run_pair(
                    "w_cursor_and_sparse",
                    [(a_d, init_d), (a_k, init_k), (a_g, bytes(g_buf))],
                    lambda: [a_g.lo + g_off, a_d.lo + d_off, a_k.lo + k_off, n, 2, 128],
                )
                done = n if bad is None else bad
                self.assertEqual(rc, -1 if bad is not None else (1 if n else 0))
                written = {d_off + i * 16 + o for i in range(done) for o in range(4, 8)}
                self.assertTrue(all(after_d[k] == init_d[k] for k in range(size) if k not in written))
        self.assertGreater(ran[0], 5)

        # 4. w_neg_stride (stride -16 + fold)
        ran[:] = [0] * 8
        for n in (0, 1, 8, 17, 33, 65):
            init_d = sentinel(size, n + 23)
            for d_off in ((n - 1) * 16 if n else 64, size - 16):
                rc, _, (after_d,) = run_pair("w_neg_stride", [(a_d, init_d)], lambda: [a_d.lo + d_off, n, n])
                self.assertEqual(rc, 1 if n else 0)
                written = {d_off - i * 16 + o for i in range(n) for o in range(4, 8)}
                self.assertTrue(all(after_d[k] == init_d[k] for k in range(size) if k not in written))
        self.assertGreater(ran[0], 5)

        # 5. w_far_stride (stride 128 -> FAR = 1 << 50 + fold)
        ran[:] = [0] * 8
        for n in (0, 1, 8, 17, 33, 65):
            init_d = sentinel(size, n + 29)
            for d_off in (0, size - n * 128):
                rc, _, (after_d,) = run_pair("w_far_stride", [(a_d, init_d)], lambda: [a_d.lo + d_off, n, n])
                self.assertEqual(rc, 1 if n else 0)
                written = {d_off + i * 128 + o for i in range(n) for o in range(8, 12)}
                self.assertTrue(all(after_d[k] == init_d[k] for k in range(size) if k not in written))
        self.assertGreater(ran[0], 5)


# -- 3. CRITICAL Adversarial Mutant Tests (BOTH Bitwuzla AND Z3 MUST return `sat`) ------------------------------------------

class AdversarialMutants(unittest.TestCase):
    def _cold_block(self, fn_name, lanes=4):
        if fn_name == "c_inplace_checked":
            _, _, _, _, _, gathered = cold_inplace_plan()
        else:
            _, _, _, _, _, gathered = cold_survey_and_plan()
        _, _, turn, codes, _, m = gathered[fn_name]
        spec = next(b for b in turn["blocks"] if isinstance(b, dict) and b["lanes"] == lanes)
        t = coldexit_proofs.Turn(turn["text"])
        return t, turn["text"], spec, codes[spec["name"]], m["blocks"]

    def _walker_block(self, fn_name, lanes=4):
        _, _, _, _, _, gathered = walker_survey_and_plan()
        _, _, turn, codes, _, _, m = gathered[fn_name]
        spec = next(b for b in turn["blocks"] if isinstance(b, dict) and b["lanes"] == lanes)
        t = walker_turn.Turn(turn["text"])
        return t, turn["text"], spec, codes[spec["name"]], m["blocks"]

    def _stream_reg_walker(self, turn, spec, stream_idx):
        names = walker_proofs.pointers(turn, spec)
        idx = names.index(f"stream{stream_idx}")
        self.assertLess(idx, len(ARGS_REG))
        return ARGS_REG[idx]

    def _out_stream(self, turn):
        return next(o["stream"] for o in turn.d["outs"] if "cursor" not in o)

    def test_1_gap_overwrite_one_byte_both_solvers_sat(self):
        """Overwriting EVEN ONE BYTE inside an inter-element gap MUST be refused (`sat`) in BOTH Bitwuzla and Z3."""
        # Coldexit in-place (bounds-checked, raw x86 injection) + guarded sparse (act: IR-compiled injection)
        for fn_name, gap in (("c_inplace_checked", 1), ("c_inplace_checked", 11)):
            t, _, spec, code, _ = self._cold_block(fn_name, lanes=4)
            s_idx = self._out_stream(t)
            reg = ARGS_REG[1 + s_idx]
            with self.subTest(family="coldexit", fn=fn_name, gap=gap):
                bad = in_front(code, f"mov byte ptr [{reg} + {gap}], 7")
                said = failed(coldexit_proofs.block_queries(t, spec, bad))
                self.assertEqual(said.get(f"writes of stream {s_idx}"), BOTH, said)
                self.assertEqual(said.get(f"gaps of stream {s_idx}"), BOTH, said)

        # Coldexit negative & far strides (guarded `act:` injection of 1-byte gap store)
        for fn_name, gap in (("c_neg_stride", -1), ("c_neg_stride", -15), ("c_far_stride", 63)):
            t, _, spec, _, blocks_path = self._cold_block(fn_name, lanes=4)
            s_idx = self._out_stream(t)
            arg_idx = 1 + s_idx
            with self.subTest(family="coldexit", fn=fn_name, gap=gap):
                def inject(ir, arg_idx=arg_idx, gap=gap):
                    return re.sub(
                        r"(\nact:[^\n]*\n)",
                        rf"\1  %mut.p = getelementptr i8, ptr %{arg_idx}, i64 {gap}\n  store volatile i8 7, ptr %mut.p, align 1\n",
                        ir,
                        count=1,
                    )
                bad = compile_mutated_block(blocks_path, spec["name"], inject, coldexit_proofs.compiled, f"c_gap_{fn_name}_{gap}")
                said = failed(coldexit_proofs.block_queries(t, spec, bad))
                self.assertEqual(said.get(f"writes of stream {s_idx}"), BOTH, said)
                self.assertEqual(said.get(f"gaps of stream {s_idx}"), BOTH, said)

        # Walker positive, negative, and far strides (raw x86 machine-code injection)
        for fn_name, gap in (("w_struct_fold", 1), ("w_struct_fold", 11), ("w_neg_stride", -1), ("w_far_stride", 63)):
            t, _, spec, code, _ = self._walker_block(fn_name, lanes=4)
            s_idx = self._out_stream(t)
            reg = self._stream_reg_walker(t, spec, s_idx)
            with self.subTest(family="walker", fn=fn_name, gap=gap):
                bad = in_front(code, f"mov byte ptr [{reg} + {gap}], 7")
                said = failed(walker_proofs.block_queries(t, spec, bad))
                self.assertEqual(said.get(f"writes of stream {s_idx}"), BOTH, said)
                self.assertEqual(said.get(f"gaps of stream {s_idx}"), BOTH, said)

    def test_2_silent_race_gap_writeback_both_solvers_sat(self):
        """Reading a gap byte and writing back its exact original value (data-race mutant) MUST be `sat` in BOTH solvers."""
        # Coldexit far stride (read+write-back of unread gap byte +63 in `act:`)
        t, _, spec, _, blocks_path = self._cold_block("c_far_stride", lanes=4)
        s_idx = self._out_stream(t)
        arg_idx = 1 + s_idx
        def race_cold(ir):
            return re.sub(
                r"(\nact:[^\n]*\n)",
                rf"\1  %rp = getelementptr i8, ptr %{arg_idx}, i64 63\n  %rv = load volatile i8, ptr %rp, align 1\n  store volatile i8 %rv, ptr %rp, align 1\n",
                ir,
                count=1,
            )
        bad = compile_mutated_block(blocks_path, spec["name"], race_cold, coldexit_proofs.compiled, "c_race")
        said = failed(coldexit_proofs.block_queries(t, spec, bad))
        self.assertEqual(said.get(f"reads of stream {s_idx}"), BOTH, said)
        self.assertEqual(said.get(f"writes of stream {s_idx}"), BOTH, said)

        # Walker far stride (x86 read+write-back of unread gap byte +63)
        t, _, spec, code, _ = self._walker_block("w_far_stride", lanes=4)
        s_idx = self._out_stream(t)
        reg = self._stream_reg_walker(t, spec, s_idx)
        bad = in_front(code, f"movzx r11d, byte ptr [{reg} + 63]", f"mov byte ptr [{reg} + 63], r11b")
        said = failed(walker_proofs.block_queries(t, spec, bad))
        self.assertEqual(said.get(f"reads of stream {s_idx}"), BOTH, said)
        self.assertEqual(said.get(f"writes of stream {s_idx}"), BOTH, said)

    def test_3_gap_overwrite_inside_guarded_act_path_both_solvers_sat(self):
        """Injecting a 1-byte gap store inside the post-guard `act:` block keeps rollback valid yet yields `sat` in BOTH solvers."""
        t, _, spec, _, blocks_path = self._cold_block("c_data_sparse_out", lanes=8)
        s_idx = self._out_stream(t)
        arg_idx = 1 + s_idx
        def inject_gap_cold(ir):
            return re.sub(
                r"(\nact:[^\n]*\n)",
                rf"\1  store volatile i8 7, ptr %{arg_idx}, align 1\n",
                ir,
                count=1,
            )
        bad_code = compile_mutated_block(blocks_path, spec["name"], inject_gap_cold, coldexit_proofs.compiled, "cold_act_gap")
        said = failed(coldexit_proofs.block_queries(t, spec, bad_code))
        self.assertEqual(said.get(f"writes of stream {s_idx}"), BOTH, said)
        self.assertEqual(said.get(f"gaps of stream {s_idx}"), BOTH, said)
        self.assertNotIn("rollback", said)

        t, _, spec, _, blocks_path = self._walker_block("w_data_sparse", lanes=8)
        s_idx = self._out_stream(t)
        arg_idx = walker_proofs.pointers(t, spec).index(f"stream{s_idx}")
        def inject_gap_walker(ir):
            return re.sub(
                r"(\nact:[^\n]*\n)",
                rf"\1  store volatile i8 7, ptr %{arg_idx}, align 1\n",
                ir,
                count=1,
            )
        bad_code = compile_mutated_block(blocks_path, spec["name"], inject_gap_walker, walker_proofs.compiled, "walk_act_gap")
        said = failed(walker_proofs.block_queries(t, spec, bad_code))
        self.assertEqual(said.get(f"writes of stream {s_idx}"), BOTH, said)
        self.assertEqual(said.get(f"gaps of stream {s_idx}"), BOTH, said)
        self.assertNotIn("rollback stores", said)

    def test_4_shifted_output_field_by_one_byte_both_solvers_sat(self):
        """Shifting an output field's byte offset by +1 byte into a gap MUST return `sat` in BOTH Bitwuzla and Z3."""
        t, _, spec, _, blocks_path = self._cold_block("c_inplace_checked", lanes=4)
        s_idx = self._out_stream(t)
        arg_idx = 1 + s_idx
        def shift_one_cold(ir):
            return re.sub(rf"(getelementptr (?:inbounds )?i8, ptr %{arg_idx}, i64 )4\b", r"\g<1>5", ir, count=1)
        bad_code = compile_mutated_block(blocks_path, spec["name"], shift_one_cold, coldexit_proofs.compiled, "cold_shift1")
        said = failed(coldexit_proofs.block_queries(t, spec, bad_code))
        self.assertEqual(said.get(f"writes of stream {s_idx}"), BOTH, said)
        self.assertEqual(said.get(f"gaps of stream {s_idx}"), BOTH, said)
        self.assertEqual(said.get(f"stream {s_idx} byte 4"), BOTH, said)

        t, _, spec, _, blocks_path = self._walker_block("w_struct_fold", lanes=4)
        s_idx = self._out_stream(t)
        arg_idx = walker_proofs.pointers(t, spec).index(f"stream{s_idx}")
        def shift_one_walker(ir):
            return re.sub(rf"(getelementptr (?:inbounds )?i8, ptr %{arg_idx}, i64 )4\b", r"\g<1>5", ir, count=1)
        bad_code = compile_mutated_block(blocks_path, spec["name"], shift_one_walker, walker_proofs.compiled, "walk_shift1")
        said = failed(walker_proofs.block_queries(t, spec, bad_code))
        self.assertEqual(said.get(f"writes of stream {s_idx}"), BOTH, said)
        self.assertEqual(said.get(f"gaps of stream {s_idx}"), BOTH, said)
        self.assertEqual(said.get(f"seen stream{s_idx} byte 4"), BOTH, said)

    def test_5_out_of_order_writes_swapped_lanes_both_solvers_sat(self):
        """Swapping lane 0 and lane 1 output stores (exact same allowed bytes, wrong order!) MUST return `sat` in BOTH solvers."""
        t, _, spec, _, blocks_path = self._cold_block("c_inplace_checked", lanes=4)
        s_idx = self._out_stream(t)
        arg_idx = 1 + s_idx
        def swap_lanes_cold(ir):
            p = rf"getelementptr (?:inbounds )?i8, ptr %{arg_idx}, i64 "
            out = re.sub(rf"({p})4\b", r"\g<1>__SWAP_4__", ir, count=1)
            out = re.sub(rf"({p})20\b", r"\g<1>4", out, count=1)
            return out.replace("__SWAP_4__", "20")
        bad_code = compile_mutated_block(blocks_path, spec["name"], swap_lanes_cold, coldexit_proofs.compiled, "cold_swap")
        said = failed(coldexit_proofs.block_queries(t, spec, bad_code))
        self.assertNotIn(f"writes of stream {s_idx}", said)
        self.assertNotIn(f"gaps of stream {s_idx}", said)
        self.assertEqual(said.get(f"stream {s_idx} byte 4"), BOTH, said)
        self.assertEqual(said.get(f"stream {s_idx} byte 20"), BOTH, said)

        t, _, spec, _, blocks_path = self._walker_block("w_struct_fold", lanes=4)
        s_idx = self._out_stream(t)
        arg_idx = walker_proofs.pointers(t, spec).index(f"stream{s_idx}")
        def swap_lanes_walker(ir):
            p = rf"getelementptr (?:inbounds )?i8, ptr %{arg_idx}, i64 "
            out = re.sub(rf"({p})4\b", r"\g<1>__SWAP_4__", ir, count=1)
            out = re.sub(rf"({p})20\b", r"\g<1>4", out, count=1)
            return out.replace("__SWAP_4__", "20")
        bad_code = compile_mutated_block(blocks_path, spec["name"], swap_lanes_walker, walker_proofs.compiled, "walk_swap")
        said = failed(walker_proofs.block_queries(t, spec, bad_code))
        self.assertNotIn(f"writes of stream {s_idx}", said)
        self.assertNotIn(f"gaps of stream {s_idx}", said)
        self.assertEqual(said.get(f"seen stream{s_idx} byte 4"), BOTH, said)
        self.assertEqual(said.get(f"seen stream{s_idx} byte 20"), BOTH, said)

    def test_6_sparse_order_hazards_both_solvers_sat_and_static_reject(self):
        """Cross-turn overlapping writes and RAW/WAR hazards MUST return `sat` in BOTH solvers; duplicate within-turn write rejected statically."""
        _, c_text, _, _, _ = self._cold_block("c_inplace_checked", lanes=4)
        _, w_text, _, _, _ = self._walker_block("w_struct_fold", lanes=4)

        for family, make_turn, order_fn, prefix, text in (
            ("coldexit", coldexit_proofs.Turn, coldexit_proofs.order_queries, "", c_text),
            ("walker", walker_turn.Turn, walker_proofs.order_queries, "seen ", w_text),
        ):
            with self.subTest(family=family, hazard="overlap"):
                said = failed(order_fn(make_turn(restepped(text, 16, 2))))
                self.assertEqual(said.get(f"{prefix}own bytes 0"), BOTH, said)
            with self.subTest(family=family, hazard="raw_war"):
                said = failed(order_fn(make_turn(restepped(text, 16, 4))))
                self.assertEqual(said.get(f"{prefix}loads of later turns 0"), BOTH, said)
                self.assertEqual(said.get(f"{prefix}loads of earlier turns 0"), BOTH, said)
            with self.subTest(family=family, hazard="duplicate_write"):
                dup = json.loads(text)
                dup["outs"][0]["elements"].append(dup["outs"][0]["elements"][0])
                dup_text = json.dumps(dup)
                with self.assertRaisesRegex(solver.Reject, "a turn stores a byte twice"):
                    list(order_fn(make_turn(dup_text)))
                static_fn = coldexit_planner.static if family == "coldexit" else walker_planner.static
                no = static_fn(("order", (dup_text,)))
                self.assertIsNotNone(no)
                self.assertFalse(no["proved"])
                self.assertIn("a turn stores a byte twice", no["why"])

    def test_7_refuted_sparse_mutant_classifies_as_refuted_not_timeout(self):
        """A real refuted sparse mutant from `coldexit_proofs.block` / `walker_proofs.block` classifies as `refuted` (cold & warm)."""
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            with mock.patch.object(machine, "OUT", out_dir), _context.environment(EVIS_NO_PROOF_CACHE="1"):
                t, text, spec, code, _ = self._cold_block("c_inplace_checked", lanes=4)
                s_idx = self._out_stream(t)
                reg = ARGS_REG[1 + s_idx]
                bad = in_front(code, f"mov byte ptr [{reg} + 1], 7")
                r_cold = coldexit_proofs.block(text, spec, bad)
                r_warm = coldexit_proofs.block(text, spec, bad)
                self.assertEqual(r_cold, r_warm)
                self.assertFalse(r_cold["proved"])
                self.assertEqual((r_cold.get("bitwuzla_status"), r_cold.get("z3_status")), BOTH)
                self.assertEqual(vec.refusal_stage(dict(why=f"not proved: {r_cold['name']} {r_cold['why']}", proofs=[r_cold])), "refuted")
                self.assertEqual(
                    vec.refusal_stage(dict(why="not proved: block proof exceeded 45s", proofs=[dict(proved=False, timeout=True), r_warm])),
                    "refuted",
                )

                wt, wtext, wspec, wcode, _ = self._walker_block("w_struct_fold", lanes=4)
                ws_idx = self._out_stream(wt)
                wreg = self._stream_reg_walker(wt, wspec, ws_idx)
                wbad = in_front(wcode, f"mov byte ptr [{wreg} + 1], 7")
                wr_cold = walker_proofs.block(wtext, wspec, wbad)
                wr_warm = walker_proofs.block(wtext, wspec, wbad)
                self.assertEqual(wr_cold, wr_warm)
                self.assertFalse(wr_cold["proved"])
                self.assertEqual((wr_cold.get("bitwuzla_status"), wr_cold.get("z3_status")), BOTH)
                self.assertEqual(vec.refusal_stage(dict(why=f"not proved: {wr_cold['name']} {wr_cold['why']}", proofs=[wr_cold])), "refuted")


if __name__ == "__main__":
    unittest.main(verbosity=2)

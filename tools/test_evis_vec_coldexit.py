#!/usr/bin/env python3
"""Tests of loops with a cold exit in Engine A: `evis_vec_coldexit.cpp`, `coldexit_proofs.py`, `coldexit_planner.py`.

    /home/micah/work/pare-ood/pare_slot.py --slots 1 -- python3 -B tools/test_evis_vec_coldexit.py [Class ...]
"""
import copy
import ctypes
import fcntl
import functools
import itertools
import json
import mmap
import os
import random
import re
import subprocess
import sys
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))

BASE = ROOT / "target/wg-t2-test"
PLUGIN = ROOT / "llvm-plugin"
os.environ["EVIS_PLUGIN"] = str(BASE / "libevis.so")  # `kernels.survey` asks it which sources a survey is from

from evis_opt import arbiter, plan_schema, vec  # noqa: E402
from pare_opt_x86_ext import coldexit_planner, coldexit_proofs, kernels, machine, meaning, planner  # noqa: E402
from pare_x86_core import solver  # noqa: E402

SYSROOT = subprocess.run(["rustc", "--print", "sysroot"], capture_output=True, text=True).stdout.strip()
once = functools.lru_cache(None)

# What WG-G.1 has to write into evis_plugin.cpp: (what is there, what comes instead of it). Here it goes into a copy.
WIRING = [
    ("namespace evis {\n", """namespace evis::vec::detail { // evis_vec_coldexit.cpp
struct PreparedColdExit;
bool isColdBailoutBlock(llvm::BasicBlock *B, llvm::Loop &L);
void surveyColdExit(llvm::Module &M, llvm::FunctionAnalysisManager &FAM, const FunctionFingerprint &FP, llvm::StringRef Hook, llvm::StringRef OutDir);
std::shared_ptr<PreparedColdExit> prepareColdExit(LoopSite &S, const LoweringEntry &E);
bool lowerColdExit(LoopSite &S, const LoweringEntry &E, const PreparedColdExit *Known);
} // namespace evis::vec::detail

namespace evis {
"""),
    ("      vec::surveySymbolic(M, FAM, P.of(schemeOf(Engine_Vec)), HookOptimizerEarly, C.surveyPath(Engine_Vec));\n",
     """      vec::surveySymbolic(M, FAM, P.of(schemeOf(Engine_Vec)), HookOptimizerEarly, C.surveyPath(Engine_Vec)),
      vec::detail::surveyColdExit(M, FAM, P.of(schemeOf(Engine_Vec)), HookOptimizerEarly, C.surveyPath(Engine_Vec)), listCold(M, FAM, C.surveyPath(Engine_Vec));
"""),
    ("  std::shared_ptr<vec::PreparedSymbolic> Known;\n", "  std::shared_ptr<vec::PreparedSymbolic> Known;\n  std::shared_ptr<vec::detail::PreparedColdExit> Cold; // instead of `Known`, for an entry with \"cold\"\n"),
    ("        X.Known = vec::prepareSymbolic(S, *X.E);\n", """        if (X.E->has("cold"))
          X.Cold = vec::detail::prepareColdExit(S, *X.E);
        else
          X.Known = vec::prepareSymbolic(S, *X.E);
"""),
    ("      if (!X.Known)\n", "      if (!X.Known && !X.Cold)\n"),
    ("      Done = isSymbolic(*X.E)              ?", "      Done = X.E->has(\"cold\")              ? vec::detail::lowerColdExit(S, *X.E, X.Cold.get())\n             : isSymbolic(*X.E)            ?"),
]
# Only for the tests: which blocks are cold, as lines "function header block". WG-G.1 leaves this out, and `, listCold(..)` above.
LIST_COLD = r"""
static void listCold(Module &M, FunctionAnalysisManager &FAM, const std::string &Dir) {
  std::error_code EC;
  raw_fd_ostream OS(Dir + "/cold", EC);
  for (Function &F : M)
    if (!F.isDeclaration())
      for (Loop *L : FAM.getResult<LoopAnalysis>(F).getLoopsInPreorder())
        for (BasicBlock &B : F)
          if (vec::detail::isColdBailoutBlock(&B, *L))
            OS << F.getName() << " " << L->getHeader()->getName() << " " << B.getName() << "\n";
}

"""


def run(cmd, env=None, ok=True, **kw):
    clean = {k: v for k, v in os.environ.items() if not k.startswith(("PARE_", "EVIS_")) and k != "RUSTFLAGS"}
    r = subprocess.run([str(x) for x in cmd], env={**clean, **{k: str(v) for k, v in (env or {}).items()}}, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=600, **kw)
    if ok and r.returncode:
        raise AssertionError(f"{' '.join(map(str, cmd))[:400]}\n{r.stderr[-3000:]}")
    return r


def llvm(name, *args, env=None, ok=True):
    return run([kernels.LLVM / name, *args], {"LD_LIBRARY_PATH": f"{SYSROOT}/lib", **(env or {})}, ok)


@once
def evis(sanitize=False):
    """libevis.so with every file of this checkout, and `WIRING` in its copy of evis_plugin.cpp. Classes of this file may run side by side, so one of them builds."""
    BASE.mkdir(parents=True, exist_ok=True)
    with open(BASE / "lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return build(sanitize)


def build(sanitize):
    here = BASE / "tree/llvm-plugin"
    files = {str(f.relative_to(PLUGIN)): f.read_bytes() for d in ("evis", "src", "include") for f in (PLUGIN / d).iterdir() if f.is_file()}
    files |= {f: (PLUGIN / f).read_bytes() for f in ("build_evis.sh", "fetch_headers.sh")}
    text = files["evis/evis_plugin.cpp"].decode()
    for old, new in WIRING:
        if text.count(old) != 1:
            raise AssertionError(f"evis_plugin.cpp has changed: {text.count(old)} times {old!r}")
        text = text.replace(old, new)
    at = "struct EvisSurveyPass : PassInfoMixin<EvisSurveyPass> {\n"
    files["evis/evis_plugin.cpp"] = text.replace(at, LIST_COLD + at).encode()
    for f, b in files.items():
        if not (here / f).exists() or (here / f).read_bytes() != b:
            (here / f).parent.mkdir(parents=True, exist_ok=True)
            (here / f).write_bytes(b)
            (here / f).chmod(0o755 if f.endswith(".sh") else 0o644)
    for d in ("evis", "src"):
        for f in (here / d).iterdir():
            if f"{d}/{f.name}" not in files:
                f.unlink()
    r = run(["bash", here / "build_evis.sh", BASE], {"EVIS_BUILD_JOBS": os.environ.get("EVIS_WORKERS", "1"), "RUSTUP_TOOLCHAIN": os.environ.get("RUSTUP_TOOLCHAIN", ""), **({"SANITIZE": 1} if sanitize else {})}, ok=False)
    if r.returncode:
        raise AssertionError(r.stderr[-4000:])
    if "warning" in r.stderr:
        raise AssertionError(r.stderr[-4000:])
    return Path(r.stdout.split()[-1])


# -- loops --------------------------------------------------------------------------------------------------------------------

HEAD = 'target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"\ntarget triple = "x86_64-unknown-linux-gnu"\n'
# The names say nothing about what they do: nobody may look at them. `quux` never returns, `frob` makes room.
TAIL = """
declare void @quux(i64 noundef, i64 noundef) #1
declare void @frob(ptr noundef align 8 dereferenceable(24)) #2
declare i32 @__gcc_personality_v0(...)
declare {i8, i1} @llvm.uadd.with.overflow.i8(i8, i8)
declare {i32, i1} @llvm.uadd.with.overflow.i32(i32, i32)
declare {i32, i1} @llvm.sadd.with.overflow.i32(i32, i32)
declare {i16, i1} @llvm.umul.with.overflow.i16(i16, i16)
declare {i32, i1} @llvm.ssub.with.overflow.i32(i32, i32)
declare i64 @llvm.umin.i64(i64, i64)
attributes #0 = { uwtable "target-cpu"="x86-64-v3" }
attributes #1 = { cold noinline noreturn }
attributes #2 = { noinline }
!0 = !{}
"""


def module(*functions):
    return HEAD + "\n".join(functions) + TAIL


# (a) `for i in 0..n { dst[i] = src[i] ^ 0x5a }` with two bounds checks, as rustc leaves them, and a landing pad for their panics.
CHECKED = """define void @checked(ptr noalias noundef %d, i64 noundef %dn, ptr noalias noundef %s, i64 noundef %sn, i64 noundef %n) #0 personality ptr @__gcc_personality_v0 {
start:
  %none = icmp eq i64 %n, 0
  br i1 %none, label %out, label %loop
loop:
  %i = phi i64 [ 0, %start ], [ %next, %body ]
  %next = add nuw i64 %i, 1
  %c1 = icmp eq i64 %i, %sn
  br i1 %c1, label %p1, label %second
second:
  %c2 = icmp eq i64 %i, %dn
  br i1 %c2, label %p2, label %body
p1:
  invoke void @quux(i64 noundef %sn, i64 noundef 1) to label %never unwind label %pad
p2:
  invoke void @quux(i64 noundef %dn, i64 noundef 2) to label %never unwind label %pad
never:
  unreachable
pad:
  %l = landingpad { ptr, i32 } cleanup
  resume { ptr, i32 } %l
body:
  %a = getelementptr inbounds nuw i8, ptr %s, i64 %i
  %x = load i8, ptr %a, align 1, !noundef !0
  %b = getelementptr inbounds nuw i8, ptr %d, i64 %i
  %y = xor i8 %x, 90
  store i8 %y, ptr %b, align 1
  %done = icmp eq i64 %next, %n
  br i1 %done, label %out, label %loop
out:
  ret void
}
"""


def filled(name, arguments, body, back="body", start="", result=""):
    """for i in 0..n { body }, n = 0 is no turn"""
    return f"""define void @{name}({arguments}, i64 noundef %n) #0 {{
start:
  %none = icmp eq i64 %n, 0
  br i1 %none, label %out, label %ahead
ahead:
{start}  br label %loop
loop:
  %i = phi i64 [ 0, %ahead ], [ %next, %{back} ]
{body}
  %next = add nuw i64 %i, 1
  %done = icmp eq i64 %next, %n
  br i1 %done, label %out, label %loop
out:
  ret void
}}
"""


def load(name, w, base, at="%i"):
    return f"  %{name}.at = getelementptr inbounds i{w}, ptr {base}, i64 {at}\n  %{name} = load i{w}, ptr %{name}.at, align {w // 8}, !noundef !0\n"


def store(value, w, base, at="%i"):
    return f"  %to{value[1:]} = getelementptr inbounds i{w}, ptr {base}, i64 {at}\n  store i{w} {value}, ptr %to{value[1:]}, align {w // 8}\n"


def leave(cond, block, code, value="%i", on="body"):
    """if cond { panic(value, code) }"""
    return f"  br i1 {cond}, label %{block}, label %{on}\n{block}:\n  call void @quux(i64 noundef {value}, i64 noundef {code})\n  unreachable\n{on}:\n"


TWO = "ptr noalias noundef %d, ptr noalias noundef %s"
# (b) dst[i] = src[i].checked_add(k).unwrap(), and two arrays of 32 bits. One is written with an intrinsic, the other as LLVM leaves it.
ADD8 = filled("add8", TWO + ", i8 noundef %k", load("x", 8, "%s") + "  %y = add i8 %x, %k\n  %c = icmp ult i8 %y, %x\n" + leave("%c", "bad", 3) + store("%y", 8, "%d"))
ADD32 = filled("add32", TWO + ", ptr noalias noundef %t", load("x", 32, "%s") + load("z", 32, "%t")
               + "  %p = call {i32, i1} @llvm.uadd.with.overflow.i32(i32 %x, i32 %z)\n  %y = extractvalue {i32, i1} %p, 0\n  %c = extractvalue {i32, i1} %p, 1\n" + leave("%c", "bad", 4) + store("%y", 32, "%d"))
# (c) out[i] = table[idx[i]] with its check: entries of 8 and of 32 bits.
TABLE = "ptr noalias noundef %d, ptr noalias noundef %s, ptr noalias noundef %t, i64 noundef %tn"


def looked_up(name, w, arguments=TABLE, index=32):
    wide = f"  %j = zext i{index} %x to i64\n" if index < 64 else "  %j = add i64 %x, 0\n"
    return filled(name, arguments, load("x", index, "%s") + wide + "  %c = icmp ult i64 %j, %tn\n  %nc = xor i1 %c, true\n" + leave("%nc", "bad", 5, "%j") + load("y", w, "%t", "%j") + store("%y", w, "%d"))


TABLE8, TABLE32 = looked_up("table8", 8), looked_up("table32", 32)
# (d) for x in src { v.push(x ^ k) }, with the length kept in a phi and in memory, as rustc leaves it. {capacity, pointer, length}
PUSH = """define void @push(ptr noalias noundef align 8 dereferenceable(24) %v, ptr noalias noundef %s, i8 noundef %k, i64 noundef %n) #0 personality ptr @__gcc_personality_v0 {
start:
  %end = getelementptr inbounds nuw i8, ptr %s, i64 %n
  %none = icmp eq i64 %n, 0
  br i1 %none, label %out, label %ahead
ahead:
  %len.at = getelementptr inbounds nuw i8, ptr %v, i64 16
  %ptr.at = getelementptr inbounds nuw i8, ptr %v, i64 8
  %len0 = load i64, ptr %len.at, align 8, !noundef !0
  br label %loop
loop:
  %len = phi i64 [ %len0, %ahead ], [ %more, %body ]
  %at = phi ptr [ %s, %ahead ], [ %on, %body ]
  %on = getelementptr inbounds nuw i8, ptr %at, i64 1
  %x = load i8, ptr %at, align 1, !noundef !0
  %y = xor i8 %x, %k
  %cap = load i64, ptr %v, align 8, !noundef !0
  %full = icmp eq i64 %len, %cap
  br i1 %full, label %grow, label %body
grow:
  invoke void @frob(ptr noundef nonnull align 8 dereferenceable(24) %v) to label %body unwind label %pad
pad:
  %l = landingpad { ptr, i32 } cleanup
  resume { ptr, i32 } %l
body:
  %p = load ptr, ptr %ptr.at, align 8, !noundef !0
  %to = getelementptr inbounds nuw i8, ptr %p, i64 %len
  store i8 %y, ptr %to, align 1
  %more = add i64 %len, 1
  store i64 %more, ptr %len.at, align 8
  %done = icmp eq ptr %on, %end
  br i1 %done, label %out, label %loop
out:
  ret void
}
"""


# -- more shapes ------------------------------------------------------------------------------------------------------------------

def checked_by(name, op, w, code, other="%z", more=""):
    """dst[i] = src[i] op other, with LLVM's operation that tells about an overflow"""
    second = load("z", w, "%t") if other == "%z" else ""
    t = f"{{i{w}, i1}}"
    return filled(name, TWO + (", ptr noalias noundef %t" if other == "%z" else f", i{w} noundef %k") + more, load("x", w, "%s") + second
                  + f"  %p = call {t} @llvm.{op}.with.overflow.i{w}(i{w} %x, i{w} {other})\n  %y = extractvalue {t} %p, 0\n  %c = extractvalue {t} %p, 1\n" + leave("%c", "bad", code) + store("%y", w, "%d"))


MUL16, SADD32, SSUB32 = checked_by("mul16", "umul", 16, 6, "%k"), checked_by("sadd32", "sadd", 32, 7), checked_by("ssub32", "ssub", 32, 8)
# Two guards on data, each with its own panic. Both arrays are read before the first one. (If the second array were only read behind the first guard, then nobody
# could say that the first turn may read it: that is refused, see `Surveys`.)
G1, G2 = load("x", 8, "%s"), load("z", 8, "%t")
FIRST, SECOND = "  %c1 = icmp ugt i8 %x, 200\n" + leave("%c1", "bad1", 9, on="mid"), "  %c2 = icmp eq i8 %z, 77\n" + leave("%c2", "bad2", 10)
THREE = TWO + ", ptr noalias noundef %t"
GUARDS = filled("guards", THREE, G1 + G2 + FIRST + SECOND + "  %y = sub i8 %x, %z\n" + store("%y", 8, "%d"))
INDEX64 = looked_up("index64", 8, index=64)
WORKED = looked_up("worked", 32).replace("  %y = load i32", "  %v = load i32").replace("!noundef !0\n  %toy", "!noundef !0\n  %a = mul i32 %v, %x\n  %b = xor i32 %a, %x\n  %e = add i32 %b, 77\n  %f = lshr i32 %e, 3\n  %y = xor i32 %f, %v\n  %toy")
MAYALIAS = looked_up("mayalias", 32, "ptr noundef %d, ptr noundef %s, ptr noundef %t, i64 noundef %tn")  # nobody promises that these are apart
# d[i] = d[i] * 3 for i in from..n, where `from` may lie behind the end already
SLICE = """define void @slice(ptr noalias noundef %d, i64 noundef %dn, i64 noundef %from, i64 noundef %n) #0 {
start:
  %some = icmp ult i64 %from, %n
  br i1 %some, label %loop, label %out
loop:
  %i = phi i64 [ %from, %start ], [ %next, %body ]
  %in = icmp ult i64 %i, %dn
  br i1 %in, label %body, label %bad
bad:
  call void @quux(i64 noundef %i, i64 noundef 11)
  unreachable
body:
  %a = getelementptr inbounds i32, ptr %d, i64 %i
  %x = load i32, ptr %a, align 4, !noundef !0
  %y = mul i32 %x, 3
  store i32 %y, ptr %a, align 4
  %next = add nuw i64 %i, 1
  %done = icmp eq i64 %next, %n
  br i1 %done, label %out, label %loop
out:
  ret void
}
"""
# The loop of add8 inside of another one: it is entered again and again, and what is added changes.
ROWS = """define void @rows(ptr noalias noundef %d, ptr noalias noundef %s, i64 noundef %m, i64 noundef %n) #0 {
start:
  %none = icmp eq i64 %n, 0
  br i1 %none, label %out, label %row
row:
  %r = phi i64 [ 0, %start ], [ %rnext, %done ]
  %k = trunc i64 %r to i8
  %off = mul i64 %r, %n
  %to = getelementptr inbounds i8, ptr %d, i64 %off
  br label %loop
loop:
  %i = phi i64 [ 0, %row ], [ %next, %body ]
  %at = getelementptr inbounds i8, ptr %s, i64 %i
  %x = load i8, ptr %at, align 1, !noundef !0
  %y = add i8 %x, %k
  %c = icmp ult i8 %y, %x
  br i1 %c, label %bad, label %body
bad:
  call void @quux(i64 noundef %i, i64 noundef %r)
  unreachable
body:
  %b = getelementptr inbounds i8, ptr %to, i64 %i
  store i8 %y, ptr %b, align 1
  %next = add nuw i64 %i, 1
  %last = icmp eq i64 %next, %n
  br i1 %last, label %done, label %loop
done:
  %rnext = add nuw i64 %r, 1
  %end = icmp eq i64 %rnext, %m
  br i1 %end, label %out, label %row
out:
  ret void
}
"""
# A call that comes back, for some data only: `if x == 0 { note(i) }`. The loop goes on behind it.
RARE = filled("rare", TWO + ", i8 noundef %k", load("x", 8, "%s") + "  %zero = icmp eq i8 %x, 0\n  br i1 %zero, label %tell, label %body\ntell:\n  call void @blip(i64 noundef %i)\n  br label %body\nbody:\n"
              + "  %y = xor i8 %x, %k\n" + store("%y", 8, "%d"))
PUSH32 = (PUSH.replace("@push(", "@push32(").replace("i8 noundef %k", "i32 noundef %k").replace("getelementptr inbounds nuw i8, ptr %s, i64 %n", "getelementptr inbounds nuw i32, ptr %s, i64 %n")
          .replace("getelementptr inbounds nuw i8, ptr %at, i64 1", "getelementptr inbounds nuw i32, ptr %at, i64 1").replace("%x = load i8, ptr %at, align 1", "%x = load i32, ptr %at, align 4")
          .replace("%y = xor i8 %x", "%y = xor i32 %x").replace("getelementptr inbounds nuw i8, ptr %p, i64 %len", "getelementptr inbounds nuw i32, ptr %p, i64 %len").replace("store i8 %y, ptr %to, align 1", "store i32 %y, ptr %to, align 4"))
PUSHGE = PUSH.replace("@push(", "@pushge(").replace("icmp eq i64 %len, %cap", "icmp uge i64 %len, %cap")
TAIL = TAIL.replace("declare void @frob(", "declare void @blip(i64 noundef) #2\ndeclare void @frob(")
# d[i] = (t[i] != 0 && s[i] == 7). Nobody promises that s[i] is initialized, and nobody has to: if t[i] is 0 the program does not care.
MASKED = filled("masked", THREE + ", i64 noundef %sn", "  %c = icmp uge i64 %i, %sn\n" + leave("%c", "bad", 12) + load("x", 8, "%s").replace(", !noundef !0", "") + load("z", 8, "%t")
                + "  %nz = icmp ne i8 %z, 0\n  %seven = icmp eq i8 %x, 7\n  %both = select i1 %nz, i1 %seven, i1 false\n  %y = zext i1 %both to i8\n" + store("%y", 8, "%d"))
# Guards that are a choice themselves: if z != 0 && x == 99 { panic }, if !(x < 200 && z < 200) { panic }
CHOSEN = filled("chosen", THREE, G1 + G2 + "  %nz = icmp ne i8 %z, 0\n  %nn = icmp eq i8 %x, 99\n  %c1 = select i1 %nz, i1 %nn, i1 false\n" + leave("%c1", "bad1", 13, on="mid")
                + "  %l1 = icmp ult i8 %x, 200\n  %l2 = icmp ult i8 %z, 200\n  %ok = select i1 %l1, i1 %l2, i1 false\n  %c2 = xor i1 %ok, true\n" + leave("%c2", "bad2", 14) + "  %y = add i8 %x, %z\n" + store("%y", 8, "%d"))
# A count that is kept in memory only, without a phi
TALLY = filled("tally", TWO + ", ptr noalias noundef align 8 dereferenceable(8) %c, i8 noundef %k", load("x", 8, "%s") + "  %y = add i8 %x, %k\n  %over = icmp ult i8 %y, %x\n" + leave("%over", "bad", 15) + store("%y", 8, "%d")
               + "  %old = load i64, ptr %c, align 8, !noundef !0\n  %new = add i64 %old, 1\n  store i64 %new, ptr %c, align 8\n")

MAIN = {"checked": CHECKED, "add8": ADD8, "add32": ADD32, "table8": TABLE8, "table32": TABLE32, "push": PUSH}
MORE = {"mul16": MUL16, "sadd32": SADD32, "ssub32": SSUB32, "guards": GUARDS, "index64": INDEX64, "worked": WORKED, "mayalias": MAYALIAS, "slice": SLICE, "rows": ROWS, "rare": RARE, "push32": PUSH32, "pushge": PUSHGE, "masked": MASKED, "chosen": CHOSEN, "tally": TALLY}
ALL = {**MAIN, **MORE}
WIDTHS = (4, 8, 16, 32)


def one_of(k, body):
    """Loop number k of `SEVERAL`"""
    return f"ahead{k}:\n  br label %loop{k}\nloop{k}:\n  %i{k} = phi i64 [ 0, %ahead{k} ], [ %next{k}, %body{k} ]\n{body}  %next{k} = add nuw i64 %i{k}, 1\n  %done{k} = icmp eq i64 %next{k}, %n\n  br i1 %done{k}, label %ahead{k + 1}, label %loop{k}\n"


def adds(k, to, source, code):
    return one_of(k, load(f"x{k}", 8, source, f"%i{k}") + f"  %y{k} = add i8 %x{k}, %k\n  %c{k} = icmp ult i8 %y{k}, %x{k}\n" + leave(f"%c{k}", f"bad{k}", code, f"%i{k}", f"body{k}") + store(f"%y{k}", 8, to, f"%i{k}"))


# Three loops in one function: d = s + k, e = t ^ s where t must not be 77, d = t + k. The first one and the last one are the same turn.
SEVERAL = ("define void @several(ptr noalias noundef %d, ptr noalias noundef %e, ptr noalias noundef %s, ptr noalias noundef %t, i8 noundef %k, i64 noundef %n) #0 {\nstart:\n  %none = icmp eq i64 %n, 0\n  br i1 %none, label %ahead4, label %ahead1\n"
           + adds(1, "%d", "%s", 21) + one_of(2, load("x2", 8, "%s", "%i2") + load("z2", 8, "%t", "%i2") + "  %c2 = icmp eq i8 %z2, 77\n" + leave("%c2", "bad2", 22, "%i2", "body2") + "  %y2 = xor i8 %x2, %z2\n" + store("%y2", 8, "%e", "%i2"))
           + adds(3, "%d", "%t", 23) + "ahead4:\n  ret void\n}\n")


# -- what `opt` does --------------------------------------------------------------------------------------------------------------

WORK = BASE / f"work-{os.getpid()}"
FLAGS = "calls,undef,float,blocks"


def fresh(name, count=itertools.count()):
    d = WORK / f"{next(count)}-{name}"
    d.mkdir(parents=True)
    return d


def look(name, text, plugin=None, env=None):
    """(folder of the contracts, folder of the survey) of a module"""
    d = fresh(name)
    (d / "in.ll").write_text(text)
    for passes, more in (("evis-contract", {"EVIS_CONTRACT_OUT": d / "contracts", "EVIS_CONTRACT_MODE": "full", "EVIS_CONTRACT_FLAGS": FLAGS}), ("evis-survey", {"EVIS_SURVEY": d / "survey", "EVIS_SURVEY_ENGINES": "vec"})):
        next(iter(more.values())).mkdir()
        llvm("opt", f"-load-pass-plugin={plugin or evis()}", f"-passes={passes}", "-disable-output", d / "in.ll", env={**more, **(env or {})})
    return d / "contracts", d / "survey/vec"


def planned(name, text, force="any", workers=None, only=None):
    """(candidates, rows, folder) of a module: contracts, survey, all proofs"""
    contracts, survey = look(name, text)
    found, _, rows = coldexit_planner.make(contracts, survey, workers, only, force)
    return found, rows, contracts.parent


def write_plan(path, candidates, change=None):
    entries = json.loads(json.dumps(coldexit_planner.entries(candidates)))  # copies: `change` may spoil them
    for e in entries:
        if change:
            change(e)
    plan_schema.write_plan(path, plan_schema.build_plan({"stage2_lowering": entries}, kernels.evis_digest(), "0" * 64))
    return path


def lowered(folder, candidates, change=None, plugin=None, env=None):
    """(the module after Engine A has done what the plan says, what it said about each entry)"""
    n = len(list(folder.glob("plan*.json")))
    log, out = folder / f"log{n}", folder / f"out{n}.ll"
    plan = write_plan(folder / f"plan{n}.json", candidates, change)
    llvm("opt", f"-load-pass-plugin={plugin or evis()}", "-passes=evis-lower,verify", "-S", folder / "in.ll", "-o", out, env={"EVIS_PLAN": plan, "EVIS_LOG": log, **(env or {})})
    return out.read_text(), [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []


def least(e):
    e["params"]["min"] = e["params"]["lanes"]  # as soon as one block is possible, whether it pays or not


def counted(text):
    """The same module, but every fast loop adds one to @blocks for each block that it begins"""
    out, inside, n = [], False, 0
    for line in text.splitlines():
        if inside and " = phi " not in line:
            out += [f"  %blocks{n} = load i64, ptr @blocks", f"  %more.blocks{n} = add i64 %blocks{n}, 1", f"  store i64 %more.blocks{n}, ptr @blocks"]
            inside, n = False, n + 1
        out.append(line)
        inside |= line.startswith("evis.fast")
    return "\n".join(out) + "\n@blocks = global i64 0\n"


# What the loops call, and a way to come back from a panic. Memory for a vector ends where nobody may read.
HELPER = r"""
#include <setjmp.h>
#include <stdint.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>
typedef uint64_t u64;
struct vec { u64 cap; uint8_t *ptr; u64 len; };
static jmp_buf back;
u64 seen[2], calls, notes[4096], unit = 1;
__attribute__((noreturn, noinline)) void quux(u64 a, u64 b) { seen[0] = a, seen[1] = b; longjmp(back, 1); }
__attribute__((noinline)) void blip(u64 a) { notes[calls++ & 4095] = a; }
uint8_t *room(u64 bytes) {
  u64 page = 4096, all = (bytes + page - 1) / page * page;
  uint8_t *p = mmap(0, all + page, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  mprotect(p + all, page, PROT_NONE);
  return p + all - bytes;
}
__attribute__((noinline)) void frob(struct vec *v) {
  notes[calls++ & 4095] = v->cap << 32 | v->len;
  u64 cap = v->cap ? 2 * v->cap : 8;
  uint8_t *p = room(cap * unit);
  memcpy(p, v->ptr, v->len * unit);
  v->ptr = p, v->cap = cap;
}
int go(void (*f)(u64, u64, u64, u64, u64, u64), u64 *a) {
  seen[0] = seen[1] = calls = 0;
  memset(notes, 0, sizeof notes);
  if (setjmp(back))
    return 1;
  f(a[0], a[1], a[2], a[3], a[4], a[5]);
  return 0;
}
"""


def library(folder, name, text, passes):
    """The functions of a module as code that this processor runs, with their helpers"""
    (folder / f"{name}.ll").write_text(text)
    (folder / "helper.c").write_text(HELPER)
    llvm("opt", f"-passes={passes}", folder / f"{name}.ll", "-o", folder / f"{name}.bc")
    llvm("llc", "-O3", "-relocation-model=pic", "-filetype=obj", folder / f"{name}.bc", "-o", folder / f"{name}.o")
    run(["cc", "-O1", "-fPIC", "-fexceptions", "-shared", folder / "helper.c", folder / f"{name}.o", "-o", folder / f"{name}.so"])
    return ctypes.CDLL(str(folder / f"{name}.so"))


# -- running loops ----------------------------------------------------------------------------------------------------------------

PAGE = mmap.PAGESIZE
FAILS = (0, 1, 7, 8, 15, 31, 33)  # the lane that fails


class Arena:
    """Memory with a page behind it that nobody may touch: an access past the end stops the test"""

    def __init__(self, pages=4):
        self.map = mmap.mmap(-1, (pages + 1) * PAGE)
        self.at, self.size = ctypes.addressof(ctypes.c_char.from_buffer(self.map)), pages * PAGE
        libc = ctypes.CDLL(None, use_errno=True)
        libc.mprotect.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        if libc.mprotect(self.at + self.size, PAGE, 0):
            raise OSError(ctypes.get_errno(), "mprotect")

    def put(self, data, slide=0):
        """The address of this data, which ends where the memory ends, or `slide` bytes earlier. All the rest is 0xA5."""
        ctypes.memset(self.at, 0xA5, self.size)
        at = self.at + self.size - len(data) - slide
        ctypes.memmove(at, data, len(data))
        return at

    def all(self):
        return ctypes.string_at(self.at, self.size)


ARENAS = [Arena() for _ in range(4)]


def packed(xs, w):
    return b"".join(x.to_bytes(w // 8, "little") for x in xs)


def called(lib, name, arguments, slide=0):
    """(did it panic, with what, what the calls noted, all memory afterwards). Bytes among the arguments get memory of their own."""
    if any(isinstance(x, bytes) for x in arguments):
        used, put = iter(ARENAS), []
        for x in arguments:
            put.append(next(used).put(x, slide) if isinstance(x, bytes) else x)
        arguments = put
    if hasattr(lib, "blocks"):
        ctypes.c_uint64.in_dll(lib, "blocks").value = 0
    left = lib.go(ctypes.cast(getattr(lib, name), ctypes.c_void_p), (ctypes.c_uint64 * 6)(*arguments))
    calls = ctypes.c_uint64.in_dll(lib, "calls").value
    return left, tuple((ctypes.c_uint64 * 2).in_dll(lib, "seen")), tuple((ctypes.c_uint64 * 4096).in_dll(lib, "notes")[:min(calls, 4096)]), calls, tuple(a.all() for a in ARENAS)


def blocks(lib):
    return ctypes.c_uint64.in_dll(lib, "blocks").value


def job(name, n, bad, rng):
    """(arguments, bits of an element of the first array, what element i of it becomes, with which numbers it panics) for n turns, of which `bad` fails, or none"""
    blank = lambda w: b"\xA5" * (n * w // 8)  # noqa: E731
    few = lambda w, top: [rng.randrange(top) for _ in range(n)]  # noqa: E731
    if name == "checked":
        s, first = few(8, 256), rng.random() < 0.5
        ends = [n if bad is None else bad, n] if first else [n + rng.randrange(3), n if bad is None else bad]
        dn, sn = ends if not first else ends[::-1]  # which of the two is too short
        return [blank(8), dn, packed(s, 8), sn, n], 8, lambda i: s[i] ^ 90, (sn, 1) if sn == bad else (dn, 2)
    if name in ("add8", "rows"):
        k = 3
        s = few(8, 256 - k)
        if bad is not None:
            s[bad] = 254
        if name == "rows":
            return [b"\xA5" * (n * 4), packed(s, 8), 4, n], 8, None, (bad, 2)
        return [blank(8), packed(s, 8), k, n], 8, lambda i: s[i] + k, (bad, 3)
    if name in ("add32", "sadd32", "ssub32"):
        s, t = few(32, 1 << 30), few(32, 1 << 30)
        if bad is not None:
            s[bad], t[bad] = {"add32": (1 << 32) - 1, "sadd32": (1 << 31) - 1, "ssub32": 1 << 31}[name], 1 + rng.randrange(1 << 30)
        return [blank(32), packed(s, 32), packed(t, 32), n], 32, lambda i: s[i] + t[i] if name != "ssub32" else s[i] - t[i] & 0xFFFFFFFF, (bad, {"add32": 4, "sadd32": 7, "ssub32": 8}[name])
    if name in ("table8", "table32", "index64", "mayalias", "worked"):
        w, index, size = 32 if name in ("table32", "mayalias", "worked") else 8, 64 if name == "index64" else 32, rng.choice((1, 5, 100, 256))
        table, s = [rng.getrandbits(w) for _ in range(size)], few(index, size)
        if bad is not None:
            s[bad] = rng.choice((size, 1_000_000, (1 << index) - 1))
        return [blank(w), packed(s, index), packed(table, w), size, n], w, lambda i: table[s[i]] if name != "worked" else (((table[s[i]] * s[i] & 0xFFFFFFFF) ^ s[i]) + 77 & 0xFFFFFFFF) >> 3 ^ table[s[i]], (s[bad] if bad is not None else 0, 5)
    if name == "mul16":
        k = 200
        s = few(16, 65535 // k + 1)
        if bad is not None:
            s[bad] = 65535 // k + 1 + rng.randrange(1000)
        return [blank(16), packed(s, 16), k, n], 16, lambda i: s[i] * k, (bad, 6)
    if name == "guards":
        s, t = few(8, 201), [rng.choice((1, 76, 78, 255)) for _ in range(n)]
        code = rng.choice((9, 10))
        if bad is not None:
            s[bad], t[bad] = 200 + (code == 9), 77  # if both fail then the first one tells
        return [blank(8), packed(s, 8), packed(t, 8), n], 8, lambda i: s[i] - t[i] & 255, (bad, code)
    if name == "slice":
        s = few(32, 1 << 32)
        return [packed(s, 32), n if bad is None else bad, 0, n], 32, lambda i: s[i] * 3 & 0xFFFFFFFF, (bad, 11)
    if name == "rare":
        s = [1 + rng.randrange(255) for _ in range(n)]
        for i in ([] if bad is None else [bad, n - 1]):
            s[i] = 0
        return [blank(8), packed(s, 8), 77, n], 8, lambda i: s[i] ^ 77, None
    if name == "masked":
        s, t = [rng.choice((7, 7, 8, 0)) for _ in range(n)], few(8, 3)
        return [blank(8), packed(s, 8), packed(t, 8), n if bad is None else bad, n], 8, lambda i: int(t[i] != 0 and s[i] == 7), (bad, 12)
    if name == "chosen":
        s, t = few(8, 99), few(8, 200)
        s[:3], t[:3] = [99, 199, 98][:n], [0, 199, 99][:n]  # just allowed
        code = rng.choice((13, 14))
        if bad is not None:
            s[bad], t[bad] = (99, 1 + rng.randrange(255)) if code == 13 else rng.choice(((200, 5), (5, 200), (255, 0), (201, 201)))
        return [blank(8), packed(s, 8), packed(t, 8), n], 8, lambda i: s[i] + t[i] & 255, (bad, code)
    if name == "tally":
        k = 3
        s = few(8, 256 - k)
        if bad is not None:
            s[bad] = 254
        return [blank(8), packed(s, 8), packed([(1 << 32) - 5], 64), k, n], 8, lambda i: s[i] + k, (bad, 15)
    raise KeyError(name)


def pushed(lib, name, cap, have, data, k, unit):
    """What a vector with room for `cap` numbers, `have` of them there, is after all of `data` was pushed"""
    lib.room.restype = ctypes.c_void_p
    ctypes.c_uint64.in_dll(lib, "unit").value = unit
    old = bytes(i & 255 for i in range(have * unit))
    at = lib.room(ctypes.c_uint64(cap * unit))
    ctypes.memmove(at, old, len(old))
    v = (ctypes.c_uint64 * 3)(cap, at, have)
    left, _, notes, calls, _ = called(lib, name, [ctypes.addressof(v), ARENAS[0].put(data), k, len(data) // unit])
    return left, notes, calls, v[0], v[2], ctypes.string_at(v[1], v[2] * unit)


def answers(queries):
    """What Bitwuzla and Z3 say to the question that a proof fails with"""
    r = solver.conclude("spoiled", lambda: list(queries), {}, budget_ms=30000)
    return r.bitwuzla_status, r.z3_status


PROVED, SPOILED = ("unsat", "unsat"), ("sat", "sat")


@once
def built(lanes, least_first=True):
    """All loops with so many lanes: (what they were, what Engine A made of them, the same with a counter of blocks, names, log)"""
    found, rows, folder = planned(f"built{lanes}{least_first}", module(*ALL.values()), lanes)
    now, log = lowered(folder, found, least if least_first else None)
    text = (folder / "in.ll").read_text()
    return library(folder, "scalar", text, "verify"), library(folder, "fast", now, "default<O3>"), library(folder, "counted", counted(now), "default<O3>"), {c.function for c in found}, log, rows


# -- tests --------------------------------------------------------------------------------------------------------------------------

def cold(name, text):
    """{loop: its cold blocks}"""
    _, survey = look(name, text)
    out = {}
    for line in (survey / "cold").read_text().splitlines():
        f, header, block = line.split()
        out.setdefault((f, header), set()).add(block)
    return out, survey


class ColdBlocks(unittest.TestCase):
    """isColdBailoutBlock"""

    def test_the_loops_here(self):
        got, _ = cold("cold", module(*ALL.values()))
        self.assertEqual({f: b for (f, _), b in got.items() if f != "rows"}, {"checked": {"p1", "p2", "never"}, **dict.fromkeys(("add8", "add32", "table8", "table32", "mul16", "sadd32", "ssub32", "index64", "mayalias", "worked", "slice"), {"bad"}),
                                                          "guards": {"bad1", "bad2"}, "rare": {"tell"}, **dict.fromkeys(("push", "push32", "pushge"), {"grow"}), "masked": {"bad"}, "chosen": {"bad1", "bad2"}, "tally": {"bad"}})
        self.assertEqual(got["rows", "loop"], {"bad"})

    def test_names_mean_nothing(self):
        """The same loops when what they call has other names: the same turns, and the same blocks are cold."""
        plain = module(*ALL.values())
        other = plain.replace("@quux", "@fine").replace("@frob", "@core_panicking_panic_bounds_check").replace("@blip", "@llvm_like_name")
        (a, one), (b, two) = cold("names1", plain), cold("names2", other)
        self.assertEqual(a, b)
        turns = [{x["function"]: x.get("turn") for m in kernels.survey(s / "coldexit") for x in m["loops"]} for s in (one, two)]
        self.assertEqual(*turns)
        self.assertEqual(set(turns[0]), set(ALL))
        self.assertNotIn(None, turns[0].values())

    def test_what_is_not_cold(self):
        body = lambda x: load("x", 8, "%s") + x + "  %y = xor i8 %x, 1\n" + store("%y", 8, "%d")  # noqa: E731
        maybe = "  %c = icmp eq i8 %x, 0\n  br i1 %c, label %side, label %body\nside:\n{}  br label %body\nbody:\n"
        shapes = {
            "every": (body("  call void @panic_grow_slice(i64 %i)\n  br label %body\nbody:\n"), set()),  # a call that every turn makes, whatever its name
            "after": (body("  br label %body\nbody:\n  call void @panic_grow_slice(i64 %i)\n"), set()),
            "intrinsic": (body(maybe.format("  call void @llvm.sideeffect()\n")), set()),
            "nothing": (body(maybe.format("")), set()),
            "sometimes": (body(maybe.format("  call void @fine(i64 %i)\n")), {"side"}),
            "trap": (body("  %c = icmp eq i8 %x, 0\n  br i1 %c, label %side, label %body\nside:\n  call void @llvm.trap()\n  unreachable\nbody:\n"), {"side"}),
            "never": (body("  %c = icmp eq i8 %x, 0\n  br i1 %c, label %side, label %body\nside:\n  call void @fine(i64 %i) #3\n  br label %body\nbody:\n"), {"side"}),
            "bare": (body("  %c = icmp eq i8 %x, 0\n  br i1 %c, label %side, label %body\nside:\n  unreachable\nbody:\n"), {"side"}),
        }
        text = module(*[filled(f"f_{k}", TWO, b) for k, (b, _) in shapes.items()])
        text += "declare void @panic_grow_slice(i64)\ndeclare void @fine(i64)\ndeclare void @llvm.sideeffect()\ndeclare void @llvm.trap()\nattributes #3 = { noreturn }\n"
        got, _ = cold("notcold", text)
        self.assertEqual({k: got.get((f"f_{k}", "loop"), set()) for k in shapes}, {k: want for k, (_, want) in shapes.items()})


class Surveys(unittest.TestCase):
    """What the plugin understands, and what it leaves alone"""

    def test_classes(self):
        _, survey = look("classes", module(*ALL.values()))
        (m,) = kernels.survey(survey / "coldexit")
        got = {x["function"]: x for x in m["loops"]}
        self.assertEqual(set(got), set(ALL))
        data = {f for f, x in got.items() if x["about"]["stop"]}
        self.assertEqual(data, set(ALL) - {"checked", "slice", "push", "push32", "pushge", "masked"})
        self.assertEqual({f for f, x in got.items() if x["again"]}, {"push", "push32", "pushge", "rare"})
        self.assertEqual({f: len(x["about"]["looks"]) for f, x in got.items() if x["about"]["looks"]}, dict.fromkeys(("table8", "table32", "index64", "mayalias", "worked"), 1))
        self.assertEqual([ask for *_, ask in got["mayalias"]["about"]["beside"]], [True])
        for f, x in got.items():
            self.assertEqual([b["lanes"] if isinstance(b, dict) else b for b in m["turns"][x["turn"]]["blocks"]], list(WIDTHS), f)
            self.assertEqual({b["page"] is not None for b in m["turns"][x["turn"]]["blocks"]}, {f in data}, f)

    def test_refused(self):
        x, y = load("x", 8, "%s"), store("%y", 8, "%d")
        stop = "  %c = icmp eq i8 %x, 0\n" + leave("%c", "bad", 1)
        some = {
            "inplace": (TWO, load("x", 8, "%d") + stop + "  %y = add i8 %x, 1\n" + y, "data can end the loop, and it changes what it reads"),
            # a store in front of the guard, and the guard of a later turn would see it
            "ahead": (TWO, load("x", 8, "%d") + "  %j = add i64 %i, 1\n" + store("%x", 8, "%d", "%j") + stop, ""),
            "hot": (TWO, x + stop + "  %h = icmp ugt i8 %x, 9\n  br i1 %h, label %one, label %two\none:\n  %y1 = mul i8 %x, 3\n" + store("%y1", 8, "%d") + "  br label %last\ntwo:\n  br label %last\nlast:\n", ""),
            "strides": (TWO, "  %j = mul i64 %i, 3\n" + load("x", 8, "%s", "%j") + stop + "  %y = add i8 %x, 1\n" + y, "what it reads does not follow each other"),
            "later": (THREE, G1 + FIRST + G2 + SECOND + "  %y = sub i8 %x, %z\n" + store("%y", 8, "%d"), "not clear what may be read"),
            "carry": (THREE, x + stop + load("z", 8, "%t", "0") + "  %y = add i8 %x, %z\n" + y + store("%y", 8, "%t", "0").replace("%toy", "%keep"), "neither a counter nor the last one of something"),
        }
        text = module(*[filled(f, a, b, back="last" if f == "hot" else "body") for f, (a, b, _) in some.items()])
        _, survey = look("refusedcold", text)
        said = {x["function"]: x.get("why") for m in kernels.survey(survey / "coldexit") for x in m["loops"]}
        for f, (*_, want) in some.items():
            with self.subTest(loop=f):
                self.assertTrue(said[f], "this was taken")
                self.assertIn(want, said[f])

    def test_numbers_made_into_pointers(self):
        """The plugin asks LLVM which objects are apart, and takes an object from the pointer in the formula of an address. In all of these the formula is
        `a + something`, but the address belongs to another object: here the loop writes b[i + 1] and reads b[i], and LLVM knows that a and b are apart."""
        stop = "  %c = icmp eq i8 %x, 0\n" + leave("%c", "bad", 1)
        ab, x = "ptr noalias noundef %a, ptr noalias noundef %b, i64 noundef %diff, ptr noalias noundef align 8 dereferenceable(8) %m", load("x", 8, "%b") + stop
        number = "  %pa = ptrtoint ptr %a to i64\n  %pb = add i64 %pa, %diff\n"
        some = {
            "cast": (x + number + "  %j = add i64 %pb, %i\n  %j1 = add i64 %j, 1\n  %to = inttoptr i64 %j1 to ptr\n  store i8 %x, ptr %to, align 1\n", "an integer turned into a pointer"),
            "distance": (x + "  %pa = ptrtoint ptr %a to i64\n  %q = ptrtoint ptr %b to i64\n  %off = sub i64 %pa, %q\n  %j = add i64 %off, %i\n  %to = getelementptr i8, ptr %b, i64 %j\n  store i8 %x, ptr %to, align 1\n", "an address made of two pointers"),
            "memory": (x + number + "  store i64 %pb, ptr %m, align 8\n  %p = load ptr, ptr %m, align 8, !noundef !0\n  %to = getelementptr i8, ptr %p, i64 %i\n  store i8 %x, ptr %to, align 1\n", "a pointer that was written as a number"),
        }
        _, survey = look("pointers", module(*[filled(f, ab, b) for f, (b, _) in some.items()]))
        got = {x["function"]: x for m in kernels.survey(survey / "coldexit") for x in m["loops"]}
        for f, (_, want) in some.items():
            with self.subTest(loop=f):
                self.assertEqual(got[f].get("why"), want)

    def test_nothing_without_a_cold_exit(self):
        _, survey = look("nocold", module(filled("copy", TWO, load("x", 8, "%s") + "  br label %body\nbody:\n" + store("%x", 8, "%d"))))
        self.assertEqual(list(survey.glob("coldexit/*")), [])


class Proofs(unittest.TestCase):
    """CI-1 to CI-4 for every loop here and every number of lanes"""
    part, parts = 0, 1

    def test_all(self):
        contracts, survey = look(f"proofs{self.part}", module(*ALL.values()))
        rows = coldexit_planner.gather(contracts, survey)
        self.assertEqual({x["function"] for _, x, *_ in rows}, set(ALL))
        jobs, names = [], []
        for found, x, turn, codes, read, _ in rows:
            self.assertEqual(len(found), 1)
            with self.subTest(loop=x["function"], proof="turn"):
                facts, why, said = coldexit_proofs.check(found[0], x["about"], turn["text"])
                self.assertIsNone(why, said)
                grows = x["function"] in ("push", "push32", "pushge", "rare")
                self.assertEqual((facts["contract_mode"], facts["cold_exits"]), ("guarded_fast_path", 1) if grows else ("full", 0))
            for b in turn["blocks"]:
                for q in coldexit_planner.questions(turn, b, codes, read):
                    jobs.append(q), names.append((x["function"], b["lanes"], q[0]))
        for name, r in list(zip(names, planner.each(coldexit_planner.one_proof, jobs, None)))[self.part::self.parts]:
            with self.subTest(loop=name[0], lanes=name[1], proof=name[2]):
                self.assertTrue(r["proved"], r["why"])
        print(f"\n  {len(jobs)} proofs", end="")


class Rewriting(unittest.TestCase):
    def test_lanewise(self):
        """It is the same formula, and it leaves everything else alone."""
        z = coldexit_proofs.z
        a, b = [z.BitVecs(" ".join(f"{x}{i}" for i in range(4)), 16) for x in "ab"]
        c, p = z.BitVec("c", 64), z.Bool("p")
        both, zero = z.Concat(*a) ^ z.Concat(*b), z.BitVecVal(0, 64)
        nested = z.Concat(z.Concat(a[0], a[1]), z.Concat(a[2], a[3])) ^ z.Concat(*b)
        for x, changed in ((zero == both, True), (both == zero, True), (z.Not(zero == nested), True), (both & both == zero, True), (both & nested == zero, False), (z.Or(p, z.And(both == zero, c == zero)), True), (z.Implies(both == zero, p), True), (c ^ zero == zero, True),
                           (z.BitVecVal(1, 64) == both, False), (zero == z.Concat(*a) | z.Concat(*b), False), (zero == z.Concat(z.Extract(47, 0, c), a[0]) ^ z.Concat(*b), False), (p == z.Not(p), False), (c == zero, False)):
            y = coldexit_proofs.lanewise(x)
            with self.subTest(x):
                self.assertEqual(not y.eq(x), changed)
                self.assertEqual(answers([("other", x != y)]), PROVED)


class Instructions(unittest.TestCase):
    """What the instructions in the blocks mean"""

    @classmethod
    def setUpClass(cls):
        _, survey = look("instructions", module(*ALL.values()))
        (m,) = kernels.survey(survey / "coldexit")
        show, cls.some, cls.names, seen = meaning.iced.Formatter(meaning.iced.FormatterSyntax.INTEL), {}, set(), set()
        for code in coldexit_proofs.compiled(m["blocks"]).values():
            for path in coldexit_proofs.paths(code):
                for i in path:
                    text = re.sub(r"\b(r\d+)b\b", r"\1l", show.format(i))  # `meaning.shape` knows r8l
                    key = meaning.shape(i, "" if i.mnemonic in meaning.STACK else text)
                    if i.flow_control == coldexit_proofs.FLOW.NEXT and key not in seen:
                        seen.add(key)
                        cls.some[text] = code[i.ip:i.ip + i.len]
                        cls.names.add(machine.X.MNEMONIC[i.mnemonic].lower())

    def test_the_processor_agrees(self):
        r = meaning.against_cpu(list(self.some.values()))
        self.assertEqual(r["mismatches"], [])
        self.assertGreater(len(self.some), 60)

    def test_the_new_rules(self):
        from pare_x86_core import elf
        lines = [f"{m} {r}1, {x}" for m in ("vtestps", "vtestpd") for r in ("xmm", "ymm") for x in (f"{r}2", f"{r}1", f"{r}mmword ptr [rsi]".replace("mmmmword", "mmword"))]
        forms = {}
        for line in lines:
            code = elf.assemble("one", f".intel_syntax noprefix\n.globl one\none:\n{line}\nret\n")[0]
            i = next(iter(meaning.iced.Decoder(64, code, ip=0)))
            forms[line] = code[:i.len]
        self.assertEqual(meaning.against_cpu(list(forms.values()), trials=200)["mismatches"], [])
        wrong = {m: coldexit_proofs._signs(w) for m, w in ((machine.M.VTESTPS, 64), (machine.M.VTESTPD, 32))}
        right = {m: machine.X._EXEC[m] for m in wrong}
        try:
            machine.X._EXEC.update(wrong)
            self.assertGreater(len(meaning.against_cpu(list(forms.values()), trials=200)["mismatches"]), 5)
        finally:
            machine.X._EXEC.update(right)


def body_of(text, name):
    """(where a function of the module begins, where it ends)"""
    at = text.index(f"@{name}(")
    begin = text.rindex("define ", 0, at)
    return begin, text.index("\n}\n", begin) + 3


class Mutants(unittest.TestCase):
    """CI-5: each of these is wrong in one way, and both solvers have to find a counterexample"""

    @classmethod
    def setUpClass(cls):
        cls.contracts, cls.survey = look("mutants", module(*ALL.values()))
        cls.rows = {x["function"]: (found[0], x, turn, codes, read, m) for found, x, turn, codes, read, m in coldexit_planner.gather(cls.contracts, cls.survey)}

    def block(self, function, lanes, change=None, name="mutant"):
        """The queries of a block whose IR was changed in one place: {name: query}"""
        _, _, turn, codes, _, m = self.rows[function]
        spec = next(b for b in turn["blocks"] if b["lanes"] == lanes)
        if change is None:
            code = codes[spec["name"]]
        else:
            text = m["blocks"].read_text()
            a, b = body_of(text, spec["name"])
            new = change(text[a:b])
            self.assertNotEqual(new, text[a:b])
            path = fresh(f"{name}-{function}-{lanes}") / "k.ll"
            path.write_text(text[:a] + new + text[b:])
            code = coldexit_proofs.compiled(path, [spec["name"]])[spec["name"]]
            self.assertNotEqual(code, codes[spec["name"]])
        return dict(coldexit_proofs.block_queries(coldexit_proofs.Turn(turn["text"]), spec, code))

    def only(self, queries, *spoiled):
        """Those with one of these words in their name have a counterexample, and all others none"""
        bad = {k: answers([(k, q)]) for k, q in queries.items() if any(w in k for w in spoiled)}
        good = {k: q for k, q in queries.items() if k not in bad}
        self.assertIn(SPOILED, bad.values(), list(queries))
        self.assertLessEqual(set(bad.values()), {SPOILED, PROVED})  # on the other paths there is nothing wrong
        self.assertEqual(answers(good.items()), PROVED)

    def test_1_a_store_before_the_block_leaves(self):
        """The lanes in front of the one that fails are written, and then the block says that it has done nothing."""
        def change(text):
            (cond,), (sums,) = re.findall(r"br i1 (%\d+), label %leave", text), re.findall(r"store <8 x i8> (%\d+), ptr %1", text)
            return text.replace(f"  br i1 {cond}, label %leave", f"  %first = extractelement <8 x i8> {sums}, i64 0\n  store volatile i8 %first, ptr %1, align 1\n  br i1 {cond}, label %leave")
        self.only(self.block("add8", 8, change), "rollback")

    def test_2_a_lookup_before_the_guard(self):
        """The table is read for the first lane, and then the block asks whether it may."""
        def change(text):
            head, act = text.split("\nact:")
            lines = act.splitlines()
            end = next(i for i, x in enumerate(lines) if re.search(r"= load i8, ptr", x))  # down to the first number from the table
            up = [re.sub(r"%(\d+)", lambda m: m[0] if int(m[1]) <= 4 else f"%up{m[1]}", x) for x in lines[1:end + 1]]
            up[-1] = up[-1].replace("load i8", "load volatile i8")
            at = head.rindex("  br i1 ")
            return head[:at] + "\n".join(up) + "\n" + head[at:] + "\nact:" + act
        self.only(self.block("table8", 8, change), "speculative lookup")

    def test_2b_a_load_before_the_guard(self):
        """An array that a turn reads behind its guard only: that is for the second phase."""
        text = filled("late", TWO + ", ptr noalias noundef %t", load("x", 8, "%s") + "  %c = icmp ugt i8 %x, 200\n" + leave("%c", "bad", 9) + load("z", 8, "%t") + "  %y = sub i8 %x, %z\n" + store("%y", 8, "%d"))
        contracts, survey = look("late", module(text))
        ((found, x, turn, codes, read, m),) = coldexit_planner.gather(contracts, survey)
        self.rows["late"] = found[0], x, turn, codes, read, m
        self.assertEqual(answers(self.block("late", 8).items()), PROVED)
        self.only(self.block("late", 8, lambda t: t.replace("  br i1 ", "  %early = load volatile i8, ptr %3, align 1\n  br i1 ", 1)), "speculative load")

    def test_2c_a_guard_that_is_not_asked(self):
        """One lane of the mask is forgotten."""
        def change(text):
            (n,) = re.findall(r"(%\d+) = freeze <8 x i1>", text)
            return text.replace(f"bitcast <8 x i1> {n} to i8", "bitcast <8 x i1> %less to i8").replace("  br i1 ", "  br i1 ", 1).replace(f"\n  {re.findall(r'(%[0-9]+) = bitcast <8 x i1>', text)[0]} =", f"\n  %less = insertelement <8 x i1> {n}, i1 false, i64 5\n  {re.findall(r'(%[0-9]+) = bitcast <8 x i1>', text)[0]} =")
        self.only(self.block("add8", 8, change), "seen 5 ")

    def entrance(self, function, lanes, change):
        _, _, turn, _, read, _ = self.rows[function]
        spec = next(b for b in turn["blocks"] if b["lanes"] == lanes)
        body = read[spec["enter"]["name"]]
        new = change(body)
        self.assertNotEqual(new, body)
        ask = lambda x: list(coldexit_proofs.entrance_queries(coldexit_proofs.Turn(turn["text"]), spec["enter"], x, lanes))  # noqa: E731
        self.assertEqual(answers(ask(body)), PROVED)
        return dict(ask(new))

    def test_3_room_without_asking_whether_there_is_any(self):
        """FastTurns = cap - len, where len may be larger than cap already: then it is almost 2^64."""
        def change(body):
            (line, name, value), = [x for x in re.findall(r"^(  (%\d+) = select i1 %\d+, i64 (%\d+), i64 0)$", body, re.M)][:1]
            return body.replace(line, f"  {name} = add i64 {value}, 0")
        self.assertRegex(self.rows["pushge"][4][next(b for b in self.rows["pushge"][2]["blocks"])["enter"]["name"]], r"select i1 %\d+, i64 %\d+, i64 0\n.*\n")
        for f in ("pushge", "slice"):
            with self.subTest(loop=f):
                q = self.entrance(f, 8, change)
                bad = {k: x for k, x in q.items() if k.startswith("count")}
                got = {k: answers([(k, x)]) for k, x in bad.items()}
                self.assertEqual(sorted(got.values()), sorted([SPOILED] + [PROVED] * (len(got) - 1)), got)

    def test_3b_a_table_in_the_way(self):
        """Nobody asks whether the table and what is written are apart."""
        def change(body):
            *_, last = re.finditer(r"icmp uge i64 (%\d+), (%\d+)", body)
            return "\n".join(re.sub(r"= icmp uge i64 %\d+, %\d+", "= icmp uge i64 0, 0", x) if re.search(r"icmp uge i64 %\d+, %\d+", x) else x for x in body.split("\n"))
        q = self.entrance("mayalias", 8, change)
        self.assertEqual(answers([x for x in q.items() if x[0].startswith("beside")]), SPOILED)
        self.assertEqual(answers([x for x in q.items() if x[0].startswith("apart")]), SPOILED)

    def test_3c_pages(self):
        _, _, turn, _, read, _ = self.rows["add32"]
        spec = next(b for b in turn["blocks"] if b["lanes"] == 8)
        body, t = read[spec["page"]["name"]], coldexit_proofs.Turn(turn["text"])
        ask = lambda x: answers(coldexit_proofs.page_queries(t, spec, x))  # noqa: E731
        self.assertEqual(ask(body), PROVED)
        self.assertEqual(ask(body.replace(", 4096\n", ", 8192\n")), SPOILED)  # two pages are one
        self.assertEqual(ask(re.sub(r"icmp uge i64 %\d+, %\d+", "icmp uge i64 0, 0", body)), SPOILED)  # back to turns that were never there
        self.assertEqual(ask(re.sub(r"ret i64 %\d+", "ret i64 0", body)), SPOILED)  # nobody looks at the page

    def turn(self, function, change):
        contract, x, turn, *_ = self.rows[function]
        about, text = copy.deepcopy(x["about"]), json.loads(turn["text"])
        for d in (about, text):
            change(d)
        return coldexit_proofs.check(contract, about, json.dumps(text))

    def test_4_a_cold_exit_that_nobody_guards(self):
        """The contract is one of the fast path only. The plugin forgets the guard in front of the call that makes room."""
        contract = self.rows["push"][0]
        self.assertEqual((contract["region_mode"], len(contract["fallback"]["exits"])), ("guarded_fast_path", 1))
        self.assertIsNone(self.turn("push", lambda d: None)[1])
        said = []
        for i in range(3):
            facts, why, got = self.turn("push", lambda d, i=i: d["count"].pop(i))
            if why and "cold call" in why:
                said.append(got)
                self.assertIsNone(facts)
        self.assertEqual(said, [SPOILED])

    def test_4b_other_words_about_a_turn(self):
        for f, change, want in (("add8", lambda d: d["stop"].clear(), "may leave the loop"), ("table8", lambda d: d["stop"].clear(), "for some data only"),
                                ("table8", lambda d: d["stop"][0].update({"is": False}), "may leave the loop"), ("checked", lambda d: d["count"].pop(0), "may leave the loop")):
            with self.subTest(loop=f):
                _, why, got = self.turn(f, change)
                self.assertIn(want, why)
                if "may leave" in want:
                    self.assertEqual(got, SPOILED)
        for f, change in (("table8", lambda d: d["looks"][0].update(scale=2)), ("table8", lambda d: d["looks"][0].update(index=1)), ("table8", lambda d: d["looks"][0].update(bound=4)), ("table8", lambda d: d["looks"].clear()),
                          ("table8", lambda d: d["beside"].clear()), ("add32", lambda d: d["asks"][0].update(sure=4, high=5)), ("add32", lambda d: d["asks"].pop()), ("guards", lambda d: d["asks"][1].update(low=-1)),
                          ("add8", lambda d: d["first"].clear()), ("push", lambda d: d["kept"].clear()), ("push", lambda d: d["apart"].pop()), ("add8", lambda d: d["slots"][0].update(first=1)), ("push", lambda d: d["slots"][0].update(phi=1))):
            with self.subTest(loop=f):
                facts, why, _ = self.turn(f, change)
                self.assertIsNone(facts)
                self.assertTrue(why)

    def test_4c_state_that_is_not_put_back(self):
        """A count in memory, and the description does not say that a turn changes it: the plugin would then not write it back after the fast loop."""
        self.assertIsNone(self.turn("tally", lambda d: None)[1])
        facts, why, got = self.turn("tally", lambda d: d["kept"].clear())
        self.assertIsNone(facts)
        self.assertIn("leaves other state behind", why)
        self.assertEqual(got, SPOILED)

    def test_4d_state_that_begins_with_something_else(self):
        """What the count is before the first turn has to be what is in memory there."""
        slot = lambda d: next(s for s in d["slots"] if "at" in s)  # noqa: E731

        def number(d):  # 0 in the place of the load: the forms fit together
            d["nodes"][slot(d)["first"]].update(op="const", a=[], c=["0"])

        def elsewhere(d):  # the memory behind another pointer
            other = next(i for i, n in enumerate(d["nodes"]) if n["op"] == "sym" and n["w"] == 64 and i != slot(d)["at"])
            d["nodes"][slot(d)["first"]]["a"] = [other]

        for change, want in ((number, "begins with something else"), (elsewhere, "begins with something else"), (lambda d: slot(d).update(bytes=4), "begins with something else"), (lambda d: d["slots"].append(dict(slot(d))), "mentioned twice")):
            with self.subTest(want=want):
                facts, why, _ = self.turn("tally", change)
                self.assertIsNone(facts)
                self.assertIn(want, why)

    def test_5_undef(self):
        """WD-01: a contract that does not promise that what is looked at twice is initialized. A guard on it is as good as a promise."""
        contract = copy.deepcopy(self.rows["add8"][0])
        self.assertEqual(coldexit_proofs.undefined(contract), [])
        for e in contract["effects"]:
            e.pop("noundef", None)
        self.assertEqual(coldexit_proofs.undefined(contract), [])  # every turn branches on it
        text = filled("twice", TWO + ", i64 noundef %sn", "  %c = icmp uge i64 %i, %sn\n" + leave("%c", "bad", 1) + load("x", 8, "%s").replace(", !noundef !0", "") + "  %q = mul i8 %x, %x\n  %y = xor i8 %q, 1\n" + store("%y", 8, "%d"))
        found, rows, _ = planned("undef", module(text))
        self.assertEqual(found, [])
        self.assertIn("undef or poison", rows[0]["why"])
        found, rows, _ = planned("noundef", module(text.replace("%x = load i8, ptr %x.at, align 1", "%x = load i8, ptr %x.at, align 1, !noundef !0")))
        self.assertEqual(len(found), 1, rows)

    def test_5b_a_branch_that_is_not_always_taken(self):
        """A guard on a number is as good as a promise only if every turn branches on it, and if nothing hides it from the branch."""
        x, y = load("x", 8, "%s").replace(", !noundef !0", ""), "  %q = mul i8 %x, %x\n  %y = xor i8 %q, 1\n" + store("%y", 8, "%d")
        ask, second = "  %c = icmp eq i8 %x, 99\n", "\nask:\n  %c = icmp eq i8 %x, 99\n" + leave("%c", "bad", 1)
        z = load("z", 8, "%t") + "  %nz = icmp ne i8 %z, 0\n"
        some = {
            "always": ("", x + ask + leave("%c", "bad", 1) + y, True),
            "flag": (", i1 noundef %flag", x + "  br i1 %flag, label %ask, label %body" + second + y, False),
            "second": (", i1 noundef %flag, i64 noundef %sn", "  %over = icmp uge i64 %i, %sn\n" + leave("%over", "bad0", 1, on="go") + x + "  br i1 %flag, label %ask, label %body" + second + y, False),
            "select": ("", x + z + ask + "  %e = select i1 %nz, i1 %c, i1 false\n" + leave("%e", "bad", 1) + y, False),
            "product": ("", x + "  %p = mul i8 %x, 2\n  %c = icmp eq i8 %p, 98\n" + leave("%c", "bad", 1) + y, False),
            "behind": ("", x + z + leave("%nz", "bad0", 1, on="ask") + "  %c = icmp eq i8 %x, 99\n" + leave("%c", "bad", 1) + y, False),
        }
        for promise in (False, True):
            text = module(*[filled(f, THREE + more, b.replace("%x.at, align 1\n", "%x.at, align 1, !noundef !0\n") if promise else b) for f, (more, b, _) in some.items()])
            contracts, _ = look("branches", text)
            loops = {r.function: r.contract for r in coldexit_proofs.regions.load(contracts) if r.is_loop}
            self.assertEqual(set(loops), set(some))
            for f, (*_, fine) in some.items():
                with self.subTest(loop=f, promise=promise):
                    self.assertEqual(coldexit_proofs.undefined(loops[f]) == [], fine or promise)
            _, rows, _ = planned("branches", text, 8)
            why = {r["function"]: r["why"] or "" for r in rows}
            self.assertEqual({f for f, x in why.items() if "undef or poison" in x}, set() if promise else set(why) - {"always"}, why)
            self.assertLessEqual({"always", "second", "select"}, set(why))

    def test_5c_a_choice_hides_poison(self):
        """`t != 0 && s == 7` where t is 0 and s was never written is 0, also in the fast loop. LLVM itself says so: it folds a block that gets poison there."""
        _, _, turn, _, _, m = self.rows["masked"]
        ops = {n["op"] for n in json.loads(turn["text"])["nodes"]}
        self.assertTrue("select" in ops and not {"and", "or"} & ops, ops)
        for lanes in (8, 32):
            spec, text = next(b for b in turn["blocks"] if b["lanes"] == lanes), m["blocks"].read_text()
            a, b = body_of(text, spec["name"])
            loads = re.findall(rf"^  (%\d+) = load <{lanes} x i8>, ptr (%\d+), align 1$", text[a:b], re.M)
            self.assertEqual(len(loads), 2, text[a:b])
            stored = []
            for spoiled, _ in loads:
                new = text[a:b]
                for v, p in loads:
                    new = new.replace(f"  {v} = load <{lanes} x i8>, ptr {p}, align 1\n", f"  {v} = " + (f"insertelement <{lanes} x i8> poison, i8 poison, i64 0\n" if v == spoiled else f"xor <{lanes} x i8> zeroinitializer, zeroinitializer\n"))
                d = fresh(f"poison{lanes}")
                (d / "k.ll").write_text(text[:a] + new + text[b:])
                out = llvm("opt", "-passes=instsimplify", "-S", d / "k.ll", "-o", "-").stdout
                a2, b2 = body_of(out, spec["name"])
                stored.append(re.findall(rf"store <{lanes} x i8> (\S+), ", out[a2:b2]))
            self.assertIn(["zeroinitializer"], stored)  # s is poison, t is 0

    def test_5d_every_load_is_frozen(self):
        """What the fast loop loads is one number from then on, whoever uses it and how often."""
        found, _, folder = planned("frozen", module(*ALL.values()), 8)
        now, log = lowered(folder, found, least)
        self.assertEqual({x["action"] for x in log}, {"lowered"})
        seen = 0
        for f in re.findall(r"^define .*?^}$", now, re.M | re.S):
            blocks = re.split(r"\n(?=evis\.|[\w.]+:)", f)
            for block in (b for b in blocks if b.startswith("evis.")):
                for v in re.findall(r"^  (%\S+) = load (?!volatile)", block, re.M):
                    uses = [line for line in f.splitlines() if re.search(rf"{re.escape(v)}(?![\w.])", line) and not line.startswith(f"  {v} = ")]
                    with self.subTest(load=v):
                        self.assertEqual([line.split(" = ")[-1].split()[0] for line in uses], ["freeze"], uses)
                    seen += 1
        self.assertGreater(seen, 20)

    def test_6_instructions_that_have_no_place_in_a_block(self):
        _, _, turn, codes, _, _ = self.rows["add8"]
        spec, t = turn["blocks"][1], coldexit_proofs.Turn(turn["text"])
        code = codes[spec["name"]]
        for name, some in (("call", "e800000000"), ("syscall", "0f05"), ("ud2", "0f0b"), ("int3", "cc"), ("div", "f7f1"), ("idiv", "f7f9"), ("div byte", "f6f1"), ("idiv 64", "48f7f9"), ("hlt", "f4"), ("int 0x80", "cd80")):
            with self.subTest(name), self.assertRaises((solver.Reject, ValueError)):
                coldexit_proofs.block_queries(t, spec, bytes.fromhex(some) + code)


class Runs:
    """Compiled loops. The loop as it was says what is right, and so does Python."""
    lanes = ()

    def same(self, name, arguments, w, slide=0):
        scalar, fast, more, *_ = built(w)
        want = called(scalar, name, arguments, slide)
        for lib in (fast, more):
            got = called(lib, name, arguments, slide)
            self.assertEqual(got[:4], want[:4])
            self.assertTrue(got[4] == want[4], "other memory")
        return want

    def test_all_are_lowered(self):
        for w in self.lanes:
            *_, names, log, rows = built(w)
            with self.subTest(lanes=w):
                self.assertEqual(names, set(ALL), [(r["function"], r["why"]) for r in rows if r["why"]])
                self.assertEqual([(x["action"], x["why"]) for x in log], [("lowered", "")] * len(ALL))

    def test_exact_panics(self):
        """A panic in lane k: the same panic, everything in front of it is written, nothing from there on is touched."""
        rng, n = random.Random(1), 65
        for w in self.lanes:
            for name in (x for x in ALL if not x.startswith("push") and x not in ("rare", "rows")):
                for k in FAILS:
                    with self.subTest(loop=name, lanes=w, fails=k):
                        for _ in range(3):
                            arguments, bits, element, panic = job(name, n, k, rng)
                            left, seen, _, _, memory = self.same(name, arguments, w)
                            self.assertEqual((left, seen), (1, panic))
                            out, size = memory[0][-len(arguments[0]):], bits // 8
                            self.assertEqual(out[:k * size], packed([element(i) for i in range(k)], bits))
                            self.assertEqual(out[k * size:], arguments[0][k * size:])
                            self.assertEqual(set(memory[0][:-len(arguments[0])]) - {0xA5}, set())
                            if k >= 2 * w:
                                self.assertGreaterEqual(blocks(built(w)[2]), 1)

    def test_all_lengths(self):
        rng = random.Random(2)
        for w in self.lanes:
            for name in (x for x in ALL if not x.startswith("push")):
                with self.subTest(loop=name, lanes=w):
                    for n in (*range(0, 2 * w + 3), 63, 64, 65, 100, 257):
                        bad = rng.choice((None, rng.randrange(n))) if n else None
                        arguments, bits, element, _ = job(name, n, bad, rng)
                        left, *_, memory = self.same(name, arguments, w, rng.choice((0, 0, rng.randrange(0, 64, 8))))
                        if bad is None and element and n:
                            self.assertEqual(left, 0)
                            began = blocks(built(w)[2])
                            self.assertEqual(began > 0, n > w)  # the last turn ends the loop, and the loop as it was does that
                            self.assertLessEqual(began, (n - 1) // w)

    def test_pages(self):
        """Long arrays that end in front of a page that is not there, so that blocks meet the ends of pages in every way"""
        rng = random.Random(3)
        for w in self.lanes:
            for name in ("add8", "add32", "table8", "index64", "guards", "mul16", "ssub32"):
                with self.subTest(loop=name, lanes=w):
                    size = {"add8": 8, "guards": 8, "table8": 32, "mul16": 16, "index64": 64}.get(name, 32) // 8
                    for n in [PAGE // size + rng.randrange(-3, 40) for _ in range(6)] + [2 * PAGE // size + rng.randrange(60)]:
                        for bad in (None, n - 1, n - rng.randrange(1, 2 * w), rng.randrange(n)):
                            arguments, *_ = job(name, n, bad, rng)
                            slide = rng.choice((0, 0, 8, 24))
                            left, *_ = self.same(name, arguments, w, slide)
                            self.assertEqual(left, int(bad is not None))
                            if -(n * size + slide) % PAGE + w * size > PAGE:  # the first block does not fit, and there is no turn to go back to: the loop as it was does it all
                                self.assertLessEqual(blocks(built(w)[2]), 1)
                            elif bad is None:  # going back at the end of a page does not cost all the rest
                                self.assertGreater(blocks(built(w)[2]) * w, n * 3 // 4)

    def test_a_table_in_front_of_nothing(self):
        """idx[W - 1] = 1000000 points far behind the table, where no memory is. The block has to see that before it looks."""
        rng = random.Random(4)
        for w in self.lanes:
            for name in ("table8", "table32", "index64", "mayalias"):
                bits, index = 32 if name in ("table32", "mayalias") else 8, 64 if name == "index64" else 32
                with self.subTest(loop=name, lanes=w):
                    for far in (1_000_000, 16, 17, 1 << 20, (1 << index) - 1, 1 << 31):
                        table = [rng.getrandbits(bits) for _ in range(16)]  # ends where the page ends
                        s = [rng.randrange(16) for _ in range(4 * w)]
                        s[w - 1] = far
                        left, seen, _, _, memory = self.same(name, [b"\xA5" * (4 * w * bits // 8), packed(s, index), packed(table, bits), 16, 4 * w], w)
                        self.assertEqual((left, seen), (1, (far, 5)))
                        self.assertEqual(blocks(built(w)[2]), 1)
                        self.assertEqual(memory[0][-4 * w * bits // 8:], packed([table[i] for i in s[:w - 1]], bits) + b"\xA5" * ((3 * w + 1) * bits // 8))

    def test_an_end_that_is_behind_already(self):
        """slice: from >= dn. There is not one turn to be had, and dn - from would be a very large number."""
        for w in self.lanes:
            for dn, begin in ((0, 0), (5, 5), (5, 6), (5, 100), (0, 1)):
                with self.subTest(lanes=w, dn=dn, begin=begin):
                    data = packed(range(300), 32)
                    left, seen, _, _, memory = self.same("slice", [data, dn, begin, 300], w)
                    self.assertEqual((left, seen), (1, (begin, 11)))
                    self.assertEqual(memory[0][-len(data):], data)
                    self.assertEqual(blocks(built(w)[2]), 0)

    def test_areas_that_overlap(self):
        """mayalias: what is written lies on the table or on the indexes. The fast loop must not be entered then."""
        rng = random.Random(5)
        for w in self.lanes:
            scalar, fast, more, *_ = built(w)
            n = 2 * w + 5
            for off in (-4 * n - 64, -4 * n, -4 * n + 4, -4 * w, -4, 0, 4, 4 * 15, 4 * 16, 4 * 16 + 4, 4 * 64):
                results = []
                for lib in (scalar, fast, more):
                    s = ARENAS[1].put(packed([(i * 7) % 16 for i in range(n)], 32))
                    t = ARENAS[0].at + 2 * PAGE
                    ctypes.memset(ARENAS[0].at, 3, ARENAS[0].size)
                    left = called(lib, "mayalias", [t + off, s, t, 16, n])
                    results.append(left)
                with self.subTest(lanes=w, off=off):
                    self.assertEqual(results[0][:4], results[1][:4])
                    self.assertTrue(results[0][4] == results[1][4] == results[2][4])
                    apart = off <= -4 * (n - 1) or off >= 4 * 16 + 4  # the last turn is never fast; at 4 * 16 they would be apart, but one entry is kept free
                    self.assertEqual(blocks(more) > 0, apart)
        del rng

    def test_calls_that_come_back(self):
        """rare: the calls happen in the same turns, and in the same order, and the loop is fast again behind them."""
        rng = random.Random(6)
        for w in self.lanes:
            for zeros in (0, 1, 3, 30):
                n = 2000
                s = [1 + rng.randrange(255) for _ in range(n)]
                for i in rng.sample(range(n), zeros):
                    s[i] = 0
                with self.subTest(lanes=w, zeros=zeros):
                    _, _, notes, calls, memory = self.same("rare", [b"\xA5" * n, packed(s, 8), 9, n], w)
                    self.assertEqual(notes, tuple(i for i, x in enumerate(s) if not x))
                    self.assertEqual(memory[0][-n:], bytes(x ^ 9 for x in s))
                    if zeros <= 3:
                        self.assertGreater(blocks(built(w)[2]) * w, n * 3 // 4)

    def test_a_vector_that_grows(self):
        """push: from no room at all. Every call that makes room sees the same vector, and the fast loop is entered again behind each of them."""
        rng = random.Random(7)
        for w in self.lanes:
            scalar, fast, more, *_ = built(w)
            for name, unit in (("push", 1), ("push32", 4), ("pushge", 1)):
                for cap, have, n in ((0, 0, 0), (0, 0, 1), (0, 0, 8), (0, 0, 9), (0, 0, 3000), (8, 8, 100), (100, 3, 97), (100, 3, 98), (64, 0, 64), (33, 1, 500), (5000, 17, 2500), (0, 0, rng.randrange(1000, 3500))):
                    data, k = bytes(rng.getrandbits(8) for _ in range(n * unit)), rng.getrandbits(8 * unit)
                    with self.subTest(loop=name, lanes=w, cap=cap, n=n):
                        want = pushed(scalar, name, cap, have, data, k, unit)
                        self.assertEqual(pushed(fast, name, cap, have, data, k, unit), want)
                        self.assertEqual(pushed(more, name, cap, have, data, k, unit), want)
                        self.assertEqual((want[0], want[4]), (0, have + n))
                        self.assertEqual(want[5], bytes(i & 255 for i in range(have * unit)) + packed([x ^ k for x in memoryview(data).cast("B" if unit == 1 else "I")], 8 * unit))
                        if n >= 1000:  # all but the first few turns and those at the ends
                            self.assertGreater(blocks(more) * w, n - (want[2] + 1) * w - 8 * w)

    def test_no_calls_in_the_fast_loop(self):
        for w in self.lanes[:1]:
            found, _, folder = planned("text", module(*MAIN.values()), w)
            now, _ = lowered(folder, found)
            for f in re.findall(r"^define [^@]*@(\w+)\(", now, re.M):
                a, b = body_of(now, f)
                inner = [x for x in re.split(r"\n(?=[\w.]+:)", now[a:b]) if re.match(r"evis\.(fast|back|go|act)\d*:", x)]
                self.assertTrue(inner, f)
                for x in inner:
                    self.assertNotRegex(x, r"\binvoke\b|landingpad|@quux|@frob|unreachable", f)


class Runs4(Runs, unittest.TestCase):
    lanes = (4,)


class Runs8(Runs, unittest.TestCase):
    lanes = (8,)


class Runs16(Runs, unittest.TestCase):
    lanes = (16,)


class Runs32(Runs, unittest.TestCase):
    lanes = (32,)


ASAN = {"ASAN_OPTIONS": "detect_leaks=0:alloc_dealloc_mismatch=0:detect_container_overflow=0:halt_on_error=1", "UBSAN_OPTIONS": "halt_on_error=1:print_stacktrace=1"}


def watched():
    """(the plugin with ASan and UBSan, what `opt` needs in its environment to load it)"""
    return evis(True), {"LD_PRELOAD": run(["g++", "-print-file-name=libasan.so"]).stdout.strip(), **ASAN}


class SeveralLoops(unittest.TestCase):
    """A function with three such loops. All of them are looked at before the first one is changed, and after each change LLVM makes its Loops anew."""

    def three(self, lanes, *how):
        found, rows, folder = planned(f"several{lanes}", module(SEVERAL), lanes)
        self.assertEqual(len(found), 3, [(r["function"], r["why"]) for r in rows])
        now, log = lowered(folder, found, least, *how)
        self.assertEqual([(x["action"], x["why"]) for x in log], [("lowered", "")] * 3)
        self.assertEqual(len(re.findall(r"^evis\.fast\d*:", now, re.M)), 3)
        return folder, now

    def test_they_run(self):
        rng = random.Random(8)
        for w in (8, 32):
            folder, now = self.three(w)
            scalar, fast = library(folder, "scalar", (folder / "in.ll").read_text(), "verify"), library(folder, "fast", counted(now), "default<O3>")
            for n in (0, 1, w - 1, w, w + 1, 2 * w, 65, 200):
                for which in (None, 1, 2, 3) if n else (None,):
                    for bad in {0, n // 2, n - 1} if which else (None,):
                        k = 7
                        s, t = [rng.randrange(248) for _ in range(n)], [rng.choice((5, 76, 78, 240)) for _ in range(n)]
                        if which == 1:
                            s[bad] = 251
                        elif which:
                            t[bad] = 77 if which == 2 else 252
                        # the arguments that are memory share the four arenas in this order
                        arguments = [b"\xA5" * n, b"\xA5" * n, packed(s, 8), packed(t, 8), k, n]
                        want, got = called(scalar, "several", arguments), called(fast, "several", arguments)
                        with self.subTest(lanes=w, n=n, loop=which, turn=bad):
                            self.assertEqual(want[:2], (1, (bad, 20 + which)) if which else (0, (0, 0)))
                            self.assertEqual(got[:4], want[:4])
                            self.assertTrue(got[4] == want[4], "other memory")
                            if n >= 2 * w and which is None:
                                self.assertGreaterEqual(blocks(fast), 3)

    def test_the_plugin_with_asan(self):
        """What is known about the second loop must not point to anything that is gone when the first one has been lowered."""
        for w in (8, 32):
            _, now = self.three(w)
            _, same = self.three(w, *watched())
            code = lambda text: [x for x in text.splitlines() if not x.startswith(("; ModuleID", "source_filename"))]  # those name the folder  # noqa: E731
            self.assertEqual(code(now), code(same))


class Plans(unittest.TestCase):
    def test_what_is_worth_it(self):
        contracts, survey = look("worth", module(*ALL.values()))
        found, evidence, rows = coldexit_planner.make(contracts, survey)
        why = {r["function"]: r["why"] for r in rows}
        self.assertEqual({f for f, x in why.items() if "vectorizes" in x}, {r["function"] for r in rows} & {"checked", "slice", "masked"}, why)
        self.assertEqual({c.function for c in found}, {f for f, x in why.items() if not x})
        self.assertEqual({f for f, x in why.items() if x == "not cheaper"}, {"table8", "table32", "index64", "mayalias"}, why)  # hardly anything but a lookup
        self.assertGreaterEqual(len(found), 10, why)
        for c in found:
            self.assertEqual((c.engine, c.kind, c.plan_kind, c.params["cold"]), ("evis_vec", "lanes", "vec_lanes", 1))
            self.assertGreaterEqual(c.params["min"], max(16, 2 * c.params["lanes"], 2 * c.cost.breakeven))
            self.assertLess(c.cost.kernel_uops_per_turn, c.cost.scalar_uops_per_turn)
            self.assertIn(c.proof_id, evidence)
        # A panic is an error. But `rare` calls something and goes on: nobody knows how often, and the arbiter wants such loops to begin slowly.
        self.assertEqual({c.function for c in found if c.loop.data_dependent_exit}, {"rare"})
        result = arbiter.arbitrate(found)
        self.assertEqual({d.candidate.function: d.reason for d in result.decisions if d not in result.accepted}.keys(), {"rare"}, [(d.candidate.function, d.reason) for d in result.decisions])
        plan, _ = arbiter.make_plan(result, kernels.evis_digest(), "0" * 64)
        self.assertEqual(plan_schema.verify_plan(plan), (True, []))

    def test_a_vector_that_grows_keeps_its_way_back(self):
        """The older planner has an entry for `push` too, one with a better score that never comes back. `merged` settles that."""
        contracts, survey = look("both", module(PUSH, ADD8))
        cold, older = coldexit_planner.make(contracts, survey)[0], vec.candidates(contracts, survey.parent, 1)
        self.assertEqual([{c.function for c in x if c.plan_kind == "vec_lanes"} for x in (cold, older)], [{"push", "add8"}] * 2)
        turns = {}
        for name, both in (("scores", [*older, *cold]), ("merged", coldexit_planner.merged(older, cold))):
            plan, _ = arbiter.make_plan(arbiter.arbitrate(both), kernels.evis_digest(), "0" * 64)
            path, out = contracts.parent / f"{name}.json", contracts.parent / f"{name}.ll"
            plan_schema.write_plan(path, plan)
            llvm("opt", f"-load-pass-plugin={evis()}", "-passes=evis-lower,verify", "-S", contracts.parent / "in.ll", "-o", out, env={"EVIS_PLAN": path})
            lib = library(contracts.parent, name, counted(out.read_text()), "default<O3>")
            pushed(lib, "push", 0, 0, bytes(3000), 7, 1)
            turns[name] = blocks(lib) * 32
        self.assertEqual(turns["scores"], 0)
        self.assertGreater(turns["merged"], 2500)

    def test_a_plan_that_says_otherwise(self):
        found, _, folder = planned("otherwise", module(TABLE8, PUSH))
        self.assertEqual([x["action"] for x in lowered(folder, found)[1]], ["lowered"] * 2)
        table = [c for c in found if c.function == "table8"]
        for change, why in ((lambda e: e["params"].update(turn_sha256="0" * 64), "not the one that was proved"), (lambda e: e["params"].update(lanes=5), "number of lanes"), (lambda e: e["params"].update(lanes=64), "number of lanes"),
                            (lambda e: e["params"].update(again=1), "no cold path that comes back"), (lambda e: e.update(ir_sha256="0" * 64), "")):
            now, log = lowered(folder, table, change)
            with self.subTest(why=why):
                self.assertEqual([x["action"] for x in log], ["skipped"])
                self.assertIn(why, log[0]["why"])
                self.assertNotIn("evis.fast", now)

    def test_command_line(self):
        contracts, survey = look("main", module(ADD32))
        plan = contracts.parent / "made.json"
        coldexit_planner.main([str(contracts), str(survey), str(plan)])
        made = json.loads(plan.read_text())
        self.assertEqual(plan_schema.verify_plan(made), (True, []))
        self.assertEqual([(e["kind"], e["params"]["cold"]) for e in made["stage2_lowering"]], [("vec_lanes", 1)])


# A program of its own that rustc compiles. Every loop runs with every place where it may panic, and says what it saw.
PROGRAM = r"""
use std::panic::{catch_unwind, AssertUnwindSafe};
#[inline(never)] pub fn checked(dst: &mut [u8], src: &[u8], n: usize) { for i in 0..n { dst[i] = src[i] ^ 0x5a; } }
#[inline(never)] pub fn add8(dst: &mut [u8], src: &[u8], k: u8) { let n = dst.len().min(src.len()); for i in 0..n { dst[i] = src[i].checked_add(k).unwrap(); } }
#[inline(never)] pub fn add32(dst: &mut [u32], a: &[u32], b: &[u32]) { let n = dst.len().min(a.len()).min(b.len()); for i in 0..n { dst[i] = a[i].checked_add(b[i]).expect("too much"); } }
#[inline(never)] pub fn table8(out: &mut [u8], idx: &[u32], tbl: &[u8]) { let n = out.len().min(idx.len()); for i in 0..n { out[i] = tbl[idx[i] as usize]; } }
#[inline(never)] pub fn table32(out: &mut [u32], idx: &[u32], tbl: &[u32]) { let n = out.len().min(idx.len()); for i in 0..n { out[i] = tbl[idx[i] as usize]; } }
#[inline(never)] pub fn push(v: &mut Vec<u8>, src: &[u8], k: u8) { for &x in src { v.push(x.rotate_left(3) ^ k); } }
#[inline(never)] pub fn push32(src: &[u32], k: u32) -> Vec<u32> { let mut v = Vec::new(); for &x in src { v.push(x ^ k); } v }
fn say(name: &str, n: usize, k: usize, r: std::thread::Result<()>, out: &dyn std::fmt::Debug) {
    let what = match r { Ok(()) => "fine".to_string(), Err(e) => e.downcast_ref::<String>().cloned().or(e.downcast_ref::<&str>().map(|x| x.to_string())).unwrap_or("?".into()) };
    println!("{name} {n} {k}: {what} {out:?}");
}
fn main() {
    std::panic::set_hook(Box::new(|x| println!("{x}"))); // the message and the line
    for n in [0usize, 1, 16, 40, 65, 200] {
        for k in [0usize, 1, 7, 8, 15, 31, 33, 64, 150, usize::MAX] {
            let some: Vec<u32> = (0..n as u32).map(|i| i.wrapping_mul(2654435761) >> 8 & 63).collect();
            let small: Vec<u8> = some.iter().map(|&x| x as u8).collect();
            let at = |bad: u32| { let mut x = some.clone(); if k < n { x[k] = bad; } x };
            let mut d = vec![0xa5u8; n]; let r = catch_unwind(AssertUnwindSafe(|| checked(&mut d, &small[..k.min(n)], n))); say("checked src", n, k, r, &d);
            let mut d = vec![0xa5u8; k.min(n)]; let r = catch_unwind(AssertUnwindSafe(|| checked(&mut d, &small, n))); say("checked dst", n, k, r, &d);
            let mut s = small.clone(); if k < n { s[k] = 250; }
            let mut d = vec![0xa5u8; n]; let r = catch_unwind(AssertUnwindSafe(|| add8(&mut d, &s, 9))); say("add8", n, k, r, &d);
            let mut d = vec![7u32; n]; let b = at(u32::MAX); let a: Vec<u32> = some.iter().map(|x| x + 1).collect(); let r = catch_unwind(AssertUnwindSafe(|| add32(&mut d, &a, &b))); say("add32", n, k, r, &d);
            let t: Vec<u8> = (0..64).map(|x| x * 3).collect(); let mut d = vec![0xa5u8; n]; let r = catch_unwind(AssertUnwindSafe(|| table8(&mut d, &at(1_000_000), &t))); say("table8", n, k, r, &d);
            let t: Vec<u32> = (0..64).map(|x| x * 30001).collect(); let mut d = vec![7u32; n]; let r = catch_unwind(AssertUnwindSafe(|| table32(&mut d, &at(64), &t))); say("table32", n, k, r, &d);
        }
        let s: Vec<u8> = (0..n * 20).map(|i| (i * 37) as u8).collect();
        let mut v = Vec::new(); push(&mut v, &s, 0x33); say("push", n, 0, Ok(()), &(&v, v.capacity()));
        let mut v = Vec::with_capacity(100); v.push(1); push(&mut v, &s, 0x34); say("push", n, 1, Ok(()), &(&v, v.capacity()));
        let s: Vec<u32> = (0..n as u32 * 20).map(|i| i * 40503).collect();
        let v = push32(&s, 0x33); say("push32", n, 0, Ok(()), &(&v, v.capacity()));
    }
}
"""


class Rust(unittest.TestCase):
    """rustc with libevis.so, and real panics"""

    def test_program(self):
        d = fresh("rust")
        (d / "in.rs").write_text(PROGRAM)
        command = ["rustc", "--edition=2021", "-Copt-level=3", "-Ctarget-cpu=x86-64-v3", "-Ccodegen-units=1", "--cap-lints=allow", d / "in.rs", "-o"]
        plugin = f"-Zllvm-plugins={evis()}"
        run([*command, d / "plain"])
        (d / "c").mkdir(), (d / "s").mkdir()
        run([*command, d / "x", plugin], {"EVIS_CONTRACT_OUT": d / "c", "EVIS_CONTRACT_MODE": "full", "EVIS_CONTRACT_FLAGS": FLAGS, "EVIS_SURVEY": d / "s", "EVIS_SURVEY_ENGINES": "vec"})
        found, _, rows = coldexit_planner.make(d / "c", d / "s/vec", None, None, "any")
        for r in rows:
            print(f"\n  {r['function'][-40:]} {r['header']}: {r.get('lanes')} lanes, {r['why'] or 'planned'}", end="")
        run([*command, d / "fast", plugin], {"EVIS_PLAN": write_plan(d / "plan.json", found, least), "EVIS_LOG": d / "log"})
        log = [json.loads(x) for x in (d / "log").read_text().splitlines()]
        self.assertEqual({x["action"] for x in log}, {"lowered"}, log)
        self.assertGreaterEqual(len(log), 5, [(r["function"], r["why"]) for r in rows])
        want, got = run([d / "plain"]).stdout, run([d / "fast"]).stdout
        self.assertTrue(want == got, "the program says something else")
        self.assertEqual(want.count("panicked at"), 6 * (0 + 1 + 5 + 7 + 8 + 9))  # loops that may panic, times the k < n
        for x in ("index out of bounds: the len is 64 but the index is 1000000", "too much", "called `Option::unwrap()` on a `None` value"):
            self.assertIn(x, got)


# With ASan in the loops: memory from malloc, and every ordinary load and store is watched. What the first phase reads goes through assembly, on
# purpose further than the array and never over the end of a page; ASan does not see those.
DRIVER = r"""
#include <stdio.h>
#include <stdlib.h>
#define two(name, ...) void name(__VA_ARGS__); void old_##name(__VA_ARGS__)
two(add8, uint8_t *, uint8_t *, uint8_t, u64); two(add32, uint32_t *, uint32_t *, uint32_t *, u64); two(table8, uint8_t *, uint32_t *, uint8_t *, u64, u64);
two(table32, uint32_t *, uint32_t *, uint32_t *, u64, u64); two(checked, uint8_t *, u64, uint8_t *, u64, u64); two(push, struct vec *, uint8_t *, uint8_t, u64);
static void *copy(void *p, u64 n) { return memcpy(malloc(n), p, n); }
#define RUN(f) (seen[0] = seen[1] = 0, setjmp(back) ? 1 : (f, 0))
#define CHECK(name, unit, ...) do { uint8_t *d = malloc(n * unit), *e = malloc(n * unit); memset(d, 165, n * unit), memset(e, 165, n * unit); \
    volatile int a = RUN(name((void *)d, __VA_ARGS__)); u64 x = seen[0], y = seen[1]; volatile int b = RUN(old_##name((void *)e, __VA_ARGS__)); \
    if (a != b || x != seen[0] || y != seen[1] || memcmp(d, e, n * unit)) { printf("%s differs\n", #name); exit(1); } free(d), free(e); total += 1 + a; } while (0)
int main(void) {
  static u64 total;
  for (volatile unsigned round = 0; round < 3000; ++round) {
    volatile u64 n = 1 + rand() % 300, bad = rand() % 3 ? rand() % n : n, size = 1 + rand() % 100;
    uint8_t *volatile s = malloc(n), *volatile t = malloc(size); uint32_t *volatile p = malloc(4 * n), *volatile q = malloc(4 * n), *volatile i = malloc(4 * n), *volatile u = malloc(4 * size);
    for (u64 k = 0; k < n; ++k) s[k] = rand() % 200, p[k] = rand() / 2, q[k] = rand() / 2, i[k] = rand() % size;
    for (u64 k = 0; k < size; ++k) t[k] = rand(), u[k] = rand();
    CHECK(checked, 1, bad, s, n, n); CHECK(checked, 1, n, s, bad, n);
    if (bad < n) s[bad] = 255, p[bad] = ~0u, q[bad] = 1, i[bad] = rand() % 2 ? size : 1000000;
    CHECK(add8, 1, s, 50, n); CHECK(add32, 4, p, q, n); CHECK(table8, 1, i, t, size, n); CHECK(table32, 4, i, u, size, n);
    struct vec v = {size, copy(t, size), size / 2}, w = {size, copy(t, size), size / 2};
    push(&v, s, 7, n), old_push(&w, s, 7, n);
    if (v.len != w.len || v.cap != w.cap || memcmp(v.ptr, w.ptr, v.len)) { printf("push differs\n"); exit(1); }
    free(s), free(t), free(p), free(q), free(i), free(u);
  }
  printf("all good, %lu\n", (unsigned long)total);
}
"""


class Sanitized(unittest.TestCase):
    """AddressSanitizer and UndefinedBehaviorSanitizer, in the plugin and in the loops"""

    def test_the_plugin(self):
        so, env = watched()
        text = module(*ALL.values())
        contracts, survey = look("asan", text, so, env)
        found, _, rows = coldexit_planner.make(contracts, survey, None, None, 8)
        self.assertEqual({c.function for c in found}, set(ALL), [(r["function"], r["why"]) for r in rows])
        now, log = lowered(contracts.parent, found, least, so, env)
        self.assertEqual([x["action"] for x in log], ["lowered"] * len(ALL))
        _, other = look("noasan", text)  # and it does the same as the one without
        for f in ("cold", "coldexit/*.ll"):
            self.assertEqual(*[[x.read_text() for x in d.glob(f)] for d in (survey, other)])

    def test_the_loops(self):
        for w in (8, 32):
            found, _, folder = planned(f"driver{w}", module(*MAIN.values()), w)
            now, log = lowered(folder, found, least)
            self.assertEqual([x["action"] for x in log], ["lowered"] * len(MAIN))
            (folder / "fast.ll").write_text(re.sub(r"^(attributes #\d+ = \{ (?:uwtable|nounwind) )", r"\1sanitize_address ", now, flags=re.M))
            (folder / "old.ll").write_text(re.sub(rf"@({'|'.join(MAIN)})\(", r"@old_\1(", (folder / "in.ll").read_text()))
            llvm("opt", "-passes=default<O3>,asan", folder / "fast.ll", "-o", folder / "fast.bc")
            for x in ("fast.bc", "old.ll"):
                llvm("llc", "-O2", "-relocation-model=pic", "-filetype=obj", folder / x, "-o", folder / f"{x}.o")
            self.assertIn("__asan_report_load", run(["nm", folder / "fast.bc.o"]).stdout)
            (folder / "driver.c").write_text(HELPER.replace("room(cap * unit)", "malloc(cap * unit)") .replace("#include <setjmp.h>", "#include <setjmp.h>\n#include <stdlib.h>") + DRIVER)
            run(["gcc", "-O1", "-g", "-w", "-fsanitize=address,undefined", "-fno-sanitize-recover=undefined", folder / "driver.c", folder / "fast.bc.o", folder / "old.ll.o", "-o", folder / "driver"])
            r = run([folder / "driver"], {"ASAN_OPTIONS": "detect_leaks=0"})
            self.assertIn("all good", r.stdout)


if __name__ == "__main__":
    unittest.main()

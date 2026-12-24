#!/usr/bin/env python3
"""Tests of numbers with a variable length in Engine B: `evis_seq_varint.cpp`, `varint_proofs.py`, `varint_planner.py`.

    /home/micah/work/pare-ood/pare_slot.py --slots 1 -- python3 -B tools/test_evis_seq_varint.py [Class ...]
    /home/micah/work/pare-ood/pare_slot.py --slots 1 -- python3 -B tools/test_evis_seq_varint.py --bench

SANITIZE=1 runs all of it with a plugin that has ASan and UBSan. EVIS_NO_PROOF_CACHE=1 proves everything again.
The plugin comes from a copy of the sources under target/, with `GLUE` in it: that is what WG-G.1 has to add to the files of others.
"""
import ctypes
import dataclasses
import functools
import json
import mmap
import os
import random
import re
import subprocess
import sys
import time
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))

from evis_opt import plan_schema, types  # noqa: E402

NEW, BEFORE = "seq_varint_decode", "seq_hex_encode"
if NEW not in plan_schema.TIE_BREAK:  # what WG-G.1 writes into plan_schema.py and types.py. arbiter.py reads it when it is imported
    at = plan_schema.TIE_BREAK.index(BEFORE) + 1
    plan_schema.TIE_BREAK = (*plan_schema.TIE_BREAK[:at], NEW, *plan_schema.TIE_BREAK[at:])
    plan_schema.KINDS["seq"].add(NEW)
    types.PLACES["evis_seq", "varint_decode"] = ("stage2_lowering", "seq", NEW)

from evis_opt import arbiter  # noqa: E402
from pare_contract import region as regions  # noqa: E402
from pare_opt_x86 import kernels, varint_planner, varint_proofs  # noqa: E402
from pare_x86_core import elf, solver  # noqa: E402

ASAN = os.environ.get("SANITIZE") == "1"
BASE, PLUGIN = ROOT / "target/wg-t4b-test", ROOT / "llvm-plugin"
SYSROOT = subprocess.run(["rustc", "--print", "sysroot"], capture_output=True, text=True).stdout.strip()
LLVM = varint_proofs.proofs.LLVM
once = functools.lru_cache(None)

# (file, a line that is there once, what stands there afterwards)
GLUE = [
    ("evis/evis_seq.cpp", "bool lowerParserBits(LoopSite &S);", "bool lowerVarint(LoopSite &S);                                                                       // evis_seq_varint.cpp\n"
     "json::Array surveyVarint(Function &F);\nvoid emitVarintKernels(Module &M);\nbool lowerParserBits(LoopSite &S);"),
    ("evis/evis_seq.cpp", "    Done = detail::lowerParserBits(S);\n", "    Done = detail::lowerParserBits(S);\n  else if (E.Kind == \"seq_varint_decode\")\n    Done = detail::lowerVarint(S);\n"),
    ("evis/evis_seq.cpp", "  if (!Back.empty()) // else there is nothing to plan in it\n    Functions[F.getName().str()] = FP.own(F);\n",
     "  if (Back.empty()) // there is nothing to plan in it\n    return;\n  Functions[F.getName().str()] = FP.own(F);\n  if (json::Array Found = detail::surveyVarint(F); !Found.empty())\n    Varint[F.getName().str()] = std::move(Found);\n"),
    ("evis/evis_seq.cpp", '{"holes", std::move(Holes)}});', '{"holes", std::move(Holes)}, {"varint", std::move(Varint)}});'),
    ("evis/evis_seq.cpp", "Holes = json::Object(), Parsers = json::Object();", "Holes = json::Object(), Parsers = json::Object(), Varint = json::Object();"),
    ("evis/evis_seq.cpp", "  detail::emitParserKernels(M);\n", "  detail::emitParserKernels(M);\n  detail::emitVarintKernels(M);\n"),
    ("evis/evis_seq.h", '  llvm::json::Object Parsers;       // name -> {"ir", "loops", "refused"}\n',
     '  llvm::json::Object Parsers;       // name -> {"ir", "loops", "refused"}\n  llvm::json::Object Varint;        // name -> [{"header", "form", "load", "sink", "width"}]\n'),
    ("evis/evis_plan.cpp", '"seq_hex_encode", ', '"seq_hex_encode", "seq_varint_decode", '),
]


def run(cmd, env=None, ok=True, **kw):
    clean = {k: v for k, v in os.environ.items() if not k.startswith(("PARE_", "EVIS_")) and k not in ("RUSTFLAGS", "SANITIZE")}
    r = subprocess.run([str(x) for x in cmd], env={**clean, **{k: str(v) for k, v in (env or {}).items()}}, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=600, **kw)
    if ok and r.returncode:
        raise AssertionError(f"{' '.join(map(str, cmd))[:400]}\n{r.stderr[-3000:]}")
    return r


@once
def watched():
    """What a process needs that loads a plugin with ASan"""
    if not ASAN:
        return {}
    return {"LD_PRELOAD": " ".join(run(["gcc", f"-print-file-name={x}"]).stdout.strip() for x in ("libasan.so", "libubsan.so")),
            "ASAN_OPTIONS": "detect_leaks=0:alloc_dealloc_mismatch=0", "UBSAN_OPTIONS": "print_stacktrace=1:halt_on_error=1"}


@once
def evis():
    """libevis.so with every file of this checkout and `GLUE`"""
    here = BASE / "tree/llvm-plugin"
    files = {str(f.relative_to(PLUGIN)): f.read_bytes() for d in ("evis", "src", "include") for f in (PLUGIN / d).iterdir() if f.is_file()}
    files |= {f: (PLUGIN / f).read_bytes() for f in ("build_evis.sh", "fetch_headers.sh")}
    for name, old, new in GLUE:
        text = files[name].decode()
        if new not in text:  # it is not there yet
            if text.count(old) != 1:
                raise AssertionError(f"{name} has changed: {old!r} stands there {text.count(old)} times")
            files[name] = text.replace(old, new).encode()
    for f, b in files.items():
        if not (here / f).exists() or (here / f).read_bytes() != b:
            (here / f).parent.mkdir(parents=True, exist_ok=True)
            (here / f).write_bytes(b)
            (here / f).chmod(0o755 if f.endswith(".sh") else 0o644)
    r = run(["bash", here / "build_evis.sh", BASE], {"EVIS_BUILD_JOBS": os.environ.get("EVIS_WORKERS", "1"), "SANITIZE": int(ASAN)}, ok=False)
    if r.returncode or "warning" in r.stderr:
        raise AssertionError(r.stderr[-4000:])
    return Path(r.stdout.split()[-1])


# -- the loops ----------------------------------------------------------------------------------------------------------------------

# All of them: f(input, its bytes, output, its places, &how far it got) -> numbers or their sum. A number of too many bytes or without an end stops the loop.
HEAD = """#![crate_type = "cdylib"]
#![allow(clippy::all)]
use core::slice::{from_raw_parts as sl, from_raw_parts_mut as slm};
"""
LOOPS = {
    "nested_store": """
    let (x, out) = (sl(p, len), slm(q, m));
    let (mut i, mut n) = (0usize, 0usize);
    'all: while n < out.len() {
        let (mut v, mut s, mut j) = (0 as T, 0u32, i);
        loop {
            if j >= x.len() { break 'all; }
            let b = x[j];
            j += 1;
            v |= ((b & 0x7f) as T).wrapping_shl(s);
            if b & 0x80 == 0 { break; }
            s += 7;
        }
        out[n] = v;
        n += 1;
        i = j;
    }
    *at = i;
    n as u64""",
    "nested_raw": """
    let mut c = p;
    for i in 0..m {
        let (mut v, mut s) = (0 as T, 0u32);
        loop {
            let b = *c;
            c = c.add(1);
            v |= ((b & 0x7f) as T).wrapping_shl(s);
            if b & 0x80 == 0 { break; }
            s += 7;
        }
        *q.add(i) = v;
    }
    *at = c as usize - p as usize;
    m as u64""",
    "nested_add": """
    let x = sl(p, len);
    let (mut i, mut t) = (0usize, 0 as T);
    'all: while i < x.len() {
        let (mut v, mut s, mut j) = (0 as T, 0u32, i);
        loop {
            if j >= x.len() { break 'all; }
            let b = x[j];
            j += 1;
            v |= ((b & 0x7f) as T).wrapping_shl(s);
            if b & 0x80 == 0 { break; }
            s += 7;
        }
        t = t.wrapping_add(v);
        i = j;
    }
    *at = i;
    t as u64""",
    "flat_take": """
    let (mut x, out) = (sl(p, len), slm(q, m));
    let mut n = 0usize;
    while n < out.len() {
        match one(x) {
            Some((v, k)) => { out[n] = v; n += 1; x = &x[k..]; }
            None => break,
        }
    }
    *at = x.as_ptr() as usize - p as usize;
    n as u64""",
    "flat_add": """
    let x = sl(p, len);
    let (mut i, mut t) = (0usize, 0 as T);
    while i < x.len() {
        match one(&x[i..]) {
            Some((v, k)) => { t = t.wrapping_add(v); i += k; }
            None => break,
        }
    }
    *at = i;
    t as u64""",
}
# Every byte with a branch of its own, as a careful program has it
LOOPS["flat_store"] = """
    let (x, out) = (sl(p, len), slm(q, m));
    let (mut i, mut n) = (0usize, 0usize);
    'all: while n < out.len() {
        let mut v = 0 as T;
        let k = 'one: {
@BYTES@            break 'all;
        };
        out[n] = v;
        n += 1;
        i += k;
    }
    *at = i;
    n as u64"""
LOOPS["nested_xor"] = LOOPS["nested_add"].replace("t.wrapping_add(v)", "t ^ v")
LOOPS["flat_xor"] = LOOPS["flat_add"].replace("t.wrapping_add(v)", "t ^ v")
SINK = {"store": "decode_u{w}", "raw": "decode_u{w}", "take": "decode_u{w}", "add": "sum_add", "xor": "sum_xor"}
NAMES = [f"{name}_{w}" for name in LOOPS for w in (32, 64)]


def function(name, body, w, attributes=""):
    """One loop as a function of a program. `one` is a number of at most 5 or 10 bytes, written as people write it."""
    one = f"""
    #[inline(always)]
    fn one(x: &[u8]) -> Option<(T, usize)> {{
        let mut v = 0 as T;
        for (i, b) in x.iter().copied().enumerate().take({5 if w == 32 else 10}) {{
            v |= ((b & 0x7f) as T) << (7 * i);
            if b & 0x80 == 0 {{ return Some((v, i + 1)); }}
        }}
        None
    }}""" if "one(" in body else ""
    body = body.replace("@BYTES@", "".join(f"            if i + {t} >= x.len() {{ break 'all; }}\n            v |= ((x[i + {t}] & 0x7f) as T) << {7 * t};\n            if x[i + {t}] < 0x80 {{ break 'one {t + 1}; }}\n" for t in range(5 if w == 32 else 10)))
    return f"""{attributes}
#[no_mangle]
pub unsafe extern "C" fn {name}_{w}(p: *const u8, len: usize, q: *mut u{w}, m: usize, at: *mut usize) -> u64 {{
    let _ = (len, q, m);
    type T = u{w};{one}{body}
}}
"""


def program():
    return HEAD + "".join(function(name, body, w) for name, body in LOOPS.items() for w in (32, 64))


# Loops that look much the same and do something else. What they do has to stay, whatever is made of them.
OTHERS = {
    "high_first": LOOPS["nested_store"].replace("v |= ((b & 0x7f) as T).wrapping_shl(s);", "v = v << 7 | (b & 0x7f) as T;"),
    "other_sense": LOOPS["nested_store"].replace("if b & 0x80 == 0 { break; }", "if b & 0x80 != 0 { break; }"),
    "six_bits": LOOPS["nested_store"].replace("b & 0x7f", "b & 0x3f"),
    "steps_of_eight": LOOPS["nested_store"].replace("s += 7", "s += 8"),
    "zigzag": LOOPS["nested_store"].replace("out[n] = v;", "out[n] = (v >> 1) ^ (0 as T).wrapping_sub(v & 1);"),
    "differences": LOOPS["nested_store"].replace("out[n] = v;", "out[n] = if n > 0 { out[n - 1].wrapping_add(v) } else { v };"),
    "every_other": LOOPS["nested_store"].replace("out[n] = v;\n        n += 1;", "out[n] = v;\n        n += 2;"),
    "ends_at_zero": LOOPS["nested_store"].replace("out[n] = v;", "if v == 0 { break; }\n        out[n] = v;"),
    "product": LOOPS["nested_add"].replace("t.wrapping_add(v)", "t.wrapping_mul(v | 1)").replace("(0usize, 0 as T);", "(0usize, 3 as T);"),
    "stored_and_summed": LOOPS["nested_store"].replace("out[n] = v;", "out[n] = v;\n        t = t.wrapping_add(v);").replace("let (mut i", "let mut t = 0 as T;\n    let (mut i").replace("n as u64", "n as u64 ^ t as u64"),
    "drops_four": LOOPS["flat_store"].replace("out[n] = v;", "if k < 4 { out[n] = v; }"),
    "two_sums": LOOPS["nested_add"].replace("t = t.wrapping_add(v);", "t = t.wrapping_add(v);\n        u = u.wrapping_add(v);").replace("let (mut i", "let mut u = 100 as T;\n    let (mut i").replace("t as u64", "t as u64 ^ (u as u64) << 1"),
    "until_a_sum": LOOPS["nested_add"].replace("while i < x.len()", "while i < x.len() && t < 1000"),
    "only_the_last": LOOPS["nested_add"].replace("while i < x.len()", "while i < x.len() && t == 0").replace("t = t.wrapping_add(v)", "t = v"),
}


def flat_ir(name, w, test, body, carried=""):
    """One turn over a number of one to four bytes in LLVM IR, exactly as it stands here: rustc would turn the loop around and test the sum it has just made, and then
    the bits of the number are in the test. `test` defines %more, `body` uses the number %v, its size %k and what the header has: %i, %n and `carried`."""
    steps = "".join(f"""b{t}:
  %j{t} = add i64 %i, {t}
  %c{t} = icmp ult i64 %j{t}, %len
  br i1 %c{t}, label %r{t}, label %out
r{t}:
  %p{t} = getelementptr i8, ptr %x, i64 %j{t}
  %y{t} = load i8, ptr %p{t}, align 1, !noundef !0
  %l{t} = and i8 %y{t}, 127
  %z{t} = zext i8 %l{t} to i{w}
  %s{t} = shl i{w} %z{t}, {7 * t}
  %v{t} = or i{w} {f'%v{t - 1}' if t else 0}, %s{t}
  %e{t} = icmp sgt i8 %y{t}, -1
  br i1 %e{t}, label %have, label %{f'b{t + 1}' if t < 3 else 'out'}
""" for t in range(4))
    of = lambda what: ", ".join(f"[ {what.format(t=t, size=t + 1)}, %r{t} ]" for t in range(4))  # noqa: E731
    return f"""define i64 @{name}_{w}(ptr noalias noundef %x, i64 noundef %len, ptr noalias noundef %q, i64 noundef %m) {{
start:
  br label %loop
loop:
  %i = phi i64 [ 0, %start ], [ %i.on, %next ]
  %n = phi i64 [ 0, %start ], [ %n.on, %next ]
{carried}{test}  br i1 %more, label %b0, label %out
{steps}have:
  %v = phi i{w} {of("%v{t}")}
  %k = phi i64 {of("{size}")}
  %wide = {f"zext i{w} %v to i64" if w < 64 else "or i64 %v, 0"}
{body}  br label %next
next:
  %i.on = add i64 %i, %k
  %n.on = add i64 %n, 1
  br label %loop
out:
  ret i64 %i
}}
"""


PLACES, STORED = "  %more = icmp ult i64 %n, %m\n", "  %to = getelementptr i{w}, ptr %q, i64 %n\n  store i{w} {what}, ptr %to, align 1\n"
SUM, ADDED = "  %t = phi i{w} [ 0, %start ], [ %t.on, %next ]\n", "  %t.on = add i{w} %t, %v\n"
# {name: (test, what stands in the header, body, why this is no kernel of ours, or what it is)}
BY_HAND = {
    "store": (PLACES, "", STORED, "decode_u{w}"),
    "add": (PLACES, SUM, ADDED, "sum_add"),
    "xor": (PLACES, SUM, ADDED.replace("add", "xor"), "sum_xor"),
    # P0-1: numbers of one size go nowhere
    **{f"drops_{size}": (PLACES, "", f"  %has = icmp eq i64 %k, {size}\n  br i1 %has, label %next, label %put\nput:\n" + STORED, "goes to no place") for size in (1, 2, 4)},
    "adds_no_3": (PLACES, SUM, "  %has = icmp eq i64 %k, 3\n  %w = select i1 %has, i{w} 0, i{w} %v\n  %t.on = add i{w} %t, %w\n", "goes to no place"),
    "add_or_xor": (PLACES, SUM, "  %has = icmp eq i64 %k, 3\n  %a = add i{w} %t, %v\n  %b = xor i{w} %t, %v\n  %t.on = select i1 %has, i{w} %a, i{w} %b\n", "neither with the bytes nor with the numbers"),
    # P0-2: more than one sum, and a pointer
    "two_sums": (PLACES, SUM + SUM.replace("%t", "%u").replace("[ 0,", "[ 100,"), ADDED + ADDED.replace("%t", "%u"), "to more than one"),
    "sum_and_xor": (PLACES, SUM + SUM.replace("%t", "%u"), ADDED + ADDED.replace("%t", "%u").replace("add", "xor"), "to more than one"),
    "sum_by_turns": (PLACES, SUM + SUM.replace("%t", "%u"), "  %has = icmp eq i64 %k, 3\n  %a = select i1 %has, i{w} 0, i{w} %v\n  %b = select i1 %has, i{w} %v, i{w} 0\n  %t.on = add i{w} %t, %a\n  %u.on = add i{w} %u, %b\n", "neither with the bytes nor with the numbers"),
    "moves_a_pointer": (PLACES, "  %t = phi ptr [ %q, %start ], [ %t.on, %next ]\n", "  %t.on = getelementptr i8, ptr %t, i64 %wide\n", "a pointer that a number moves"),
    # P0-3: a test that the numbers have a part in, or one that hides what the turn does
    "until_a_sum": ("  %a = icmp ult i64 %n, %m\n  %b = icmp ult i{w} %t, 1000\n  %more = and i1 %a, %b\n", SUM, ADDED, "the sum decides whether the loop ends"),
    "only_the_last": ("  %a = icmp ult i64 %n, %m\n  %b = icmp eq i{w} %t, 0\n  %more = and i1 %a, %b\n", SUM, "  %t.on = add i{w} %v, 0\n", "neither a counter"),
    "once": ("  %more = icmp ult i64 %n, 1\n", "", "  %nw = trunc i64 %n to i{w}\n  %a = mul i{w} %nw, 999\n  %b = add i{w} %v, %a\n".replace("trunc i64 %n to i{w}", "{cut}") + STORED.replace("{what}", "%b"), "something else than the number"),
    "one_turn": ("  %more = icmp ult i64 %n, 1\n", "", STORED, "no two turns"),
}


def by_hand():
    texts = []
    for name, (test, carried, body, _) in BY_HAND.items():
        for w in (32, 64):
            fill = lambda x, w=w: x.replace("{w}", str(w)).replace("{what}", "%v").replace("{cut}", "trunc i64 %n to i32" if w == 32 else "or i64 %n, 0")  # noqa: E731
            texts.append(flat_ir(name, w, fill(test), fill(body), fill(carried)))
    return 'target triple = "x86_64-unknown-linux-gnu"\n' + "\n".join(texts) + "\n!0 = !{}\n"


def others():
    return HEAD + "".join(function(name, body, w) for name, body in OTHERS.items() for w in (32, 64))


# -- from a program to loops that this processor runs ----------------------------------------------------------------------------------

WORK = BASE / f"work-{os.getpid()}"
FLAGS = ["--edition=2021", "-C", "opt-level=3", "-C", "codegen-units=1", "-C", "panic=abort"]
AVX2 = ("-C", "target-cpu=x86-64-v3")


class Built:
    """A program compiled three times: with LLVM alone, to look at it, and with a plan"""

    def __init__(self, name, text, target=AVX2):
        self.dir, self.target, self.n = WORK / name, target, 0
        self.dir.mkdir(parents=True)
        self.source = self.dir / "loops.rs"
        self.source.write_text(text)

    def rustc(self, out, *args, env=None):
        """`env`: with the plugin"""
        if env is not None and ASAN:
            return self.sanitized(out, args, env)
        plugin = [f"-Zllvm-plugins={evis()}"] if env is not None else []
        run(["rustc", *FLAGS, *self.target, *plugin, *args, self.source, "-o", self.dir / out], env)
        return self.dir / out

    def sanitized(self, out, args, env):
        """The same in steps. rustc has an allocator of its own and does not even start with ASan in front, so the plugin runs in `opt`"""
        lib, at = {"LD_LIBRARY_PATH": f"{SYSROOT}/lib"}, self.dir / out
        run(["rustc", *FLAGS, *self.target, *args, "-Cno-prepopulate-passes", "--emit=llvm-ir", self.source, "-o", f"{at}.ll"])
        r = run([LLVM / "opt", f"-load-pass-plugin={evis()}", "-passes=default<O3>", f"{at}.ll", "-o", f"{at}.bc"], {**lib, **env, **watched()})
        if "runtime error:" in r.stderr or "AddressSanitizer" in r.stderr:
            raise AssertionError(r.stderr[-3000:])
        run([LLVM / "llc", "-O3", "-relocation-model=pic", "-filetype=obj", f"{at}.bc", "-o", f"{at}.o"], lib)
        # What a failed bounds check calls is in Rust's library, which only rustc can link. No test lets one fail
        missing = [x.split()[-1] for x in run(["nm", "-u", f"{at}.o"]).stdout.splitlines()]
        Path(f"{at}.c").write_text("void abort(void);\n" + "".join(f"void {x}(void) {{ abort(); }}\n" for x in missing if x.startswith("_R") or x.startswith("_ZN")))
        run(["gcc", "-shared", "-fPIC", f"{at}.o", f"{at}.c", "-o", at])
        return at

    @functools.cached_property
    def scalar(self):
        return ctypes.CDLL(str(self.rustc("scalar.so")))

    @functools.cached_property
    def looked(self):
        """(contracts, survey)"""
        out = self.dir / "contracts", self.dir / "survey"
        for d in out:
            d.mkdir()
        self.rustc("looked.so", env={"EVIS_ENGINES": "contract,seq", "EVIS_CONTRACT_OUT": out[0], "EVIS_CONTRACT_MODE": "full", "EVIS_CONTRACT_FLAGS": "calls,undef,float,blocks,text", "EVIS_SURVEY": out[1]})
        found = {f.parent for f in out[1].rglob("*.json") if "varint" in json.loads(f.read_text())}
        if len(found) != 1:
            raise AssertionError(f"surveys of this engine in {found or 'no folder'}")
        return out[0], found.pop()

    @functools.cached_property
    def planned(self):
        """(candidates, evidence, rows)"""
        return varint_planner.make(*self.looked)

    def lowered(self, entries, *args):
        """(the file, what the plugin says about each entry)"""
        self.n += 1
        plan, log = self.dir / f"plan{self.n}.json", self.dir / f"log{self.n}"
        plan_schema.write_plan(plan, plan_schema.build_plan({"stage2_lowering": entries}, "0" * 64, kernels.evis_digest()))
        out = self.rustc(f"fast{self.n}.so", *args, env={"EVIS_PLAN": plan, "EVIS_LOG": log})
        return out, [json.loads(x) for x in log.read_text().splitlines()] if log.exists() else []

    @functools.cached_property
    def fast(self):
        out, said = self.lowered(varint_planner.entries(self.planned[0]))
        return ctypes.CDLL(str(out)), out, said


@once
def built():
    return Built("loops", program())


# -- running them -------------------------------------------------------------------------------------------------------------------------

PAGE = mmap.PAGESIZE
CANARY = 0xA5


class Arena:
    """Memory between two pages that nobody may touch: an access before the first or behind the last byte stops the process"""

    def __init__(self, pages=4):
        self.map = mmap.mmap(-1, (pages + 2) * PAGE)
        start = ctypes.addressof(ctypes.c_char.from_buffer(self.map))
        self.at, self.size = start + PAGE, pages * PAGE
        self.end = self.at + self.size
        libc = ctypes.CDLL(None, use_errno=True)
        libc.mprotect.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        for page in (start, self.end):
            if libc.mprotect(page, PAGE, 0):
                raise OSError(ctypes.get_errno(), "mprotect")


@once
def arenas():
    return Arena(), Arena(8)


def split(name):
    kind, w = name.rsplit("_", 1)
    return kind, int(w)


def call(lib, name, data, places, behind=0, front=False):
    """(result, how far it got, all of the output with what stands in front of it and behind). Input and output end at a page that nobody may touch, or `behind`
    bytes before. `front`: they begin where such a page ends."""
    (into, out), w = arenas(), split(name)[1] // 8
    p = into.at + behind if front else into.end - len(data) - behind
    q = out.at + behind * w if front else out.end - places * w - behind * w
    ctypes.memmove(p, bytes(data), len(data))
    around = min(64, q - out.at), min(64, out.end - q - places * w)
    ctypes.memset(q - around[0], CANARY, sum(around) + places * w)
    at = ctypes.c_size_t(0)
    f = getattr(lib, name)
    f.restype, f.argtypes = ctypes.c_uint64, [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
    got = f(p, len(data), q, places, ctypes.byref(at))
    if ctypes.string_at(p, len(data)) != bytes(data):
        raise AssertionError(f"{name} writes to its input")
    return got, at.value, ctypes.string_at(q - around[0], sum(around) + places * w), around[0]


def number(rng, size):
    """One that takes `size` bytes. The extreme ones come up more often than the others."""
    bits = [rng.choice((0, 0x7F, 1, 0x40, rng.getrandbits(7), rng.getrandbits(7))) for _ in range(size)]
    return bytes([b | 0x80 for b in bits[:-1]] + bits[-1:])


def spec(name, data, places):
    """What the loop says it does, in Python: (result, how far it got, numbers)"""
    kind, w = split(name)
    most, mask = (5 if w == 32 else 10) if kind.startswith("flat") else 1 << 30, (1 << w) - 1
    i, out, total = 0, [], 0
    stores = SINK[kind.split("_")[1]].startswith("decode")
    while len(out) < places if stores else i < len(data):
        v = size = 0
        while True:
            if i + size >= len(data) or size == most:
                size = None
                break
            b = data[i + size]
            v |= (b & 0x7F) << 7 * size % w & mask  # a shift by the width and more takes what is left of it by the width
            size += 1
            if b < 0x80:
                break
        if size is None:
            break
        out.append(v)
        total = total + v & mask if kind.endswith("add") else total ^ v
        i += size
    return (len(out) if stores else total), i, out if stores else []


def cases(rng, kind, many=40):
    """(name, input, numbers in it that are complete) of all sorts. `raw` has no end of its input, so all of its numbers have to be complete."""
    for m in range(256):  # every mask of continuation bits, in front, and once more where the kernel gets it in the second round
        low = [rng.getrandbits(7) for _ in range(8)]
        eight = bytes(x | (m >> i & 1) << 7 for i, x in enumerate(low))
        tail = b"".join(number(rng, rng.randint(1, 4)) for _ in range(20))
        yield f"mask {m:#04x}", eight + number(rng, 1) + tail
        if not m & 0x80:
            yield f"mask {m:#04x} behind others", number(rng, 2) * 4 + eight + tail
    for sizes in ((1,), (2,), (3,), (4,), (5,), (10,), (1, 2), (3, 4), (1, 2, 3, 4), (1, 1, 1, 1, 1, 1, 1, 5), (1, 2, 3, 4, 5, 10), (4, 10)):
        for n in (0, 1, 3, 4, 5, 15, 16, 17, 33, 100):
            yield f"{n} of {sizes}", b"".join(number(rng, rng.choice(sizes)) for _ in range(n))
    for k in range(many):
        whole = b"".join(number(rng, rng.choice((1, 1, 2, 3, 4, 4))) for _ in range(rng.randint(5, 60)))
        yield f"cut off {k}", whole[:-1] if kind == "raw" and whole[-2] < 0x80 else whole + number(rng, 3) if kind == "raw" else whole + bytes([0x80 | rng.getrandbits(7)] * rng.randint(1, 3))
        if kind != "raw":
            yield f"never ends {k}", whole + b"\xff" * rng.randint(4, 40)
            yield f"anything {k}", rng.randbytes(rng.randint(1, 90))


def complete(data):
    return sum(b < 0x80 for b in data)


def compare(test, scalar, fast, names, seed, many=40):
    """Runs both on everything, and Python on a part. How often"""
    runs = 0
    for name in names:
        rng, kind = random.Random(f"{seed}:{name}"), split(name)[0].split("_")[1]
        for what, data in cases(rng, kind, many):
            have = complete(data)
            for places in (have,) if kind in ("raw", "add", "xor") else {have, have + 3, have // 2, min(have, 5)}:
                if kind == "raw" and places == 0:
                    continue
                behind, front = rng.choice((0, 0, 0, 1, 7, 15, 16, 17)), rng.random() < 0.2
                one, two = (call(lib, name, data, places, behind, front) for lib in (scalar, fast))
                runs += 1
                if one != two:
                    test.fail(f"{name}, {what}, {places} places, {behind} behind: {one[:2]} and {two[:2]}, input {data.hex()}")
                if runs % 7 == 0:
                    got, at, numbers = spec(name, data, places)
                    w = split(name)[1] // 8
                    out = one[2][one[3]:][:places * w]
                    test.assertEqual((got, at, b"".join(v.to_bytes(w, "little") for v in numbers)), (one[0], one[1], out[:len(numbers) * w]), f"{name}, {what}, in Python")
                    test.assertEqual(set(one[2][:one[3]] + out[len(numbers) * w:] + one[2][one[3] + places * w:]) - {CANARY}, set())
    return runs


# -- the tests -------------------------------------------------------------------------------------------------------------------------------

BOTH = ("sat", "sat")


def says(queries):
    r = solver.conclude("wrong", lambda: queries, budget_ms=20000, stop_early=False)
    return r.bitwuzla_status, r.z3_status


class Kernels(unittest.TestCase):
    """The machine code: V1, V2, and that a wrong one is found out"""

    def test_everything_is_proved(self):
        rows = varint_proofs.prove()
        self.assertEqual([r["name"] for r in rows if not r["proved"]], [])
        names = " ".join(r["name"] for r in rows)
        for s in varint_proofs.SINKS:
            for part in ("frame", "masks 0x00..0x3f", "masks 0x40..0x7f", "masks 0x80..0xbf", "masks 0xc0..0xff"):
                self.assertIn(f"{s} {part}", names)

    def test_a_wrong_table_is_refused(self):
        for s in varint_proofs.SINKS:
            for what in varint_proofs.MISTAKES:
                with self.subTest(sink=s, what=what):
                    self.assertEqual(varint_proofs.mutant(s, 0x05, what), BOTH)

    def spoiled(self, sink, old, new, part):
        """What the solvers say about one part of the kernel after this change of its text"""
        text, real = varint_proofs.text(sink), varint_proofs.text
        self.assertEqual(text.count(old), 1, old)
        varint_proofs.assembled.cache_clear()
        varint_proofs.text = lambda s: real(s).replace(old, new) if s == sink else real(s)
        try:
            k = varint_proofs.Kernel(sink)
            part(k)
            return says(k.queries())
        finally:
            varint_proofs.text = real
            varint_proofs.assembled.cache_clear()

    def test_wrong_code_is_refused(self):
        for sink in ("decode_u32", "decode_u64"):
            for old, new, part in (("cmp eax, 4080", "cmp eax, 4081", lambda k: k.guards()),         # a load that reaches into the next page
                                   ("cmp rdx, 16", "cmp rdx, 15", lambda k: k.guards()),              # one byte too few
                                   ("vpsrld xmm2, xmm2, 1", "vpsrld xmm2, xmm2, 2", lambda k: k.mask(0x05)),
                                   ("sub rcx, r8", "sub rcx, rax", lambda k: k.mask(0x05)),
                                   ("mov eax, 8\n", "mov eax, 7\n", lambda k: k.mask(0x55)),        # and the short ways for numbers of equal size
                                   ("mov r11d, 4096", "mov r11d, 4112", lambda k: k.mask(0xDB)),
                                   ("mov eax, 16", "mov eax, 12", lambda k: k.mask(0x77))):
                with self.subTest(sink=sink, new=new):
                    self.assertEqual(self.spoiled(sink, old, new, part), BOTH)

    def test_a_store_of_all_four_lanes_is_refused(self):
        """Three numbers and four lanes: the last one is behind the output"""
        self.assertEqual(varint_proofs.entry(0xD5, True)[:2], (6, 3))
        old = "vmovq qword ptr [rsi], xmm1"
        self.assertEqual(self.spoiled("decode_u32", old, "vmovdqu xmmword ptr [rsi], xmm1", lambda k: k.mask(0xD5)), BOTH)  # 1101 0101: 2, 2 and 2 bytes, and one that does not end

    def test_the_table_is_the_one_of_the_request(self):
        """count and consumed bytes of each entry, counted in another way"""
        for m in range(256):
            left, n, at = f"{m:08b}"[::-1], 0, 0
            while n < 4 and (size := left[at:].find("0") + 1) and size <= 4:
                n, at = n + 1, at + size
            self.assertEqual(varint_proofs.entry(m, False)[:2], (at, n))
            for twice in (False, True):
                places = varint_proofs.entry(m, twice)[2]
                self.assertTrue(all(p == 0x80 or p < at for p in places))


class Model(unittest.TestCase):
    """What the instructions mean, asked of Anthropic's x86-model"""

    def part(self, i):
        agreed, refused = varint_proofs.against_model((i, 2))
        self.assertEqual({k: v for k, v in agreed.items() if v}, {})
        self.assertTrue(all(refused.values()))

    def test_one_half(self):
        self.part(0)

    def test_other_half(self):
        self.part(1)


class Turns(unittest.TestCase):
    """V0: a turn of the loop is one number, by the contracts of layer 1"""

    @classmethod
    def setUpClass(cls):
        cls.regions = {r.id: r for r in regions.load(built().looked[0])}

    def loop(self, name):
        return next(r for r in self.regions.values() if r.is_loop and r.function == name and r.metadata.get("depth") == 1)

    def changed(self, region, change):
        """The same regions, one of them with another contract"""
        known = {}
        for r in (region, *region.below()):
            c = json.loads(json.dumps(r.contract))
            change(c)
            known[r.id] = regions.RegionContract(c, regions=known)
        return known[region.id]

    def test_all_loops(self):
        forms = set()
        for name in NAMES:
            facts, why = varint_proofs.check(self.loop(name))
            self.assertIsNotNone(facts, f"{name}: {why}")
            kind, w = split(name)
            self.assertEqual((facts["sink"], facts["width"]), (SINK[kind.split("_")[1]].format(w=w), w))
            forms.add((bool(self.loop(name).children), facts["sink"], w))
        self.assertEqual(forms, {(nested, s, w) for nested in (True, False) for s, w in (("decode_u32", 32), ("decode_u64", 64), ("sum_add", 32), ("sum_add", 64), ("sum_xor", 32), ("sum_xor", 64))})

    def test_a_contract_with_another_constant(self):
        """The mask, the shift, the bit that says that another byte follows"""
        seen = 0
        for name in ("nested_store_32", "flat_store_64", "flat_xor_32"):
            for old, new, w in (("127", "63", 8), ("7", "8", 32), ("7", "6", 64), ("255", "254", 8)):
                hit = []

                def change(c, old=old, new=new, w=w, hit=hit):
                    for n in c["body"]["nodes"]:
                        if n["op"] == "const" and n["w"] == w and n["v"] == old:
                            n["v"] = new
                            hit.append(1)
                region = self.changed(self.loop(name), change)
                if hit:
                    seen += 1
                    with self.subTest(name=name, old=old, w=w):
                        self.assertIsNone(varint_proofs.check(region)[0])
        self.assertGreaterEqual(seen, 7)

    def test_a_store_that_moves_in_another_way(self):
        def change(c):
            for p in c["body"]["phis"]:
                if p["next"] is not None and c["body"]["nodes"][p["next"]]["op"] in ("gep", "add") and any(e["kind"] == "store" for e in c["effects"]):
                    p["next"] = p["node"]
        self.assertIsNone(varint_proofs.check(self.changed(self.loop("nested_store_32"), change))[0])

    def test_loops_that_only_look_like_it(self):
        """Loops whose turns are a number of `spec` for some sizes, for some values of a counter, or as long as nobody asks how many sums there are"""
        d = WORK / "by_hand"
        (d / "contracts").mkdir(parents=True)
        (d / "in.ll").write_text(by_hand())
        run([LLVM / "opt", f"-load-pass-plugin={evis()}", "-passes=evis-contract", "-disable-output", d / "in.ll"],
            {"LD_LIBRARY_PATH": f"{SYSROOT}/lib", "EVIS_CONTRACT_OUT": d / "contracts", "EVIS_CONTRACT_MODE": "full", "EVIS_CONTRACT_FLAGS": "calls,undef,float,blocks", **watched()})
        found = {r.function: r for r in regions.load(d / "contracts") if r.is_loop}
        self.assertEqual(set(found), {f"{n}_{w}" for n in BY_HAND for w in (32, 64)})
        for name, (*_, want) in BY_HAND.items():
            for w in (32, 64):
                with self.subTest(loop=name, w=w):
                    self.assertTrue(found[f"{name}_{w}"].usable)
                    facts, why = varint_proofs.check(found[f"{name}_{w}"])
                    if name in ("store", "add", "xor"):
                        self.assertIsNotNone(facts, why)
                        self.assertEqual((facts["sink"], facts["width"]), (want.format(w=w), w))
                    else:
                        self.assertIsNone(facts, "this was taken for a loop over numbers")
                        self.assertIn(want, why)

    def test_undef_and_poison(self):
        """A byte that may be undef is read once. Something frozen that nobody has marked is refused, and so is a range without noundef."""
        def load(c):
            for e in c["effects"]:
                e["noundef"] = False
        facts, why = varint_proofs.check(self.changed(self.loop("nested_store_32"), load))
        self.assertIsNotNone(facts, why)
        self.assertIn("the kernel reads this byte once", [y for _, y in facts["undef"]])

        def freeze(c):
            nodes = c["body"]["nodes"]
            for i, n in enumerate(nodes):
                if n["op"] == "load":
                    e = c["effects"][n["x"]]
                    e["noundef"] = False
                    for m in nodes[i + 1:]:
                        if m.get("a") == [i] and m["op"] == "zext" or m["op"] == "and" and i in m.get("a", ()):
                            m.update(op="freeze", a=[i], w=n["w"], f=[])
                            return
        self.assertIn("undef or poison", varint_proofs.check(self.changed(self.loop("nested_store_32"), freeze))[1])

        def promise(c):
            for v in c["live_ins"]:
                v.update(noundef=False, range=["0", "9"])
        self.assertIn("undef or poison", varint_proofs.check(self.changed(self.loop("nested_store_32"), promise))[1])


class Plugin(unittest.TestCase):
    """What libevis.so finds, and what it does with a plan"""

    def test_every_loop_gets_its_kernel(self):
        candidates, evidence, rows = built().planned
        self.assertEqual({r["function"]: r["why"] for r in rows}, dict.fromkeys(NAMES, ""))
        self.assertEqual({(r["form"], r["sink"], r["width"]) for r in rows},
                         {(f, s, w) for f in ("nested", "unrolled") for s, w in (("decode_u32", 32), ("decode_u64", 64), ("sum_add", 32), ("sum_add", 64), ("sum_xor", 32), ("sum_xor", 64))})
        self.assertEqual({c.proof_id for c in candidates}, set(evidence))
        self.assertEqual({x["function"]: (x["action"], x["why"]) for x in built().fast[2]}, dict.fromkeys(NAMES, ("lowered", "")))

    def test_the_program_has_the_bytes_that_were_proved(self):
        found = {n: b for n, b in elf.linked_symbols(built().fast[1], "evis_seq_varint_")}
        self.assertEqual(set(found), {varint_proofs.symbol(s) for s in varint_proofs.SINKS})
        for s in varint_proofs.SINKS:
            code = varint_proofs.assembled(s)[0]
            self.assertEqual(found[varint_proofs.symbol(s)][:len(code)], code)

    def test_all_kernels_in_a_module(self):
        """`emitVarintKernels`: what the pass evis-seq-kernels puts into a module, by itself"""
        d = WORK / "kernels"
        d.mkdir(parents=True)
        (d / "in.ll").write_text('target triple = "x86_64-unknown-linux-gnu"\n')
        env = {"LD_LIBRARY_PATH": f"{SYSROOT}/lib"}
        run([LLVM / "opt", f"-load-pass-plugin={evis()}", "-passes=evis-seq-kernels,verify", d / "in.ll", "-o", d / "out.bc"], {**env, **watched()})
        text = run([LLVM / "opt", "-S", d / "out.bc"], env).stdout
        # The kernels of the others are for processors that the assembler would have to be told about
        lines, own, keep = [x.strip()[1:-1] for x in text.splitlines() if x.startswith('    "')], [], False
        for x in lines:
            keep = keep or x.startswith(".ifndef evis_seq_varint_")
            own += [re.sub(r"\\([0-9A-F]{2})", lambda m: chr(int(m[1], 16)), x)] * keep
            keep = keep and x != ".endif"
        self.assertEqual(own.count(".endif"), len(varint_proofs.SINKS))
        (d / "own.s").write_text("\n".join(own) + "\n")
        run([LLVM / "llvm-mc", "-triple=x86_64-unknown-linux-gnu", "-filetype=obj", "-mattr=+avx2", d / "own.s", "-o", d / "out.o"], env)
        run(["ld", "-shared", d / "out.o", "-o", d / "out.so"])
        found = dict(elf.linked_symbols(d / "out.so", "evis_seq_varint_"))
        self.assertEqual({n: b[:len(varint_proofs.assembled(s)[0])] for s in varint_proofs.SINKS for n, b in found.items() if n == varint_proofs.symbol(s)},
                         {varint_proofs.symbol(s): varint_proofs.assembled(s)[0] for s in varint_proofs.SINKS})
        weak = run(["readelf", "-sW", d / "out.o"]).stdout
        for s in varint_proofs.SINKS:
            line = next(x for x in weak.splitlines() if varint_proofs.symbol(s) in x)
            self.assertIn("WEAK", line)
            self.assertIn("HIDDEN", line)

    def test_other_loops_stay_as_they_are(self):
        b = Built("others", others())
        _, _, rows = b.planned
        self.assertEqual([r["function"] for r in rows if not r["why"]], [])
        why = {r["function"]: r["why"] for r in rows}
        self.assertIn("something else than the number is stored", why["high_first_32"])  # the survey says what is wrong with a loop that comes close
        self.assertIn("neither a counter", why["product_64"])
        out, said = b.lowered(varint_planner.entries(b.planned[0]))
        self.assertEqual(said, [])
        # A plan that lies about them changes nothing either
        prints = {f: p for _, _, f, p, _ in varint_planner.surveyed(built().looked[1])}
        self.assertTrue(prints)
        lies, functions = [], json.loads(next(b.looked[1].glob("*.json")).read_text())["functions"]
        for r in regions.load(b.looked[0]):
            if r.is_loop and r.metadata.get("depth") == 1 and r.function in functions:
                w = split(r.function)[1]
                for sink in (f"decode_u{w}", "sum_add"):
                    lies.append({"id": f"lie-{sink}-{r.id}", "engine": "seq", "kind": NEW, "function": r.function, "region": r.id, "hook": r.metadata["hook"], "ir_sha256": functions[r.function], "header": r.metadata["header_block"],
                                 "priority": 0, "proof": "none", "params": {"loads": ["4:0"], "sink": sink, "width": w, "kernel": varint_proofs.digest(sink), "min": 16}})
        out, said = b.lowered(lies)
        self.assertEqual({x["function"] for x in said}, {f"{n}_{w}" for n in OTHERS for w in (32, 64)})
        self.assertEqual([x for x in said if x["action"] == "lowered"], [])
        self.assertEqual(dict(elf.linked_symbols(out, "evis_seq_varint_")), {})

    def test_a_plan_that_does_not_fit(self):
        b, (one, *_) = built(), [e for e in varint_planner.entries(built().planned[0]) if e["function"] == "nested_store_32"]
        for change, why in (({"sink": "decode_u64"}, "another use"), ({"width": 64}, "another use"), ({"kernel": "0" * 64}, "not the one that was proved"), ({"loads": ["1:0"]}, ""), ({"loads": []}, "first byte")):
            with self.subTest(change=change):
                _, ((said),) = b.lowered([{**one, "params": {**one["params"], **change}}])
                self.assertEqual(said["action"], "skipped")
                self.assertIn(why, said["why"])

    def test_a_processor_without_avx2(self):
        b = Built("old", HEAD + function("nested_store", LOOPS["nested_store"], 32), ("-C", "target-cpu=x86-64-v2"))
        for e in varint_planner.entries(b.planned[0]):
            _, (said,) = b.lowered([e])
            self.assertEqual((said["action"], said["why"]), ("skipped", "the function is not compiled for AVX2"))
        self.assertEqual(len(b.planned[0]), 1)

    def test_the_arbiter(self):
        """Refuses them for one reason only: a short input pays 3 or 9 uops as the planner counts, and the gate of WG-4a allows 2. Which of the two numbers has to move is for WG-G.1
        to say. With 2 every gate is passed. What a loop in a loop needs, WG-5 may still change."""
        for c in built().planned[0]:
            with self.subTest(function=c.function):
                self.assertTrue(c.cost.outlined)
                failed = lambda c: [g.name for g in arbiter.gates(c) if not g.passed]  # noqa: E731
                self.assertEqual(failed(c), ["short_runs"] if c.cost.short_exit_uops > arbiter.CHEAP_EXIT else [])
                self.assertEqual(failed(dataclasses.replace(c, cost=dataclasses.replace(c.cost, short_exit_uops=2))), [])


class Programs(unittest.TestCase):
    """The loops do what they did before"""

    def test_nested(self):
        self.assertGreater(compare(self, built().scalar, built().fast[0], [n for n in NAMES if n.startswith("nested")], 1), 5000)

    def test_unrolled(self):
        self.assertGreater(compare(self, built().scalar, built().fast[0], [n for n in NAMES if n.startswith("flat")], 2), 5000)

    def test_output_in_the_input(self):
        """Raw pointers may overlap. Then the loop reads what it has written, and the kernel has to stay away."""
        rng = random.Random(3)
        for name in ("nested_raw_32", "nested_raw_64"):
            for shift in (*range(-40, 41, 3), 0, 200, -200):
                data = b"".join(number(rng, rng.randint(1, 4)) for _ in range(60)) + bytes(600)
                got = []
                for lib in (built().scalar, built().fast[0]):
                    area = ctypes.create_string_buffer(bytes(256) + data + bytes(512), 256 + len(data) + 512)
                    base = ctypes.addressof(area) + 256
                    at, f = ctypes.c_size_t(0), getattr(lib, name)
                    f.restype, f.argtypes = ctypes.c_uint64, [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
                    f(base, len(data), base + shift, 40, ctypes.byref(at))
                    got.append((at.value, area.raw))
                self.assertEqual(*got, (name, shift))

    def test_nothing_is_touched_that_belongs_to_nobody(self):
        """In a process of its own, for it dies if something is"""
        r = subprocess.run([sys.executable, "-B", __file__, "--guard", str(built().rustc("scalar2.so")), str(built().fast[1])], capture_output=True, text=True, timeout=300)
        self.assertEqual(r.returncode, 0, r.stderr[-2000:])
        self.assertGreater(int(r.stdout), 20000)
        r = subprocess.run([sys.executable, "-B", __file__, "--guard", "control"], capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, -11)  # the pages are really closed

    def test_speed(self):
        rows = bench(2)
        self.assertEqual({r[0] for r in rows}, set(NAMES))
        print("\n" + table(rows), file=sys.stderr)


def guard(argv):
    """Input that ends at a closed page and output that ends at another one, every length, every number of places"""
    if argv == ["control"]:
        return ctypes.string_at(arenas()[0].end, 1)
    scalar, fast = map(ctypes.CDLL, argv)
    rng, runs = random.Random(4), 0
    for name in NAMES:
        kind = split(name)[0].split("_")[1]
        for n in range(0, 80):
            for sizes in ((1,), (2,), (3,), (4,), (1, 2, 3, 4), (1, 1, 1, 4), (3, 4, 5)):
                data = b"".join(number(rng, rng.choice(sizes)) for _ in range(n))
                for places in {n, n + 1, max(0, n - 1)} if kind in ("store", "take") else (n,):
                    for behind, front in ((0, False), (0, True)):
                        one, two = (call(lib, name, data, places, behind, front) for lib in (scalar, fast))
                        runs += 1
                        if one != two:
                            raise SystemExit(f"{name}: {data.hex()} {places}")
    print(runs)


# -- how fast --------------------------------------------------------------------------------------------------------------------------------------

STREAMS = {"1 byte": (1,), "2 bytes": (2,), "3 bytes": (3,), "4 bytes": (4,), "1 to 2, mixed": (1, 2), "1 to 4, mixed": (1, 2, 3, 4), "mostly 1": (1,) * 9 + (2,), "one in 50 of 5 bytes": (1, 2, 3, 4, 2) * 10 + (5,)}
MANY = 200_000  # so long that the processor cannot learn where the branches go


def bench(rounds=7):
    """[(loop, stream, ns for a number before, ns after)], the best of so many rounds, taken in turns"""
    rng, out, b = random.Random(5), [], built()
    for name in NAMES:
        w = split(name)[1] // 8
        for stream, sizes in STREAMS.items():
            data = b"".join(number(rng, rng.choice(sizes)) for _ in range(MANY))
            into, places, at = ctypes.create_string_buffer(data, 5 * MANY), ctypes.create_string_buffer(MANY * w), ctypes.c_size_t(0)  # without a length the kernel has to assume four bytes for a number
            best = [float("inf")] * 2
            fs = [getattr(lib, name) for lib in (b.scalar, b.fast[0])]
            for f in fs:
                f.restype, f.argtypes = ctypes.c_uint64, [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
            args = ctypes.addressof(into), len(data), ctypes.addressof(places), MANY, ctypes.addressof(at)
            for _ in range(rounds):
                for i, f in enumerate(fs):
                    began = time.perf_counter_ns()
                    f(*args)
                    best[i] = min(best[i], time.perf_counter_ns() - began)
            out.append((name, stream, *(x / MANY for x in best)))
    return out


# Calls the loop once for each piece of the input: what one short message costs
PIECES = """#![crate_type = "cdylib"]
#[no_mangle]
pub unsafe extern "C" fn pieces(f: unsafe extern "C" fn(*const u8, usize, *mut u8, usize, *mut usize) -> u64, p: *const u8, ends: *const usize, count: usize, q: *mut u8, m: usize) -> u64 {
    let (mut from, mut t, mut at) = (0usize, 0u64, 0usize);
    for i in 0..count {
        let end = *ends.add(i);
        t = t.wrapping_add(f(p.add(from), end - from, q, m, &mut at));
        from = end;
    }
    t
}
"""
SHORT = 1, 2, 4, 6, 8, 12, 16, 24, 32, 64, 128
SHORT_STREAMS = {"1 byte": ((1,), ()), "mostly 1": ((1,) * 9 + (2,), ()), "1 to 2, mixed": ((1, 2), ()), "1 to 4, mixed": ((1, 2, 3, 4), ()), "first of 5 bytes": ((1, 2), (5,))}


def short(names, rounds=5):
    """[(loop, stream, numbers in a call, ns for a call before, ns after)]"""
    rng, out, b = random.Random(6), [], built()
    source = WORK / "pieces.rs"
    source.write_text(PIECES)
    run(["rustc", *FLAGS, source, "-o", WORK / "pieces.so"])
    f = ctypes.CDLL(str(WORK / "pieces.so")).pieces
    f.restype, f.argtypes = ctypes.c_uint64, [ctypes.c_void_p] * 3 + [ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t]
    for name in names:
        fs = [ctypes.cast(getattr(lib, name), ctypes.c_void_p) for lib in (b.scalar, b.fast[0])]
        for stream, (sizes, first) in SHORT_STREAMS.items():
            for n in SHORT:
                count, ends, data = 24_000 // (n + 4), [], bytearray()
                for _ in range(count):
                    data += b"".join(number(rng, k) for k in (*first, *(rng.choice(sizes) for _ in range(n - len(first)))))
                    ends.append(len(data))
                into, ends, places, best = ctypes.create_string_buffer(bytes(data), len(data) + 64), (ctypes.c_size_t * count)(*ends), ctypes.create_string_buffer(8 * n), [float("inf")] * 2
                for _ in range(rounds):
                    for i, g in enumerate(fs):
                        began = time.perf_counter_ns()
                        f(g, ctypes.addressof(into), ctypes.addressof(ends), count, ctypes.addressof(places), n)
                        best[i] = min(best[i], time.perf_counter_ns() - began)
                out.append((name, stream, n, *(x / count for x in best)))
    return out


def short_table(rows):
    lines = [f"{'ns for a call, before and after':38}" + "".join(f"{n:>16}" for n in SHORT)]
    for name, stream in dict.fromkeys(r[:2] for r in rows):
        lines.append(f"{name:18}{stream:20}" + "".join(f"{x:6.1f}{y:6.1f}{x / y:4.1f}" for a, c, n, x, y in rows if (a, c) == (name, stream)))
    return "\n".join(lines)


def table(rows):
    lines = [f"{'ns for a number, before and after':18}" + "".join(f"{s:>22}" for s in STREAMS)]
    for name in NAMES:
        mine = {s: (x, y) for n, s, x, y in rows if n == name}
        lines.append(f"{name:33}" + "".join(f"{x:8.2f} {y:5.2f} {x / y:5.2f}x " for x, y in (mine[s] for s in STREAMS)))
    return "\n".join(lines)


def tearDownModule():
    import shutil
    shutil.rmtree(WORK, ignore_errors=True)  # made by this process


if __name__ == "__main__":
    if sys.argv[1:2] == ["--guard"]:
        guard(sys.argv[2:])
    elif sys.argv[1:2] == ["--bench"]:
        print(table(bench()))
        tearDownModule()
    elif sys.argv[1:2] == ["--short"]:
        print(short_table(short(sys.argv[2:] or NAMES)))
        tearDownModule()
    else:
        unittest.main(verbosity=2)

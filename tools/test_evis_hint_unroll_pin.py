#!/usr/bin/env python3
"""Regression-fix tests for W1:
  1. Hint-triggered loop-unroll pin in evis_hints.cpp (metadata-only, zero proof/soundness change):
     - Prevents LLVM Cleanup from aggressively unrolling an outer loop around an early-exit /
       linked-list search loop after a hint removes a bounds-check exit (petgraph_routes pattern).
     - Preserves non-proliferating loops (countable loops, vectorized loops, versioned loops) unpinned.
     - Verified under both Release and ASan+UBSan libevis.so and both default<O3> and lto<O3>.
  2. Use-list order & codegen-flag determinism in pare_clang/driver.py and evis_cli/cc.py:
     - Byte-for-byte identical machine code on untouched C/C++ functions between plain clang and
       both pare_clang/driver.py and bin/evis-cc (including PIE, PIC, static -fno-PIC/-fno-PIE,
       -O2/-O3, switch relative lookup tables, and computed-goto blockaddress uselistorder).

Run: python3 -B tools/test_evis_hint_unroll_pin.py [-v]
"""
import ctypes as ct
import functools
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

from evis_cli import cc, driver as cli_driver  # noqa: E402
from evis_opt import plan_schema  # noqa: E402
from pare_clang import driver as pare_driver  # noqa: E402

PLUGIN = ROOT / "llvm-plugin"
HOME = ROOT / "target/evis-hint-unroll-pin-test"
ZERO = "0" * 64
WHERE = {"default<O3>": "optimizer_early", "lto<O3>": "vectorizer_start"}

# ---------------------------------------------------------------------------------------------------------------------
# Synthetic C sources for Fix 1 (hint-triggered loop-unroll pin)

HINT_UNROLL_C = r"""
#include <stdint.h>
#include <stddef.h>

extern void panic_oob(void) __attribute__((noreturn, cold));

struct Node {
    uint32_t next;
    uint32_t val;
    uint32_t weight;
    uint32_t tag;
};

/* Proliferating case 1 (multi-exit inner linked-list loop):
   With the dead (cur * cur & 7) == 5 panic present, LLVM keeps the outer 12-iteration loop intact.
   Once the edge hint removes the dead panic, Cleanup unrolls the outer loop 1 -> 12 static copies
   unless the unroll pin stamps llvm.loop.unroll.disable on the exit-losing loop and its ancestors. */
uint64_t nested_list_search(const struct Node *nodes, size_t cap, const uint32_t *buckets, uint32_t key, uint32_t extra) {
    uint64_t found = 0;
    for (uint32_t b = 0; b < 12; ++b) {
        uint32_t cur = buckets[b];
        while (cur != 0xffffffffu) {
            if (((cur * cur) & 7u) == 5u) panic_oob();
            if (cur >= cap) panic_oob();
            uint32_t v = nodes[cur].val ^ extra;
            if (v == key) { found += nodes[cur].weight + b; break; }
            found ^= (uint64_t)nodes[cur].tag * 31u + v;
            cur = nodes[cur].next;
        }
    }
    return found;
}

/* Proliferating case 2 (single-exit uncountable inner linked-list loop after dead panic removal):
   With the dead panic present, the loop sits just above LLVM's pre-OptimizerEarly unroll threshold
   (1 copy, 4 br i1). Once the edge hint removes the dead panic, the inner linked-list loop has only
   1 exiting block (cur != 0xffffffffu) — still uncountable — and Cleanup tries to unroll the outer
   loop 1 -> 12 copies (24 br i1) unless the SCEV-uncountable pin fires. */
uint64_t nested_single_exit_list(const struct Node *nodes, const uint32_t *buckets, uint32_t extra) {
    uint64_t acc = 0;
    for (uint32_t b = 0; b < 12; ++b) {
        uint32_t cur = buckets[b];
        while (cur != 0xffffffffu) {
            if (((cur * cur) & 7u) == 5u) panic_oob();
            uint32_t v = nodes[cur].val ^ extra;
            v = (v * 3u) ^ (v >> 1);
            acc = (acc * 131u) ^ ((uint64_t)nodes[cur].tag + v + nodes[cur].weight + b);
            cur = nodes[cur].next;
        }
    }
    return acc;
}

/* Non-proliferating case 1: simple countable loop that must stay unpinned and vectorize. */
uint32_t countable_squares(const uint32_t *s, uint64_t n) {
    uint32_t t = 0;
    for (uint64_t i = 0; i < n; ++i) {
        uint32_t x = s[i];
        uint32_t r = (x * x) & 7u;
        if (r == 5u) panic_oob();
        t += x ^ r;
    }
    return t;
}

/* Non-proliferating case 2: outer 12-iteration loop around a countable inner loop.
   With the dead panic present, it is not unrolled (1 copy); after hint removal, Cleanup unrolls
   and vectorizes it. Because the inner loop is single-exit and countable, the unroll pin MUST NOT fire! */
uint32_t nested_countable(const uint32_t *a, uint64_t n, uint32_t seed) {
    uint32_t acc = seed;
    for (uint32_t r = 0; r < 12; ++r) {
        for (uint64_t i = 0; i < n; ++i) {
            uint32_t x = a[i] + r;
            if (((x * x) & 7u) == 5u) panic_oob();
            x = (x * 3u) ^ (x >> 1);
            x = (x * 5u) ^ (x >> 2);
            x = (x * 7u) ^ (x >> 3);
            x = (x * 9u) ^ (x >> 4);
            acc += x ^ (x >> 3);
        }
    }
    return acc;
}

/* Non-proliferating case 3: Version hint on an early-exit loop (after == before + 0 <= before + 1). */
uint64_t version_early_exit(const uint32_t *s, uint64_t n, const uint32_t *w, uint64_t m, uint64_t d) {
    uint64_t t = 0;
    for (uint64_t i = 0; i < n; ++i) {
        uint32_t x = s[i];
        if (x == 0u) break;
        uint64_t at = (x & 255u) + d;
        if (at >= m) panic_oob();
        t = (t << 7 | t >> 57) ^ w[at];
    }
    return t;
}
"""

# ---------------------------------------------------------------------------------------------------------------------
# Synthetic C source for Fix 2 (use-list order, relocation model, computed goto, and evis-cc parity)

PARITY_C = r"""
#include <stdint.h>
#include <stddef.h>

/* 1. Switch returning string literals: exercises RelLookupTableConverterPass (-relocation-model=pic vs static). */
__attribute__((noinline))
const char *status_name(unsigned code) {
    switch (code) {
    case 0: return "ok";
    case 1: return "nomatch";
    case 2: return "badpat";
    case 3: return "ecollate";
    case 4: return "ectype";
    case 5: return "eescape";
    case 6: return "esubreg";
    case 7: return "ebrack";
    case 8: return "eparen";
    case 9: return "ebrace";
    case 10: return "badbr";
    case 11: return "erange";
    case 12: return "espace";
    case 13: return "badrpt";
    default: return "unknown";
    }
}

/* 2. Computed-goto VM with repeated label addresses (reproduces wren_vm.c blockaddress uselistorder). */
__attribute__((noinline))
uint64_t cgoto_vm(const uint8_t *ops, size_t n, uint64_t acc) {
    static const void *const tbl[16] = {
        &&op0, &&op1, &&op0, &&op2,
        &&op0, &&op1, &&op0, &&op3,
        &&op0, &&op2, &&op0, &&op1,
        &&op0, &&op3, &&op0, &&done,
    };
    size_t ip = 0;
    if (ip >= n) return acc;
    goto *tbl[ops[ip] & 15];
op0:
    acc = acc * 31u + ops[ip] + ip;
    if (++ip >= n) goto done;
    goto *tbl[ops[ip] & 15];
op1:
    acc ^= (acc >> 7) + (uint64_t)ops[ip] * 17u;
    if (++ip >= n) goto done;
    goto *tbl[ops[ip] & 15];
op2:
    acc = (acc << 3 | acc >> 61) + ops[ip];
    if (++ip >= n) goto done;
    goto *tbl[ops[ip] & 15];
op3:
    acc -= (uint64_t)ops[ip] * 13u ^ ip;
    if (++ip >= n) goto done;
    goto *tbl[ops[ip] & 15];
done:
    return acc;
}

/* 3. Complex branchy/switch/phi untouched function sensitive to IR use-list order & regalloc. */
__attribute__((noinline))
uint64_t regex_like_state(const uint8_t *buf, size_t n, uint32_t *tags, size_t ntags, uint32_t seed) {
    uint64_t h = seed ^ 0x9e3779b97f4a7c15ull;
    uint32_t s0 = seed, s1 = seed ^ 0x55555555u, s2 = seed + 17u, s3 = ~seed;
    for (size_t i = 0; i < n; ++i) {
        uint8_t c = buf[i];
        switch (c & 7u) {
        case 0:
            s0 = (s0 ^ c) * 2654435761u;
            if (c > 96 && c < 123) s1 += s0 >> 5;
            break;
        case 1:
            s1 = (s1 + c + s2) ^ (s0 >> 3);
            if (i < ntags) tags[i] = s1 ^ s3;
            break;
        case 2:
            s2 = (s2 ^ (c << 4)) + (s1 & 0xffu);
            s3 ^= s2 * 16777619u;
            break;
        case 3:
            if (c == 0x2b || c == 0x2a) { s0 ^= s3; s2 += 3; }
            else { s3 = (s3 << 5 | s3 >> 27) ^ c; }
            break;
        case 4:
            if (i + 1 < n && buf[i + 1] == c) { s1 ^= s0; ++i; }
            s0 += s2 ^ c;
            break;
        case 5:
            s3 = (s3 + s1) ^ ((uint32_t)c * 73u);
            if ((s3 & 15u) == 7u) h ^= ((uint64_t)s0 << 32) | s2;
            break;
        case 6:
            s2 ^= (s0 + s3) >> 2;
            if (i < ntags && tags[i] < s2) tags[i] = s2;
            break;
        default:
            h = (h * 0x100000001b3ull) ^ (s0 + s1 + s2 + s3 + c);
            break;
        }
    }
    return h ^ ((uint64_t)s0 << 32) ^ s1 ^ ((uint64_t)s2 << 16) ^ s3;
}

/* 4. Guardable function in the SAME translation unit so evis-cc actually modifies and replaces the .o. */
struct view { uint8_t *at; size_t len; };

__attribute__((noinline))
void scale_view(struct view *dst, const struct view *src) {
    for (size_t i = 0; i < dst->len; ++i)
        dst->at[i] = (uint8_t)(dst->at[i] + 3u * src->at[i]);
}
"""


# ---------------------------------------------------------------------------------------------------------------------
# Helpers

def run(*cmd, env=None):
    r = subprocess.run([str(c) for c in cmd], env=env, capture_output=True, text=True, stdin=subprocess.DEVNULL)
    if r.returncode:
        raise AssertionError(f"{' '.join(map(str, cmd))[:600]}\nended with {r.returncode}\n{r.stderr[-4000:]}")
    return r


@functools.lru_cache(None)
def llvm():
    return Path(run("bash", PLUGIN / "fetch_headers.sh").stdout.strip())


@functools.lru_cache(None)
def clang_bin():
    return Path(run("bash", ROOT / "tools/pare_clang/fetch_clang.sh").stdout.strip()) / "bin/clang"


@functools.lru_cache(None)
def plugin(kind="plain"):
    env = {**os.environ, "SANITIZE": str(int(kind == "asan"))}
    return Path(run("bash", PLUGIN / "build_evis.sh", env=env).stdout.strip())


def clean_env(**more):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("EVIS_", "PARE_"))}
    return {**env, "LD_LIBRARY_PATH": str(llvm() / "lib"), "EVIS_PYTHON": sys.executable, **{k: str(v) for k, v in more.items()}}


def run_opt(kind, ll, pipeline, out, **env):
    e = clean_env(**env)
    plugins = () if kind is None else (plugin(kind),)
    if kind == "asan":
        e |= {
            "LD_PRELOAD": run("g++", "-print-file-name=libasan.so").stdout.strip(),
            "UBSAN_OPTIONS": "print_stacktrace=1",
            "ASAN_OPTIONS": "detect_leaks=1:alloc_dealloc_mismatch=0:detect_container_overflow=0:check_initialization_order=1:detect_stack_use_after_return=1",
        }
    r = subprocess.run(
        [llvm() / "bin/opt", *(f"-load-pass-plugin={p}" for p in plugins), f"-passes={pipeline}", "-S", ll, "-o", out],
        env=e, capture_output=True, text=True, stdin=subprocess.DEVNULL,
    )
    errors = [x for x in r.stderr.splitlines() if "runtime error:" in x or "ERROR: AddressSanitizer" in x]
    leaks = [b for b in r.stderr.split("\n\n") if "leak of" in b and re.search(r"evis_hints\.cpp", b)]
    if errors or leaks or (r.returncode and "LeakSanitizer" not in r.stderr):
        raise AssertionError(f"opt {out.name} {env}: {r.returncode}\n{r.stderr[-5000:]}")
    return out


def functions_of(ll):
    return {m[1]: m[0] for m in re.finditer(r"^define [^@]*@([\w.]+)\(.*?^}", ll.read_text(), re.M | re.S)}


def lines_of(path, **want):
    if not path.exists():
        return []
    return [r for r in map(json.loads, path.read_text().splitlines()) if all(r.get(k) == v for k, v in want.items())]


def loop_md_map(ll_text):
    """Map !N -> list of attribute strings inside !N = distinct !{...}."""
    attrs = {m[1]: m[2] for m in re.finditer(r'^!(\d+) = !\{!"([^"]+)"', ll_text, re.M)}
    out = {}
    for m in re.finditer(r"^!(\d+) = distinct !\{(.*)\}$", ll_text, re.M):
        refs = re.findall(r"!(\d+)", m[2])
        out[m[1]] = {attrs[r] for r in refs if r in attrs}
    return out


def has_unroll_disable(ll_text, fn_name):
    fn = re.search(rf"^define [^@]*@{re.escape(fn_name)}\(.*?^}}", ll_text, re.M | re.S)
    assert fn, f"missing function {fn_name}"
    md = loop_md_map(ll_text)
    loop_ids = re.findall(r"!llvm\.loop !(\d+)", fn.group(0))
    return any("llvm.loop.unroll.disable" in md.get(lid, set()) for lid in loop_ids)


def disassemble_by_func(obj_path):
    """{func_name: [(hex_bytes, insn_text), ...]} from objdump -d."""
    out = run("objdump", "-d", obj_path).stdout
    funcs, cur = {}, None
    for line in out.splitlines():
        if line.endswith(">:"):
            cur = line.split("<", 1)[1][:-2]
            funcs[cur] = []
        elif cur is not None and "\t" in line:
            parts = line.split("\t")
            raw_bytes = parts[1].strip()
            asm = parts[2].strip() if len(parts) > 2 else ""
            funcs[cur].append((raw_bytes, asm))
    return funcs


def build_shared(ll, work):
    stub_c = work / "panic_stub.c"
    stub_o = work / "panic_stub.o"
    if not stub_o.exists():
        stub_c.write_text("#include <stdlib.h>\nvoid panic_oob(void) { abort(); }\n")
        run(clang_bin(), "-O2", "-fPIC", "-c", stub_c, "-o", stub_o)
    o = ll.with_suffix(".o")
    so = ll.with_suffix(".so")
    run(llvm() / "bin/llc", "-O3", "-relocation-model=pic", "-filetype=obj", ll, "-o", o, env=clean_env())
    run("g++", "-shared", o, stub_o, "-o", so)
    return ct.CDLL(str(so))


def ways_to_panic(rec):
    """Find branches inside a loop targeting a noreturn unreachable block (panic_oob)."""
    out = []
    for b, blk in enumerate(rec["blocks"]):
        if "tests" not in blk or blk["loop"] < 0:
            continue
        for to in sorted(set(blk["to"])):
            if rec["blocks"][to]["ops"][-1] == "unreachable":
                out.append({"block": b, "to": to, "tests": blk["tests"]})
    return out


def loop_info_of(rec, block):
    hdr = rec["blocks"][block]["loop"]
    return next({"header": lp["header"], "depth": lp["depth"]} for lp in rec["loops"] if lp["header"] == hdr)


def build_hint_entries(records):
    """Build exact true hints for every function in HINT_UNROLL_C."""
    entries = []

    def add(fn, hints):
        r = records[fn]
        entries.append({
            "id": f"hint_{fn}",
            "module": r["module"],
            "function": fn,
            "hook": r["hook"],
            "ir_sha256": r["fingerprint"],
            "blocks": len(r["blocks"]),
            "hints": hints,
            "proof": "bitwuzla+z3:synthetic_unit_test",
        })

    # For nested_list_search, there are TWO panic branches in the inner loop:
    #   icmp eq i32 ((cur*cur)&7, 5)  <-- dead (square mod 8 != 5)
    #   icmp uge i64 (cur, cap)       <-- live bounds check
    for fn in ("nested_list_search", "nested_single_exit_list", "countable_squares", "nested_countable"):
        r = records[fn]
        dead_ways = [w for w in ways_to_panic(r) if w["tests"] == "icmp eq i32" or w["tests"] == "icmp ne i32"]
        assert len(dead_ways) == 1, f"{fn}: expected 1 square-mod-8 panic branch, got {ways_to_panic(r)}"
        w = dead_ways[0]
        add(fn, [{"id": f"{fn}#edge", "kind": "edge", **w, "loop": loop_info_of(r, w["block"]), "requires": []}])

    # For version_early_exit(s, n, w, m, d):
    # Guard: n >= 8 && 256 <= m && d <= m - 256 -> (x & 255) + d < m always holds.
    r = records["version_early_exit"]
    (w,) = ways_to_panic(r)
    home = loop_info_of(r, w["block"])
    size = len(next(lp["blocks"] for lp in r["loops"] if lp["header"] == home["header"]))
    op = lambda name, width, **more: {"op": name, "w": width, **more}  # noqa: E731
    guard = [
        op("arg", 64, at=1), op("const", 64, v="8"), op("ule", 1, a=[1, 0]),
        op("arg", 64, at=3), op("const", 64, v="256"), op("ule", 1, a=[4, 3]),
        op("arg", 64, at=4), op("sub", 64, a=[3, 4]), op("ule", 1, a=[6, 7]),
        op("and", 1, a=[5, 8]), op("and", 1, a=[2, 9]),
    ]
    add("version_early_exit", [{
        "id": "version_early_exit#version",
        "kind": "version",
        "block": home["header"],
        "tests": f"loop of {size}",
        "ways": [w],
        "guard": guard,
        "first": 2,
        "loop": home,
        "requires": ["guard"],
    }])
    return entries


# ---------------------------------------------------------------------------------------------------------------------
# Tests for Fix 1: Hint-Triggered Loop-Unroll Pin

class HintUnrollPin(unittest.TestCase):
    KIND = "plain"

    @classmethod
    def setUpClass(cls):
        HOME.mkdir(parents=True, exist_ok=True)
        cls._tmp = tempfile.TemporaryDirectory(prefix=f"{cls.__name__}-", dir=HOME)
        cls.work = Path(cls._tmp.name)
        src = cls.work / "hints_pin.c"
        src.write_text(HINT_UNROLL_C)
        cls.raw_ll = cls.work / "hints_pin.ll"
        run(clang_bin(), "-O3", "-march=x86-64-v3", "-w", "-Xclang", "-disable-llvm-passes", "-emit-llvm", "-S", src, "-o", cls.raw_ll)
        cls.pre_ll = cls.work / "hints_pin.pre.ll"
        run(llvm() / "bin/opt", "-passes=lto-pre-link<O3>", "-disable-loop-unrolling", "-vectorize-loops=false", "-vectorize-slp=false", "-S", cls.raw_ll, "-o", cls.pre_ll, env=clean_env())

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def input_ll(self, pipeline):
        return self.raw_ll if pipeline == "default<O3>" else self.pre_ll

    def run_pipeline(self, pipeline, tag):
        ll_in = self.input_ll(pipeline)
        native_ll = run_opt(None, ll_in, pipeline, self.work / f"{tag}-native.ll")
        survey_dir = self.work / f"{tag}-survey"
        run_opt(self.KIND, ll_in, pipeline, self.work / f"{tag}-survey.ll", EVIS_SURVEY=survey_dir)
        records = {r["function"]: r for f in (survey_dir / "hints").glob("record-*.jsonl") for r in lines_of(f)}
        entries = build_hint_entries(records)
        plan_path = self.work / f"{tag}-plan.json"
        plan_schema.write_plan(plan_path, plan_schema.build_plan({"stage1_hints": entries}, ZERO, ZERO))
        log_path = self.work / f"{tag}-log.jsonl"
        hinted_ll = run_opt(self.KIND, ll_in, pipeline, self.work / f"{tag}-hinted.ll", EVIS_PLAN=plan_path, EVIS_LOG=log_path)
        said = lines_of(log_path, engine="hints")
        did = {k: v for r in said for k, v in r["hints"]}
        return native_ll, hinted_ll, did, said

    def _check_native_equivalence(self, native_ll, hinted_ll):
        class Node(ct.Structure):
            _fields_ = [("next", ct.c_uint32), ("val", ct.c_uint32), ("weight", ct.c_uint32), ("tag", ct.c_uint32)]

        libs = [build_shared(native_ll, self.work), build_shared(hinted_ll, self.work)]
        rng = random.Random(42)
        cap = 64
        nodes = (Node * cap)()
        for i in range(cap):
            nodes[i] = Node(0xFFFFFFFF, rng.getrandbits(32), rng.getrandbits(16), rng.getrandbits(16))
        # Build acyclic chains of varying lengths (0..12) across 12 buckets
        buckets = (ct.c_uint32 * 12)()
        cursor = 0
        for b in range(12):
            length = b % 5
            if length == 0:
                buckets[b] = 0xFFFFFFFF
                continue
            buckets[b] = cursor
            for k in range(length):
                nxt = cursor + 1 if k + 1 < length else 0xFFFFFFFF
                nodes[cursor].next = nxt
                cursor += 1
        arr = (ct.c_uint32 * 128)(*(rng.getrandbits(32) for _ in range(128)))
        arr_zero = (ct.c_uint32 * 128)(*(0 if i == 37 else (rng.getrandbits(32) | 1) for i in range(128)))
        weights = (ct.c_uint32 * 512)(*(rng.getrandbits(32) for _ in range(512)))

        for lib in libs:
            lib.nested_list_search.restype = ct.c_uint64
            lib.nested_list_search.argtypes = [ct.POINTER(Node), ct.c_size_t, ct.POINTER(ct.c_uint32), ct.c_uint32, ct.c_uint32]
            lib.nested_single_exit_list.restype = ct.c_uint64
            lib.nested_single_exit_list.argtypes = [ct.POINTER(Node), ct.POINTER(ct.c_uint32), ct.c_uint32]
            lib.countable_squares.restype = ct.c_uint32
            lib.countable_squares.argtypes = [ct.POINTER(ct.c_uint32), ct.c_uint64]
            lib.nested_countable.restype = ct.c_uint32
            lib.nested_countable.argtypes = [ct.POINTER(ct.c_uint32), ct.c_uint64, ct.c_uint32]
            lib.version_early_exit.restype = ct.c_uint64
            lib.version_early_exit.argtypes = [ct.POINTER(ct.c_uint32), ct.c_uint64, ct.POINTER(ct.c_uint32), ct.c_uint64, ct.c_uint64]

        for extra in (0, 0x12345678, nodes[0].val):
            for key in (0, nodes[0].val ^ extra, nodes[min(5, cursor - 1)].val ^ extra):
                self.assertEqual(
                    libs[0].nested_list_search(nodes, cap, buckets, key, extra),
                    libs[1].nested_list_search(nodes, cap, buckets, key, extra),
                )
            self.assertEqual(
                libs[0].nested_single_exit_list(nodes, buckets, extra),
                libs[1].nested_single_exit_list(nodes, buckets, extra),
            )
        for n in (0, 1, 7, 16, 64, 128):
            self.assertEqual(libs[0].countable_squares(arr, n), libs[1].countable_squares(arr, n))
            self.assertEqual(libs[0].nested_countable(arr, n, 99), libs[1].nested_countable(arr, n, 99))
            for d in (0, 100, 256):
                self.assertEqual(
                    libs[0].version_early_exit(arr_zero, n, weights, 512, d),
                    libs[1].version_early_exit(arr_zero, n, weights, 512, d),
                )

    def test_unroll_pin_and_preservation_both_pipelines(self):
        for pipeline in WHERE:
            with self.subTest(pipeline=pipeline):
                tag = f"{self.KIND}-{pipeline[:3]}"
                native_ll, hinted_ll, did, said = self.run_pipeline(pipeline, tag)
                self.assertEqual(
                    did,
                    {
                        "nested_list_search#edge": "applied",
                        "nested_single_exit_list#edge": "applied",
                        "countable_squares#edge": "applied",
                        "nested_countable#edge": "applied",
                        "version_early_exit#version": "applied",
                    },
                )
                self.assertEqual(sum(r["rejected_functions"] for r in said), 0)

                nat_fns = functions_of(native_ll)
                new_text = hinted_ll.read_text()
                new_fns = functions_of(hinted_ll)

                # 1. Proliferating case 1 (multi-exit linked-list inside outer 12x loop):
                #    dead panic removed, outer loop NOT blown up into 12 static copies, llvm.loop.unroll.disable stamped.
                self.assertEqual(nat_fns["nested_list_search"].count("@panic_oob"), 2)
                self.assertEqual(new_fns["nested_list_search"].count("@panic_oob"), 1)
                self.assertTrue(has_unroll_disable(new_text, "nested_list_search"))
                br_before = len(re.findall(r"\bbr i1\b", nat_fns["nested_list_search"]))
                br_after = len(re.findall(r"\bbr i1\b", new_fns["nested_list_search"]))
                self.assertLessEqual(br_after, br_before, f"unroll blowup not stopped: {br_before} -> {br_after} branches")

                # 2. Proliferating case 2 (single-exit uncountable linked-list inside outer 12x loop):
                #    dead panic completely removed, unroll pin fires via SCEV uncountable detection, no 12x blowup.
                self.assertEqual(nat_fns["nested_single_exit_list"].count("@panic_oob"), 1)
                self.assertEqual(new_fns["nested_single_exit_list"].count("@panic_oob"), 0)
                self.assertTrue(has_unroll_disable(new_text, "nested_single_exit_list"))
                br_before2 = len(re.findall(r"\bbr i1\b", nat_fns["nested_single_exit_list"]))
                br_after2 = len(re.findall(r"\bbr i1\b", new_fns["nested_single_exit_list"]))
                self.assertLessEqual(br_after2, br_before2, f"single-exit list unroll blowup: {br_before2} -> {br_after2} branches")

                # 3. Non-proliferating countable & versioned loops MUST remain unpinned and keep winning optimizations!
                self.assertEqual(new_fns["countable_squares"].count("@panic_oob"), 0)
                self.assertFalse(has_unroll_disable(new_text, "countable_squares"))
                self.assertRegex(new_fns["countable_squares"], r"<\d+ x i32>")  # still vectorized!

                self.assertEqual(new_fns["nested_countable"].count("@panic_oob"), 0)
                self.assertFalse(has_unroll_disable(new_text, "nested_countable"))
                self.assertRegex(new_fns["nested_countable"], r"<\d+ x i32>")  # still vectorized!

                self.assertFalse(has_unroll_disable(new_text, "version_early_exit"))
                self.assertIn("@panic_oob", new_fns["version_early_exit"])  # slow copy intact

                # 4. Exact native execution equivalence
                self._check_native_equivalence(native_ll, hinted_ll)


class HintUnrollPinSanitized(HintUnrollPin):
    KIND = "asan"


# ---------------------------------------------------------------------------------------------------------------------
# Tests for Fix 2: Use-List Order & Codegen-Flag Determinism in pare_clang/driver.py and evis_cli/cc.py

class ClangUselistAndCodegenParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        HOME.mkdir(parents=True, exist_ok=True)
        cls._tmp = tempfile.TemporaryDirectory(prefix="ClangParity-", dir=HOME)
        cls.work = Path(cls._tmp.name)
        cls.src = cls.work / "parity.c"
        cls.src.write_text(PARITY_C)
        # Ensure libevis.so is built for evis-cc test
        plugin("plain")

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_flag_helpers(self):
        self.assertEqual(pare_driver.relocation_model(()), "pic")
        self.assertEqual(pare_driver.relocation_model(("-fPIC",)), "pic")
        self.assertEqual(pare_driver.relocation_model(("-fPIE",)), "pic")
        self.assertEqual(pare_driver.relocation_model(("-fno-PIC",)), "static")
        self.assertEqual(pare_driver.relocation_model(("-fno-PIE",)), "static")
        self.assertEqual(pare_driver.relocation_model(("-fPIC", "-fno-PIC")), "static")
        self.assertEqual(pare_driver.relocation_model(("-fno-PIE", "-fPIC")), "pic")

        self.assertEqual(pare_driver.opt_flags(("-O3",)), ["-relocation-model=pic", "-preserve-ll-uselistorder"])
        self.assertEqual(
            pare_driver.opt_flags(("-fno-PIC", "-fno-vectorize", "-fno-slp-vectorize", "-fno-unroll-loops")),
            ["-relocation-model=static", "-preserve-ll-uselistorder", "-vectorize-loops=false", "-vectorize-slp=false", "-disable-loop-unrolling"],
        )
        self.assertEqual(pare_driver.llc_flags(None, "3"), ["-O3", "-relocation-model=pic", "-function-sections"])
        self.assertEqual(
            pare_driver.llc_flags(("-fno-PIE", "-fdata-sections"), "2", default_function_sections=False),
            ["-O2", "-relocation-model=static", "-data-sections"],
        )
        self.assertEqual(
            pare_driver.llc_flags(("-ffunction-sections", "-fdata-sections"), "3", default_function_sections=False),
            ["-O3", "-relocation-model=pic", "-function-sections", "-data-sections"],
        )

    def test_driver_plain_byte_identical_across_modes(self):
        """pare_clang.driver.plain() matches direct clang byte-for-byte on PIE, PIC, static, and -O2,
        including computed-goto blockaddress uselistorder and relative lookup tables."""
        clang = clang_bin()
        combos = [
            ("pie_o3", "3", ("-march=native", "-ffunction-sections")),
            ("pic_o3", "3", ("-march=native", "-ffunction-sections", "-fPIC")),
            ("static_o3", "3", ("-march=native", "-ffunction-sections", "-fno-PIC", "-fno-PIE")),
            ("pie_o2", "2", ("-march=native", "-ffunction-sections")),
        ]
        for name, level, flags in combos:
            with self.subTest(name=name):
                d = self.work / f"driver-{name}"
                d.mkdir()
                clang_o = d / "clang.o"
                run(clang, f"-O{level}", *flags, "-c", self.src, "-o", clang_o)
                plain_o = pare_driver.plain(self.src, d, flags=flags, level=level)

                # Confirm uselistorder preservation actually ran in text IR (and computed goto parsed cleanly!)
                plain_ll = (d / "plain.ll").read_text()
                self.assertIn("uselistorder", plain_ll)
                self.assertIn("blockaddress(@cgoto_vm", plain_ll)

                f_clang = disassemble_by_func(clang_o)
                f_plain = disassemble_by_func(plain_o)
                self.assertEqual(set(f_clang), set(f_plain))
                for fn in ("status_name", "cgoto_vm", "regex_like_state", "scale_view"):
                    self.assertEqual(f_clang[fn], f_plain[fn], f"{name}: machine code mismatch in {fn}")

    def test_evis_cc_untouched_functions_byte_identical_to_clang(self):
        """When bin/evis-cc modifies one function in a TU (scale_view), every untouched function in that
        same TU compiles byte-for-byte identically to plain clang -O3 -march=native."""
        clang = clang_bin()
        for name, extra in [
            ("pie", ("-O3", "-march=native", "-ffunction-sections")),
            ("pic", ("-O3", "-march=native", "-ffunction-sections", "-fPIC")),
            ("static", ("-O3", "-march=native", "-ffunction-sections", "-fno-PIC", "-fno-PIE")),
        ]:
            with self.subTest(name=name):
                d = self.work / f"eviscc-{name}"
                d.mkdir()
                clang_o = d / "clang.o"
                evis_o = d / "evis.o"
                run(clang, *extra, "-c", self.src, "-o", clang_o)
                run(
                    ROOT / "bin/evis-cc", *extra, "-c", self.src, "-o", evis_o,
                    env=clean_env(EVIS_BACKEND="libevis", EVIS_STRICT=1, EVIS_KEEP=d / "keep"),
                )
                lock, bad = cli_driver.audit(evis_o)
                self.assertEqual(bad, [])
                self.assertIsNotNone(lock, "expected evis-cc to guard scale_view and replace the object")
                f_clang = disassemble_by_func(clang_o)
                f_evis = disassemble_by_func(evis_o)
                self.assertTrue(any(".pare.fast." in k for k in f_evis), f"scale_view guard missing: {sorted(f_evis)}")
                for fn in ("status_name", "cgoto_vm", "regex_like_state"):
                    self.assertEqual(f_clang[fn], f_evis[fn], f"evis-cc ({name}) perturbed untouched function {fn}")

    def test_real_tre_and_wren_parity_when_cached(self):
        """If open train_cc vendor sources are cached locally, verify 0/N machine code diffs on
        tre-match-parallel.c, tre-match-approx.c, regerror.c, and wren_vm.c."""
        vendor = Path.home() / ".cache/evis-train-cc/vendor"
        tre_dirs = list(vendor.glob("tre-0.9.0-*"))
        wren_dirs = list(vendor.glob("wren-0.4.0-*"))
        if not tre_dirs and not wren_dirs:
            self.skipTest("train_cc vendor cache not populated")

        clang = clang_bin()
        base = ("-march=native", "-ffunction-sections")
        cases = []
        if tre_dirs:
            td = tre_dirs[0]
            tre_gen = self.work / "tre_gen"
            tre_gen.mkdir(exist_ok=True)
            shutil.copyfile(TOOLS / "evis_bench/train_cc_src/tre_config.h", tre_gen / "config.h")
            tf = (*base, "-std=gnu17", "-DNDEBUG", "-DHAVE_CONFIG_H", "-w", f"-I{tre_gen}", f"-I{td}/lib", f"-I{td}/local_includes")
            for rel in ("lib/tre-match-parallel.c", "lib/tre-match-approx.c", "lib/regerror.c"):
                cases.append((td / rel, tf))
        if wren_dirs:
            wd = wren_dirs[0]
            wf = (*base, "-std=gnu17", "-DNDEBUG", "-w", f"-I{wd}/src/include", f"-I{wd}/src/vm", f"-I{wd}/src/optional")
            cases.append((wd / "src/vm/wren_vm.c", wf))

        for src, flags in cases:
            with self.subTest(file=src.name):
                d = self.work / f"real-{src.stem}"
                d.mkdir(exist_ok=True)
                clang_o = d / "clang.o"
                run(clang, "-O3", *flags, "-c", src, "-o", clang_o)
                plain_o = pare_driver.plain(src, d, flags=flags)
                f_c, f_p = disassemble_by_func(clang_o), disassemble_by_func(plain_o)
                diffs = [k for k in f_c if f_c[k] != f_p.get(k)]
                self.assertEqual(diffs, [], f"{src.name}: differing functions {diffs}")


if __name__ == "__main__":
    ct.CDLL(None).prctl(4, 0, 0, 0, 0)  # PR_SET_DUMPABLE, 0
    unittest.main(verbosity=2)

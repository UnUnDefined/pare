#!/usr/bin/env python3
"""Wave-4 Track 1 comprehensive tests:
  1. Raw-length-first entry guards in evis_vec_symbolic.cpp, evis_seq_vec_prefix.cpp,
     evis_clang_guard.cpp, and LENGTH_FIRST arbiter/adapter accounting.
  2. PinUnroll on constant-exit removal in evis_hints.cpp (rsdict select1_raw shape)
     without over-pinning constant-preserved, vectorizable, or runtime-bounded loops.
  3. C/C++ guard short-run filter in evis_clang_guard.cpp + tools/evis_cli/cc.py
     (multi-block short-circuit beside() + dropping vector.memcheck pure copies while
     retaining stb_vorbis/speexdsp/fann shapes).
  4. P19a target-blind callee fingerprint in evis_common.cpp + evis_vec_symbolic.cpp
     (count == wall64 callee/Turn/pare_ext parity while preserving semantic sensitivity).

Run (Release):
    python3 -B tools/evis_slot.py --slots 2 -- python3 -B tools/test_evis_w4_entry_and_latency.py -v
Run (ASan + UBSan via opt):
    python3 -B tools/evis_slot.py --slots 2 -- env SANITIZE=1 python3 -B tools/test_evis_w4_entry_and_latency.py -v
"""
import atexit
import ctypes
import functools
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import evis_test_plugin  # noqa: E402
from evis_cli import cc  # noqa: E402
from evis_opt import adapters, arbiter, plan_schema  # noqa: E402
from evis_opt.types import CostVector, LoopFacts, OptCandidate  # noqa: E402
from pare_clang import apart_guard, driver as clang_driver  # noqa: E402
from pare_opt_x86 import kernels as seq_kernels  # noqa: E402
from pare_opt_x86_ext import kernels as vec_kernels  # noqa: E402

ASAN = os.environ.get("SANITIZE") == "1"
WORK = Path(tempfile.mkdtemp(prefix=f"w4t1-test-{os.getpid()}-", dir=str(ROOT / "target")))
atexit.register(lambda: shutil.rmtree(WORK, ignore_errors=True))
once = functools.lru_cache(None)
ZERO = "0" * 64


def _run(cmd, env=None, ok=True, **kw):
    clean = {k: v for k, v in os.environ.items() if not k.startswith(("PARE_", "EVIS_")) and k not in ("RUSTFLAGS", "SANITIZE")}
    r = subprocess.run(
        [str(x) for x in cmd],
        env={**clean, **{k: str(v) for k, v in (env or {}).items()}},
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
        timeout=600,
        **kw,
    )
    if ok and r.returncode:
        raise AssertionError(f"{' '.join(map(str, cmd))[:400]}\n{r.stderr[-3000:]}")
    return r


@once
def evis_plugin():
    return evis_test_plugin.evis(ASAN)


@once
def watched():
    if not ASAN:
        return {}
    libs = " ".join(_run(["gcc", f"-print-file-name={x}"]).stdout.strip() for x in ("libasan.so", "libubsan.so"))
    return {
        "LD_PRELOAD": libs,
        "ASAN_OPTIONS": "detect_leaks=0:alloc_dealloc_mismatch=0:detect_container_overflow=0:halt_on_error=1",
        "UBSAN_OPTIONS": "print_stacktrace=1:halt_on_error=1",
    }


def llvm_bin(name):
    return clang_driver.llvm() / name


def clang_bin():
    return clang_driver.clang() / "bin/clang"


def run_opt(ir_in, ir_out, passes, plugin=True, env=None, extra_args=()):
    cmd = [llvm_bin("opt")]
    if plugin:
        cmd.append(f"-load-pass-plugin={evis_plugin()}")
    cmd.extend([f"-passes={passes}", "-S", *extra_args, str(ir_in), "-o", str(ir_out)])
    full_env = {**(watched() if plugin else {}), **(env or {})}
    r = _run(cmd, env=full_env)
    if ASAN:
        combined = r.stderr + r.stdout
        assert "AddressSanitizer" not in combined and "runtime error:" not in combined, combined[-3000:]
    return ir_out.read_text(encoding="utf-8"), r.stderr


def extract_fn(ir_text, name):
    m = re.search(rf'^define [^\n]*?@"?{re.escape(name)}"?\(.*?^\}}', ir_text, re.M | re.S)
    return m.group(0) if m else None


def split_blocks(fn_ir):
    blocks, cur = {"<entry>": []}, "<entry>"
    for line in fn_ir.splitlines()[1:-1]:
        m = re.match(r'^([A-Za-z0-9_$.-]+):', line)
        if m:
            cur = m.group(1)
            blocks.setdefault(cur, [])
        else:
            blocks[cur].append(line)
    if not any(s.strip() for s in blocks["<entry>"]):
        blocks.pop("<entry>", None)
    return blocks


def compile_ir_to_so(ir_path, so_path):
    obj = so_path.with_suffix(".o")
    _run([llvm_bin("llc"), "-O3", "-filetype=obj", "-relocation-model=pic", "-mcpu=x86-64-v3", str(ir_path), "-o", str(obj)])
    _run([clang_bin(), "-shared", str(obj), "-o", str(so_path)])
    return obj, ctypes.CDLL(str(so_path))


def _evis_digests():
    """Read compiled vec_source and seq_kernels digests from the plugin build."""
    from evis_cli import driver
    prev = os.environ.get("EVIS_PLUGIN")
    os.environ["EVIS_PLUGIN"] = str(evis_plugin())
    try:
        return driver.Libevis().digests()
    finally:
        if prev is None:
            os.environ.pop("EVIS_PLUGIN", None)
        else:
            os.environ["EVIS_PLUGIN"] = prev


# ===================================================================================================
# 1. Raw-length-first entry guard in evis_vec_symbolic.cpp
# ===================================================================================================

VEC_OVERFLOW_C = r"""
#include <stdint.h>
#include <stddef.h>

struct Queue {
    uint32_t *next;
    uint32_t *prev;
    uint64_t *stamp;
    uint64_t counter;
    uint32_t last;
};

/* import_literal-shaped loop: 64-bit trip count [old_vars, new_vars), plus 32-bit index
   truncation and struct-field loads (counter, next, prev, stamp) that create multiple
   overflow guards + Op::Init loads before the loop body. */
__attribute__((noinline))
void init_entries(struct Queue *q, size_t old_vars, size_t new_vars) {
    uint32_t *next = q->next;
    uint32_t *prev = q->prev;
    uint64_t *stamp = q->stamp;
    uint64_t s = q->counter;
    uint32_t last = q->last;
    for (size_t idx = old_vars; idx < new_vars; ++idx) {
        uint32_t v = (uint32_t)idx;
        prev[idx] = last;
        next[idx] = 0xffffffffu;
        stamp[idx] = s++;
        last = v;
    }
    q->counter = s;
    q->last = last;
}
"""


class Part1RawLengthFirstVecSymbolic(unittest.TestCase):
    def test_raw_length_precedes_min_chain_and_preserves_semantics(self):
        d = WORK / "vec_raw_first"
        d.mkdir(parents=True, exist_ok=True)
        src = d / "init_entries.c"
        src.write_text(VEC_OVERFLOW_C, encoding="utf-8")
        raw_ll = d / "raw.ll"
        _run([clang_bin(), "-O3", "-march=x86-64-v3", "-fPIC", "-Xclang", "-disable-llvm-optzns", "-S", "-emit-llvm", str(src), "-o", str(raw_ll)])

        # Survey to obtain the exact function IR fingerprint and turn digest.
        survey_dir = d / "survey"
        survey_dir.mkdir(parents=True, exist_ok=True)
        run_opt(
            raw_ll,
            d / "surveyed.ll",
            "default<O3>",
            env={
                "EVIS_SURVEY": str(survey_dir),
                "EVIS_SURVEY_ENGINES": "vec",
                "EVIS_ENGINES": "vec",
            },
        )
        vec_files = sorted((survey_dir / "vec").glob("*.json"))
        self.assertTrue(vec_files, "expected vec survey JSON")
        doc = json.loads(vec_files[0].read_text(encoding="utf-8"))
        loops = [x for x in doc["loops"] if x["function"] == "init_entries" and "turn" in x]
        self.assertTrue(loops, f"init_entries loop not summarized: {doc['loops']}")
        loop = loops[0]
        ir_fp = doc["functions"]["init_entries"]
        turn_sha = loop["turn"]

        # Build a sealed evis.plan.v1 entry lowering init_entries with vec_lanes=8.
        vec_key, seq_key = _evis_digests()
        entry = {
            "id": "low_0001",
            "engine": "vec",
            "kind": "vec_lanes",
            "function": "init_entries",
            "region": f"init_entries#L{loop['header']}",
            "hook": "optimizer_early",
            "ir_sha256": ir_fp,
            "header": loop["header"],
            "priority": 100,
            "params": {"lanes": 8, "turn_sha256": turn_sha, "min": 16},
            "proof": "test:raw_length_first",
        }
        plan = plan_schema.build_plan({"stage2_lowering": [entry]}, vec_key, seq_key)
        plan_path = d / "plan.json"
        plan_schema.write_plan(plan_path, plan)
        log_path = d / "log.jsonl"

        # 1) Inspect unoptimized post-lowering IR (stop right after evis-lower on OptimizerEarly IR).
        pre_opt_ll = d / "pre_opt.ll"
        run_opt(raw_ll, pre_opt_ll, "default<O3>", plugin=False)
        # Apply full default<O3> with our plan (proves lowering fires cleanly under Release & ASan).
        lowered_ll = d / "lowered.ll"
        lowered_text, _ = run_opt(
            raw_ll,
            lowered_ll,
            "default<O3>",
            env={"EVIS_PLAN": str(plan_path), "EVIS_LOG": str(log_path), "EVIS_ENGINES": "vec"},
        )
        log_rows = [json.loads(x) for x in log_path.read_text(encoding="utf-8").splitlines() if x.strip()]
        self.assertTrue(any(r.get("function") == "init_entries" and r.get("action") == "lowered" for r in log_rows), log_rows)

        fn_ir = extract_fn(lowered_text, "init_entries")
        self.assertIsNotNone(fn_ir)
        blocks = split_blocks(fn_ir)
        self.assertIn("evis.count", blocks, f"expected raw-length-first evis.count block:\n{fn_ir}")
        # Find the predecessor block that branches to evis.count and evis.rest (the raw length test).
        pred_names = [b for b, lines in blocks.items() if any("label %evis.count" in ln and "label %evis.rest" in ln for ln in lines)]
        self.assertEqual(len(pred_names), 1, f"expected single raw-length branch to evis.count/evis.rest:\n{fn_ir}")
        raw_text = "\n".join(blocks[pred_names[0]])
        count_text = "\n".join(blocks["evis.count"])
        self.assertNotIn("llvm.umin", raw_text, f"umin min-chain must NOT run before raw length branch:\n{raw_text}")
        self.assertNotIn("llvm.usub.sat", raw_text, f"usub.sat must NOT run before raw length branch:\n{raw_text}")
        self.assertIn("icmp", raw_text, f"expected raw icmp in pre-branch block:\n{raw_text}")
        self.assertIn("llvm.umin", count_text, f"expected overflow umin chain inside evis.count:\n{count_text}")

        # 2) Verify x86-64 asm ordering: raw sub+cmp+jb appears BEFORE cmovb / movabs min-chain.
        plain_ll = d / "plain.ll"
        run_opt(raw_ll, plain_ll, "default<O3>", plugin=False)
        plain_obj, lib_plain = compile_ir_to_so(plain_ll, d / "libplain.so")
        evis_obj, lib_evis = compile_ir_to_so(lowered_ll, d / "libevis.so")
        asm = _run(["objdump", "-d", str(evis_obj)]).stdout
        m = re.search(r"<init_entries>:(.*?)(?:\n\n|\Z)", asm, re.S)
        self.assertIsNotNone(m)
        fn_asm = m.group(1)
        # First branch against raw threshold ($0x10, $0xf, or negated $0xfffffffffffffff0) before any cmovb min-chain!
        first_cmov = fn_asm.find("cmovb")
        first_cmp_16 = re.search(r"cmp\s+\$0x(?:10|f|fffffffffffffff0),", fn_asm)
        self.assertIsNotNone(first_cmp_16, f"expected raw length compare in asm:\n{fn_asm}")
        if first_cmov != -1:
            self.assertLess(first_cmp_16.start(), first_cmov, f"raw length cmp must precede cmovb min-chain:\n{fn_asm}")

        # 3) Bit-exact native execution across 0, 1, 2, 15, 16, 17, 31, 32, 100, and old_vars > new_vars.
        class Queue(ctypes.Structure):
            _fields_ = [
                ("next", ctypes.POINTER(ctypes.c_uint32)),
                ("prev", ctypes.POINTER(ctypes.c_uint32)),
                ("stamp", ctypes.POINTER(ctypes.c_uint64)),
                ("counter", ctypes.c_uint64),
                ("last", ctypes.c_uint32),
            ]

        for lib in (lib_plain, lib_evis):
            lib.init_entries.argtypes = [ctypes.POINTER(Queue), ctypes.c_size_t, ctypes.c_size_t]
            lib.init_entries.restype = None

        cap = 300
        for old_v, new_v in ((0, 0), (5, 5), (5, 6), (5, 7), (10, 25), (10, 26), (10, 27), (0, 64), (7, 139), (50, 20)):
            outs = []
            for lib in (lib_plain, lib_evis):
                nxt = (ctypes.c_uint32 * cap)(*[0xAAAAAAAA] * cap)
                prv = (ctypes.c_uint32 * cap)(*[0xBBBBBBBB] * cap)
                stp = (ctypes.c_uint64 * cap)(*[0xCCCCCCCCCCCCCCCC] * cap)
                q = Queue(nxt, prv, stp, 1000 + old_v, 77)
                lib.init_entries(ctypes.byref(q), old_v, new_v)
                outs.append((list(nxt), list(prv), list(stp), q.counter, q.last))
            self.assertEqual(outs[0], outs[1], f"mismatch for ({old_v}, {new_v})")


# ===================================================================================================
# 2. Raw-length-first entry guard in evis_seq_vec_prefix.cpp
# ===================================================================================================

SEQ_PREFIX_C = r"""
#include <stdint.h>
#include <stddef.h>

struct Stack {
    uint32_t *begin;
    uint32_t *end;
    uint32_t *alloc;
};

__attribute__((noinline))
void grow_stack(struct Stack *s);

/* kitten_clause_with_id_and_exception-shaped loop: push literals from [src, src_end) into stack. */
__attribute__((noinline))
void push_lits_ptr(struct Stack *s, const uint32_t *src, const uint32_t *src_end) {
    for (const uint32_t *p = src; p != src_end; ++p) {
        if (s->end == s->alloc)
            grow_stack(s);
        *s->end++ = *p ^ 0x5a5a5a5au;
    }
}

/* Signed counter shape: tests that signed bounds also get raw-length-first without xor/usub_sat in chunk. */
__attribute__((noinline))
void push_lits_signed(struct Stack *s, const uint32_t *src, int64_t n) {
    for (int64_t i = 0; i < n; ++i) {
        if (s->end == s->alloc)
            grow_stack(s);
        *s->end++ = src[i] + 3u;
    }
}
"""

GROW_HELPER_C = r"""
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

struct Stack {
    uint32_t *begin;
    uint32_t *end;
    uint32_t *alloc;
};

void grow_stack(struct Stack *s) {
    size_t len = (size_t)(s->end - s->begin);
    size_t cap = (size_t)(s->alloc - s->begin);
    size_t ncap = cap ? cap * 2 : 4;
    uint32_t *nb = (uint32_t *)malloc(ncap * sizeof(uint32_t));
    if (len)
        memcpy(nb, s->begin, len * sizeof(uint32_t));
    free(s->begin);
    s->begin = nb;
    s->end = nb + len;
    s->alloc = nb + ncap;
}
"""


class Part1RawLengthFirstSeqVecPrefix(unittest.TestCase):
    def test_seq_vec_prefix_raw_length_first_and_execution(self):
        d = WORK / "seq_prefix_raw_first"
        d.mkdir(parents=True, exist_ok=True)
        src = d / "prefix.c"
        src.write_text(SEQ_PREFIX_C, encoding="utf-8")
        helper = d / "grow.c"
        helper.write_text(GROW_HELPER_C, encoding="utf-8")
        raw_ll = d / "raw.ll"
        _run([clang_bin(), "-O3", "-march=x86-64-v3", "-fPIC", "-Xclang", "-disable-llvm-optzns", "-S", "-emit-llvm", str(src), "-o", str(raw_ll)])

        plain_ll = d / "plain.ll"
        run_opt(raw_ll, plain_ll, "default<O3>", plugin=False)

        log_path = d / "vec_prefix.jsonl"
        lowered_ll = d / "lowered.ll"
        lowered_text, _ = run_opt(
            raw_ll,
            lowered_ll,
            "default<O3>",
            env={
                "EVIS_ENGINES": "vec_prefix",
                "EVIS_VEC_PREFIX": "1",
                "EVIS_VEC_PREFIX_MIN": "16",
                "EVIS_LOG": str(log_path),
            },
        )
        rows = [json.loads(x) for x in log_path.read_text(encoding="utf-8").splitlines() if x.strip()]
        applied = {r["function"]: r for r in rows if r.get("applied")}
        self.assertIn("push_lits_ptr", applied, f"push_lits_ptr not lowered: {rows}")
        self.assertIn("push_lits_signed", applied, f"push_lits_signed not lowered: {rows}")

        # Verify IR ordering for both pointer-diff and signed-counter loops:
        # evis.chunk performs raw length test ONLY (zero usub.sat, zero umin, zero header load, zero sign-flip xor).
        for fn in ("push_lits_ptr", "push_lits_signed"):
            fn_ir = extract_fn(lowered_text, fn)
            self.assertIsNotNone(fn_ir, f"missing {fn}")
            blocks = split_blocks(fn_ir)
            self.assertIn("evis.chunk", blocks, f"missing evis.chunk in {fn}:\n{fn_ir}")
            chunk_text = "\n".join(blocks["evis.chunk"])
            self.assertNotIn("llvm.usub.sat", chunk_text, f"usub.sat leaked into evis.chunk of {fn}:\n{chunk_text}")
            self.assertNotIn("llvm.umin", chunk_text, f"umin leaked into evis.chunk of {fn}:\n{chunk_text}")
            self.assertNotIn(" load ", chunk_text, f"memory load leaked into evis.chunk of {fn}:\n{chunk_text}")
            self.assertNotIn("9223372036854775808", chunk_text, f"signed flip xor leaked into evis.chunk of {fn}:\n{chunk_text}")
            self.assertRegex(chunk_text, r"icmp u(?:ge|gt|lt|le)", f"expected raw length icmp in evis.chunk of {fn}:\n{chunk_text}")

        # Compile + link with grow_stack helper and check bit-exact execution across short, boundary, and growing runs.
        helper_o = d / "grow.o"
        _run([clang_bin(), "-O3", "-march=x86-64-v3", "-fPIC", "-c", str(helper), "-o", str(helper_o)])
        libs = {}
        for tag, ll_p in (("plain", plain_ll), ("evis", lowered_ll)):
            o = d / f"{tag}.o"
            so = d / f"lib{tag}.so"
            _run([llvm_bin("llc"), "-O3", "-filetype=obj", "-relocation-model=pic", "-mcpu=x86-64-v3", str(ll_p), "-o", str(o)])
            _run([clang_bin(), "-shared", str(o), str(helper_o), "-o", str(so)])
            libs[tag] = ctypes.CDLL(str(so))

        class Stack(ctypes.Structure):
            _fields_ = [("begin", ctypes.c_void_p), ("end", ctypes.c_void_p), ("alloc", ctypes.c_void_p)]

        libc = ctypes.CDLL("libc.so.6")
        libc.malloc.argtypes, libc.malloc.restype = [ctypes.c_size_t], ctypes.c_void_p
        libc.free.argtypes = [ctypes.c_void_p]

        for lib in libs.values():
            lib.push_lits_ptr.argtypes = [ctypes.POINTER(Stack), ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32)]
            lib.push_lits_signed.argtypes = [ctypes.POINTER(Stack), ctypes.POINTER(ctypes.c_uint32), ctypes.c_int64]

        data = (ctypes.c_uint32 * 200)(*[i * 2654435761 & 0xFFFFFFFF for i in range(200)])
        for n in (0, 1, 2, 3, 15, 16, 17, 32, 100, 180):
            for init_cap in (0, 4, 32, 256):
                for mode in ("ptr", "signed"):
                    outs = []
                    for tag in ("plain", "evis"):
                        buf = libc.malloc(init_cap * 4) if init_cap else None
                        st = Stack(buf, buf, (buf + init_cap * 4) if buf else None)
                        if mode == "ptr":
                            src_ptr = ctypes.cast(data, ctypes.POINTER(ctypes.c_uint32))
                            end_ptr = ctypes.cast(ctypes.addressof(data) + n * 4, ctypes.POINTER(ctypes.c_uint32))
                            libs[tag].push_lits_ptr(ctypes.byref(st), src_ptr, end_ptr)
                        else:
                            libs[tag].push_lits_signed(ctypes.byref(st), data, n)
                        got_len = (st.end - st.begin) // 4 if st.begin else 0
                        arr = (ctypes.c_uint32 * got_len).from_address(st.begin)[:] if got_len else []
                        if st.begin:
                            libc.free(st.begin)
                        outs.append((got_len, arr))
                    self.assertEqual(outs[0], outs[1], (mode, n, init_cap))
        # Negative n for signed counter must execute 0 turns identically.
        for neg in (-1, -100, -(1 << 40)):
            outs = []
            for tag in ("plain", "evis"):
                st = Stack(None, None, None)
                libs[tag].push_lits_signed(ctypes.byref(st), data, neg)
                outs.append((st.begin, st.end, st.alloc))
            self.assertEqual(outs[0], outs[1], neg)


# ===================================================================================================
# 3. Arbiter & adapters LENGTH_FIRST accounting for vec_lanes and seq_vec_prefix
# ===================================================================================================

class Part1ArbiterLengthFirst(unittest.TestCase):
    def _cand(self, kind, cost_kw=None, loop_kw=None, params=None):
        engine = "evis_vec" if kind == "lanes" else "evis_seq"
        base_cost = dict(
            scalar_uops_per_turn=8.0,
            kernel_uops_per_turn=1.0,
            entry_overhead_uops=10,
            peel_turns=0,
            min_turns=16,
            code_size_bytes=120,
            outlined=False,
        )
        base_loop = dict(data_dependent_exit=False, depth=1, function_loops=1, llvm_vectorized=False)
        base_params = {"lanes": 16, "turn_sha256": ZERO} if kind == "lanes" else {"min": 16}
        return OptCandidate(
            engine,
            kind,
            "m",
            "f",
            "OptimizerEarly",
            ZERO,
            1,
            "f#L1",
            "",
            {**base_params, **(params or {})},
            CostVector(**{**base_cost, **(cost_kw or {})}),
            ZERO,
            {},
            LoopFacts(**{**base_loop, **(loop_kw or {})}),
        )

    def _failed(self, c):
        return [g.name for g in arbiter.gates(c) if not g.passed]

    def test_membership_and_short_exit_accounting(self):
        self.assertIn("vec_lanes", arbiter.LENGTH_FIRST)
        self.assertIn("seq_vec_prefix", arbiter.LENGTH_FIRST)

        # seq_vec_prefix defaults to CHEAP_EXIT (2) for non-leaf, CHEAP_EXIT + PUSH (4) for leaf.
        p_nonleaf = self._cand("vec_prefix", dict(scalar_uops_per_turn=4.0))
        p_leaf_small = self._cand("vec_prefix", dict(scalar_uops_per_turn=4.0), dict(is_leaf=True))
        p_leaf_large = self._cand("vec_prefix", dict(scalar_uops_per_turn=8.0), dict(is_leaf=True))
        self.assertEqual(arbiter.short_exit_uops_of(p_nonleaf), 2)
        self.assertEqual(arbiter.short_exit_uops_of(p_leaf_small), 4)
        self.assertEqual(self._failed(p_nonleaf), [])
        # Leaf seq_vec_prefix pays 4 uops on short runs, exceeding most_in_front(scalar=4 -> 2)!
        self.assertEqual(self._failed(p_leaf_small), ["short_runs"])
        # When scalar turn is expensive (8 uops -> most_in_front = 4), leaf 4-uop exit passes.
        self.assertEqual(self._failed(p_leaf_large), [])

        # vec_lanes with honest short_exit_uops=2 passes, excessive short_exit_uops=5 on scalar=6 (most=3) fails.
        v_ok = self._cand("lanes", dict(scalar_uops_per_turn=6.0, short_exit_uops=2))
        v_bad = self._cand("lanes", dict(scalar_uops_per_turn=6.0, short_exit_uops=5))
        v_leaf_outlined_small = self._cand("lanes", dict(scalar_uops_per_turn=4.0, outlined=True, short_exit_uops=4), dict(is_leaf=True))
        self.assertEqual(self._failed(v_ok), [])
        self.assertEqual(self._failed(v_bad), ["short_runs"])
        self.assertEqual(self._failed(v_leaf_outlined_small), ["short_runs"])
        # Multi-turn win with data-dependent exit and entry <= SHORT_EXIT (12) passes without needing peel.
        v_stop_ok = self._cand("lanes", dict(scalar_uops_per_turn=10.0, entry_overhead_uops=12, short_exit_uops=2), dict(data_dependent_exit=True))
        v_stop_heavy = self._cand("lanes", dict(scalar_uops_per_turn=10.0, entry_overhead_uops=13, short_exit_uops=2), dict(data_dependent_exit=True))
        self.assertEqual(self._failed(v_stop_ok), [])
        self.assertEqual(self._failed(v_stop_heavy), ["short_runs"])


# ===================================================================================================
# 4. PinUnroll on constant-exit removal (evis_hints.cpp)
# ===================================================================================================

PIN_CONST_C = r"""
#include <stdint.h>
#include <stddef.h>

__attribute__((noinline, noreturn, cold))
void panic_oob(void) { __builtin_trap(); }

/* Positive 1 (tiny pure-ALU): rsdict::enum_code::select1_raw shape.
   Constant 64-turn bound alongside runtime `rank == 0` exit with a tiny 5-inst ALU body.
   Plain LLVM unrolls the constant-64 loop 8x with ZERO remainder loop, which beats both
   runtime-unrolled (double mispredict) and 1x unroll-disabled (taken-branch front-end cap),
   so evis_hints skips the counterproductive constant-exit removal. */
__attribute__((noinline))
uint64_t select1_like(uint64_t code, uint64_t rank) {
    for (uint32_t i = 0; i < 64u; ++i) {
        if (rank == 0)
            return (uint64_t)__builtin_ctzll(code);
        rank -= 1;
        code ^= code & (0ull - code);
    }
    return 0;
}

/* Positive 2 (non-tiny memory-accessing): constant 64-turn bound alongside runtime `rank == 0` exit.
   When an edge hint closes `i == 64`, the loop becomes runtime-bounded (`rank`) and LLVM -O3 would
   runtime-unroll it with an `and $7` prologue remainder loop unless evis_hints pins llvm.loop.unroll.disable. */
__attribute__((noinline))
uint64_t const_exit_mem_like(const uint64_t *tab, uint64_t acc, uint64_t rank) {
    for (uint32_t i = 0; i < 64u; ++i) {
        if (rank == 0)
            return acc;
        rank -= 1;
        uint64_t v = tab[acc & 63u];
        acc = (acc ^ v) + ((acc >> 7) | (v << 3));
    }
    return 0;
}

/* Negative 1 (bc7 / sweeping_field shape): constant 64-turn bound is KEPT, only a dead panic exit is removed.
   Constant upper bound stays <= 128 -> must NOT trigger constant-exit-removal pin. */
__attribute__((noinline))
uint64_t const_bound_kept(const uint32_t *a) {
    uint64_t acc = 0;
    for (uint32_t i = 0; i < 64u; ++i) {
        uint32_t x = a[i];
        if (((x * x) & 7u) == 5u)
            panic_oob();
        acc += (uint64_t)(x ^ (x >> 3));
    }
    return acc;
}

/* Negative 2 (mlkem / runtime-bounded shape): loop is ALREADY runtime-bounded before the hint removes a dead panic.
   Must NOT trigger constant-exit-removal pin. */
__attribute__((noinline))
uint64_t runtime_bound_only(const uint32_t *a, size_t n) {
    uint64_t acc = 0;
    for (size_t i = 0; i < n; ++i) {
        uint32_t x = a[i];
        if (((x * x) & 7u) == 5u)
            panic_oob();
        acc = (acc * 31u) ^ (x + 1u);
    }
    return acc;
}
"""


def _count_loops_in_ir(fn_ir):
    """Count distinct backedges (loop headers) in an LLVM IR function."""
    blocks = split_blocks(fn_ir)
    order = {b: idx for idx, b in enumerate(blocks)}
    headers = set()
    for b, lines in blocks.items():
        for dst in re.findall(r"\blabel %([A-Za-z0-9_$.-]+)", "\n".join(lines)):
            if dst in order and order[dst] <= order[b]:
                headers.add(dst)
    return headers


class Part2PinUnrollConstantExitRemoval(unittest.TestCase):
    def test_const_exit_removal_pins_unroll_without_overpinning(self):
        d = WORK / "hints_const_pin"
        d.mkdir(parents=True, exist_ok=True)
        src = d / "pin_const.c"
        src.write_text(PIN_CONST_C, encoding="utf-8")
        raw_ll = d / "raw.ll"
        _run([clang_bin(), "-O3", "-march=x86-64-v3", "-fPIC", "-Xclang", "-disable-llvm-optzns", "-S", "-emit-llvm", str(src), "-o", str(raw_ll)])

        # Record hints metadata at OptimizerEarly.
        rec_dir = d / "rec"
        rec_dir.mkdir(parents=True, exist_ok=True)
        run_opt(
            raw_ll,
            d / "plain.ll",
            "default<O3>",
            env={"EVIS_SURVEY": str(rec_dir), "EVIS_SURVEY_ENGINES": "hints", "EVIS_ENGINES": "hints"},
        )
        recs = {}
        for f in sorted((rec_dir / "hints").glob("record-*.jsonl")):
            for line in f.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    recs[row["function"]] = row

        for fn in ("select1_like", "const_exit_mem_like", "const_bound_kept", "runtime_bound_only"):
            self.assertIn(fn, recs, f"missing hint record for {fn}")

        # Build edge hints for each of the four functions:
        # 1) select1_like & const_exit_mem_like: close the constant i==64 exit edge (leaving rank==0 exit).
        # 2) const_bound_kept & runtime_bound_only: close the dead panic_oob exit edge.
        stage1 = []
        for idx, fn in enumerate(("select1_like", "const_exit_mem_like", "const_bound_kept", "runtime_bound_only"), 1):
            r = recs[fn]
            loop_info = r["loops"][0]
            loop_blocks = set(loop_info["blocks"])
            chosen = None
            for bidx, b in enumerate(r["blocks"]):
                if bidx not in loop_blocks or "tests" not in b or b["tests"].startswith("switch "):
                    continue
                outs = [t for t in b["to"] if t not in loop_blocks]
                if not outs:
                    continue
                if fn in ("select1_like", "const_exit_mem_like"):
                    # The constant bound exit compares i32 (0..64) while rank is i64.
                    if "i32" in b["tests"]:
                        chosen = (bidx, b, outs[0])
                        break
                else:
                    # Panic exit targets block ending with unreachable.
                    for t in outs:
                        if "unreachable" in r["blocks"][t]["ops"]:
                            chosen = (bidx, b, t)
                            break
                if chosen:
                    break
            self.assertIsNotNone(chosen, f"failed to locate target exit edge in {fn}: {r}")
            bidx, b, to = chosen
            stage1.append(
                {
                    "id": f"hint_{idx:04d}",
                    "module": r["module"],
                    "function": fn,
                    "hook": "optimizer_early",
                    "ir_sha256": r["fingerprint"],
                    "blocks": len(r["blocks"]),
                    "hints": [
                        {
                            "id": f"h_{fn}",
                            "kind": "edge",
                            "block": bidx,
                            "to": to,
                            "tests": b["tests"],
                            "loop": {"header": loop_info["header"], "depth": loop_info["depth"]},
                            "panic": fn not in ("select1_like", "const_exit_mem_like"),
                            "requires": [],
                        }
                    ],
                    "proof": "test:pin_const_exit",
                }
            )

        vec_key, seq_key = _evis_digests()
        plan = plan_schema.build_plan({"stage1_hints": stage1}, vec_key, seq_key)
        plan_path = d / "hints_plan.json"
        plan_schema.write_plan(plan_path, plan)
        log_path = d / "hints_log.jsonl"

        hinted_ll = d / "hinted.ll"
        hinted_text, _ = run_opt(
            raw_ll,
            hinted_ll,
            "default<O3>",
            env={"EVIS_PLAN": str(plan_path), "EVIS_LOG": str(log_path), "EVIS_ENGINES": "hints"},
        )
        log_rows = [json.loads(x) for x in log_path.read_text(encoding="utf-8").splitlines() if x.strip()]
        applied = {hid: status for row in log_rows for hid, status in row.get("hints", [])}
        self.assertEqual(applied.get("h_select1_like"), "tiny constant-bounded loop keeps remainder-free unrolling", applied)
        self.assertEqual(applied.get("h_const_exit_mem_like"), "applied", applied)
        self.assertEqual(applied.get("h_const_bound_kept"), "applied", applied)
        self.assertEqual(applied.get("h_runtime_bound_only"), "applied", applied)

        # 1a) Tiny pure-ALU constant-64 loop (select1_like): hint skipped, plain remainder-free unrolling preserved.
        sel_ir = extract_fn(hinted_text, "select1_like")
        self.assertIsNotNone(sel_ir)
        sel_headers = _count_loops_in_ir(sel_ir)
        self.assertEqual(len(sel_headers), 1, f"select1_like should keep plain remainder-free loop! headers={sel_headers}\n{sel_ir}")
        self.assertNotIn("prol", sel_ir, f"unexpected unroll prologue in select1_like:\n{sel_ir}")
        self.assertNotIn("epil", sel_ir, f"unexpected unroll epilogue in select1_like:\n{sel_ir}")
        self.assertNotIn("xtraiter", sel_ir, f"unexpected runtime unroll remainder math in select1_like:\n{sel_ir}")

        # 1b) Non-tiny memory-accessing constant-64 loop (const_exit_mem_like): hint applied AND unroll-pinned (NO remainder loop!).
        mem_ir = extract_fn(hinted_text, "const_exit_mem_like")
        self.assertIsNotNone(mem_ir)
        mem_headers = _count_loops_in_ir(mem_ir)
        self.assertEqual(len(mem_headers), 1, f"const_exit_mem_like was runtime-unrolled with remainder loop! headers={mem_headers}\n{mem_ir}")
        self.assertNotIn("prol", mem_ir, f"unexpected unroll prologue in const_exit_mem_like:\n{mem_ir}")
        self.assertNotIn("epil", mem_ir, f"unexpected unroll epilogue in const_exit_mem_like:\n{mem_ir}")
        self.assertNotIn("xtraiter", mem_ir, f"unexpected runtime unroll remainder math in const_exit_mem_like:\n{mem_ir}")

        # 2) Negative check 1: const_bound_kept MUST NOT be pinned (still vectorizes or unrolls cleanly, no panic_oob).
        kept_ir = extract_fn(hinted_text, "const_bound_kept")
        self.assertNotIn("panic_oob", kept_ir)
        self.assertTrue("<4 x i32>" in kept_ir or "<8 x i32>" in kept_ir or len(_count_loops_in_ir(kept_ir)) == 0,
                        f"const_bound_kept should still vectorize/unroll:\n{kept_ir}")

        # 3) Negative check 2: runtime_bound_only MUST NOT be pinned (still unrolls with prologue/vectorizes cleanly, no panic_oob).
        rt_ir = extract_fn(hinted_text, "runtime_bound_only")
        self.assertNotIn("panic_oob", rt_ir)
        # In O3, runtime_bound_only (scalar recurrence acc*31 ^ (x+1)) is runtime-unrolled (2 loops: prol + main).
        self.assertGreaterEqual(len(_count_loops_in_ir(rt_ir)), 2, f"runtime_bound_only should NOT be unroll-pinned:\n{rt_ir}")

        # 4) Native execution parity for both select1_like and const_exit_mem_like across valid ranks.
        _, lib_plain = compile_ir_to_so(d / "plain.ll", d / "libplain.so")
        _, lib_hinted = compile_ir_to_so(hinted_ll, d / "libhinted.so")
        for lib in (lib_plain, lib_hinted):
            lib.select1_like.argtypes = [ctypes.c_uint64, ctypes.c_uint64]
            lib.select1_like.restype = ctypes.c_uint64
            lib.const_exit_mem_like.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_uint64, ctypes.c_uint64]
            lib.const_exit_mem_like.restype = ctypes.c_uint64
        for code in (0xFFFFFFFFFFFFFFFF, 0xAAAAAAAAAAAAAAAA, 0x8000000000000001, 0x0123456789ABCDEF, 1 << 63):
            pop = bin(code).count("1")
            for rank in range(pop):
                self.assertEqual(lib_plain.select1_like(code, rank), lib_hinted.select1_like(code, rank), (hex(code), rank))
        tab = (ctypes.c_uint64 * 64)(*((i * 0x9E3779B97F4A7C15 + 7) & 0xFFFFFFFFFFFFFFFF for i in range(64)))
        for rank in (0, 1, 7, 8, 15, 31, 63):
            self.assertEqual(lib_plain.const_exit_mem_like(tab, 0x12345, rank), lib_hinted.const_exit_mem_like(tab, 0x12345, rank), rank)


# ===================================================================================================
# 5. Clang guard raw-trip-count-first + cc.py short-run filter & multi-block beside()
# ===================================================================================================

GUARD_C = r"""
#include <stdint.h>
#include <stddef.h>

struct View { uint8_t *at; size_t len; };

/* Alias guard with pointer-overlap checks. */
void scale_view(struct View *dst, const struct View *src) {
    for (size_t i = 0; i < dst->len; ++i)
        dst->at[i] = (uint8_t)(dst->at[i] + 3u * src->at[i]);
}

/* Read-only 32-bit no-wrap guard (speexdsp shape). */
float interp_gather_u32(const float *table, const float *in, uint32_t n,
                        uint32_t base, uint32_t stride, uint32_t sub_off) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (uint32_t i = 0; i < n; i++) {
        uint32_t idx = (uint32_t)(base + i * stride) - sub_off;
        float v = in[i];
        s0 += v * table[idx];
        s1 += v * table[idx + 1u];
        s2 += v * table[idx + 2u];
        s3 += v * table[idx + 3u];
    }
    return s0 + s1 + s2 + s3;
}
"""


class Part3ClangGuardRawFirstAndShortRunFilter(unittest.TestCase):
    def test_clang_guard_raw_trip_first_and_dual_solver_proof(self):
        d = WORK / "clang_guard_raw_first"
        d.mkdir(parents=True, exist_ok=True)
        src = d / "guards.c"
        src.write_text(GUARD_C, encoding="utf-8")
        raw_ll = d / "raw.ll"
        _run([clang_bin(), "-O3", "-march=x86-64-v3", "-fPIC", "-Xclang", "-disable-llvm-optzns", "-S", "-emit-llvm", str(src), "-o", str(raw_ll)])

        draft_dir = d / "draft_survey"
        contracts_dir = d / "contracts"
        draft_dir.mkdir(parents=True, exist_ok=True)
        contracts_dir.mkdir(parents=True, exist_ok=True)
        draft_ll = d / "draft.ll"
        draft_text, _ = run_opt(
            raw_ll,
            draft_ll,
            "default<O3>",
            env={
                "EVIS_CLANG_GUARD": "draft",
                "EVIS_SURVEY": str(draft_dir),
                "EVIS_SURVEY_ENGINES": "clang_guard",
                "EVIS_CONTRACT_OUT": str(contracts_dir),
                "EVIS_CONTRACT_MODE": "full",
                "EVIS_CONTRACT_FLAGS": "calls,undef,float,blocks,function,locs",
                "EVIS_ENGINES": "all",
            },
        )
        guard_jsons = sorted((draft_dir / "clang_guard").glob("*.json"))
        self.assertTrue(guard_jsons, "no clang_guard draft JSON emitted")
        draft_doc = json.loads(guard_jsons[0].read_text(encoding="utf-8"))
        by_id = {x["id"]: x for x in draft_doc["loops"]}
        self.assertIn("scale_view#0", by_id)
        self.assertIn("interp_gather_u32#0", by_id)

        # Verify 3-block short-circuit guard CFG (entry -> checks | short) BEFORE proving!
        for gid in ("scale_view#0", "interp_gather_u32#0"):
            gname = by_id[gid]["guard"]
            g_ir = extract_fn(draft_text, gname)
            self.assertIsNotNone(g_ir, f"guard function {gname} missing in draft.ll")
            gblocks = split_blocks(g_ir)
            self.assertGreaterEqual(len(gblocks), 2, f"guard {gname} must split raw trip-count from heavy checks:\n{g_ir}")
            # First block (entry) must branch on raw trip count (icmp ult) and must NOT contain ptrtoint or mul!
            first_bb = next(iter(gblocks.values()))
            first_text = "\n".join(first_bb)
            self.assertIn("icmp ult", first_text, f"entry block of {gname} must test raw trip count first:\n{g_ir}")
            self.assertNotIn("ptrtoint", first_text, f"ptrtoint must NOT be in entry block of {gname}:\n{g_ir}")
            self.assertNotIn("mul ", first_text, f"address/bound multiply must NOT be in entry block of {gname}:\n{g_ir}")

        # Verify Bitwuzla + Z3 accept the 3-block short-circuit guards!
        from pare_contract import schema
        contracts = schema.load(contracts_dir, check=False).contracts
        for gid, expect_noalias in (("scale_view#0", True), ("interp_gather_u32#0", False)):
            params, ev = apart_guard.prove(by_id[gid], contracts)
            self.assertEqual(bool(params), expect_noalias, f"unexpected noalias for {gid}: {(params, ev)}")
            self.assertEqual(ev["loop"], gid)
            self.assertGreater(ev["goals"], 0, f"expected dual-solver goals for {gid}: {ev}")

    def test_cc_useful_short_run_filter_and_multiblock_beside(self):
        marks = """
!0 = distinct !{!0, !1, !2}
!1 = !{!"llvm.loop.isvectorized", i32 1}
!2 = !{!"llvm.loop.unroll.runtime.disable"}
!3 = distinct !{!3, !4}
!4 = !{!"llvm.loop.mustprogress"}
"""
        # Caller with TWO-BLOCK short-circuit guard (trip-count -> checks -> call, both falling back to slow) INSIDE an outer loop!
        caller_2block = """
define void @f(ptr %p, ptr %q, i64 %n, i1 %c) {
entry:
  br label %outer
outer:
  %t1 = icmp uge i64 %n, 32
  br i1 %t1, label %checks, label %slow
checks:
  %t2 = icmp ne ptr %p, %q
  br i1 %t2, label %call, label %slow
call:
  tail call void @f.pare.fast.0(ptr %p, ptr %q)
  br label %end
slow:
  %xs = load i64, ptr %p, align 8
  store i64 %xs, ptr %q, align 8
  br i1 %c, label %end, label %slow, !llvm.loop !3
end:
  br i1 %c, label %outer, label %out
out:
  ret void
}
"""
        # 1) csparse cs_amd#7 shape: vector.memcheck + pure load/store vector copy (no compute) -> DROPPED!
        cs_amd_copy = """
define internal void @f.pare.fast.0(ptr noalias %p, ptr noalias %q) {
iter.check:
  br i1 %c, label %scalar.ph, label %vector.memcheck
vector.memcheck:
  br i1 %c, label %scalar.ph, label %vector.body
vector.body:
  %v = load <4 x i64>, ptr %p, align 8
  store <4 x i64> %v, ptr %q, align 8
  br i1 %c, label %done, label %vector.body, !llvm.loop !0
scalar.ph:
  br label %done
done:
  ret void
}
"""
        # 2) stb_vorbis shape: vector compute (bitreverse / trunc+shuffle), no vector.memcheck -> KEPT!
        stb_copy = """
define internal void @f.pare.fast.0(ptr noalias %p, ptr noalias %q) {
entry:
  br label %vector.body
vector.body:
  %v = load <8 x i32>, ptr %p, align 4
  %r = tail call <8 x i32> @llvm.bitreverse.v8i32(<8 x i32> %v)
  store <8 x i32> %r, ptr %q, align 4
  br i1 %c, label %done, label %vector.body, !llvm.loop !0
done:
  ret void
}
"""
        # 3) speexdsp shape: no_wrap=1, SLP <4 x float> without !llvm.loop.isvectorized -> KEPT!
        speex_copy = """
define internal void @f.pare.fast.0(ptr noalias %p, ptr noalias %q) {
entry:
  br label %l
l:
  %v = load <4 x float>, ptr %p, align 4
  %m = fmul <4 x float> %v, %v
  store <4 x float> %m, ptr %q, align 4
  br i1 %c, label %done, label %l, !llvm.loop !3
done:
  ret void
}
"""
        # 4) fann shape: no_wrap=1, scalar FMA eliminating zext i32->i64 -> KEPT!
        caller_wrap = caller_2block.replace(
            "%xs = load i64, ptr %p, align 8",
            "%z = zext i32 %i to i64\n  %xs = load i64, ptr %p, align 8",
        )
        fann_copy = """
define internal void @f.pare.fast.0(ptr noalias %p, ptr noalias %q) {
entry:
  br label %l
l:
  %xs = load float, ptr %p, align 4
  %ys = fmul float %xs, %xs
  store float %ys, ptr %q, align 4
  br i1 %c, label %done, label %l, !llvm.loop !3
done:
  ret void
}
"""
        # 5) Already-vectorized slow loop behind 2-block short-circuit guard inside outer loop -> DROPPED ("of the loop itself")!
        caller_vec_slow = caller_2block.replace(
            "%xs = load i64, ptr %p, align 8\n  store i64 %xs, ptr %q, align 8\n  br i1 %c, label %end, label %slow, !llvm.loop !3",
            "%xs = load <8 x i32>, ptr %p, align 4\n  store <8 x i32> %xs, ptr %q, align 4\n  br i1 %c, label %end, label %slow, !llvm.loop !0",
        )

        d = WORK / "cc_useful"
        d.mkdir(parents=True, exist_ok=True)

        def check(tag, ir_text, no_wrap=0):
            f = d / f"{tag}.ll"
            f.write_text(ir_text + marks, encoding="utf-8")
            g = SimpleNamespace(params={"id": "f#0"}, evidence={"no_wrap": no_wrap})
            return cc.useful([g], SimpleNamespace(accepted=[]), f)["f#0"]

        self.assertIn("dropped:", check("cs_amd", caller_2block + cs_amd_copy, no_wrap=0))
        self.assertIn("runtime alias check", check("cs_amd2", caller_2block + cs_amd_copy, no_wrap=0))
        self.assertTrue(check("stb", caller_2block + stb_copy, no_wrap=0).startswith("kept: LLVM"))
        self.assertTrue(check("speex", caller_2block + speex_copy, no_wrap=1).startswith("kept:"))
        self.assertTrue(check("fann", caller_wrap + fann_copy, no_wrap=1).startswith("kept:"))
        # Crucial: multi-block beside() MUST still see the vectorized slow loop inside an outer loop!
        self.assertIn("of the loop itself", check("vec_slow_outer", caller_vec_slow + stb_copy, no_wrap=0))


# ===================================================================================================
# 6. P19a Target-blind callee fingerprint (evis_common.cpp + evis_vec_symbolic.cpp)
# ===================================================================================================

P19A_IR_TEMPLATE = """target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

define internal float @dot_lane(float noundef %a, float noundef %b) @CALLEE_ATTR_REF@ {
entry:
  %m = fmul float %a, %b
  %s = fadd float %m, 1.000000e+00
  %i = bitcast float %s to i32
  %j = add @SEM_FLAG@ i32 %i, 7
  %r = bitcast i32 %j to float
  ret float %r
}

define void @transform_scene(ptr noalias noundef %dst, ptr noalias noundef %src, i64 noundef %n) #0 {
entry:
  %ok = icmp ne i64 %n, 0
  br i1 %ok, label %loop, label %done
loop:
  %i = phi i64 [ 0, %entry ], [ %next, %loop ]
  %ps = getelementptr inbounds float, ptr %src, i64 %i
  %pd = getelementptr inbounds float, ptr %dst, i64 %i
  %x = load float, ptr %ps, align 4, !noundef !0
  %y = call float @dot_lane(float noundef %x, float noundef %x)
  store float %y, ptr %pd, align 4
  %next = add nuw i64 %i, 1
  %more = icmp ult i64 %next, %n
  br i1 %more, label %loop, label %done
done:
  ret void
}

attributes #0 = { nounwind "target-cpu"="x86-64-v3" }
@CALLEE_ATTR_DEF@
!0 = !{}
"""


class Part4P19aTargetBlindCalleeFingerprint(unittest.TestCase):
    def _survey(self, tag, attr_ref, attr_def, sem_flag=""):
        d = WORK / f"p19a_{tag}"
        d.mkdir(parents=True, exist_ok=True)
        ir = (
            P19A_IR_TEMPLATE.replace("@CALLEE_ATTR_REF@", attr_ref)
            .replace("@CALLEE_ATTR_DEF@", attr_def)
            .replace("@SEM_FLAG@", sem_flag)
        )
        ll = d / "in.ll"
        ll.write_text(ir, encoding="utf-8")
        surv = d / "survey"
        surv.mkdir()
        run_opt(
            ll,
            d / "out.ll",
            "evis-survey",
            env={"EVIS_SURVEY": str(surv), "EVIS_SURVEY_ENGINES": "vec", "EVIS_ENGINES": "vec"},
        )
        vec_json = sorted((surv / "vec").glob("*.json"))[0]
        doc = json.loads(vec_json.read_text(encoding="utf-8"))
        loop = next(x for x in doc["loops"] if x["function"] == "transform_scene" and "turn" in x)
        turn_sha = loop["turn"]
        turn_obj = doc["turns"][turn_sha]
        turn_json = json.loads(turn_obj["text"])
        block_names = sorted(b["name"] for b in turn_obj.get("blocks", []))
        return turn_sha, turn_json["callees"], block_names

    def test_count_and_wall64_callee_digests_and_block_names_match(self):
        # 1) count build (x86-64-v3, -gfni, -Crelro-level=off -> no nonlazybind) vs
        #    wall64 build (raptorlake, +gfni, nonlazybind, tune-cpu) vs no target attrs at all.
        t_count, c_count, b_count = self._survey(
            "count",
            "#1",
            'attributes #1 = { noinline nounwind "target-cpu"="x86-64-v3" "target-features"="+avx2,+fma,-gfni" }',
        )
        t_wall, c_wall, b_wall = self._survey(
            "wall64",
            "#1",
            'attributes #1 = { noinline nounwind nonlazybind "target-cpu"="raptorlake" "target-features"="+avx2,+fma,+gfni,+vaes" "tune-cpu"="raptorlake" }',
        )
        t_plain, c_plain, b_plain = self._survey(
            "plain_nounwind",
            "#1",
            "attributes #1 = { noinline nounwind }",
        )
        self.assertTrue(c_count, "expected non-empty callees list in Turn")
        self.assertEqual(c_count, c_wall, "target-cpu/target-features/tune-cpu must NOT change callee digest")
        self.assertEqual(c_count, c_plain, "target-only attributes must NOT change callee digest")
        self.assertEqual(t_count, t_wall, "Turn SHA-256 must match across count and wall64")
        self.assertEqual(t_count, t_plain, "Turn SHA-256 must match when target attrs are absent")
        self.assertEqual(b_count, b_wall, "pare_ext_<hash>_<W> block names must match across count and wall64")

        # Target-only attribute group (#1 with ONLY target-cpu) vs NO attribute group at all on the callee!
        t_only_tgt, c_only_tgt, _ = self._survey(
            "only_target",
            "#1",
            'attributes #1 = { "target-cpu"="x86-64-v3" "target-features"="+avx2" }',
        )
        t_no_attr, c_no_attr, _ = self._survey("no_attr", "", "")
        self.assertEqual(c_only_tgt, c_no_attr, "callee with only target attrs must match callee with no attrs")
        self.assertEqual(t_only_tgt, t_no_attr)

    def test_semantic_promises_still_change_callee_digest(self):
        t_base, c_base, _ = self._survey("sem_base", "#1", 'attributes #1 = { noinline nounwind "target-cpu"="x86-64-v3" }')
        t_nsw, c_nsw, _ = self._survey("sem_nsw", "#1", 'attributes #1 = { noinline nounwind "target-cpu"="x86-64-v3" }', sem_flag="nsw")
        t_ro, c_ro, _ = self._survey("sem_mem", "#1", 'attributes #1 = { noinline nounwind memory(none) "target-cpu"="x86-64-v3" }')
        self.assertNotEqual(c_base, c_nsw, "nsw semantic promise MUST change callee digest")
        self.assertNotEqual(t_base, t_nsw)
        self.assertNotEqual(c_base, c_ro, "memory(none) semantic attribute MUST change callee digest")
        self.assertNotEqual(t_base, t_ro)


if __name__ == "__main__":
    ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)
    unittest.main()

#!/usr/bin/env python3
"""Unit & integration tests for the 4 Wave 1 follow-up fixes (W2F):
  1. evis_contract.cpp: distinguish true cross-iteration LoopVectorize (`Mark && V`)
     from intra-iteration SLP inside a scalar loop (`!Mark && V`), preserving
     pare_contract.schema.validate_post_opt, evis_opt.adapters.Loops / arbiter,
     blackboard._vectorized, and legacy PARE_CONTRACT_OUT parity.
  2. coldexit_planner.py: enforce planner.idle(t, steps) guard (rejecting short
     trivial byte-move / fill loops with "only moves or fills, in few steps" while
     preserving compute loops, byte-rearranging loops, and force overrides).
  3. evis_hints.cpp: lightweight local cleanup (SimplifyCFG + ADCE + SimplifyCFG)
     at OptimizerEarlyEP instead of double-running full -O3 function simplification,
     while keeping rehearsal-driven unroll pinning intact.
  4. driver.py: strip rustc --error-format=json dep-info artifact lines before
     truncating pass-1 survey / pass-2 apply stderr diagnostics.

Run: python3 -B tools/test_evis_w1_followups.py [-v]
"""
import contextlib
import ctypes as ct
import functools
import io
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

from evis_cli import driver as cli_driver  # noqa: E402
from evis_contract import blackboard  # noqa: E402
from evis_opt import adapters, arbiter, plan_schema, vec  # noqa: E402
from evis_opt.types import ACCEPTED, REJECTED, CostVector, OptCandidate  # noqa: E402
from pare_contract import schema as contract_schema  # noqa: E402
from pare_opt_x86_ext import coldexit_planner  # noqa: E402
import test_evis_vec_coldexit as cold  # noqa: E402

PLUGIN = ROOT / "llvm-plugin"
HOME = ROOT / "target/w2f-followups-test"
ZERO = "0" * 64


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
    return {**env, "LD_LIBRARY_PATH": str(llvm() / "lib"), **{k: str(v) for k, v in more.items()}}


def run_opt(kind, ll, pipeline, out, **env):
    e = clean_env(**env)
    plugins = () if kind is None else (plugin(kind),)
    if kind == "asan":
        e |= {
            "LD_PRELOAD": run("g++", "-print-file-name=libasan.so").stdout.strip(),
            "UBSAN_OPTIONS": "print_stacktrace=1:halt_on_error=1",
            "ASAN_OPTIONS": "detect_leaks=0:alloc_dealloc_mismatch=0:detect_container_overflow=0:halt_on_error=1",
        }
    r = subprocess.run(
        [llvm() / "bin/opt", *(f"-load-pass-plugin={p}" for p in plugins), f"-passes={pipeline}", "-S", ll, "-o", out],
        env=e, capture_output=True, text=True, stdin=subprocess.DEVNULL,
    )
    errors = [x for x in r.stderr.splitlines() if "runtime error:" in x or "ERROR: AddressSanitizer" in x]
    if errors or r.returncode:
        raise AssertionError(f"opt {out.name} {env}: {r.returncode}\n{r.stderr[-5000:]}")
    return out


# ---------------------------------------------------------------------------------------------------------------------
# 1. evis_contract.cpp: SLP-scalar vs LoopVectorize classification

POST_OPT_C = r"""
#include <stdint.h>
#include <stddef.h>

struct Vec4 { float x, y, z, w; };

/* Early-exit loop whose body performs 4-wide float ops that SLPVectorizer packs into <4 x float>,
   while LoopVectorize CANNOT vectorize across turns because of the data-dependent early break. */
__attribute__((noinline))
size_t slp_early_exit(struct Vec4 *restrict dst, const struct Vec4 *restrict src, size_t n, float scale) {
    for (size_t i = 0; i < n; ++i) {
        float x = src[i].x, y = src[i].y, z = src[i].z, w = src[i].w;
        float det = x * w - y * z;
        if (det == 0.0f) return i;
        float inv = scale / det;
        dst[i].x = x * inv + 1.0f;
        dst[i].y = y * inv + 2.0f;
        dst[i].z = z * inv + 3.0f;
        dst[i].w = w * inv + 4.0f;
    }
    return n;
}

/* Countable loop that LLVM's LoopVectorize genuinely vectorizes across turns (llvm.loop.isvectorized = true). */
__attribute__((noinline))
void loop_vec_map(float *restrict dst, const float *restrict src, size_t n, float a, float b) {
    for (size_t i = 0; i < n; ++i) {
        dst[i] = src[i] * a + b;
    }
}

/* Pure scalar early-exit loop with no SLP vector instructions at all. */
__attribute__((noinline))
size_t pure_scalar_scan(const uint32_t *restrict src, size_t n, uint32_t target) {
    uint32_t acc = 0;
    for (size_t i = 0; i < n; ++i) {
        acc = (acc * 31u) ^ src[i];
        if (acc == target) return i;
    }
    return n;
}

/* Function containing BOTH a genuinely LoopVectorize'd loop AND an intra-iteration SLP early-exit loop. */
__attribute__((noinline))
size_t mixed_vec_and_slp(float *restrict fdst, const float *restrict fsrc,
                         struct Vec4 *restrict vdst, const struct Vec4 *restrict vsrc,
                         size_t n, float scale) {
    for (size_t i = 0; i < n; ++i) {
        fdst[i] = fsrc[i] * scale + 1.0f;
    }
    for (size_t i = 0; i < n; ++i) {
        float x = vsrc[i].x, y = vsrc[i].y, z = vsrc[i].z, w = vsrc[i].w;
        float det = x * w - y * z;
        if (det == 0.0f) return i;
        float inv = scale / det;
        vdst[i].x = x * inv + 1.0f;
        vdst[i].y = y * inv + 2.0f;
        vdst[i].z = z * inv + 3.0f;
        vdst[i].w = w * inv + 4.0f;
    }
    return n;
}
"""


class PostOptSlpClassification(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        HOME.mkdir(parents=True, exist_ok=True)
        cls._tmp = tempfile.TemporaryDirectory(prefix="postopt-", dir=HOME)
        cls.work = Path(cls._tmp.name)
        src = cls.work / "postopt.c"
        src.write_text(POST_OPT_C)
        cls.raw_ll = cls.work / "postopt.ll"
        run(clang_bin(), "-O3", "-gline-tables-only", "-march=x86-64-v3", "-w",
            "-Xclang", "-disable-llvm-passes", "-emit-llvm", "-S", src, "-o", cls.raw_ll)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def _extract(self, tag, kind="plain", legacy=False):
        out_dir = self.work / f"c-{tag}"
        out_dir.mkdir()
        env = {"PARE_CONTRACT_OUT": out_dir, "PARE_CONTRACT_LOCS": "1"} if legacy else {
            "EVIS_CONTRACT_OUT": out_dir,
            "EVIS_CONTRACT_MODE": "full",
            "EVIS_CONTRACT_FLAGS": "calls,undef,float,blocks,function,locs",
        }
        ll_out = run_opt(kind, self.raw_ll, "default<O3>", self.work / f"out-{tag}.ll", **env)
        loaded = contract_schema.load(out_dir, check=True)
        post = {r["function"]: r for r in loaded.post_opt}
        return out_dir, ll_out, loaded, post

    def test_slp_scalar_vs_loop_vectorize_and_arbiter(self):
        for kind in ("plain", "asan"):
            with self.subTest(plugin=kind):
                out_dir, _, loaded, post = self._extract(f"evis-{kind}", kind=kind, legacy=False)

                # 1. slp_early_exit: has intra-iteration SLP vector insns, Mark == false -> NOT vectorized!
                slp = post["slp_early_exit"]
                self.assertEqual(slp["scalar_loops"], 1, slp)
                self.assertEqual(slp["vectorized_loops"], 0, slp)
                self.assertEqual(slp["remainder_loops"], 0, slp)
                self.assertFalse(slp["is_vectorized"], slp)
                self.assertEqual(len(slp["loops"]), 1, slp)
                lp = slp["loops"][0]
                self.assertEqual(lp["kind"], "scalar", lp)
                self.assertTrue(lp.get("slp_scalar"), f"expected intra-iteration SLP on slp_early_exit: {lp}")
                self.assertGreater(lp["vector_insns"], 0, lp)
                self.assertIs(blackboard._vectorized(slp), False)

                # 2. loop_vec_map: genuine LoopVectorize (Mark == true && V == true) -> "vector"!
                lvec = post["loop_vec_map"]
                self.assertTrue(lvec["is_vectorized"], lvec)
                self.assertGreaterEqual(lvec["vectorized_loops"], 1, lvec)
                self.assertTrue(any(x["kind"] == "vector" and not x.get("slp_scalar") and x["vector_insns"] > 0 for x in lvec["loops"]), lvec)
                self.assertIs(blackboard._vectorized(lvec), True)

                # 3. pure_scalar_scan: no vector insns at all -> plain scalar, no slp_scalar tag.
                ps = post["pure_scalar_scan"]
                self.assertFalse(ps["is_vectorized"], ps)
                self.assertEqual(ps["scalar_loops"], 1, ps)
                self.assertEqual(ps["loops"][0]["kind"], "scalar", ps)
                self.assertNotIn("slp_scalar", ps["loops"][0])
                self.assertEqual(ps["loops"][0]["vector_insns"], 0)

                # 4. mixed_vec_and_slp: BOTH a true vector loop AND an SLP-scalar loop in one function!
                mix = post["mixed_vec_and_slp"]
                self.assertTrue(mix["is_vectorized"], mix)
                self.assertTrue(any(x["kind"] == "vector" for x in mix["loops"]), mix)
                self.assertTrue(any(x["kind"] == "scalar" and x.get("slp_scalar") and x["vector_insns"] > 0 for x in mix["loops"]), mix)
                # blackboard._vectorized MUST return None (mixed), never falsely True!
                self.assertIsNone(blackboard._vectorized(mix))

                # 5. adapters.Loops + arbiter: slp_early_exit is NOT vetoed; loop_vec_map IS vetoed!
                loops_idx = adapters.Loops(out_dir)
                by_fn = {}
                for c in loaded.contracts:
                    if c["kind"] == "loop":
                        by_fn.setdefault(c["metadata"]["function"], []).append(c)
                slp_c = by_fn["slp_early_exit"][0]
                lvec_c = by_fn["loop_vec_map"][0]
                slp_facts = loops_idx.facts("slp_early_exit", slp_c["metadata"]["hook"], slp_c["metadata"]["header_block"], data_exit=False)
                lvec_facts = loops_idx.facts("loop_vec_map", lvec_c["metadata"]["hook"], lvec_c["metadata"]["header_block"], data_exit=False)
                self.assertFalse(slp_facts.llvm_vectorized, "SLP-scalar loop must NOT be flagged llvm_vectorized")
                self.assertTrue(lvec_facts.llvm_vectorized, "LoopVectorize loop MUST stay flagged llvm_vectorized")

                # Feed synthetic high-speedup vec_lanes candidates into arbiter.arbitrate
                cost = CostVector(scalar_uops_per_turn=544, kernel_uops_per_turn=56.5, entry_overhead_uops=9, peel_turns=0, min_turns=16, code_size_bytes=200, outlined=False, short_exit_uops=2)
                c_slp = OptCandidate("evis_vec", "lanes", "m", "slp_early_exit", "OptimizerEarly", ZERO, slp_c["metadata"]["header_block"], "r1", "", {"lanes": 8, "turn_sha256": ZERO}, cost, "p1", {}, slp_facts)
                c_lvec = OptCandidate("evis_vec", "lanes", "m", "loop_vec_map", "OptimizerEarly", ZERO, lvec_c["metadata"]["header_block"], "r2", "", {"lanes": 8, "turn_sha256": ZERO}, cost, "p2", {}, lvec_facts)
                res = arbiter.arbitrate([c_slp, c_lvec])
                verdicts = {d.candidate.function: (d.verdict, d.reason) for d in res.decisions}
                self.assertEqual(verdicts["slp_early_exit"][0], ACCEPTED, verdicts)
                self.assertEqual(verdicts["loop_vec_map"][0], REJECTED, verdicts)
                self.assertIn("llvm_vectorized", verdicts["loop_vec_map"][1])

    def test_legacy_pare_contract_out_parity(self):
        """Legacy PARE_CONTRACT_OUT preserves historical behavior for frozen standalone extractor fixtures."""
        _, _, _, post = self._extract("legacy", kind="plain", legacy=True)
        slp = post["slp_early_exit"]
        self.assertTrue(slp["is_vectorized"], slp)
        self.assertEqual(slp["loops"][0]["kind"], "vector", slp)
        self.assertNotIn("slp_scalar", slp["loops"][0])


# ---------------------------------------------------------------------------------------------------------------------
# 2. coldexit_planner.py: planner.idle(t, steps) guard

# Trivial byte-move loop with cold panic exit (fst_build::Builder::insert#L0 pattern):
# few steps (< PLAIN = 32), does not calculate, does not rearrange bytes.
COLD_TRIVIAL_MOVE = cold.filled(
    "cold_trivial_move",
    "ptr noalias noundef %d, ptr noalias noundef %s, i8 noundef %stop_val",
    cold.load("x", 8, "%s")
    + "  %isbad = icmp eq i8 %x, %stop_val\n"
    + cold.leave("%isbad", "bad", 1)
    + cold.store("%x", 8, "%d"),
)

# Trivial constant-fill loop with cold panic exit (few steps, no compute).
COLD_TRIVIAL_FILL = cold.filled(
    "cold_trivial_fill",
    "ptr noalias noundef %d, ptr noalias noundef %g, i8 noundef %fill",
    cold.load("gv", 8, "%g")
    + "  %isbad = icmp eq i8 %gv, -1\n"
    + cold.leave("%isbad", "bad", 2)
    + cold.store("%fill", 8, "%d"),
)

# Byte-rearranging loop (swaps adjacent bytes in 2-byte pairs) with cold exit:
# planner.rearranges(t) == True -> MUST NOT be rejected as idle!
COLD_BYTE_REARRANGE = cold.filled(
    "cold_byte_rearrange",
    "ptr noalias noundef %d, ptr noalias noundef %s",
    "  %i2 = mul nuw i64 %i, 2\n"
    "  %i2p1 = add nuw i64 %i2, 1\n"
    "  %p0 = getelementptr inbounds i8, ptr %s, i64 %i2\n"
    "  %b0 = load i8, ptr %p0, align 1, !noundef !0\n"
    "  %p1 = getelementptr inbounds i8, ptr %s, i64 %i2p1\n"
    "  %b1 = load i8, ptr %p1, align 1, !noundef !0\n"
    "  %isbad = icmp eq i8 %b0, -1\n"
    + cold.leave("%isbad", "bad", 3)
    + "  %q0 = getelementptr inbounds i8, ptr %d, i64 %i2\n"
    "  store i8 %b1, ptr %q0, align 1\n"
    "  %q1 = getelementptr inbounds i8, ptr %d, i64 %i2p1\n"
    "  store i8 %b0, ptr %q1, align 1\n",
)


class ColdExitIdleGuard(unittest.TestCase):
    def test_idle_rejects_trivial_moves_and_fills_but_keeps_compute_and_rearrange(self):
        ir = cold.module(COLD_TRIVIAL_MOVE, COLD_TRIVIAL_FILL, COLD_BYTE_REARRANGE, cold.ADD8)
        contracts, survey = cold.look("w2f_cold_idle", ir)

        # Real profitability mode (force=None): trivial move and fill MUST be rejected by idle()
        found, _, rows = coldexit_planner.make(contracts, survey, workers=2, force=None)
        by_fn = {r["function"]: r for r in rows}
        self.assertEqual(by_fn["cold_trivial_move"]["why"], "only moves or fills, in few steps", by_fn)
        self.assertEqual(by_fn["cold_trivial_fill"]["why"], "only moves or fills, in few steps", by_fn)
        self.assertEqual(vec.refusal_stage(by_fn["cold_trivial_move"]), "price_rejected")
        self.assertEqual(vec.refusal_stage(by_fn["cold_trivial_fill"]), "price_rejected")
        # Real compute loop (add8) MUST still be planned!
        self.assertIn("add8", {c.function for c in found}, by_fn)
        # Rearranging loop MUST NOT be hit by the idle guard!
        self.assertNotEqual(by_fn["cold_byte_rearrange"]["why"], "only moves or fills, in few steps", by_fn)

        # force="any" override for unit tests MUST still bypass the idle guard and prove trivial move!
        forced, _, forced_rows = coldexit_planner.make(contracts, survey, workers=2, only=lambda x: x["function"] == "cold_trivial_move", force="any")
        self.assertEqual([c.function for c in forced], ["cold_trivial_move"], forced_rows)


# ---------------------------------------------------------------------------------------------------------------------
# 3. evis_hints.cpp: lightweight local cleanup at OptimizerEarlyEP + unroll pin preservation

HINTS_LIGHT_C = r"""
#include <stdint.h>
#include <stddef.h>

extern void panic_oob(void) __attribute__((noreturn, cold));

struct Node { uint32_t next, val, weight, tag; };

/* One hinted loop (dead square-mod-8 panic) AND an unrelated separate loop in the same function.
   Standalone -passes=evis-hints must clean up @panic_oob via SimplifyCFG+ADCE without running a
   second full -O3 simplification pipeline (e.g. unrolling the unrelated 8-trip loop). */
uint64_t hinted_plus_unrelated(const uint32_t *restrict a, const uint32_t *restrict b, size_t n, uint32_t seed) {
    uint64_t acc = seed;
    for (size_t i = 0; i < n; ++i) {
        uint32_t x = a[i];
        if (((x * x) & 7u) == 5u) panic_oob();
        acc += x ^ (x >> 3);
    }
    /* Unrelated small loop that full -O3 LoopFullUnroll would blow up if re-run inside EvisHintsPass. */
    uint32_t h = (uint32_t)acc;
    for (size_t k = 0; k < 8; ++k) {
        h = (h * 2654435761u) ^ b[k];
        h = (h << 5) | (h >> 27);
        acc ^= h;
    }
    return acc;
}

/* Nested early-exit linked-list search: rehearse() must STILL detect downstream -O3 unroll blowup
   and stamp llvm.loop.unroll.disable even though apply() runs lightweight cleanup at OptimizerEarlyEP! */
uint64_t nested_unroll_guard(const struct Node *nodes, size_t cap, const uint32_t *buckets, uint32_t key, uint32_t extra) {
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
"""


def functions_of(ll):
    return {m[1]: m[0] for m in re.finditer(r"^define [^@]*@([\w.]+)\(.*?^}", ll.read_text(), re.M | re.S)}


def lines_of(path, **want):
    if not path.exists():
        return []
    return [r for r in map(json.loads, path.read_text().splitlines()) if all(r.get(k) == v for k, v in want.items())]


def loop_md_map(ll_text):
    attrs = {m[1]: m[2] for m in re.finditer(r'^!(\d+) = !\{!"([^"]+)"', ll_text, re.M)}
    out = {}
    for m in re.finditer(r"^!(\d+) = distinct !\{(.*)\}$", ll_text, re.M):
        out[m[1]] = {attrs[r] for r in re.findall(r"!(\d+)", m[2]) if r in attrs}
    return out


def has_unroll_disable(ll_text, fn_name):
    fn = re.search(rf"^define [^@]*@{re.escape(fn_name)}\(.*?^}}", ll_text, re.M | re.S)
    assert fn, f"missing function {fn_name}"
    md = loop_md_map(ll_text)
    return any("llvm.loop.unroll.disable" in md.get(lid, set()) for lid in re.findall(r"!llvm\.loop !(\d+)", fn.group(0)))


def dead_square_edge_entries(records):
    entries = []
    for fn, r in records.items():
        ways = [
            {"block": b, "to": to, "tests": blk["tests"]}
            for b, blk in enumerate(r["blocks"])
            if "tests" in blk and blk["loop"] >= 0
            for to in sorted(set(blk["to"]))
            if r["blocks"][to]["ops"][-1] == "unreachable" and blk["tests"] in ("icmp eq i32", "icmp ne i32")
        ]
        assert len(ways) == 1, f"{fn}: expected 1 dead square-mod-8 panic branch, got {ways}"
        w = ways[0]
        hdr = r["blocks"][w["block"]]["loop"]
        lp = next({"header": x["header"], "depth": x["depth"]} for x in r["loops"] if x["header"] == hdr)
        entries.append({
            "id": f"hint_{fn}",
            "module": r["module"],
            "function": fn,
            "hook": r["hook"],
            "ir_sha256": r["fingerprint"],
            "blocks": len(r["blocks"]),
            "hints": [{"id": f"{fn}#edge", "kind": "edge", **w, "loop": lp, "requires": []}],
            "proof": "bitwuzla+z3:synthetic_w2f_test",
        })
    return entries


class HintsLightweightCleanup(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        HOME.mkdir(parents=True, exist_ok=True)
        cls._tmp = tempfile.TemporaryDirectory(prefix="hints-light-", dir=HOME)
        cls.work = Path(cls._tmp.name)
        src = cls.work / "hints_light.c"
        src.write_text(HINTS_LIGHT_C)
        cls.raw_ll = cls.work / "hints_light.ll"
        run(clang_bin(), "-O3", "-march=x86-64-v3", "-w", "-Xclang", "-disable-llvm-passes", "-emit-llvm", "-S", src, "-o", cls.raw_ll)
        # Pre-simplified un-unrolled IR so standalone -passes=evis-hints sees both loops intact.
        cls.pre_ll = cls.work / "hints_light.pre.ll"
        run(llvm() / "bin/opt", "-passes=lto-pre-link<O3>", "-disable-loop-unrolling", "-vectorize-loops=false", "-vectorize-slp=false",
            "-S", cls.raw_ll, "-o", cls.pre_ll, env=clean_env())

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_standalone_evis_hints_cleans_dead_panic_without_unrolling_unrelated_loop(self):
        sdir = self.work / "standalone-survey"
        run_opt("plain", self.pre_ll, "evis-hints", self.work / "standalone-rec.ll", EVIS_SURVEY=sdir)
        records = {r["function"]: r for f in (sdir / "hints").glob("record-*.jsonl") for r in lines_of(f)}
        entries = dead_square_edge_entries(records)
        plan_path = self.work / "standalone-plan.json"
        plan_schema.write_plan(plan_path, plan_schema.build_plan({"stage1_hints": entries}, ZERO, ZERO))
        log_path = self.work / "standalone-log.jsonl"
        out_ll = run_opt("plain", self.pre_ll, "evis-hints", self.work / "standalone-out.ll", EVIS_PLAN=plan_path, EVIS_LOG=log_path)

        did = {k: v for r in lines_of(log_path, engine="hints") for k, v in r["hints"]}
        self.assertEqual(did, {"hinted_plus_unrelated#edge": "applied", "nested_unroll_guard#edge": "applied"})

        pre_fns = functions_of(self.pre_ll)
        out_fns = functions_of(out_ll)
        # Dead panic removed cleanly by SimplifyCFG + ADCE alone!
        self.assertEqual(pre_fns["hinted_plus_unrelated"].count("@panic_oob"), 1)
        self.assertEqual(out_fns["hinted_plus_unrelated"].count("@panic_oob"), 0)
        # Unrelated 8-trip loop (multiply by 2654435761u) was NOT blown up 8x inside EvisHintsPass!
        self.assertEqual(pre_fns["hinted_plus_unrelated"].count("-1640531535"), 1)
        self.assertEqual(out_fns["hinted_plus_unrelated"].count("-1640531535"), 1,
                         "EvisHintsPass must NOT run full -O3 LoopFullUnroll on unrelated loops")

    def test_optimizer_early_preserves_unroll_pin_and_semantics_release_and_asan(self):
        for kind in ("plain", "asan"):
            with self.subTest(plugin=kind):
                native_ll = run_opt(None, self.raw_ll, "default<O3>", self.work / f"{kind}-native.ll")
                sdir = self.work / f"{kind}-survey"
                run_opt(kind, self.raw_ll, "default<O3>", self.work / f"{kind}-survey.ll", EVIS_SURVEY=sdir)
                records = {r["function"]: r for f in (sdir / "hints").glob("record-*.jsonl") for r in lines_of(f)}
                entries = dead_square_edge_entries(records)
                plan_path = self.work / f"{kind}-plan.json"
                plan_schema.write_plan(plan_path, plan_schema.build_plan({"stage1_hints": entries}, ZERO, ZERO))
                log_path = self.work / f"{kind}-log.jsonl"
                hinted_ll = run_opt(kind, self.raw_ll, "default<O3>", self.work / f"{kind}-hinted.ll", EVIS_PLAN=plan_path, EVIS_LOG=log_path)

                did = {k: v for r in lines_of(log_path, engine="hints") for k, v in r["hints"]}
                self.assertEqual(did, {"hinted_plus_unrelated#edge": "applied", "nested_unroll_guard#edge": "applied"})

                nat_fns, new_fns = functions_of(native_ll), functions_of(hinted_ll)
                new_text = hinted_ll.read_text()
                self.assertEqual(new_fns["hinted_plus_unrelated"].count("@panic_oob"), 0)
                self.assertFalse(has_unroll_disable(new_text, "hinted_plus_unrelated"))
                self.assertEqual(nat_fns["nested_unroll_guard"].count("@panic_oob"), 2)
                self.assertEqual(new_fns["nested_unroll_guard"].count("@panic_oob"), 1)
                self.assertTrue(has_unroll_disable(new_text, "nested_unroll_guard"))
                self.assertLessEqual(
                    len(re.findall(r"\bbr i1\b", new_fns["nested_unroll_guard"])),
                    len(re.findall(r"\bbr i1\b", nat_fns["nested_unroll_guard"])),
                )

                # Compile & compare native execution bit-for-bit
                stub_c, stub_o = self.work / "panic_stub.c", self.work / "panic_stub.o"
                if not stub_o.exists():
                    stub_c.write_text("#include <stdlib.h>\nvoid panic_oob(void) { abort(); }\n")
                    run(clang_bin(), "-O2", "-fPIC", "-c", stub_c, "-o", stub_o)
                libs = []
                for ll in (native_ll, hinted_ll):
                    o, so = ll.with_suffix(".o"), ll.with_suffix(".so")
                    run(llvm() / "bin/llc", "-O3", "-relocation-model=pic", "-filetype=obj", ll, "-o", o, env=clean_env())
                    run("g++", "-shared", o, stub_o, "-o", so)
                    libs.append(ct.CDLL(str(so)))
                rng = random.Random(77)
                a = (ct.c_uint32 * 64)(*(rng.getrandbits(32) for _ in range(64)))
                b = (ct.c_uint32 * 8)(*(rng.getrandbits(32) for _ in range(8)))
                for lib in libs:
                    lib.hinted_plus_unrelated.restype = ct.c_uint64
                    lib.hinted_plus_unrelated.argtypes = [ct.POINTER(ct.c_uint32), ct.POINTER(ct.c_uint32), ct.c_size_t, ct.c_uint32]
                for n in (0, 1, 7, 16, 64):
                    self.assertEqual(libs[0].hinted_plus_unrelated(a, b, n, 123), libs[1].hinted_plus_unrelated(a, b, n, 123))


# ---------------------------------------------------------------------------------------------------------------------
# 4. driver.py: filter rustc dep-info JSON lines before truncating survey/apply errors

class DriverDepInfoFiltering(unittest.TestCase):
    def test_is_dep_info_json_and_filter_stderr(self):
        dep1 = '{"artifact":"/very/long/path/target/release/deps/libworkloads_fresh-abc123.d","emit":"dep-info"}'
        dep2 = '{"$message_type":"artifact","artifact":"/very/long/path/target/release/deps/foo.d","emit":"dep-info"}'
        meta = '{"artifact":"/path/to/libfoo.rmeta","emit":"metadata"}'
        diag = '{"$message_type":"diagnostic","message":"cannot load LLVM plugin","level":"error"}'
        real_err = "LLVM ERROR: evis plugin failed on function foo_bar"

        self.assertTrue(cli_driver._is_dep_info_json(dep1))
        self.assertTrue(cli_driver._is_dep_info_json(dep2))
        self.assertFalse(cli_driver._is_dep_info_json(meta))
        self.assertFalse(cli_driver._is_dep_info_json(diag))
        self.assertFalse(cli_driver._is_dep_info_json(real_err))
        self.assertFalse(cli_driver._is_dep_info_json("{not valid json}"))

        # 2 KB of dep-info lines trailing the real error MUST NOT drown out the real error!
        noisy = "\n".join([real_err, diag, *[dep1 for _ in range(15)], *[dep2 for _ in range(15)]]).encode()
        filtered = cli_driver.filter_stderr(noisy, limit=600)
        self.assertIn(real_err, filtered)
        self.assertIn("cannot load LLVM plugin", filtered)
        self.assertNotIn('"emit":"dep-info"', filtered)

        # Fallback when stderr contains ONLY dep-info lines: never blank.
        only_dep = "\n".join([dep1, dep2]).encode()
        self.assertIn("dep-info", cli_driver.filter_stderr(only_dep, limit=600))
        self.assertEqual(cli_driver.filter_stderr(b"", limit=600), "")

    def test_two_pass_and_apply_strip_dep_info_noise(self):
        dep_spam = "\n".join(
            f'{{"$message_type":"artifact","artifact":"/tmp/target/release/deps/crate_{i:03d}_very_long_hash.d","emit":"dep-info"}}'
            for i in range(25)
        )
        real_survey_err = "error: LLVM pass plugin crash in work_fresh_fn (exit 139)"
        real_apply_err = "error: pass 2 backend verifier failure in work_fresh_fn"

        class FakeBack:
            name = "fake"
            flags = ["-Zllvm-plugins=/fake.so"]
            plugins = []

            def survey_env(self, work):
                return {"EVIS_SURVEY": work / "survey", "EVIS_CONTRACT_OUT": work / "contracts"}

            def apply_env(self, work, result):
                return {"EVIS_PLAN": work / "evis_plan.json"}

        with tempfile.TemporaryDirectory(prefix="driver-depinfo-") as td:
            home = Path(td)

            # Case 1: two_pass survey fails with real error buried before 2KB of dep-info JSON; fallback plain rustc succeeds.
            calls = []

            def fake_run_survey(cmd, **kw):
                calls.append(cmd)
                if len(calls) == 1:
                    return subprocess.CompletedProcess(cmd, 1, b"", f"{real_survey_err}\n{dep_spam}\n".encode())
                return subprocess.CompletedProcess(cmd, 0, b"", b"")

            buf = io.StringIO()
            with contextlib.redirect_stderr(buf):
                rc = cli_driver.two_pass("rustc", ["--crate-name", "workloads_fresh", "--out-dir", str(home)], FakeBack(), run=fake_run_survey)
            self.assertEqual(rc, 0)
            msg = buf.getvalue()
            self.assertIn("the survey failed, compiled without it.", msg)
            self.assertIn(real_survey_err, msg)
            self.assertNotIn('"emit":"dep-info"', msg)

            # Case 2: apply (pass 2) fails with real error buried before 2KB of dep-info JSON.
            def fake_run_apply(cmd, **kw):
                return subprocess.CompletedProcess(cmd, 1, b"", f"{real_apply_err}\n{dep_spam}\n".encode())

            with self.assertRaises(cli_driver.Failed) as cm:
                cli_driver.apply(["rustc", "--crate-name", "workloads_fresh", "--out-dir", str(home)], FakeBack(), home, {}, None, "workloads_fresh", fake_run_apply)
            self.assertIn(real_apply_err, str(cm.exception))
            self.assertNotIn('"emit":"dep-info"', str(cm.exception))


if __name__ == "__main__":
    ct.CDLL(None).prctl(4, 0, 0, 0, 0)  # PR_SET_DUMPABLE, 0
    unittest.main(verbosity=2)

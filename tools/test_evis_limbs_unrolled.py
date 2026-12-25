#!/usr/bin/env python3
"""End-to-end verification, formal proof, mutant, and guard-page tests for Wave 2C:
fixed-width unrolled N-limb (N in {4, 6, 8}) MULX/ADCX/ADOX multiply-accumulate rows.

    python3 tools/evis_slot.py --slots 2 -- env RUSTUP_TOOLCHAIN=nightly-2026-08-15 \\
        /home/micah/envs/simd-bridge/bin/python3 -B tools/test_evis_limbs_unrolled.py -v

Covers:
  * BuildAndSymbols          Release & ASan+UBSan builds (0 warnings), exports ONLY llvmGetPassPluginInfo,
                             byte-for-byte C++/Python kernel agreement, COMDAT leaf kernel execution + PROT_NONE guard pages.
  * FormalProofsAndMutants   Bitwuzla+Z3 unsat proofs (< 50 ms per row), WD-01 noundef_gate enforcement,
                             and 4 adversarial mutant classes returning literal ("sat", "sat") in BOTH solvers.
  * EndToEndRustLoops        Rust 4x4 (p256), 6x6 (ark-ff), 8x8 (512-bit) outer-row & batched schoolbook
                             multiplies through real libevis.so (Release + ASan+UBSan), sealed evis.plan.v1,
                             disassembly MULX/ADCX/ADOX check, bit-exact edge/carry-saturation & overlap tests,
                             PROT_NONE guard pages, and non-ADX feature refusal.
  * EndToEndCLoops           Clang-23 C 4x4/6x6/8x8 outer-row & batched multiplies through opt/llc (incl. -frame-pointer=all).
  * StraightLineFunctions    Loop-free straight-line 4x4/6x6/8x8 SSA and memory-backed rows (Rust + C)
                             exercising surveyUnrolledLimbs + lowerUnrolledLimbsFunction + planner.make_unrolled.
"""
from __future__ import annotations

import copy
import ctypes
import json
import os
import random
import re
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import iced_x86 as iced  # noqa: E402
from evis_opt import plan_schema  # noqa: E402
from pare_contract import region as regions, schema  # noqa: E402
from pare_opt_x86 import kernels, limbs_unrolled, limbs_unrolled_proofs, planner, proofs  # noqa: E402
from pare_x86_core import elf, model_check  # noqa: E402

WORK = ROOT / "target/w2c-limbs-unrolled-test"
LLVM = proofs.LLVM
CLANG = Path(os.environ.get("EVIS_CLANG") or Path.home() / ".cache/pare-clang/clang-23.1.0/bin") / "clang"
LIB_ENV = {"LD_LIBRARY_PATH": str(LLVM.parent / "lib")}
U64, PTR = ctypes.c_uint64, ctypes.c_void_p
MASK64 = (1 << 64) - 1
EDGE_U64 = (
    0,
    1,
    2,
    0x7FFF_FFFF_FFFF_FFFF,
    0x8000_0000_0000_0000,
    0xFFFF_FFFF_FFFF_FFFE,
    0xFFFF_FFFF_FFFF_FFFF,
)


def run(cmd, env=None, ok=True, timeout=300):
    base = {k: v for k, v in os.environ.items() if not k.startswith(("PARE_", "EVIS_"))}
    if "RUSTUP_TOOLCHAIN" not in base:
        base["RUSTUP_TOOLCHAIN"] = "nightly-2026-08-15"
    merged = {**base, **{k: str(v) for k, v in (env or {}).items()}}
    r = subprocess.run([str(x) for x in cmd], env=merged, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=timeout)
    if ok and r.returncode:
        raise RuntimeError(f"{cmd[0]} exited {r.returncode}\nSTDOUT:\n{r.stdout[-1500:]}\nSTDERR:\n{r.stderr[-3000:]}")
    return r


def limbs_to_int(xs):
    val = 0
    for i, x in enumerate(xs):
        val |= (int(x) & MASK64) << (64 * i)
    return val


def int_to_limbs(val, n):
    return [(val >> (64 * i)) & MASK64 for i in range(n)]


def ref_row_mul_acc(y, a, m, carry_in):
    n = len(y)
    out = list(y)
    c = carry_in & MASK64
    for i in range(n):
        t = out[i] + a[i] * m + c
        out[i] = t & MASK64
        c = t >> 64
    return out, c


def ref_outer_mul(acc, a, b, n):
    out = list(acc)
    for j, m in enumerate(b):
        c = 0
        for i in range(n):
            t = out[j + i] + a[i] * m + c
            out[j + i] = t & MASK64
            c = t >> 64
        out[j + n] = c
    return out


def edge_vectors(n, rng):
    """Edge-case limb arrays including 0, 1, UINT64_MAX, all-0xFFFF carry saturation, and random vectors."""
    out = []
    for e in EDGE_U64:
        out.append([e] * n)
    out.append([MASK64 if i % 2 == 0 else 0 for i in range(n)])
    out.append([0 if i % 2 == 0 else MASK64 for i in range(n)])
    out.append([1 if i == 0 else MASK64 for i in range(n)])
    out.append([MASK64 if i == n - 1 else 0 for i in range(n)])
    for _ in range(12):
        out.append([rng.choice(EDGE_U64) if rng.random() < 0.35 else rng.getrandbits(64) for _ in range(n)])
    return out


def count_mnemonics_in_binary(so_path, symbol_filter=None):
    """Disassemble defined functions in ELF shared library and count mulx/adcx/adox/adc instructions."""
    out = run(["objdump", "-d", "-M", "intel", str(so_path)]).stdout
    counts = {"mulx": 0, "adcx": 0, "adox": 0, "adc": 0}
    in_sym = symbol_filter is None
    for line in out.splitlines():
        m = re.match(r"^[0-9a-f]+\s+<([^>]+)>:", line)
        if m:
            sym = m.group(1)
            in_sym = symbol_filter is None or symbol_filter(sym)
            continue
        if not in_sym:
            continue
        parts = line.split("\t")
        if len(parts) < 3:
            continue
        mnem = parts[2].strip().split()[0] if parts[2].strip() else ""
        if mnem in counts:
            counts[mnem] += 1
    return counts


def build_evis_v1_plan(entries, seq_digest=None):
    """Convert `planner.make` entries into a verified `evis.plan.v1` plan dict."""
    v1_entries = []
    for e in entries:
        v1_entries.append(limbs_unrolled.build_evis_v1_entry(
            function=e["function"],
            hook=e["hook"],
            ir_sha256=e["ir"],
            header=e["header"],
            region=e["region"],
            width=e["limbs"],
            mode=e["mode"],
            proof_id=e["proof"],
        ))
    plan = plan_schema.build_plan({"stage2_lowering": v1_entries}, "0" * 64, seq_digest or kernels.evis_digest())
    ok, problems = plan_schema.verify_plan(plan)
    assert ok, f"evis.plan.v1 verification failed: {problems}"
    return plan


# -- Rust and C test sources ------------------------------------------------------------------------------------------

RUST_LOOPS_SRC = r"""#![crate_type = "cdylib"]

#[inline(always)]
fn mac(a: u64, b: u64, c: u64, carry: u64) -> (u64, u64) {
    let t = (a as u128) + (b as u128) * (c as u128) + (carry as u128);
    (t as u64, (t >> 64) as u64)
}

macro_rules! outer_mul {
    ($name:ident, $n:literal) => {
        #[no_mangle]
        pub unsafe extern "C" fn $name(acc: *mut u64, a: *const u64, b: *const u64, m_rows: usize) {
            for j in 0..m_rows {
                let m = *b.add(j);
                let mut c = 0u64;
                for i in 0..$n {
                    let (lo, hi) = mac(*acc.add(j + i), *a.add(i), m, c);
                    *acc.add(j + i) = lo;
                    c = hi;
                }
                *acc.add(j + $n) = c;
            }
        }
    };
}

outer_mul!(mul_outer_4, 4);
outer_mul!(mul_outer_6, 6);
outer_mul!(mul_outer_8, 8);

macro_rules! batch_schoolbook {
    ($name:ident, $n:literal, $n2:literal) => {
        #[no_mangle]
        pub unsafe extern "C" fn $name(a: *const u64, b: *const u64, out: *mut u64, count: usize) {
            for k in 0..count {
                let ap = a.add(k * $n);
                let bp = b.add(k * $n);
                let op = out.add(k * $n2);
                let mut r = [0u64; $n2];
                for j in 0..$n {
                    let bj = *bp.add(j);
                    let mut c = 0u64;
                    for i in 0..$n {
                        let (lo, hi) = mac(r[i + j], *ap.add(i), bj, c);
                        r[i + j] = lo;
                        c = hi;
                    }
                    r[j + $n] = c;
                }
                for t in 0..$n2 {
                    *op.add(t) = r[t];
                }
            }
        }
    };
}

batch_schoolbook!(mul_4x4_batch, 4, 8);
batch_schoolbook!(mul_6x6_batch, 6, 12);
batch_schoolbook!(mul_8x8_batch, 8, 16);

// Adversarial negative: corrupted carry bit MUST be refused by both planner and plugin!
#[no_mangle]
pub unsafe extern "C" fn bad_outer_4(acc: *mut u64, a: *const u64, b: *const u64, m_rows: usize) {
    for j in 0..m_rows {
        let m = *b.add(j);
        let mut c = 0u64;
        for i in 0..4 {
            let t = (*acc.add(j + i) as u128) + (*a.add(i) as u128) * (m as u128) + (c as u128);
            *acc.add(j + i) = t as u64;
            c = ((t >> 64) as u64) & !1u64;
        }
        *acc.add(j + 4) = c;
    }
}
"""

RUST_STRAIGHT_SRC = r"""#![crate_type = "lib"]

#[inline(always)]
fn mac(a: u64, b: u64, c: u64, carry: u64) -> (u64, u64) {
    let t = (a as u128) + (b as u128) * (c as u128) + (carry as u128);
    (t as u64, (t >> 64) as u64)
}

macro_rules! straight_mul {
    ($name:ident, $n:literal, $n2:literal) => {
        #[no_mangle]
        pub extern "C" fn $name(a: &[u64; $n], b: &[u64; $n], out: &mut [u64; $n2]) {
            let mut r = [0u64; $n2];
            for j in 0..$n {
                let mut c = 0u64;
                for i in 0..$n {
                    let (lo, hi) = mac(r[i + j], a[i], b[j], c);
                    r[i + j] = lo;
                    c = hi;
                }
                r[j + $n] = c;
            }
            *out = r;
        }
    };
}

straight_mul!(mul_4x4_ssa, 4, 8);
straight_mul!(mul_6x6_ssa, 6, 12);
straight_mul!(mul_8x8_ssa, 8, 16);

macro_rules! straight_row_mem {
    ($name:ident, $n:literal) => {
        #[no_mangle]
        pub unsafe extern "C" fn $name(y: *mut u64, a: *const u64, m: u64, mut c: u64) -> u64 {
            for i in 0..$n {
                let (lo, hi) = mac(*y.add(i), *a.add(i), m, c);
                *y.add(i) = lo;
                c = hi;
            }
            c
        }
    };
}

straight_row_mem!(row4_mem_rs, 4);
straight_row_mem!(row6_mem_rs, 6);
straight_row_mem!(row8_mem_rs, 8);
"""

C_SRC = r"""#include <stdint.h>
#include <stddef.h>

typedef unsigned __int128 u128;

#define DEFINE_OUTER_MUL(NAME, N) \
void NAME(uint64_t *restrict acc, const uint64_t *restrict a, const uint64_t *restrict b, size_t m_rows) { \
    for (size_t j = 0; j < m_rows; j++) { \
        uint64_t m = b[j]; \
        uint64_t c = 0; \
        for (int i = 0; i < (N); i++) { \
            u128 t = (u128)acc[j + i] + (u128)a[i] * (u128)m + (u128)c; \
            acc[j + i] = (uint64_t)t; \
            c = (uint64_t)(t >> 64); \
        } \
        acc[j + (N)] = c; \
    } \
}

DEFINE_OUTER_MUL(mul_outer_4_c, 4)
DEFINE_OUTER_MUL(mul_outer_6_c, 6)
DEFINE_OUTER_MUL(mul_outer_8_c, 8)

#define DEFINE_BATCH_SCHOOLBOOK(NAME, N, N2) \
void NAME(const uint64_t *restrict a, const uint64_t *restrict b, uint64_t *restrict out, size_t count) { \
    for (size_t k = 0; k < count; k++) { \
        const uint64_t *ap = a + k * (N); \
        const uint64_t *bp = b + k * (N); \
        uint64_t *op = out + k * (N2); \
        uint64_t r[N2] = {0}; \
        for (int j = 0; j < (N); j++) { \
            uint64_t bj = bp[j]; \
            uint64_t c = 0; \
            for (int i = 0; i < (N); i++) { \
                u128 t = (u128)r[i + j] + (u128)ap[i] * (u128)bj + (u128)c; \
                r[i + j] = (uint64_t)t; \
                c = (uint64_t)(t >> 64); \
            } \
            r[j + (N)] = c; \
        } \
        for (int t = 0; t < (N2); t++) op[t] = r[t]; \
    } \
}

DEFINE_BATCH_SCHOOLBOOK(mul_4x4_batch_c, 4, 8)
DEFINE_BATCH_SCHOOLBOOK(mul_6x6_batch_c, 6, 12)
DEFINE_BATCH_SCHOOLBOOK(mul_8x8_batch_c, 8, 16)

#define DEFINE_ROW_MEM(NAME, N) \
uint64_t NAME(uint64_t *y, const uint64_t *a, uint64_t m, uint64_t c) { \
    for (int i = 0; i < (N); i++) { \
        u128 t = (u128)y[i] + (u128)a[i] * (u128)m + (u128)c; \
        y[i] = (uint64_t)t; \
        c = (uint64_t)(t >> 64); \
    } \
    return c; \
}

DEFINE_ROW_MEM(row4_mem_c, 4)
DEFINE_ROW_MEM(row6_mem_c, 6)
DEFINE_ROW_MEM(row8_mem_c, 8)

#define DEFINE_STRAIGHT_MUL(NAME, N, N2) \
void NAME(const uint64_t *restrict a, const uint64_t *restrict b, uint64_t *restrict out) { \
    uint64_t r[N2] = {0}; \
    for (int j = 0; j < (N); j++) { \
        uint64_t bj = b[j]; \
        uint64_t c = 0; \
        for (int i = 0; i < (N); i++) { \
            u128 t = (u128)r[i + j] + (u128)a[i] * (u128)bj + (u128)c; \
            r[i + j] = (uint64_t)t; \
            c = (uint64_t)(t >> 64); \
        } \
        r[j + (N)] = c; \
    } \
    for (int t = 0; t < (N2); t++) out[t] = r[t]; \
}

DEFINE_STRAIGHT_MUL(mul_4x4_c, 4, 8)
DEFINE_STRAIGHT_MUL(mul_6x6_c, 6, 12)
DEFINE_STRAIGHT_MUL(mul_8x8_c, 8, 16)
"""

# Minimal standalone pass plugin driver for testing loop-free detail::surveyUnrolledLimbs
# and detail::lowerUnrolledLimbsFunction directly against the real evis_seq_limbs_unrolled.cpp object!
STRAIGHT_DRIVER_CPP = r"""#include "evis_seq.h"

#include "llvm/Analysis/AliasAnalysis.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Verifier.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Plugins/PassPlugin.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/raw_ostream.h"

#include <cstdlib>

using namespace llvm;

namespace evis::seq::detail {
json::Array surveyUnrolledLimbs(Function &F);
bool lowerUnrolledLimbsFunction(Function &F, const TargetFeatures &Features, AAResults *AA,
                                int64_t BlockIdx, unsigned RequestedLimbs, StringRef Mode, std::string &Why);
} // namespace evis::seq::detail

namespace {

struct SurveyPass : PassInfoMixin<SurveyPass> {
  static bool isRequired() { return true; }
  PreservedAnalyses run(Module &M, ModuleAnalysisManager &) {
    json::Object Out;
    for (Function &F : M) {
      if (F.isDeclaration()) continue;
      json::Array A = evis::seq::detail::surveyUnrolledLimbs(F);
      if (!A.empty())
        Out[F.getName().str()] = std::move(A);
    }
    if (const char *P = std::getenv("W2C_SURVEY_OUT")) {
      std::error_code EC;
      raw_fd_ostream OS(P, EC);
      if (!EC) OS << json::Value(std::move(Out)) << "\n";
    }
    return PreservedAnalyses::all();
  }
};

struct LowerPass : PassInfoMixin<LowerPass> {
  static bool isRequired() { return true; }
  PreservedAnalyses run(Module &M, ModuleAnalysisManager &MAM) {
    auto &FAM = MAM.getResult<FunctionAnalysisManagerModuleProxy>(M).getManager();
    json::Object Log;
    bool Changed = false;
    for (Function &F : M) {
      if (F.isDeclaration()) continue;
      auto &AA = FAM.getResult<AAManager>(F);
      std::string Why;
      bool Done = evis::seq::detail::lowerUnrolledLimbsFunction(
          F, evis::TargetFeatures::of(F), &AA, /*BlockIdx=*/-1, /*RequestedLimbs=*/0, /*Mode=*/"", Why);
      Log[F.getName().str()] = json::Object{{"lowered", Done}, {"why", Why}};
      if (Done) {
        if (verifyFunction(F, &errs()))
          report_fatal_error("w2c driver: broken IR in " + F.getName());
        FAM.invalidate(F, PreservedAnalyses::none());
        Changed = true;
      }
    }
    if (const char *P = std::getenv("W2C_LOG_OUT")) {
      std::error_code EC;
      raw_fd_ostream OS(P, EC);
      if (!EC) OS << json::Value(std::move(Log)) << "\n";
    }
    return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
  }
};

} // namespace

extern "C" LLVM_ATTRIBUTE_VISIBILITY_DEFAULT PassPluginLibraryInfo llvmGetPassPluginInfo() {
  return {LLVM_PLUGIN_API_VERSION, "w2c_unrolled_driver", LLVM_VERSION_STRING, [](PassBuilder &PB) {
    PB.registerPipelineParsingCallback([](StringRef Name, ModulePassManager &MPM, ArrayRef<PassBuilder::PipelineElement>) {
      if (Name == "w2c-survey-unrolled") { MPM.addPass(SurveyPass()); return true; }
      if (Name == "w2c-lower-unrolled") { MPM.addPass(LowerPass()); return true; }
      return false;
    });
  }};
}
"""


SHARED = {}


def setUpModule():
    shutil.rmtree(WORK, ignore_errors=True)
    WORK.mkdir(parents=True)
    SHARED["release_so"] = kernels.build_plugin(sanitize=False)
    SHARED["asan_so"] = kernels.build_plugin(sanitize=True)
    SHARED["asan_env"] = {
        **LIB_ENV,
        "LD_PRELOAD": run(["g++", "-print-file-name=libasan.so"]).stdout.strip(),
        "UBSAN_OPTIONS": "halt_on_error=1:print_stacktrace=1",
        "ASAN_OPTIONS": "detect_leaks=0:alloc_dealloc_mismatch=0:detect_container_overflow=0:halt_on_error=1",
    }


# -- 1. Build, symbol hygiene, and COMDAT leaf kernel verification ----------------------------------------------------


class BuildAndSymbols(unittest.TestCase):
    def test_release_and_asan_export_only_plugin_entry(self):
        rel_syms = [line.split()[-1] for line in run(["nm", "-D", "--defined-only", SHARED["release_so"]]).stdout.splitlines() if line.strip()]
        self.assertEqual(rel_syms, ["llvmGetPassPluginInfo"])
        asan_syms = [
            line.split()[-1]
            for line in run(["nm", "-D", "--defined-only", SHARED["asan_so"]]).stdout.splitlines()
            if line.strip() and not re.search(r"__(asan|ubsan|sanitizer|lsan|sancov|interception)", line)
        ]
        self.assertEqual(asan_syms, ["llvmGetPassPluginInfo"])

    def test_plugin_asm_matches_python_byte_for_byte(self):
        extracted = limbs_unrolled.extract_plugin_asm()
        self.assertEqual(sorted(extracted), [3, 4, 5, 6, 7, 8])
        for n in (3, 4, 5, 6, 7, 8):
            self.assertEqual(extracted[n], limbs_unrolled.mem_kernel_asm(n))

    def test_comdat_leaf_kernels_emit_link_and_run_with_guard_pages(self):
        d = WORK / "comdat_kernels"
        d.mkdir(parents=True)
        (d / "stub.ll").write_text(proofs.STUB)
        run([LLVM / "opt", f"-load-pass-plugin={SHARED['release_so']}", "-passes=evis-seq-kernels,verify", "-S", d / "stub.ll", "-o", d / "k.ll"], LIB_ENV)
        ir = (d / "k.ll").read_text()
        syms = {n: limbs_unrolled.symbol_name(n) for n in (4, 6, 8)}
        for n, sym in syms.items():
            self.assertIn(f"declare hidden i64 @{sym}(ptr, ptr, i64, i64)", ir)

        run([LLVM / "llc", "-O3", "-mcpu=raptorlake", "-relocation-model=pic", "-filetype=obj", d / "k.ll", "-o", d / "k.o"], LIB_ENV)
        groups = run(["readelf", "-gW", d / "k.o"]).stdout
        symtab = run(["readelf", "-sW", d / "k.o"]).stdout
        for n, sym in syms.items():
            self.assertRegex(groups, rf"COMDAT group section \[\s*\d+\] `\.group' \[{sym}\]")
            line = next(x for x in symtab.splitlines() if sym in x)
            self.assertIn("WEAK", line)
            self.assertIn("HIDDEN", line)

        # Expose hidden symbols through a tiny C shim and execute against PROT_NONE guard pages!
        c_shim = "#include <stdint.h>\n" + "".join(
            f'extern uint64_t {sym}(uint64_t *, const uint64_t *, uint64_t, uint64_t) __attribute__((visibility("hidden")));\n'
            f'uint64_t call_u{n}(uint64_t *y, const uint64_t *a, uint64_t m, uint64_t c) {{ return {sym}(y, a, m, c); }}\n'
            for n, sym in syms.items()
        )
        (d / "shim.c").write_text(c_shim)
        run(["gcc", "-O2", "-shared", "-fPIC", d / "shim.c", d / "k.o", "-o", d / "k.so"])

        # Verify exact linked ELF bytes match the proved assembled bytes!
        linked = dict(elf.linked_symbols(d / "k.so", "evis_limbs_unrolled_u"))
        for n, sym in syms.items():
            proved = limbs_unrolled.synth_unrolled_mem(n).code_bytes
            self.assertEqual(linked[sym][:len(proved)], proved, f"linked bytes mismatch for u{n}")

        # Execute with PROT_NONE guard pages right before and right after y and a buffers!
        lib = ctypes.CDLL(str(d / "k.so"))
        arena_y, arena_a = model_check.Arena(2), model_check.Arena(2)
        rng = random.Random(20261225)
        try:
            for n in (4, 6, 8):
                fn = getattr(lib, f"call_u{n}")
                fn.restype, fn.argtypes = U64, [PTR, PTR, U64, U64]
                nbytes = 8 * n
                # Test right at lower guard-page boundary AND right at upper guard-page boundary!
                spots = [(arena_y.lo, arena_a.lo), (arena_y.hi - nbytes, arena_a.hi - nbytes), (arena_y.hi - nbytes, arena_a.lo)]
                vecs = edge_vectors(n, rng)
                for y_addr, a_addr in spots:
                    for y_in, a_in in zip(vecs, reversed(vecs)):
                        for m, cin in ((0, 0), (1, 0), (MASK64, MASK64), (rng.getrandbits(64), rng.getrandbits(64))):
                            ctypes.memmove(y_addr, b"".join(int(v).to_bytes(8, "little") for v in y_in), nbytes)
                            ctypes.memmove(a_addr, b"".join(int(v).to_bytes(8, "little") for v in a_in), nbytes)
                            got_c = fn(y_addr, a_addr, m, cin)
                            raw_y = ctypes.string_at(y_addr, nbytes)
                            got_y = [int.from_bytes(raw_y[8 * i:8 * i + 8], "little") for i in range(n)]
                            want_y, want_c = ref_row_mul_acc(y_in, a_in, m, cin)
                            self.assertEqual((got_y, got_c), (want_y, want_c))
                # Same-base aliasing (y == a) right up against PROT_NONE guard page!
                y_edge = arena_y.hi - nbytes
                for y_in in vecs:
                    for m, cin in ((0, 0), (MASK64, MASK64), (0x123456789ABCDEF1, 7)):
                        ctypes.memmove(y_edge, b"".join(int(v).to_bytes(8, "little") for v in y_in), nbytes)
                        got_c = fn(y_edge, y_edge, m, cin)
                        raw_y = ctypes.string_at(y_edge, nbytes)
                        got_y = [int.from_bytes(raw_y[8 * i:8 * i + 8], "little") for i in range(n)]
                        want_y, want_c = ref_row_mul_acc(y_in, y_in, m, cin)
                        self.assertEqual((got_y, got_c), (want_y, want_c))
        finally:
            arena_y.close()
            arena_a.close()


# -- 2. Formal dual-solver proofs, WD-01 noundef gate, and adversarial mutants ----------------------------------------


class FormalProofsAndMutants(unittest.TestCase):
    def test_all_kernels_and_lemmas_proved_dual_solver(self):
        res = limbs_unrolled_proofs.ensure_kernels()
        self.assertTrue(res["proved"])
        for row in res["summary"]:
            self.assertTrue(row["proved"], row)
            self.assertEqual((row["bitwuzla"], row["z3"]), ("unsat", "unsat"), row)

    def test_adversarial_mutants_all_return_sat_sat(self):
        verdicts = limbs_unrolled_proofs.check_adversarial_mutants()
        self.assertEqual(len(verdicts), 8)
        for name, (bz, z3_st) in verdicts.items():
            self.assertEqual((bz, z3_st), ("sat", "sat"), f"mutant {name} not refuted by both solvers: {(bz, z3_st)}")

    def test_wd01_noundef_gate_rejects_undef_and_unmarked_freeze(self):
        # Extract a real mul_outer_4 contract, then strip noundef / inject unmarked freeze!
        d = WORK / "wd01"
        d.mkdir(parents=True)
        (d / "loops.rs").write_text(RUST_LOOPS_SRC)
        (d / "contracts").mkdir()
        run([
            "rustc", "--edition=2021", "-Cpanic=abort", "-Ccodegen-units=1", "-Copt-level=3",
            "-Ctarget-cpu=raptorlake", f"-Zllvm-plugins={SHARED['release_so']}",
            d / "loops.rs", "-o", d / "libloops.so",
        ], env={"EVIS_CONTRACT_MODE": "full", "EVIS_CONTRACT_OUT": d / "contracts", "EVIS_CONTRACT_FLAGS": "calls,undef,float"})

        good = next(c for c in schema.load(d / "contracts", check=False).contracts
                    if c.get("kind") == "loop" and c["metadata"]["function"] == "mul_outer_4")
        # Baseline contract MUST verify cleanly!
        facts = limbs_unrolled_proofs.verify_contract_rows(regions.RegionContract(good))
        self.assertTrue(facts["noundef_ok"])
        self.assertEqual(facts["primary_limbs"], 4)

        # 1. Multi-use leaf without `noundef`: extract acyclic `row4_mem_rs` where `arg 0` is used 4 times,
        #    strip `noundef=False` on `args` -> WD-01 `requires` (`looked_at_twice`) MUST refuse!
        (d / "straight.rs").write_text(RUST_STRAIGHT_SRC)
        (d / "s_contracts").mkdir()
        run([
            "rustc", "--edition=2021", "-Cpanic=abort", "-Ccodegen-units=1", "-Copt-level=3",
            "-Ctarget-cpu=raptorlake", "--emit=llvm-bc", d / "straight.rs", "-o", d / "straight.bc",
        ])
        run([LLVM / "opt", f"-load-pass-plugin={SHARED['release_so']}", "-passes=evis-contract-module", d / "straight.bc", "-o", d / "s.bc"],
            env={**LIB_ENV, "EVIS_CONTRACT_MODE": "full", "EVIS_CONTRACT_OUT": d / "s_contracts",
                 "EVIS_CONTRACT_FLAGS": "calls,undef,float,function,acyclic=4000"})
        row4_c = next(c for c in schema.load(d / "s_contracts", check=False).contracts
                      if c.get("kind") == "acyclic_function" and c["metadata"]["function"] == "row4_mem_rs")
        self.assertTrue(limbs_unrolled_proofs.verify_contract_rows(regions.RegionContract(row4_c))["noundef_ok"])
        no_noundef = copy.deepcopy(row4_c)
        for a in no_noundef.get("args", ()):
            a["noundef"] = False
        with self.assertRaises(limbs_unrolled_proofs.UnrolledLimbsRejected) as ctx:
            limbs_unrolled_proofs.verify_contract_rows(regions.RegionContract(no_noundef))
        self.assertIn("noundef_gate", str(ctx.exception))

        # 2. Broken promise (`nonnull` without `noundef`) -> WD-01 `refused` MUST refuse!
        broken_p = copy.deepcopy(good)
        broken_p["live_ins"][0]["noundef"] = False
        broken_p["live_ins"][0]["nonnull"] = True
        with self.assertRaises(limbs_unrolled_proofs.UnrolledLimbsRejected) as ctx_bp:
            limbs_unrolled_proofs.verify_contract_rows(regions.RegionContract(broken_p))
        self.assertIn("noundef_gate", str(ctx_bp.exception))

        # 3. Inject an unmarked freeze of a potentially-undef live-in -> WD-01 `refused` MUST refuse!
        bad_freeze = copy.deepcopy(good)
        bad_freeze["live_ins"][0]["noundef"] = False
        li0_idx = next(i for i, n in enumerate(bad_freeze["body"]["nodes"]) if n["op"] == "livein" and n.get("x") == 0)
        bad_freeze["body"]["nodes"].append({"op": "freeze", "w": bad_freeze["body"]["nodes"][li0_idx]["w"], "a": [li0_idx]})
        with self.assertRaises(limbs_unrolled_proofs.UnrolledLimbsRejected) as ctx2:
            limbs_unrolled_proofs.verify_contract_rows(regions.RegionContract(bad_freeze))
        self.assertIn("noundef_gate", str(ctx2.exception))

        # Verify bad_outer_4 contract is rejected (wrong carry)!
        bad_c = next(c for c in schema.load(d / "contracts", check=False).contracts
                     if c.get("kind") == "loop" and c["metadata"]["function"] == "bad_outer_4")
        with self.assertRaises(limbs_unrolled_proofs.UnrolledLimbsRejected):
            limbs_unrolled_proofs.verify_contract_rows(regions.RegionContract(bad_c))


# -- 3. End-to-end Rust outer-loop & batched schoolbook lowering (Release + ASan+UBSan) -------------------------------


class EndToEndRustLoops(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        d = cls.d = WORK / "rust_loops"
        d.mkdir(parents=True)
        (d / "loops.rs").write_text(RUST_LOOPS_SRC)
        (d / "contracts").mkdir()
        (d / "survey").mkdir()

        # Plain baseline (no plugin)
        run([
            "rustc", "--edition=2021", "-Cpanic=abort", "-Ccodegen-units=1", "-Copt-level=3",
            "-Ctarget-cpu=raptorlake", d / "loops.rs", "-o", d / "plain.so",
        ])

        # Survey + contracts via real Release libevis.so
        run([
            "rustc", "--edition=2021", "-Cpanic=abort", "-Ccodegen-units=1", "-Copt-level=3",
            "-Ctarget-cpu=raptorlake", f"-Zllvm-plugins={SHARED['release_so']}",
            d / "loops.rs", "-o", d / "survey.so",
        ], env={
            "EVIS_CONTRACT_MODE": "full",
            "EVIS_CONTRACT_OUT": d / "contracts",
            "EVIS_CONTRACT_FLAGS": "calls,undef,float",
            "EVIS_SURVEY": d / "survey",
            "EVIS_SURVEY_ENGINES": "seq",
        })

        cls.entries, cls.evidence, cls.refused = planner.make(d / "contracts", d / "survey/seq", workers=2)
        cls.plan_v1 = build_evis_v1_plan(cls.entries)
        plan_schema.write_plan(d / "evis_plan.json", cls.plan_v1)

        # Lower with sealed evis.plan.v1 through real Release libevis.so!
        run([
            "rustc", "--edition=2021", "-Cpanic=abort", "-Ccodegen-units=1", "-Copt-level=3",
            "-Ctarget-cpu=raptorlake", f"-Zllvm-plugins={SHARED['release_so']}",
            d / "loops.rs", "-o", d / "lowered.so",
        ], env={"EVIS_PLAN": d / "evis_plan.json", "EVIS_LOG": d / "lowered.log"})

    def test_planner_accepts_all_six_good_and_refuses_bad(self):
        planned_fns = {e["function"]: e for e in self.entries}
        expected = {
            "mul_outer_4": 4,
            "mul_outer_6": 6,
            "mul_outer_8": 8,
            "mul_4x4_batch": 4,
            "mul_6x6_batch": 6,
            "mul_8x8_batch": 8,
        }
        self.assertEqual({k: v["limbs"] for k, v in planned_fns.items()}, expected)
        self.assertNotIn("bad_outer_4", planned_fns)
        for fn, e in planned_fns.items():
            self.assertEqual(e["kind"], "limbs")
            self.assertEqual(e["unrolled"], 1)

    def test_plugin_lowers_all_six_and_emits_mulx_adcx_adox(self):
        events = [json.loads(x) for x in (self.d / "lowered.log").read_text().splitlines() if x.strip()]
        by_fn = {}
        for e in events:
            by_fn.setdefault(e["function"], []).append((e["action"], e["why"]))
        for fn in ("mul_outer_4", "mul_outer_6", "mul_outer_8", "mul_4x4_batch", "mul_6x6_batch", "mul_8x8_batch"):
            fn_evs = by_fn.get(fn, [])
            self.assertIn(("lowered", ""), fn_evs, f"{fn}: {fn_evs}")

        plain_cnt = count_mnemonics_in_binary(self.d / "plain.so")
        low_cnt = count_mnemonics_in_binary(self.d / "lowered.so")
        self.assertEqual((plain_cnt["adcx"], plain_cnt["adox"]), (0, 0), f"plain unexpectedly had ADX: {plain_cnt}")
        self.assertGreater(low_cnt["mulx"], 0, low_cnt)
        self.assertGreater(low_cnt["adcx"], 0, low_cnt)
        self.assertGreater(low_cnt["adox"], 0, low_cnt)

    def test_bit_exact_execution_with_guard_pages_and_aliasing(self):
        plain = ctypes.CDLL(str(self.d / "plain.so"))
        lowered = ctypes.CDLL(str(self.d / "lowered.so"))
        arena_y, arena_a, arena_b = model_check.Arena(3), model_check.Arena(2), model_check.Arena(2)
        rng = random.Random(20261226)
        try:
            # 1. Outer-row loops (4, 6, 8) with disjoint, same-base (acc == a), AND partial-overlap (acc == a + 8)!
            for n in (4, 6, 8):
                name = f"mul_outer_{n}"
                f_p, f_l = getattr(plain, name), getattr(lowered, name)
                for fn in (f_p, f_l):
                    fn.restype, fn.argtypes = None, [PTR, PTR, PTR, U64]
                vecs = edge_vectors(n, rng)
                for m_rows in (0, 1, 2, n):
                    acc_bytes = 8 * (n + m_rows)
                    a_bytes = 8 * n
                    b_bytes = max(8, 8 * m_rows)
                    y_addr = arena_y.hi - acc_bytes
                    a_addr = arena_a.hi - a_bytes
                    b_addr = arena_b.hi - b_bytes
                    for idx in range(min(8, len(vecs))):
                        a_in = vecs[idx]
                        b_in = [vecs[(idx + j) % len(vecs)][j % n] for j in range(m_rows)]
                        acc_in = [vecs[(idx + 1) % len(vecs)][i % n] for i in range(n + m_rows)]
                        want = ref_outer_mul(acc_in, a_in, b_in, n)
                        for lib_fn in (f_p, f_l):
                            ctypes.memmove(y_addr, b"".join(int(v).to_bytes(8, "little") for v in acc_in), acc_bytes)
                            ctypes.memmove(a_addr, b"".join(int(v).to_bytes(8, "little") for v in a_in), a_bytes)
                            if m_rows:
                                ctypes.memmove(b_addr, b"".join(int(v).to_bytes(8, "little") for v in b_in), b_bytes)
                            lib_fn(y_addr, a_addr, b_addr, m_rows)
                            raw = ctypes.string_at(y_addr, acc_bytes)
                            got = [int.from_bytes(raw[8 * i:8 * i + 8], "little") for i in range(n + m_rows)]
                            self.assertEqual(got, want, f"{name} disjoint m_rows={m_rows}")

                    # Pathological partial overlap: acc = buf + 8, a = buf (runtime apart guard MUST fall back!)
                    if m_rows >= 1:
                        buf_len = n + m_rows + 2
                        buf_bytes = 8 * buf_len
                        buf_addr = arena_y.hi - buf_bytes
                        init_buf = [rng.choice(EDGE_U64) if i % 2 == 0 else rng.getrandbits(64) for i in range(buf_len)]
                        b_in = [MASK64 if j % 2 == 0 else rng.getrandbits(64) for j in range(m_rows)]
                        results = []
                        for lib_fn in (f_p, f_l):
                            ctypes.memmove(buf_addr, b"".join(int(v).to_bytes(8, "little") for v in init_buf), buf_bytes)
                            ctypes.memmove(b_addr, b"".join(int(v).to_bytes(8, "little") for v in b_in), b_bytes)
                            lib_fn(buf_addr + 8, buf_addr, b_addr, m_rows)
                            results.append(ctypes.string_at(buf_addr, buf_bytes))
                        self.assertEqual(results[0], results[1], f"{name} partial overlap mismatch!")

            # 2. Batched schoolbook 4x4, 6x6, 8x8 multiplies!
            for n in (4, 6, 8):
                name = f"mul_{n}x{n}_batch"
                f_p, f_l = getattr(plain, name), getattr(lowered, name)
                for fn in (f_p, f_l):
                    fn.restype, fn.argtypes = None, [PTR, PTR, PTR, U64]
                vecs = edge_vectors(n, rng)
                count = len(vecs)
                in_bytes = 8 * n * count
                out_bytes = 8 * 2 * n * count
                a_addr = arena_a.hi - in_bytes
                b_addr = arena_b.hi - in_bytes
                o_addr = arena_y.hi - out_bytes
                a_list = vecs
                b_list = list(reversed(vecs))
                ctypes.memmove(a_addr, b"".join(int(v).to_bytes(8, "little") for row in a_list for v in row), in_bytes)
                ctypes.memmove(b_addr, b"".join(int(v).to_bytes(8, "little") for row in b_list for v in row), in_bytes)
                want_all = []
                for av, bv in zip(a_list, b_list):
                    want_all.extend(int_to_limbs(limbs_to_int(av) * limbs_to_int(bv), 2 * n))
                for lib_fn in (f_p, f_l):
                    ctypes.memset(o_addr, 0x5A, out_bytes)
                    lib_fn(a_addr, b_addr, o_addr, count)
                    raw = ctypes.string_at(o_addr, out_bytes)
                    got = [int.from_bytes(raw[8 * i:8 * i + 8], "little") for i in range(2 * n * count)]
                    self.assertEqual(got, want_all, f"{name} mismatch!")
        finally:
            arena_y.close()
            arena_a.close()
            arena_b.close()

    def test_asan_ubsan_plugin_matches_release_and_rejects_forged_bad(self):
        w = self.d / "asan_check"
        w.mkdir(parents=True)
        run([
            "rustc", "--edition=2021", "-Cpanic=abort", "-Ccodegen-units=1", "-Copt-level=3",
            "-Ctarget-cpu=raptorlake", "-Cno-prepopulate-passes", "--emit=llvm-bc",
            "--crate-type=lib", self.d / "loops.rs", "-o", w / "in.bc",
        ])
        # Extract bitcode survey + plan, then run BOTH Release and ASan+UBSan libevis.so through opt!
        for sub in ("contracts", "survey"):
            (w / sub).mkdir()
        run([LLVM / "opt", f"-load-pass-plugin={SHARED['release_so']}", "-passes=default<O3>", w / "in.bc", "-o", w / "survey.bc"],
            env={**LIB_ENV, "EVIS_CONTRACT_MODE": "full", "EVIS_CONTRACT_OUT": w / "contracts",
                 "EVIS_CONTRACT_FLAGS": "calls,undef,float", "EVIS_SURVEY": w / "survey", "EVIS_SURVEY_ENGINES": "seq"})
        entries, _, _ = planner.make(w / "contracts", w / "survey/seq", workers=2)
        plan_schema.write_plan(w / "plan.json", build_evis_v1_plan(entries))

        outs = []
        for arm, so, env in (("rel", SHARED["release_so"], LIB_ENV), ("asan", SHARED["asan_so"], SHARED["asan_env"])):
            r = run([LLVM / "opt", f"-load-pass-plugin={so}", "-passes=default<O3>", w / "in.bc", "-o", w / f"{arm}.bc"],
                    env={**env, "EVIS_PLAN": w / "plan.json", "EVIS_LOG": w / f"{arm}.log"})
            self.assertNotRegex(r.stderr, r"Sanitizer|runtime error")
            outs.append((w / f"{arm}.bc").read_bytes())
        self.assertEqual(outs[0], outs[1])

        # Forge a plan targeting `bad_outer_4` and verify the C++ plugin's concrete APInt(128) self-check rejects it!
        bad_c = next(c for c in schema.load(w / "contracts", check=False).contracts
                     if c.get("kind") == "loop" and c["metadata"]["function"] == "bad_outer_4")
        surv = json.loads(next((w / "survey/seq").glob("*.json")).read_text())
        forged_entry = limbs_unrolled.build_evis_v1_entry(
            function="bad_outer_4",
            hook=bad_c["metadata"]["hook"],
            ir_sha256=surv["functions"]["bad_outer_4"],
            header=bad_c["metadata"]["header_block"],
            region=bad_c["metadata"]["region_id"],
            width=4,
            mode="memory",
            proof_id="0" * 64,
        )
        forged_plan = plan_schema.build_plan({"stage2_lowering": [forged_entry]}, "0" * 64, kernels.evis_digest())
        plan_schema.write_plan(w / "forged.json", forged_plan)
        r = run([LLVM / "opt", f"-load-pass-plugin={SHARED['asan_so']}", "-passes=default<O3>", w / "in.bc", "-o", w / "forged.bc"],
                env={**SHARED["asan_env"], "EVIS_PLAN": w / "forged.json", "EVIS_LOG": w / "forged.log"})
        self.assertNotRegex(r.stderr, r"Sanitizer|runtime error")
        log = [json.loads(x) for x in (w / "forged.log").read_text().splitlines() if x.strip()]
        self.assertEqual(len(log), 1)
        self.assertEqual(log[0]["action"], "skipped")

    def test_refuses_target_without_adx_bmi2(self):
        w = self.d / "no_adx"
        w.mkdir(parents=True)
        for sub in ("contracts", "survey"):
            (w / sub).mkdir()
        run([
            "rustc", "--edition=2021", "-Cpanic=abort", "-Ccodegen-units=1", "-Copt-level=3",
            "-Ctarget-cpu=x86-64", f"-Zllvm-plugins={SHARED['release_so']}",
            self.d / "loops.rs", "-o", w / "s.so",
        ], env={"EVIS_CONTRACT_MODE": "full", "EVIS_CONTRACT_OUT": w / "contracts",
                "EVIS_CONTRACT_FLAGS": "calls,undef,float", "EVIS_SURVEY": w / "survey", "EVIS_SURVEY_ENGINES": "seq"})
        entries, _, _ = planner.make(w / "contracts", w / "survey/seq", workers=2)
        plan_schema.write_plan(w / "plan.json", build_evis_v1_plan(entries))
        run([
            "rustc", "--edition=2021", "-Cpanic=abort", "-Ccodegen-units=1", "-Copt-level=3",
            "-Ctarget-cpu=x86-64", f"-Zllvm-plugins={SHARED['release_so']}",
            self.d / "loops.rs", "-o", w / "out.so",
        ], env={"EVIS_PLAN": w / "plan.json", "EVIS_LOG": w / "out.log"})
        events = [json.loads(x) for x in (w / "out.log").read_text().splitlines() if x.strip()]
        self.assertTrue(events)
        for ev in events:
            self.assertEqual(ev["action"], "skipped")
            self.assertIn("ADX", ev["why"])
        cnt = count_mnemonics_in_binary(w / "out.so")
        self.assertEqual((cnt["mulx"], cnt["adcx"], cnt["adox"]), (0, 0, 0))


# -- 4. End-to-end C (Clang 23) outer-loop & batched schoolbook lowering ----------------------------------------------


class EndToEndCLoops(unittest.TestCase):
    def test_clang_c_4x4_6x6_8x8_loops_and_frame_pointer(self):
        if not CLANG.is_file():
            self.skipTest(f"clang-23 not installed at {CLANG}")
        d = WORK / "c_loops"
        d.mkdir(parents=True)
        (d / "limbs.c").write_text(C_SRC)
        (d / "contracts").mkdir()
        (d / "survey").mkdir()

        # Emit unoptimized pre-opt bitcode from clang-23, then run default<O3> through opt + libevis.so
        run([CLANG, "-O3", "-march=raptorlake", "-Xclang", "-disable-llvm-passes", "-emit-llvm", "-c", d / "limbs.c", "-o", d / "raw.bc"])
        run([LLVM / "opt", f"-load-pass-plugin={SHARED['release_so']}", "-passes=default<O3>", d / "raw.bc", "-o", d / "survey.bc"],
            env={**LIB_ENV, "EVIS_CONTRACT_MODE": "full", "EVIS_CONTRACT_OUT": d / "contracts",
                 "EVIS_CONTRACT_FLAGS": "calls,undef,float", "EVIS_SURVEY": d / "survey", "EVIS_SURVEY_ENGINES": "seq"})
        entries, _, _ = planner.make(d / "contracts", d / "survey/seq", workers=2)
        planned = {e["function"] for e in entries}
        for fn in ("mul_outer_4_c", "mul_outer_6_c", "mul_outer_8_c", "mul_4x4_batch_c", "mul_6x6_batch_c", "mul_8x8_batch_c"):
            self.assertIn(fn, planned, f"missing C function {fn} in {planned}")

        plan_schema.write_plan(d / "plan.json", build_evis_v1_plan(entries))
        run([LLVM / "opt", f"-load-pass-plugin={SHARED['release_so']}", "-passes=default<O3>", d / "raw.bc", "-o", d / "lowered.bc"],
            env={**LIB_ENV, "EVIS_PLAN": d / "plan.json", "EVIS_LOG": d / "lowered.log"})
        run([LLVM / "opt", "-passes=default<O3>", d / "raw.bc", "-o", d / "plain.bc"], LIB_ENV)

        # Verify clean codegen under BOTH default AND -frame-pointer=all (zero regalloc failures for N=4,6,8!)
        for fp_flag, tag in (([], "norm"), (["-frame-pointer=all"], "fp")):
            run([LLVM / "llc", "-O3", "-mcpu=raptorlake", "-relocation-model=pic", *fp_flag, "-filetype=obj", d / "lowered.bc", "-o", d / f"lowered_{tag}.o"], LIB_ENV)
            run(["gcc", "-shared", d / f"lowered_{tag}.o", "-o", d / f"lowered_{tag}.so"])
        run([LLVM / "llc", "-O3", "-mcpu=raptorlake", "-relocation-model=pic", "-filetype=obj", d / "plain.bc", "-o", d / "plain.o"], LIB_ENV)
        run(["gcc", "-shared", d / "plain.o", "-o", d / "plain.so"])

        cnt = count_mnemonics_in_binary(d / "lowered_norm.so")
        self.assertGreater(cnt["mulx"], 0, cnt)
        self.assertGreater(cnt["adcx"], 0, cnt)
        self.assertGreater(cnt["adox"], 0, cnt)

        # Differential bit-exact execution on edge & carry-saturation inputs!
        lib_l = ctypes.CDLL(str(d / "lowered_norm.so"))
        lib_fp = ctypes.CDLL(str(d / "lowered_fp.so"))
        arena_y, arena_a, arena_b = model_check.Arena(3), model_check.Arena(2), model_check.Arena(2)
        rng = random.Random(20261227)
        try:
            for lib in (lib_l, lib_fp):
                for n in (4, 6, 8):
                    fn = getattr(lib, f"mul_{n}x{n}_batch_c")
                    fn.restype, fn.argtypes = None, [PTR, PTR, PTR, U64]
                    vecs = edge_vectors(n, rng)
                    cnt_n = len(vecs)
                    in_b, out_b = 8 * n * cnt_n, 8 * 2 * n * cnt_n
                    a_p, b_p, o_p = arena_a.hi - in_b, arena_b.hi - in_b, arena_y.hi - out_b
                    ctypes.memmove(a_p, b"".join(int(v).to_bytes(8, "little") for r in vecs for v in r), in_b)
                    ctypes.memmove(b_p, b"".join(int(v).to_bytes(8, "little") for r in reversed(vecs) for v in r), in_b)
                    fn(a_p, b_p, o_p, cnt_n)
                    raw = ctypes.string_at(o_p, out_b)
                    got = [int.from_bytes(raw[8 * i:8 * i + 8], "little") for i in range(2 * n * cnt_n)]
                    want = [x for av, bv in zip(vecs, reversed(vecs)) for x in int_to_limbs(limbs_to_int(av) * limbs_to_int(bv), 2 * n)]
                    self.assertEqual(got, want, f"C batch {n}x{n} mismatch")
        finally:
            arena_y.close()
            arena_a.close()
            arena_b.close()


# -- 5. Straight-line (loop-free) 4x4, 6x6, 8x8 functions (Rust + C) --------------------------------------------------


class StraightLineFunctions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        d = cls.d = WORK / "straight_line"
        d.mkdir(parents=True)
        # Compile tiny driver plugin linking the real evis_seq_limbs_unrolled.cpp + core objects!
        dev = run(["bash", ROOT / "llvm-plugin/fetch_headers.sh"]).stdout.strip()
        sysroot = run(["rustc", "--print", "sysroot"]).stdout.strip()
        (d / "driver.cpp").write_text(STRAIGHT_DRIVER_CPP)
        srcs = [
            d / "driver.cpp",
            ROOT / "llvm-plugin/evis/evis_common.cpp",
            ROOT / "llvm-plugin/evis/evis_loop_utils.cpp",
            ROOT / "llvm-plugin/evis/evis_plan.cpp",
            ROOT / "llvm-plugin/evis/evis_seq_limbs_unrolled.cpp",
        ]
        # Need evis_digests.cpp stub for evis_plan.cpp
        (d / "digests.cpp").write_text(
            '#include "evis_digests.h"\nnamespace evis {\n'
            'const char *evisVecSourceKey() { return "0000000000000000000000000000000000000000000000000000000000000000"; }\n'
            'const char *evisSeqKernelDigest() { return "0000000000000000000000000000000000000000000000000000000000000000"; }\n'
            'const char *evisPluginBuildId() { return "0000000000000000000000000000000000000000000000000000000000000000"; }\n'
            'std::string legacySeqParsersDigest() { return "0000000000000000000000000000000000000000000000000000000000000000"; }\n'
            'std::string legacySeqLowerDigest() { return "0000000000000000000000000000000000000000000000000000000000000000"; }\n'
            '}\n'
        )
        srcs.append(d / "digests.cpp")
        flags = [
            "-std=c++17", "-O2", "-fPIC", "-fno-exceptions", "-fno-rtti", "-fvisibility=hidden",
            "-D_GNU_SOURCE", "-D_GLIBCXX_USE_CXX11_ABI=1", "-D__STDC_CONSTANT_MACROS",
            "-D__STDC_FORMAT_MACROS", "-D__STDC_LIMIT_MACROS", "-Wall", "-Wextra", "-Werror",
            f"-I{ROOT / 'llvm-plugin/evis'}", f"-I{ROOT / 'llvm-plugin'}", f"-isystem{dev}/include",
        ]
        objs = []
        for s in srcs:
            o = d / f"{s.stem}.o"
            run(["g++", *flags, "-c", s, "-o", o])
            objs.append(o)
        cls.driver_so = d / "libw2c_driver.so"
        run(["g++", "-shared", *objs, "-o", cls.driver_so, f"-L{sysroot}/lib", "-l:libLLVM.so.23.1-rust-1.99.0-nightly", "-Wl,--no-undefined"])

    def test_rust_straight_line_4x4_6x6_8x8_and_row_mem(self):
        d = self.d / "rust"
        d.mkdir(parents=True)
        (d / "straight.rs").write_text(RUST_STRAIGHT_SRC)
        run([
            "rustc", "--edition=2021", "-Cpanic=abort", "-Ccodegen-units=1", "-Copt-level=3",
            "-Ctarget-cpu=raptorlake", "--emit=llvm-bc", d / "straight.rs", "-o", d / "in.bc",
        ])

        # Also verify planner.make_unrolled on acyclic_function Layer-1 contracts!
        (d / "contracts").mkdir()
        (d / "survey").mkdir()
        run([LLVM / "opt", f"-load-pass-plugin={SHARED['release_so']}", "-passes=evis-contract-module,evis-survey", d / "in.bc", "-o", d / "c.bc"],
            env={**LIB_ENV, "EVIS_CONTRACT_MODE": "full", "EVIS_CONTRACT_OUT": d / "contracts",
                 "EVIS_CONTRACT_FLAGS": "calls,undef,float,function,acyclic=4000", "EVIS_SURVEY": d / "survey", "EVIS_SURVEY_ENGINES": "seq"})
        unrolled_entries, _, _ = planner.make_unrolled(d / "contracts", d / "survey/seq", workers=2)
        unrolled_by_fn = {e["function"]: e["limbs"] for e in unrolled_entries}
        for fn, want_w in (
            ("mul_4x4_ssa", 4),
            ("mul_6x6_ssa", 6),
            ("mul_8x8_ssa", 8),
            ("row4_mem_rs", 4),
            ("row6_mem_rs", 6),
            ("row8_mem_rs", 8),
        ):
            self.assertEqual(unrolled_by_fn.get(fn), want_w, f"planner.make_unrolled mismatch for {fn}: {unrolled_by_fn}")

        # Run surveyUnrolledLimbs + lowerUnrolledLimbsFunction via our test driver!
        run([LLVM / "opt", f"-load-pass-plugin={self.driver_so}", "-passes=w2c-survey-unrolled,w2c-lower-unrolled,verify",
             d / "in.bc", "-o", d / "lowered.bc"],
            env={**LIB_ENV, "W2C_SURVEY_OUT": d / "unrolled_survey.json", "W2C_LOG_OUT": d / "unrolled_log.json"})

        survey = json.loads((d / "unrolled_survey.json").read_text())
        log = json.loads((d / "unrolled_log.json").read_text())
        for fn, want_w, want_modes in (
            ("mul_4x4_ssa", 4, ("ssa",)),
            ("mul_6x6_ssa", 6, ("ssa", "memory")),
            ("mul_8x8_ssa", 8, ("ssa", "memory")),
            ("row4_mem_rs", 4, ("memory",)),
            ("row6_mem_rs", 6, ("memory",)),
            ("row8_mem_rs", 8, ("memory",)),
        ):
            self.assertIn(fn, survey, f"{fn} not surveyed: {survey}")
            self.assertEqual(survey[fn][0]["limbs"], want_w, survey[fn])
            self.assertIn(survey[fn][0]["mode"], want_modes, survey[fn])
            self.assertTrue(log[fn]["lowered"], f"{fn} not lowered: {log[fn]}")

        # Compile lowered bitcode (both default and -frame-pointer=all!) and verify bit-exactness + guard pages!
        for fp_flag, tag in (([], "norm"), (["-frame-pointer=all"], "fp")):
            run([LLVM / "llc", "-O3", "-mcpu=raptorlake", "-relocation-model=pic", *fp_flag, "-filetype=obj", d / "lowered.bc", "-o", d / f"low_{tag}.o"], LIB_ENV)
            run(["gcc", "-shared", d / f"low_{tag}.o", "-o", d / f"low_{tag}.so"])

        cnt = count_mnemonics_in_binary(d / "low_norm.so")
        self.assertGreaterEqual(cnt["mulx"], 30, cnt)
        self.assertGreaterEqual(cnt["adcx"], 30, cnt)
        self.assertGreaterEqual(cnt["adox"], 30, cnt)

        arena_y, arena_a, arena_b = model_check.Arena(2), model_check.Arena(2), model_check.Arena(2)
        rng = random.Random(20261228)
        try:
            for tag in ("norm", "fp"):
                lib = ctypes.CDLL(str(d / f"low_{tag}.so"))
                for n in (4, 6, 8):
                    fn = getattr(lib, f"mul_{n}x{n}_ssa")
                    fn.restype, fn.argtypes = None, [PTR, PTR, PTR]
                    vecs = edge_vectors(n, rng)
                    a_p, b_p, o_p = arena_a.hi - 8 * n, arena_b.hi - 8 * n, arena_y.hi - 16 * n
                    for av, bv in zip(vecs, reversed(vecs)):
                        ctypes.memmove(a_p, b"".join(int(v).to_bytes(8, "little") for v in av), 8 * n)
                        ctypes.memmove(b_p, b"".join(int(v).to_bytes(8, "little") for v in bv), 8 * n)
                        fn(a_p, b_p, o_p)
                        raw = ctypes.string_at(o_p, 16 * n)
                        got = [int.from_bytes(raw[8 * i:8 * i + 8], "little") for i in range(2 * n)]
                        want = int_to_limbs(limbs_to_int(av) * limbs_to_int(bv), 2 * n)
                        self.assertEqual(got, want, f"straight Rust mul_{n}x{n}_ssa ({tag})")

                    # Memory-backed row + same-base + partial overlap + PROT_NONE guard pages!
                    rfn = getattr(lib, f"row{n}_mem_rs")
                    rfn.restype, rfn.argtypes = U64, [PTR, PTR, U64, U64]
                    y_p = arena_y.hi - 8 * n
                    for yv, av in zip(vecs, reversed(vecs)):
                        for m, cin in ((0, 0), (1, 1), (MASK64, MASK64), (rng.getrandbits(64), rng.getrandbits(64))):
                            ctypes.memmove(y_p, b"".join(int(v).to_bytes(8, "little") for v in yv), 8 * n)
                            ctypes.memmove(a_p, b"".join(int(v).to_bytes(8, "little") for v in av), 8 * n)
                            gc = rfn(y_p, a_p, m, cin)
                            raw = ctypes.string_at(y_p, 8 * n)
                            gy = [int.from_bytes(raw[8 * i:8 * i + 8], "little") for i in range(n)]
                            wy, wc = ref_row_mul_acc(yv, av, m, cin)
                            self.assertEqual((gy, gc), (wy, wc), f"row{n}_mem_rs ({tag})")
        finally:
            arena_y.close()
            arena_a.close()
            arena_b.close()

    def test_c_straight_line_4x4_6x6_8x8_and_row_mem(self):
        if not CLANG.is_file():
            self.skipTest(f"clang-23 not installed at {CLANG}")
        d = self.d / "c"
        d.mkdir(parents=True)
        (d / "limbs.c").write_text(C_SRC)
        run([CLANG, "-O3", "-march=raptorlake", "-emit-llvm", "-c", d / "limbs.c", "-o", d / "in.bc"])
        run([LLVM / "opt", f"-load-pass-plugin={self.driver_so}", "-passes=w2c-survey-unrolled,w2c-lower-unrolled,verify",
             d / "in.bc", "-o", d / "lowered.bc"],
            env={**LIB_ENV, "W2C_SURVEY_OUT": d / "survey.json", "W2C_LOG_OUT": d / "log.json"})
        log = json.loads((d / "log.json").read_text())
        for fn in ("mul_4x4_c", "mul_6x6_c", "mul_8x8_c", "row4_mem_c", "row6_mem_c", "row8_mem_c"):
            self.assertTrue(log[fn]["lowered"], f"C straight-line {fn} not lowered: {log[fn]}")

        run([LLVM / "llc", "-O3", "-mcpu=raptorlake", "-relocation-model=pic", "-filetype=obj", d / "lowered.bc", "-o", d / "low.o"], LIB_ENV)
        run(["gcc", "-shared", d / "low.o", "-o", d / "low.so"])
        cnt = count_mnemonics_in_binary(d / "low.so")
        self.assertGreaterEqual(cnt["adcx"], 30, cnt)
        self.assertGreaterEqual(cnt["adox"], 30, cnt)

        lib = ctypes.CDLL(str(d / "low.so"))
        arena_y, arena_a, arena_b = model_check.Arena(2), model_check.Arena(2), model_check.Arena(2)
        rng = random.Random(20261229)
        try:
            for n in (4, 6, 8):
                fn = getattr(lib, f"mul_{n}x{n}_c")
                fn.restype, fn.argtypes = None, [PTR, PTR, PTR]
                vecs = edge_vectors(n, rng)
                a_p, b_p, o_p = arena_a.hi - 8 * n, arena_b.hi - 8 * n, arena_y.hi - 16 * n
                for av, bv in zip(vecs, reversed(vecs)):
                    ctypes.memmove(a_p, b"".join(int(v).to_bytes(8, "little") for v in av), 8 * n)
                    ctypes.memmove(b_p, b"".join(int(v).to_bytes(8, "little") for v in bv), 8 * n)
                    fn(a_p, b_p, o_p)
                    raw = ctypes.string_at(o_p, 16 * n)
                    got = [int.from_bytes(raw[8 * i:8 * i + 8], "little") for i in range(2 * n)]
                    want = int_to_limbs(limbs_to_int(av) * limbs_to_int(bv), 2 * n)
                    self.assertEqual(got, want, f"C straight-line mul_{n}x{n}_c")
        finally:
            arena_y.close()
            arena_a.close()
            arena_b.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)

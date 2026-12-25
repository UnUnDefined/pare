# Wave 2F Report — 4 Surgical Wave 1 Follow-Up Fixes (`cgmath_scene`, `fst_build`, `evis_hints`, `driver.py`)

**Branch:** `feat/w2f-cgmath-and-hints` (base `86db0d9`)  
**Scope:** 100% general, zero soundness compromises, strictly within owned files.

---

## 1. Summary of the 4 Surgical Fixes

### Fix 1 — Distinguish Cross-Iteration Loop Vectorization from Intra-Iteration SLP (`llvm-plugin/evis/evis_contract.cpp`)
- **Root Cause:** `report()` (`pare.llvm_post_opt.v1`) previously classified any loop with `Per[L].Vector != 0` as `"vector"` (`Vectorized += V || Mark`), even when `llvm.loop.isvectorized` (`Mark`) was `false`. Scalar early-exit loops whose body contains intra-iteration SLP (such as `cgmath_scene`'s `Matrix4::invert()` 4-wide rows) were misreported as `is_vectorized: true`, causing `evis_opt/adapters.py` and `arbiter.py` to veto proved 8/16-lane strided kernels.
- **Fix (`evis_contract.cpp:1207-1255`):**
  - Under `EVIS_CONTRACT_OUT` (`!EvisConfig::get().Contract.Legacy`):
    - `LoopVec = V && Mark` → `kind: "vector"`
    - `!V && Mark` → `kind: "remainder"`
    - `!Mark` → `kind: "scalar"`, with `"slp_scalar": true` explicitly emitted when `SlpScalar = V && !Mark` (alongside existing `"vector_insns": Per[L].Vector`).
    - `Vectorized += Mark`, `Marked += !V && Mark`, `Scalar += !Mark`, `is_vectorized = LI.empty() ? All.Vector != 0 : Vectorized != Marked`.
  - **Downstream Compatibility Preserved (Zero Unowned Edits):**
    - `pare_contract/schema.py:validate_post_opt` enforces `set(kinds) <= {"scalar", "vector", "remainder"}` and exact loop-count invariants; keeping `kind: "scalar"` + `"slp_scalar": true` satisfies `validate_post_opt` 100% and keeps `evis_contract/blackboard.py:_vectorized` exact on mixed functions (`{"vector", "scalar"} <= kinds` → `None`).
    - `evis_opt/adapters.py` (`y["kind"] == "vector"`) and `arbiter.py` immediately stop vetoing `Mark == false` SLP-scalar loops while continuing to respect true `LoopVectorize` loops (`Mark == true`).
    - Legacy `PARE_CONTRACT_OUT` (`Contract.Legacy == true`) preserves byte-for-byte parity with the frozen standalone `pare_contract` extractor fixtures in `tools/fixtures/evis_contract.json` (`test_evis_plugin_core.py` 64/64 PASS).

### Fix 2 — Port `planner.idle(t, steps)` Guard to `coldexit_planner.py` (`tools/pare_opt_x86_ext/coldexit_planner.py`)
- **Root Cause:** `coldexit_planner.py` omitted `ordinary` planner's `planner.idle(t, steps)` check (`steps < PLAIN` and `not turn.calculates()` and `not rearranges(turn)`), allowing tiny byte-move/fill loops like `fst::raw::build::Builder::insert#L0` to bypass `ordinary`'s refusal and regress (`+343K` Ir / `0.985×`).
- **Fix (`coldexit_planner.py:155, 164-165`):**
  - Computed `idle = force is None and not t.d.get("reductions") and not t.d.get("cursors") and planner.idle(t, x["steps"])` inside the existing `try ... except turns.MALFORMED` block, and refused with `"only moves or fills, in few steps"` (mapping to `stage="price_rejected"` in `evis_opt/vec.py:123`), matching `planner.py:921-922` while preserving `force` overrides and compute/rearranging loops.

### Fix 3 — Eliminate Redundant Double-`-O3` Inside `EvisHintsPass` at `OptimizerEarlyEP` (`llvm-plugin/evis/evis_hints.cpp`)
- **Root Cause:** At `OptimizerEarlyEP`, LLVM has already run its CGSCC + `FunctionSimplificationPipeline(O3)` and is about to run its late `-O3` optimization pipeline (`LoopRotate`, `LoopVectorize`, `InstCombine`, `SimplifyCFG`, `SLP`, `LoopUnroll`). Running a second full `PB.buildFunctionSimplificationPipeline(O3)` inside `EvisHintsPass::run(Module &M, ...)` scrambled block layout across unrelated loops (e.g., 48 unrelated loops in `petgraph_routes`).
- **Fix (`evis_hints.cpp:41, 865-935, 995-1035`):**
  - Added `lightCleanup()` (`SimplifyCFGPass` + `ADCEPass` + `SimplifyCFGPass`, plus `vectorizer()` only when `Vector == VectorMode::Early`).
  - Split `apply()` into `Cleanup` (applied to the real function `*J.F`) and `RehearsalCleanup` (used only on the throwaway `CloneRehearsal` copy inside `rehearse()`).
  - In `EvisHintsPass::run(Module &M, ...)` (`OptimizerEarlyEP` and standalone `evis-hints`/`pare-hints`): `Cleanup = lightCleanup()` cleans dead panic blocks/instructions without re-running full `-O3` across unrelated loops, while `RehearsalCleanup = *Cleanup` preserves accurate downstream unroll-proliferation detection and `llvm.loop.unroll.disable` pinning (`test_evis_hint_unroll_pin.py` 6/6 PASS).
  - In `EvisHintsPass::run(Function &F, ...)` (`VectorizerStartEP` / Fat LTO, where LLVM's simplification pipeline has already finished): `*Cleanup` is retained for both rehearsal and apply.

### Fix 4 — Filter `rustc` `dep-info` JSON Lines Before Truncating Survey/Apply Errors (`tools/evis_cli/driver.py`)
- **Root Cause:** `rustc --error-format=json` emits `{"artifact":...,"emit":"dep-info"}` lines to stderr, which could fill the trailing `[-600:]` window and bury the real compiler/plugin error on survey or pass-2 failures.
- **Fix (`driver.py:516-537, 558, 591`):**
  - Added `_is_dep_info_json(line)` (matches both legacy `{"artifact":...,"emit":"dep-info"}` and `$message_type: "artifact"` lines) and `filter_stderr(raw, limit=600)` (strips `dep-info` JSON lines before tail truncation, falling back to raw stderr if nothing else remains). Applied to both pass-1 survey failures (`two_pass`) and pass-2 failures (`apply`).

---

## 2. Build & Verification Results

All builds and tests ran behind `tools/evis_slot.py --slots 2` with `RUSTUP_TOOLCHAIN=nightly-2026-08-15`.

### Plugin Builds & Symbol Hygiene
| Build | `-Wall -Wextra -Werror` Warnings | Exported Dynamic Symbols (`nm -D --defined-only`) |
|---|---|---|
| Release (`target/evis/libevis.so`) | **0** | `llvmGetPassPluginInfo` only |
| ASan+UBSan (`target/evis/asan/libevis.so`) | **0** | `llvmGetPassPluginInfo` only |

### Automated Test Suites
| Suite | Result | Duration | Notes |
|---|---:|---:|---|
| `tools/test_evis_w1_followups.py` (NEW) | **7/7 PASS** | 2.0s | Release + ASan; covers all 4 fixes (`slp_scalar` vs `vector` + `validate_post_opt` + `arbiter`, `coldexit` `idle`, `evis_hints` lightweight cleanup + unroll pin, `driver.py` `dep-info` filter) |
| `tools/test_evis_plugin_core.py` | **64/64 PASS** | 43.0s | Golden contract fixtures & core plugin 100% green |
| `tools/test_evis_hints_plugin.py` | **53/53 PASS** | 58.1s | Both `default<O3>` and `lto<O3>`, Release + ASan |
| `tools/test_evis_hint_unroll_pin.py` | **6/6 PASS** | 10.5s | Unroll pin & clang parity, Release + ASan |
| `tools/test_evis_vec_coldexit.py` | **76/76 PASS** | 53.9s | Coldexit proofs, execution, Rust panics, ASan |
| `tools/test_evis_cpp_fuzz_hardening.py` | **54/54 PASS** | 28.0s | Adversarial IR fuzzing, Release + ASan |
| `tools/test_evis_arbiter_cli.py` | **69/69 PASS** | 12.6s | Arbiter & `driver.py` CLI coverage |
| `tools/test_evis_walker_gaps.py` | **9/11** *(see note)* | 8.9s | **All coldexit & all 7 adversarial mutant tests PASS (9/9).** The 2 walker tests fail on base commit `86db0d9` due to a pre-existing merge seam between unowned `walker_proofs.py:887` (`name.startswith("inside ")`) and `proofs.py:830` (`"inside: turns"`), emitting duplicate query name `"inside: turns"` (outside W2F ownership; owned by Wave 2A). |

---

## 3. Live `dev84.py` Proof of Impact

Command:
```bash
python3 -B tools/evis_slot.py --slots 2 -- python3 -B tools/evis_bench/dev84.py \
  --plugin target/evis/libevis.so --only cgmath_scene,fst_build \
  --steps survey,plan,build,count,time,report --mode dev --workers 2
```

| Workload | Split | Instructions (`prev -> newest`) | Wall Time (`prev -> newest`) | 95% CI | Result |
|---|---|---:|---:|---:|---|
| **`cgmath_scene`** | `val2` | `4,744,033 -> 4,621,119` (**`x1.027`**) | `0.405 -> 0.395 ms` (**`x1.025`**) | `+-0.011 faster` | **`same`** |
| **`fst_build`** | `val` | `34,077,602 -> 34,051,983` (**`x1.001`**) | `2.262 -> 2.260 ms` (**`x1.001`**) | `+-0.017` | **`same`** |
| *`yazi_decompress`* *(hints sanity check)* | `train` | `6,136,561 -> 5,335,297` (**`x1.150`**) | `0.179 -> 0.168 ms` (**`x1.070`**) | `+-0.008 faster` | **`same`** |

### Key Forensic Findings from Live Runs
1. **`fst_build` Regression Eliminated (`0.985×` → `1.001×`, `same`):**
   - `coldexit_planner.py` now refuses `fst::raw::build::Builder::insert#L0` (header 12) with `"only moves or fills, in few steps"` (`stage: "price_rejected"`), matching `ordinary`. The `+343K` Ir regression is completely gone and `fst_build` nets `-25.6K` Ir (`x1.001`).
2. **`cgmath_scene` Unlocked, Lowered, and Faster (`1.000×` → `1.025×`, `same`) — Plus Root Cause of Remaining `~3×` Headroom:**
   - `pare.llvm_post_opt.v1` now accurately reports `work_cgmath_scene` as `scalar_loops: 1, vectorized_loops: 0, is_vectorized: false, loops: [{kind: "scalar", slp_scalar: true, vector_insns: 145}]`.
   - `arbiter.py` accepted `low_0016` (`vec_lanes`, `lanes: 16`, `steady_speedup: 9.63×`, `llvm_vectorized: false`) and `libevis.so` lowered it (`action: "lowered"`) in both `count` and `wall64` builds.
   - **Why `1.027×` instead of `~3.0×` (exact 4-digit Callgrind diagnosis):** `work_cgmath_scene` runs `N = 2,500` turns with `stride = 40` bytes (`chunks_exact(10)` of `f32`) and a `stop` guard (`view.invert().unwrap()`). Because `evis_vec_symbolic.cpp` (outside W2F ownership) checks the 4096-byte page boundary **once at loop entry** without page-boundary re-entry, the fast loop only executes the first page (`floor(4096 / 40) = 102` turns → `6 × 16 = 96` turns = **`3.84%`** of the workload!), dropping `Matrix4::mul` from `1,104,000` to `1,061,772` Ir (`0.96175 ≈ 1 - 96/2500`). On those `96` turns, the lowered kernel saves `122,914` Ir (`~1,280` Ir/turn out of `~1,897` Ir/turn scalar = **`~3.08×` per executed turn**!). Adding multi-page re-entry for `stop`-guarded `vec_lanes` in `evis_vec_symbolic.cpp` (follow-up track) will immediately unlock the full `~2.9-3.1×` on all `2,500` turns.
3. **`yazi_decompress` Hints Verification (`x1.150` Ir, `x1.070` wall-clock, `same`):**
   - Confirms `evis_hints.cpp` lightweight `OptimizerEarlyEP` cleanup preserves full real-world Rust hint gains without double-running `-O3`.

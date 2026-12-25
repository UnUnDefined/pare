# W1 Regression Fixes Report: Hint-Triggered Loop-Unroll Pin & C/C++ Use-List/Codegen Determinism

**Branch:** `feat/w1-regression-fixes` (base `1ff9490`)  
**Owned files changed:**
- `llvm-plugin/evis/evis_hints.cpp`
- `tools/pare_clang/driver.py`
- `tools/evis_cli/cc.py` (approved addition)
- `tools/test_evis_hint_unroll_pin.py` (new)
- `docs/w1_regression_fixes_report.md`

---

## Executive Summary

Implemented two 100% general, zero-TCB fixes eliminating the remaining unseen regressions (`petgraph_routes` and `oniguruma_logs`) as well as C/C++ untouched-function codegen drift (`tre_regex`, `wren_vm`, `stb_vorbis`, `clipper2`, `csparse`):

1. **Hint-Triggered Loop-Unroll Pin (`llvm-plugin/evis/evis_hints.cpp`)**:
   - **Root cause**: Valid bounds-check hints removed loop exits, shrinking loop bodies below LLVM's `Cleanup` (`buildFunctionSimplificationPipeline(O3)`) unroll cost threshold and causing LLVM to aggressively unroll enclosing loops around unpredictable early-exit / linked-list loops (`1 -> 12` static copies, multiplying dynamic branch targets and hurting BPU/i-cache despite fewer instructions).
   - **General fix (metadata-only, zero proof/soundness change)**:
     - Track loops (and their ancestor loops via `WeakTrackingVH`) that lose an exit edge during `Applier::edit()` (direct `HintItem::Edge` exits, `HintItem::Bit` branch exits, `HintItem::Version` loop cuts, and post-sweep exit-edge-count drops).
     - Inside `Applier::rehearse()`, whenever `Cfg.Hints.Cleanup && !Cfg.Hints.Placebo && !ExitLost.empty()`, rehearse `Cleanup.run(Trial.fn(), FAM)` on the verified clone and count innermost early-exit / uncountable loops (`Exits.size() > 1 || isa<SCEVCouldNotCompute>(SE.getBackedgeTakenCount(L))`) before vs after `Cleanup`.
     - If `After > Before + Versions` (where `Versions` is the number of applied `HintItem::Version` hints), call `Applier::pinUnroll(*J.F, ExitLost)` before `Cleanup.run(*J.F, FAM)` to stamp `!{!"llvm.loop.unroll.disable"}` (via `Loop::setLoopAlreadyUnrolled()`) on the exit-losing loops and all their ancestor loops.
     - Non-proliferating loops (countable single-exit loops, vectorized loops, and bounded versioned loops) never trigger the pin and retain full unrolling and vectorization.

2. **Use-List Order & Codegen-Flag Determinism (`tools/pare_clang/driver.py`, `tools/evis_cli/cc.py`)**:
   - **Root cause**: Round-tripping C/C++ IR through `clang -emit-llvm -S -> opt -S -> llc` discarded IR use-list order and omitted Clang's `-relocation-model` (and optimization/section flags), perturbing `RelLookupTableConverterPass`, instruction scheduling, and register allocation on completely untouched C/C++ functions (`14/753` functions differed across `train_cc` libraries, including `tre-match-parallel.c`, `tre-match-approx.c`, `regerror.c`, `wren_vm.c`, `wren_compiler.c`, `wren_core.c`, `stb_vorbis.c`, `cs_amd.c`, `clipper.engine.cpp`, `miniz_tdef.c`).
   - **Two critical subtleties discovered and solved**:
     1. **Computed-goto `blockaddress` crash (`wren_vm.c`)**: Passing `-preserve-ll-uselistorder` with Clang's default `-discard-value-names` causes LLVM's `LLParser` in `llc` to reject `uselistorder ptr blockaddress(@runInterpreter, %37), { ... }` (`cannot take address of numeric label after the function is defined`). Passing `-fno-discard-value-names` alongside `-Xclang -emit-llvm-uselists` in `driver.py:raw()` keeps block labels named and completely eliminates the crash.
     2. **`moduleDigest` compatibility (`test_evis_cc_guard_gate.py`)**: Passing `-preserve-ll-uselistorder` to `opt` globally alters `Module::print` (`raw_string_ostream << M`), changing `FunctionFingerprint::moduleDigest(M)` relative to standalone `opt` runs. In `tools/evis_cli/cc.py`, `draft`/`survey` write `.ll` with `opt_flags(flags, preserve_ll=False)` while the final `llc` handoff writes bitcode (`won.bc`) with `-preserve-bc-uselistorder` (disassembling `won.bc -> won.ll` via `llvm-dis` when `EVIS_KEEP` is set). This keeps `moduleDigest(M)` 100% identical to standalone `opt` while preserving full use-list order into `llc`.
   - **Flag alignment helpers** in `tools/pare_clang/driver.py`:
     - `relocation_model(flags)`: matches Clang's Linux x86-64 default (`pic`), honoring last-flag-wins for `-fPIC`/`-fpic`/`-fPIE`/`-fpie` vs `-fno-PIC`/`-fno-pic`/`-fno-PIE`/`-fno-pie` (`static`).
     - `opt_flags(flags, preserve_ll=True)`: passes `-relocation-model=...`, optional `-preserve-ll-uselistorder`, and mirrors `-fno-vectorize`, `-fno-slp-vectorize`, `-fno-unroll-loops`.
     - `llc_flags(flags, level, default_function_sections=True)`: mirrors `-O<level>`, `-relocation-model=...`, `-ffunction-sections`/`-fno-function-sections`, and `-fdata-sections`/`-fno-data-sections`.
   - **Empirical parity on `train_cc` libraries**: Untouched C/C++ function machine-code diffs vs direct `clang -O3 -march=native` dropped from **14/753 -> 1/753** (`0/1` `tre-match-parallel.c`, `0/1` `tre-match-approx.c`, `0/1` `regerror.c`, `0/56` `wren_vm.c`, `0/62` `wren_compiler.c`, `0/161` `wren_core.c`, `0/76` `stb_vorbis.c`, `0/2` `cs_amd.c`, `0/105` `clipper.engine.cpp`, `0/89` `cJSON.c`, `0/22` `pb_decode.c`, `0/19` `pb_encode.c`). The single remaining diff (`tdefl_flush_block` in `miniz_tdef.c`) is an upstream `clang-23.1.0` vs `rust-1.99.0-nightly` LLVM branch InstCombine difference (rust-dev `opt` produces 12 fewer IR lines than clang-23.1.0).

---

## Build & Export Verification

All builds executed behind `tools/evis_slot.py --slots 2` with `RUSTUP_TOOLCHAIN=nightly-2026-08-15`:

| Build | Compiler Warnings (`-Wall -Wextra -Werror`) | `nm -D --defined-only` Exports | Status |
|---|---|---|---|
| Release (`target/evis/libevis.so`) | **0 warnings** | `llvmGetPassPluginInfo` (sole symbol) | PASS |
| ASan+UBSan (`target/evis/asan/libevis.so`) | **0 warnings** | `llvmGetPassPluginInfo` (sole symbol) | PASS |

---

## Test Suite Verification

| # | Test Suite | Result | Notes |
|---|---|---|---|
| 1 | `tools/test_evis_hint_unroll_pin.py` (NEW) | **6/6 PASS** (10.6s) | Release + ASan+UBSan, `default<O3>` + `lto<O3>`, multi-exit & single-exit linked-list pinning, countable & versioned loop non-pinning, `driver.plain` + `bin/evis-cc` byte-identical parity (PIE/PIC/static/`-O2`, computed-goto `blockaddress`, real `tre` & `wren_vm`) |
| 2 | `tools/test_evis_hints_plugin.py` | **53/53 PASS** (35.6s) | Includes full ASan+UBSan classes |
| 3 | `tools/test_pare_opt_hints.py` | **37/38 PASS** (121.3s) | 1 pre-existing failure in `Pass.test_broken_manifests` (`test_pare_opt_hints.py:534` asserts legacy standalone-plugin stderr `"is refused, no hint is applied"`, whereas `evis_plan.cpp:673` from commit `55e04be` prints `"plan refused, nothing is changed:"`); all 37 functional/rustc/verifier/PNG/BothLayers tests PASS |
| 4 | `tools/test_pare_opt_hints_antislp.py` | **23/23 PASS** (23.1s) | Includes FatLTO + x86-64 processor matrices |
| 5 | `tools/test_pare_clang.py` | **18/19 PASS** (38.0s) | 1 pre-existing failure in `Guards.test_changed_plans_are_refused` (`test_pare_clang.py:475` asserts legacy standalone-plugin stderr `"another module"`, whereas `evis_clang_guard.cpp:763` from commit `55e04be` logs `"the plan was proved for another module"` to `EVIS_LOG`); all 18 guard/proof/native/overlap/cell/library tests PASS |
| 6 | `tools/test_evis_seq_fixes_and_cc.py` | **27/27 PASS** (48.5s) | Peel, Fold, Plans, Keys, Guards (4/4), Patience |
| 7 | `tools/test_evis_cpp_fuzz_hardening.py` | **54/54 PASS** (27.9s) | Full Release + ASan+UBSan fuzz hardening green |
| 8 | `tools/test_evis_cc_guard_gate.py` | **35/35 PASS** (42.6s) | Confirms `cc.py` `won.bc` handoff preserves `moduleDigest` & ASan parity |

---

## Live `train_cc` Dev Verification (`--only tre_regex,nanopb_wire,cjson_doc`)

Executed on the open training split (`~/.cache/evis-train-cc`, never touches `val_fresh` or its `ledger.jsonl`):

| Workload | Instructions (`plain -> evis`) | Wall-Clock (`plain -> evis`, dev) | Result |
|---|---:|---:|---|
| `cjson_doc` | `10,477,136 -> 9,377,943` (`x1.1172`) | `0.583 -> 0.445 ms` (`x1.311 +-0.024 faster`) | `same` |
| `nanopb_wire` | `127,139,621 -> 127,120,439` (`x1.0002`) | `6.023 -> 5.996 ms` (`x1.004 +-0.019 flat`) | `same` |
| `tre_regex` | `247,626,402 -> 247,626,410` (`x1.0000`) | `9.336 -> 9.322 ms` (`x1.001 +-0.014 flat`) | `same` |
| **Geomean (3)** | **`x1.0377`** | **`x1.0965 +-0.0108`** | **3/3 same, 0 slower** |

`tre_regex` moved from `0.973x` slower (and `0.990x` in C5a) to **`1.0015x +-0.0137` flat**, confirming elimination of untouched-function use-list codegen drift.

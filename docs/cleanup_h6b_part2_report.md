# H6b Part 2 · Standalone LLVM plugins

Local branch `feat/cleanup-legacy-plugins`, base `d738878`. **15,951 net lines removed** across 96 files including this report (721 insertions, 16,672 deletions). Excluding this report, 671 insertions and 16,672 deletions give **16,001 net lines removed**.

## Removed from `llvm-plugin/`

| Source | Builder | Lines |
|---|---|---:|
| `pare_contract.cpp` | `build.sh` | 524 |
| `pare_x86_lower.cpp` | `build_x86_lower.sh` | 2,903 |
| `pare_x86_ext.cpp` | `build_x86_ext.sh` | 3,893 |
| `pare_x86_parsers.cpp` | `build_x86_parsers.sh` | 2,454 |
| `pare_x86_pixel.cpp` | `build_x86_pixel.sh` | 2,088 |
| `pare_hints.cpp` | `build_hints.sh` | 1,602 |
| `pare_vec_prefix.cpp` | `build_vec_prefix.sh` | 1,442 |
| `pare_clang_guard.cpp` | `build_clang.sh` | 945 |
| **8 pairs** | | **15,851** |

Dev-84, the CLI, planners, audits, ThinLTO and sanitizer builds use `libevis.so` once per pipeline. Direct vector builds now use unified surveys and plans. The adapter still consumes its intermediate file. The vector source digest now follows the unified build inputs, invalidating old cache keys. The CLI also lets each Cargo wrapper select the Python environment with the solvers. The stale fast-tier entry was already absent at the base.

Before deletion, two independent captures compared the standalone extractor and real `libevis.so` byte for byte. Each matched on 5,614 records in 107 runs. `tools/fixtures/evis_contract.json` stores 109 intrinsics in order and a SHA-256 per output stream. Only the input directory is removed. The check rejected an extra space in each nonempty stream.

## Verification

WSL2 `ml-workstation`, `nightly-2026-08-15`, simd-bridge Python with `-B`, each build and suite behind `tools/evis_slot.py --slots 2`. A cold `build_evis.sh` compiled 38/38 files with zero warnings. Both that build and `target/evis/libevis.so` exported only `llvmGetPassPluginInfo` under `nm -D --defined-only`.

| Requested suite | Passed | Skipped |
|---|---:|---:|
| `test_imports.py` | 2 | 0 |
| `test_evis_plugin_core.py` | 64 | 0 |
| `test_pare_opt_x86.py` | 27 | 1 |
| `test_pare_opt_pixel.py` | 19 | 0 |
| `test_evis_hints_plugin.py` | 53 | 0 |
| `test_evis_vec_plugin.py` | 29 | 0 |
| `test_evis_infra5.py` | 34 | 0 |
| `test_evis_dev84.py` | 55 | 0 |
| `test_evis_fast_solver.py` | 43 | 0 |
| `test_pare_contract_cpp_ext.py` | 53 | 0 |
| `test_evis_blackboard_router.py` | 49 | 0 |
| `test_evis_e2_adapters.py` | 51 | 0 |
| `test_pare_opt_vec.py` | 33 | 0 |
| `test_evis_seq_fixes_and_cc.py` | 27 | 0 |
| `test_evis_pixel_lto_hardening.py` | 54 | 0 |
| **Total** | **593** | **1** |

The x86 benchmark binary check skipped because no prior benchmark build existed. Imports covered 269 open Python sources. Extra checks passed for the CLI, planner hardening, Clang, ThinLTO, parser, vector and hint integrations. The unified plugin skips ASan-marked prefix functions, so that test checks correct output and zero rewrites.

The extra parser instruction-count test now isolates the one-visit policy with loop unrolling disabled on both sides. The default retry policy still costs 3,829 and 36,251 extra instructions versus plain rustc on the long frequent-stop inputs for `five_states` and `dfa_skip`. With matched unrolling and retries disabled after a short run, the extra cost stayed at 70 and 18 instructions respectively on both input lengths. The unified C++ code was left unchanged.

The final filtered ripgrep audit found no live references to the deleted files. Historical comments remain in read-only files. One earlier search returned a single `build.plugins()` line under `pare_bench` because a later include glob overrode the exclusions. The exclusions were moved last and the audit repeated. No forbidden file was edited.

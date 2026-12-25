# H6b, part 1: dead code in the x86 core

Branch `feat/cleanup-h6b-core`, based on `b3d6c8d`. Local commit only, nothing pushed.

**Net result: 902 lines gone, not the hoped 16,000.** Part 1 (the core) is complete. In part 2 none of the eight standalone plugins could go, because each of them still has callers in files this track may not touch. The list of what blocks them is below.

## What was deleted

Three whole files:

| File | Lines | Why it was dead |
|---|---|---|
| `tools/pare_x86_core/llvm_ir.py` | 320 | no caller, no test |
| `tools/pare_x86_core/features.py` | 60 | only its own test |
| `tools/pare_x86_core/llvm_cstr.py` | 35 | only `llvm_ir.py` and its own test |

Inside the files that stay:

| File | What went |
|---|---|
| `inductive.py` | `ScanProof`, `CrcProof`, `CRC_MNEMONICS`, the add and subtract half of `LimbProof`, two hooks in `Stream` that only `ScanProof` used |
| `lz77_copy.py` | the SSE copy kernel, which no plugin ships, `reference_copy`, fields nobody reads |
| `lz77_proof.py` | `verify_lz77_kernel`, the bounded grid and its constants |
| `elf.py` | `embed`, `audit`, `global_asm`, `rust_global_asm` |
| `cache.py` | `cache_root`, `verifier_digest`, `locked`. Only `publish` is left |
| `solver.py` | `evaluate` |

`git diff --shortstat` against the base, without this report: 10 files, 205 insertions, 1,107 deletions. The core alone: 74 insertions, 917 deletions.

`LimbShape.op` stays because `pare_opt_x86/limbs.py` passes it. `variant()` in `lz77_copy.py` keeps its `family` argument because `test_evis_fast_solver.py` passes it. Parts of `model_check.py` that only tests of others use stay as well.

## Tests of the core

`test_pare_x86_core.py` lost the classes `Features` and `Strings`, the test of `embed` and `audit`, two mutants of the SSE kernel and the full induction of the SSE kernel. The bounded check of the copy kernel moved from the core into this file, since only the tests use it. The trap with a 32-bit counter now runs on the shipped AVX2 kernel. `linked_symbols` has a test of its own.

The suite now reads `EVIS_TEST_TIER` itself. `evis_test.py:102` still names `Features` and `Strings`, and a test in `test_evis_dev84.py` checks that such classes exist. Both files are off limits here. A suite that picks its own tier is exempt from that check, and the fast tier runs the same classes as before, minus the two deleted ones.

## The proofs are the same

I built every query that the live proofs make on the core, once with the base and once with the new code: 98 proofs, 14,608 queries. All are the same, up to the order of arguments in `and`, `or`, `=` and other operations where order has no meaning. The plain text differs in 8 of the 98, and it also differs on the base alone when the proofs run in another order, because Z3 sorts such arguments by internal numbers.

**All kernel proofs get new keys once,** as every key hashes all of `pare_x86_core/`. The first plan after the merge proves them again. Answers to single queries are still found in the cache.

## Suites

All behind the gate, with `nightly-2026-08-15`. The column "H6a" has the counts from the report of phase A, where there is one. I did not run the base again.

| Suite | H6a | Now |
|---|---|---|
| `test_imports.py`, without `pare_bench` and the blind splits | 2 of 2 | 2 of 2, no import error |
| `test_pare_x86_core.py` | 46 of 46 | 39 of 39 (fewer tests, see above) |
| the same with `EVIS_TEST_TIER=fast` | not run | 11 of 11, 28 left to the full tier |
| `test_pare_x86_audit.py` | 22 of 22 | 22 of 22 |
| `test_evis_fast_solver.py` | 43 of 43 | 43 of 43 |
| `test_evis_plugin_core.py` | not run | 64 of 64 |
| `test_pare_opt_x86.py`, full tier | 27 of 28, 1 skipped | 27 of 28, 1 skipped |
| `test_pare_opt_pixel.py` | 19 of 19 | 19 of 19 |
| `test_evis_seq_varint.py` | not run | 24 of 24 |
| `test_evis_tcb_h2a_soundness.py` | not run | 25 of 25 |
| `test_evis_h1_soundness.py` | not run | 18 of 18 |
| `test_evis_infra5.py` | 34 of 34 | 34 of 34 |
| `test_evis_infra6.py` | 49 of 49 | 49 of 49 |
| `test_evis_p11a_planner.py` | 28 of 28 | 28 of 28 |
| `test_evis_p11b_pool.py` | not run | 28 of 28 |
| `test_evis_vec_plugin.py`, classes `Sources`, `Planner`, `Kernels` | not run | 13 of 13 |
| `test_evis_dev84.py`, only the test about the fast tier | not run | 1 of 1 |

The core suite failed once on the way. `test_every_instruction_of_the_shipped_kernels` wants at least 150 instructions checked on the processor, a number set when the SSE kernel was among them. Without it there are 143, none with a mismatch, so I lowered the floor to 140. The two shipped kernels have the same 174 encodings as before. The table shows the run after that change.

Three checks beside the suites:

- **Build:** `build_evis.sh` with an empty object cache compiles 38 of 38 files with 0 warnings.
- **Copy kernel:** `proofs.copy()` proves the shipped kernel again without stored proofs: all 34 parts, 13,779 queries, both solvers, 99 s.
- **Names:** 59 files take something from the core, in 797 places. Every name still exists. This also finds uses inside functions, which an import check does not see.

## The plugins: nothing deleted

The brief allows deleting a plugin only if all its callers are in the test files this track owns. I looked for callers of all eight pairs, with the build script or the C++ file named directly or through a pattern.

| Pair | Lines | Callers in forbidden files | Other callers not on my list |
|---|---|---|---|
| `pare_contract.cpp`, `build.sh` | 524 | `evis_bench/dev84.py:269`, `evis_cli/driver.py:246`, `pare_contract/census.py:114`, `pare_opt_hints/build.py:27` | `pare_alive2/pipeline.py:31`, `pare_alive2/train_audit.py:44`, `pare_clang/driver.py:71`, `pare_thinlto/builds.py:174`, `llvm-plugin/sanitize.py:47`, `test_pare_contract.py:639`, `test_pare_contract_cpp_ext.py:42`, `test_evis_blackboard_router.py:907`, `test_evis_dev84.py:172`, `test_evis_e2_adapters.py:694` |
| `pare_x86_lower.cpp`, `build_x86_lower.sh` | 2,903 | `dev84.py:91`, `dev84_cache.py:93`, `evis_cli/driver.py:241` | `pare_opt_x86/kernels.py:21`, `pare_clang/driver.py:71`, `pare_x86_parsers.cpp:29` (includes it), `test_evis_fast_solver.py:620`, `test_evis_infra5.py:88`, `test_evis_e2_adapters.py:693` |
| `pare_x86_ext.cpp`, `build_x86_ext.sh` | 3,893 | `dev84.py:92`, `dev84_cache.py:94`, `evis_cli/driver.py:241`, `pare_opt_x86_ext/kernels.py:15` | `test_evis_infra5.py:110` |
| `pare_x86_parsers.cpp`, `build_x86_parsers.sh` | 2,454 | `dev84.py:93`, `dev84_cache.py:95`, `pare_opt_parsers/kernels.py:19` | none |
| `pare_x86_pixel.cpp`, `build_x86_pixel.sh` | 2,088 | `dev84.py:94`, `dev84_cache.py:96` | `pare_opt_pixel/planner.py:39`, `test_evis_infra5.py:88` |
| `pare_hints.cpp`, `build_hints.sh` | 1,602 | `dev84.py:95`, `dev84_cache.py:97`, `pare_opt_hints/build.py:27`, `pare_opt_hints/sanitize.py:46` | `pare_clang/driver.py:71` |
| `pare_vec_prefix.cpp`, `build_vec_prefix.sh` | 1,442 | none | `pare_opt_vec/build.py:36`, `pare_opt_vec/sanitize.py:36`, `test_pare_opt_vec.py:23` |
| `pare_clang_guard.cpp`, `build_clang.sh` | 945 | none | `pare_clang/driver.py:71` |

The test files this track owns use five of them too: `test_evis_plugin_core.py:874` and `:1045` (contract), `test_pare_opt_x86.py:988` (lower), `test_evis_vec_plugin.py:235` (ext), `test_evis_hints_plugin.py:209-211` (hints and guard). I left those as they are, since they compare with files that stay.

Together 15,851 lines. The last two have no forbidden caller, but their callers are not on the list of files I may edit, so deleting them would have broken `pare_opt_vec` and `pare_clang`.

**No golden file for the contracts yet.** `test_evis_plugin_core.py` still compares with a fresh build of `pare_contract.cpp`. As long as that file stays, the live comparison is the stronger check, and a golden file made from `b3d6c8d` could be stale once the sibling tracks merge their changes to `llvm-plugin/src`. It should be made in the same commit that deletes `pare_contract.cpp`. The places that need it: `test_evis_plugin_core.py:873`, `:1043-1047`, `:1778`, `:1815-1830`, `:1999`.

## Work list for part 2

After the sibling tracks have merged, in this order:

1. **`evis_bench/dev84.py`, `dev84_cache.py`, `evis_cli/driver.py`:** drop the old set of plugins (`Legacy` and its `PARTS` in the driver). This alone frees `pare_x86_parsers.cpp` except for `pare_opt_parsers/kernels.py`, and it blocks six of the eight pairs.
2. **Planners that build an old plugin:** `pare_opt_x86/kernels.py`, `pare_opt_x86_ext/kernels.py`, `pare_opt_parsers/kernels.py`, `pare_opt_pixel/planner.py`, `pare_opt_hints/build.py`. Some of these pin `EVIS_USE_LIBEVIS=0`: `pare_opt_x86/planner.py:587`, `pare_opt_parsers/plan.py:48`, `state_skip.py:451`, `bench_x86.py:55`, `thinlto_harness.py:47`.
3. **`pare_opt_x86_ext/kernels.py`:** `digest()` hashes `pare_x86_ext.cpp`, and `evis_opt/_context.py:389` puts that into the plan keys. `copy_text()` compares the kernel with `kCopy` in that file. Both have to point at `llvm-plugin/evis/` first. This changes plan keys once.
4. **`pare_clang/driver.py:71`** and `evis_cli/cc.py:97-131, 337`: `evis-cc` still reaches old plugins through them.
5. **`pare_alive2/pipeline.py`, `pare_thinlto/builds.py:174`, `pare_opt_vec/build.py`:** they load old plugins only. `builds.py` makes up the script name from a pattern (`build_{which}.sh`), so a search for the full name does not find it. The question here is whether these three packages are still needed at all.
6. **Tests:** `test_evis_infra5.py:88` and `:110` name old plugins as examples and need other files.
7. **`evis_test.py:102`:** the entry for `test_pare_x86_core` can go.
8. **`README.md:38` and `:79`** describe `PARE_CACHE`. Nothing under `tools/` that I searched reads it any more.

## Not checked, and slips

- **Not run:** Dev-84, the suites of `pare_opt_x86_ext`, `pare_opt_parsers` and `pare_clang`, the rest of `test_evis_vec_plugin.py`, and the suites of single vector features (bit operations, cold exits, cursor loops, reductions, strides, subset scan, walker). They load the core, so they were only covered by the check of names and by the comparison of proofs.
- **Blind files:** they were left out of the import check and of every search. If one of them uses a deleted name, I would not know.
- **Blindness slip:** one early search left out only `pare_bench`, and it printed one line of `tools/test_val4_bench.py`, a general assertion without any workload data. All later searches left out the blind files.
- **Gate slip:** one run of 11 quick tests (0.7 s) went past the CPU gate. Everything else ran behind it.

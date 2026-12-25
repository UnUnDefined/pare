# Track C5a: which overlap guards evis-cc keeps, and where in the pipeline it works

2026-12-24, branch `feat/cc-guard-gate-and-post-inline`, based on `a154997`.

All four fixes are in. The guards no longer cost anything on `train_cc`: miniz, tre, libtommath and stb_vorbis are flat now, and 12 of 12 programs still compute the same bits. Two things did not come out as the spec hoped:

1. **One row is still below the bar.** `nanopb_wire` is at x0.9896 (second run x0.9900), and 0.990 was asked. It never had a guard. The cause is two scan kernels, see "nanopb" below. By the letter of the acceptance rule this is **not** a green light yet.
2. **The late hook changes nothing for C++.** The inliner already runs before `optimizer_early`, so C++ loops were never invisible. The three C++ programs still have exactly the instruction count of plain `-O3`.

## `train_cc run --mode final`

Every number is plain / evis: above 1 evis is better. 24 random orders of the functions. File: `target/evis-train-cc/post_c5a_train_cc.json`.

| | instructions before | now | time before | now |
|---|---:|---:|---:|---:|
| **All 12** | x0.9768 | **x1.0074** | x1.0068 | **x1.0167 +-0.0030** |
| C (9) | x0.9692 | x1.0098 | x1.0104 | x1.0220 +-0.0039 |
| C++ (3) | x1.0000 | x1.0000 | x0.9958 | x1.0009 +-0.0038 |
| Faster / flat / slower | 1 / 6 / 5 | 2 / 9 / 1 | 2 / 6 / 4 | 1 / 10 / 1 |

| workload | instructions before | now | time before | now | guards before | now |
|---|---:|---:|---:|---:|---:|---:|
| cjson_doc | x1.0964 | x1.0940 | x1.245 | x1.229 +-0.009 | 2 | 0 |
| libtommath_arith | x0.7470 | x1.0000 | x1.030 | x1.010 +-0.019 | 25 | 0 |
| timsort_records (C++) | x1.0000 | x1.0000 | x0.998 | x1.005 +-0.005 | 0 | 0 |
| stb_vorbis_audio | x1.0005 | x1.0036 | x0.993 | x1.003 +-0.006 | 17 | 2 |
| stb_dxt_blocks | x1.0000 | x1.0000 | x1.000 | x1.003 +-0.005 | 0 | 0 |
| csparse_la | x0.9931 | x1.0000 | x1.003 | x1.002 +-0.007 | 4 | 0 |
| clipper2_bool (C++) | x1.0000 | x1.0000 | x0.994 | x1.001 +-0.009 | 4 | 0 |
| wren_vm | x1.0000 | x1.0000 | x0.999 | x0.998 +-0.004 | 2 | 0 |
| nanoflann_kdtree (C++) | x1.0000 | x1.0000 | x0.996 | x0.997 +-0.005 | 0 | 0 |
| miniz_deflate | x0.9365 | x0.9999 | x0.945 | x0.994 +-0.008 | 11 | 0 |
| tre_regex | x0.9951 | x1.0000 | x0.921 | x0.990 +-0.023 | 21 | 0 |
| nanopb_wire | x0.9948 | x0.9948 | x0.989 | **x0.9896 +-0.0063** | 0 | 0 |

The three lowest rows, timed again on their own: miniz x0.9963 +-0.0045, tre x0.9909 +-0.0218, nanopb x0.9900 +-0.0077.

| asked | result |
|---|---|
| 12 of 12 `same` | yes |
| `cjson_doc` >= 1.22 | yes, 1.229 |
| every row >= 0.990 | **no**: nanopb 0.9896, all others yes |

**nanopb.** evis needs 660,000 more instructions, all of them in `pb_check_proto3_default_value` (+489,000) and `encode_basic_field` (+172,000). The arbiter accepted a `seq_scan` in each of them. They are called 130,000 and 96,000 times, and the plain code needs about 40 instructions per call of the first, so the loops are short. The scan adds 4 and 2 instructions per call. Its `short_runs` gate says "short runs are as fast as before", because 8 turns are peeled. The first baseline had the same two scans and the same loss. The fix belongs in `tools/evis_opt/arbiter.py` or in the costs of Engine B, and neither was mine to change.

## The four fixes

1. **`EVIS_CLANG_GUARD_ALL` is 0 unless the caller says 1** (`cc.py`). Before, 86 guards went into the 12 programs. Now 9 are proved, and one of those exists only because of fix 4.
2. **A guard has to earn its place** (`cc.py`, `useful`). It stays if an accepted kernel sits in its copy of the loop, or if LLVM's vectorizer made vector code of the copy and none of the loop itself. The loop itself still stands beside the call in `survey.ll`, so the comparison is within one file. If a guard goes, the file is surveyed once more without it, because the function around it has changed and its other kernels must be proved for the code that is compiled. `EVIS_KEEP` keeps the reason for each guard in `survey*.guards.json`. Of the 9 guards, 2 stay (both in stb_vorbis) and 7 go.
3. **`EVIS_PIPELINE_HOOK=vectorizer_start`** (`evis_plugin.cpp`). `optimizerEarly` then has only the guard pass and the start of the survey, everything else runs in front of the vectorizer, and `OptimizerLast` writes the surveys. evis-c++ uses it. Drafts are always made at `optimizer_early`, since a proof names the blocks at that place.
4. **Functions that catch exceptions may have guards** (`evis_clang_guard.cpp`). The test is now per loop: no landing pad in it or right behind it, and nothing that may unwind. Clipper2 got its first guard of this kind, in the constructor of `ClipperOffset::Group`. It was proved, and then dropped by the gate.

## What the late hook shows

In `default<O3>` the inliner comes before `OptimizerEarlyEP`, not after it. `Hook.test_order_of_passes` checks this in LLVM's own trace. So "0 before" in the spec does not hold for loops and contracts, only for kernels:

| | loops | innermost | of these with a complete contract | candidates | accepted |
|---|---:|---:|---:|---:|---|
| clipper2_bool | 580 | 459 | 379 | 19 | 2 edge hints, 1 anti-SLP, 1 guard (then dropped) |
| nanoflann_kdtree | 50 | 40 | 34 | 1 | 1 anti-SLP |
| timsort_records | 56 | 47 | 45 | 2 | 1 edge hint, 1 anti-SLP |

These numbers are the same at both hooks. So is the result for all 144 source files of the 12 programs: evis replaces the same 22 objects, and they are equal byte for byte. That is why C stays at `optimizer_early`: the spec wanted the late hook for C if other C programs gain, none does, and it costs one more look at every file.

What stops C++ comes after the contracts. Engine A says why, for the loops where the time goes:

| function | share of the program | answer of Engine A for its innermost loops |
|---|---:|---|
| Clipper2 `BuildIntersectList` | 58% | a conversion |
| Clipper2 `DoTopOfScanbeam` | 16% | a call of a function that is defined elsewhere |
| nanoflann `searchLevel` (two instances) | 26% and 8% | `llvm.fmuladd`; or data can end the loop and it is not clear what may be read |
| nanoflann `middleSplit_` | 24% | only one of two ways writes |
| `TimSort` and `work_timsort_records` | 28% and 23% | a value carried from the turn before |

The other 15 Clipper2 candidates are loops that move `unique_ptr`s, and all were rejected because a short run would pay 15 uops. A kernel for one of these C++ programs needs new abilities in Engine A, not another place in the pipeline.

Every loop, contract, answer and candidate is in `target/evis-train-cc/post_c5a_cpp_loops.json`.

## Tests

| suite | result |
|---|---|
| `test_evis_cc_guard_gate.py` (new) | 32 passed |
| `test_evis_train_cc.py` | 18 passed |
| `test_evis_hints_plugin.py`, with its ASan classes | 55 passed |
| `test_evis_arbiter_cli.py` | 66 passed, 2 skipped (the old x86 proofs are not in this checkout) |
| `test_imports.py` | 2 passed, over 301 of 310 files. I left out the 9 that this track may not read |
| `test_pare_clang.py` (from the spec) | 19 passed |
| `test_evis_seq_fixes_and_cc.py Guards` | **1 of 4 is red, by design** |

- **The red test** is `test_1_buffers_that_may_overlap`. It wants a guard on `scale_add`, a loop that LLVM vectorizes itself. The file was not on my list. `EVIS_CLANG_GUARD_ALL=1` alone does not make it green, since the gate drops that guard. It has to expect `{"scale_view"}` and one guard, as `test_2` there already does.
- **Not run:** `tools/evis_test.py` and Dev-84.
- **Builds:** Release and ASan without warnings, only `llvmGetPassPluginInfo` is exported, `VEC_KEY` and `SEQ_KEY` are unchanged.
- **Rust:** the plugin of `a154997` and the new one give the same IR, contracts and surveys for three Rust files (10,000 lines of IR), and the same object from `evis rustc` with two kernels in it.
- What evis changes in the test programs is also run, next to clang's code: with buffers that overlap, that end where a page ends or that contain the view itself, and with exceptions thrown out of a loop.

## For you to decide

1. **nanopb:** fix the scan gate first, or accept x0.990 and start the Fresh Validation run? I would fix it first, because short fields like these are common in C and that run can only be used once.
2. **`memcpy` and `memset`:** 5 of the 7 dropped guards had a copy that LLVM turned into such a call. That is not the vectorizer, so rule (B) drops them. Two are in cJSON (`print_value`): without them it needs 0.2% more instructions, and the time went from x1.245 to x1.229, part of which may be noise. The other three are in tre (`tre_tnfa_run_backtrack`), and nobody has measured them on their own. Keeping such guards would be a small change in `useful`. I would leave the rule as it is until that is measured.

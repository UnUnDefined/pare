# Wave H2c: Engine A across crates, in a link with fat LTO

Branch `feat/wave-h2c-fat-lto-interprocedural`, from `b0e7b47`. Nothing pushed.

All four deliverables are done. In a real Cargo build of two crates, a loop that calls a function of the other crate is refused without LTO. With fat LTO it is surveyed at `vectorizer_start`, proved by Bitwuzla and Z3, lowered, and gives the same bits.

**Fix this before the next Dev-84 run: Engine A's lowering aborts on one `jpeg_decoder` loop, also without LTO.** Details in the next section. Nothing that this branch changes runs in a build without LTO, so the bug was there before. It is in files that H2c may not touch.

## What needs a decision or a fix

1. **`UpsamplerH2V1::upsample_row` aborts the compiler** (`src/upsampler.rs:155`, turn `e97c768f`, 16 lanes). LLVM stops with "evis vec: a formula of a turn in front of the loop" (`evis_vec_ir.cpp:1098`).
   - A plan with this one entry is enough. It fails without LTO for `native` (the default of Dev-84) and `x86-64-v3`, and with fat LTO for `x86-64-v3`.
   - The planner puts it into its normal plan for `val`, so `dev84.py --splits val` with a fresh plan stops there. From reading the code, `evis build` falls back to plain code for that crate, or for the whole program with fat LTO.
   - Its turn has the `lookahead` field from H1 (P0-2). That is a lead, not a proven cause: I did not test the code before H1.
2. **`val` does not build with fat LTO for this processor, even without our plugin.** This nightly's LLVM fails in `libbz2_rs_sys::compress_block` ("Cannot select: sign_extend"). `train`, `val2` and `val` with thin LTO build. With `-Ctarget-cpu=x86-64-v3` `val` builds too. I did not put that into the flavours, because it changes what the scorecard measures. **Decision for you:** use it for `val`, or wait for another nightly.
3. **`glam` gains nothing.** Its one hot loop in Dev-84 adds up floats, and all modes refuse that because another order rounds differently. Count with fat LTO: 1,980,017 before and after.
4. **`tools/test_evis_h1_ir_parity.py` has three red tests now.** They assert that the hooks are not wired yet (`test_a_function_and_its_module`, `test_they_are_not_used_yet`, `test_every_file` for `plugin.lto`). The file is not on my list, so I left it. Run against the real library, its comparison passes: 700 files of single functions say the same as the surveys of whole modules.

## What was done

| | |
|---|---|
| Hooks | `surveySymbolicFunction` also calls the reduce, coldexit, dynout and walker hooks. The walker is still H2a's empty stub. 0 warnings, the only export is `llvmGetPassPluginInfo` |
| Filter | `_context.after_link`, called in `driver.candidates`, which both `evis build` and Dev-84 go through. Functions with rows from after the link lose those from before it. If there is nothing to drop, the planners get the same two folders as before |
| `--lto off\|thin\|fat` | Own flavours and keys. No build starts from one with another kind of LTO. A plan for part of a split (`--only`, `--profile`, `--tier`) is refused before anything is compiled. The message names `--all-crates` as the way out |
| Error text | When a Dev-84 build fails, the compiler's error now comes first. Before, it could be cut off |

`EVIS_CONTRACT_HOOK` is never set, and a test checks that a value from outside does not get through.

**Differences from the brief**

- **The stale rows do not occur with this rustc.** With `-Clto=fat` and 1, 2 or 16 codegen units, all rows came from `vectorizer_start`. LLVM's own two-step pipeline (`opt`) does write both kinds: 17 of 18 functions were there twice, and two loops got a second, dead plan entry. The filter is tested on that.
- Functions that only have rows from before the link keep them, as the brief says. They cannot be lowered in the link and only cost planning time.
- Partial plans are refused for `thin` too, because modules have other names there and cannot be matched to packages.

## Cache keys

`plain_key`, `extract_key` and `lower_key` without LTO are byte-identical to those of `b0e7b47`, for all 3 splits and 3 flavours. The test compares them with the old formulas and with the old code from git.

Two things do change once, as with any edit of these files: the plugin's own `lower_key` (because `evis_vec.cpp` changed) and the keys of plans and proofs (because `_context.py` counts as planner code).

## Measured

Instruction counts with fat LTO, plain against `libevis.so`. No run times were measured.

| Split | Results | Instructions | Engine A loops lowered |
|---|---|---|---|
| `val2`, native | 31 of 31 the same | x1.324, but **x1.001** without the two CRC workloads | 6 |
| `val`, `x86-64-v3`, without the entry from point 1 | 28 of 28 the same | x1.034 | 9 |

- In `val` the gains are `bmp` x2.90 and `jpeg_decoder` x1.65. `seahash` (x0.64) and `xxh64` (x0.73) need more instructions. That is probably the anti-SLP choice, which trades instructions for time, but nobody has timed it with LTO.
- About 60 entries per split are planned for functions that were not compiled for AVX2 (mostly the standard library), and the plugin skips them. Leaving them out earlier would save planning time.
- Planning a whole split took 182 s (`val2`) and 201 s (`val`) with 6 workers. In `val2` a planner ran out of time.

## Tests

| Suite | Result |
|---|---|
| `test_evis_lto_survey.py` (new) | 25 passed, 13 s. The two-crate class also passed with the proof cache off |
| `test_evis_dev84.py` | 55 passed |
| `test_evis_infra5.py` | 34 passed |
| `test_evis_p11b_pool.py` | 28 passed |
| `test_evis_arbiter_cli.py` | 62 run, 2 of them skipped |
| `test_imports.py` | 2 passed |
| Also run: `plugin_core`, `wg_g1_integration`, `wg0b_dev84_speed`, `infra6` | 64, 16, 52 and 49 passed |
| `test_evis_h1_ir_parity.py` | 3 of 8 red, see point 4 |

In the two-crate program the cold-exit and cursor loops are lowered in the link as well. The reduction is surveyed and proved, but the arbiter declines it as too short to pay off, as it does without LTO.

## Seen by reading, not tested

`dev84_cache.part_of_survey` keeps the turns named by `turn` but not those named by `samples`. `vec.py:300` and `reduce_planner.py:153` read the latter, so a partial plan could end in a `KeyError`. No survey I looked at has such a loop.

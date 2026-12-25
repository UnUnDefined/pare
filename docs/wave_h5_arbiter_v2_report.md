# Wave H5: Adaptive Cost Arbiter v2

Branch `feat/wave-h5-arbiter-v2`, from `17a538e`. Only the files on the ownership list were changed. Nothing was pushed.

## In short

- `libevis.so` now writes how often every loop runs (LLVM's block frequencies) to `loop_profile.evisprof`. No contract, digest or proof id changes.
- The 160-byte cliff is gone. A larger kernel has to be faster in proportion, so `Big32x40::mul_pow2` (162 bytes) passes.
- A function keeps either its kernels or its full hint bundle, whichever saves more.
- Vector blocks of called functions are priced with spills and with what LLVM's own SLP saves. The three reference functions come out on the right side, within 15%.
- Dev-84, instruction counts against `17a538e`: 84 of 84 results correct, 5 workloads better (`http` 1.8%), 1 worse (`fst_build` 0.87%), 78 the same.
- **Needs action at the merge:** compacting filters are refused until H2a's planners say that their kernel has a backoff. See "For the merge", item 1.

## 1. Loop profile (`evis_contract.cpp`)

`profile()` stands beside `report()`. It builds its own `DominatorTree`, `LoopInfo`, `BranchProbabilityInfo` and `BlockFrequencyInfo` and leaves the cached analyses alone. One row for each loop:

`{schema, function, hook, header, header_freq_milli, backedge_ppm, exit_ppms, is_leaf, has_pgo}`

- Written under module hooks, function hooks and in a full link, wherever contracts are written.
- `is_leaf` ignores calls that never return (panics), since these stand in cold blocks.
- `adapters.Loops` puts the numbers into new `LoopFacts` fields. A missing file, a broken line or two rows that disagree all mean "unknown", never an error.
- Without PGO the numbers are guesses (about 32 turns for each level of loops). They are used to compare things inside one function and to find leaf functions. No number of turns (`min`, `max_turns`) depends on them, and a test pins that.

**No digest churn.** I ran the plugin of `17a538e` and the new one over three real Rust files at four hooks: every `.jsonl` line is the same, byte for byte.

## 2. Code size and short runs

    size_factor = 1 / (1 + max(0, inline - 128) / 512) / (1 + helper / 4096)

The gate asks for `min(steady, 16) * size_factor >= needed_speedup`, and `score()` has the same factor. `COPIES_MAX = 1620` is still a hard limit.

**`Big32x40::mul_pow2`**, compiled from its source in `core`: refused on `17a538e` ("162 bytes inline"), now accepted (15x left of 16x) and lowered, and the program prints the same for every size and shift. Do not expect much from it: the kernel starts at 32 digits and the number has 40 at most.

Three decisions of mine that the brief did not spell out:

- **The hard limit counts the copies in front of a kernel only.** A parser has `again` more copies behind a run. Counted together, `csv_core`'s `read_field` has 1776 bytes and would have been refused, and that is the largest real parser win (0.55x time). The copies behind a run still cost score.
- **A kernel that is too slow anyway is not called too large as well.** The record names the real reason.
- **In the 1.75x class** (outlined, one test in front, data does not end the loop) the helper counts in the score and not in the gate. That bar was found with such a helper in the program (biguint: 1.83x, 327 bytes).

What a short run pays is now honest in four places:

| engine | before | now |
|---|---|---|
| subset scan | always 2 | what the planner counted, up to 5 (7 in a leaf function) |
| parsers | 8 | 0: the turns in front are plain copies. Their size is in `inline_bytes` |
| dynout | planner's number | 3 more if data decides what a turn does |
| outlined kernels in leaf functions | nothing for the call | 2 for aligning the stack |

`APART = 4` for blocks exists but adds nothing today: the plugin asks for the length first, and a test pins that.

**H4 seam.** `first`, `ask` and `cap` go from the plan entry into the parameters and set `has_runtime_backoff`. With it `again >= 1` is enough and `long` is not needed. Without it the old rules hold.

**Stale plans (`_context.py`).** Answers of the walker, coldexit, dynout and varint planners have costs in them, so their key now includes the hash of the cost model.

## 3. Kernels or hints

For each function with both: kernels win if the uops they save, by the loop profile and after size and entry, exceed what the hints save (`edge` and `bit` 1, `table` and `version` 2). Without a profile a kernel has to score 4.0. When the hints win, the function's kernels are recorded as `LOST` with both numbers, and the whole proved bundle stays.

Where it decides on Dev-84: the URI parsers of `http` (one scan in `parse_exact` changed there as well), `mac3_u64` in `num-bigint` (19 hints instead of 2 kernels) and `build_decoder` in `ruzstd`.

**`yazi_decompress` is unchanged at x1.193.** No kernel competes in its functions today, so it keeps its full bundle with or without the rule. The protection starts to matter there once an engine finds a kernel in `inflate`.

## 4. SIMD in called functions (`vec.py`)

`packs()` and its fixed 3x are gone. The rule is the one from the brief: ratio at least 1.5 (2.0 if data decides) and at least 4 uops saved. `SPILL = 0.25`.

| function | uops scalar / block | model | timed (WG-5) | verdict |
|---|---|---|---|---|
| 2x2 inverse f64, 32 lanes | 16 / 13.6 | 0.84x | 0.78 to 0.92x | refused |
| 4x4 inverse f64, 8 lanes | 102 / 65.7 | 1.11x | 1.07 to 1.15x | accepted |
| 4x4 product f32, 8 lanes | 48 / 101.7 | 0.34x | 0.21 to 0.45x | refused |

"Model" is the ratio of uops divided by 1.4. A ratio of 1.5 in uops is about 1.07x in time, which is how the bar of 1.5 and a timed gain of only 1.07x fit together.

What to know about it:

- The constants were fitted on these three functions. On seven others (2x2 to 4x4 inverses and products, complex product, quaternion, norm) every verdict was right at the widths the planner picks, but some predictions were more than 15% off (4-element norm: 2.34x predicted, 1.6 to 1.86x timed).
- The 4x4 inverse passes by only 3.5%.
- At 32 lanes the 3x3 and 4x4 inverses would pass although they timed at 0.85 to 1.0x. The planner does not pick that width today.

**Switches.** Compaction needs `has_runtime_backoff`. `expand` with `forks > 0` sets it, since the plugin always keeps count there. `EVIS_DYNOUT_BLOCKS`, `_COMPACT` and `_COPIES` are all still off by default: I have no measurement that supports turning one on.

## Verification

| | result |
|---|---|
| release and ASan/UBSan builds, `-Wall -Wextra -Werror` | 0 warnings, only `llvmGetPassPluginInfo` exported |
| `test_evis_loop_profile` (new) | 18 passed |
| `test_evis_arbiter_cli` | 68 run, 2 skipped (also skipped on `17a538e`), rest passed |
| `test_evis_e2_adapters` | 51 passed |
| `test_evis_summary_engine_wiring` | 31 passed |
| `test_evis_vec_bitops` | 45 passed, with `Arbiter.test_subset_scan` |
| `test_evis_antislp_outline` | 19 passed |
| `test_evis_plugin_core` | 64 passed |
| `test_imports` | 2 passed |

`test_evis_vec_bitops` had 5 failures on `17a538e`, all in `Arbiter.test_subset_scan`. They are fixed.

### Dev-84

`17a538e` and this branch, each planned and built by itself, all 84 workloads. Instructions, not time.

| workload | split | `17a538e` | H5 | |
|---|---|---:|---:|---:|
| http | Train | 7,702,796 | 7,562,760 | -1.82% |
| pulldown_cmark | Train | 12,790,645 | 12,764,635 | -0.20% |
| ruzstd | Val-1 | 9,656,685 | 9,648,484 | -0.08% |
| num_bigint | Train | 44,425,283 | 44,391,546 | -0.08% |
| daachorse_build | Val-2 | 32,271,255 | 32,270,786 | 0.00% |
| fst_build | Val-1 | 34,036,529 | 34,331,897 | +0.87% |

`csv_core` (x1.545) and `yazi_decompress` (x1.193) run the same code as before.

**Why `fst_build` is slower.** Only one decision changed there. Two proved kernels want the same loop in `Builder::insert`, and both are at the cap of 16x. `seq_vec_prefix` used to win by 8.39 to 8.24. It is about 70 bytes larger, so now `vec_lanes` wins by 7.79 to 7.04, but that one costs a short run 18 uops, and the score does not look at short runs. I left it, because Val-1 is not for tuning. If short runs should count in the score, that should be decided on Train.

## For the merge

1. **H2a has to say that its kernels have a backoff**, or every walker and dynout filter that compacts stays refused. Any of these is enough: a true `backoff` in the parameters, in `params.dynout` or in the evidence, or one of the numbers `first`, `ask`, `cap`.
2. **Four tests outside my files are red now.** All four pass on `17a538e`.
   - `test_evis_wg_g2_regressions`: `Calls.test_the_bar_for_functions` pins the old 3x rule and replaces `vec.packs` by a mock. It needs the new rule.
   - `test_evis_wg_g1_integration`: `Shipped.test_every_engine_lowers_its_loop` (`moved_keep`) and `Sanitized.test_survey_and_lowering`; `test_evis_lto_survey`: `CrossCrate.test_lowered_in_the_link` (`far_keep`). They turn compaction on without a backoff, which is refused now. Item 1 should fix them.

   `test_evis_wave_f_soundness`: `Endings.test_a_region_that_is_never_left` is red too, but it already was on `17a538e`. The other 20 suites I ran outside my files pass.
3. **Cached planner answers** for vectors are made once more, since `vec.py` changed. Kernel proofs stay.

## Not done

- No timing on Dev-84, instruction counts only.
- No compacting filter was run with a real backoff, since H2a's is not merged yet.
- Not run: `test_evis_h1_*`, `test_evis_vec_plugin`, `test_evis_walker_proofs`, and the suites that do not use these modules.
- `plan_schema.py`, `plan.py` and `hints.py` were on the ownership list and needed no change.

# Wave H2a: one walker and one lowering for Engine A

Branch `feat/wave-h2a-composable-walker`, commit `9ac1e8d` on top of `b0e7b47`. It holds the three owned files and nothing else. Nothing is pushed, and this report is not committed.

The walker reads guards, filters, sums, calls, choices, bit operations and stack slots in one turn. The lowering makes the five phases of it. All allowed pairs work, all forbidden ones are refused with a reason, and idiomatic `Vec::push` filters lower in rustc.

**Three things you should know first**

1. **`test_evis_h1_soundness.py` is red until one line is added** in a file that I may not edit (see "At the merge"). With that line all 18 tests pass.
2. **The 5% goal holds on average, not for every binary.** Over 24 code layouts the filters reach 0.98x to 0.99x. One particular binary can be at 0.94x.
3. **Nothing is proved and no real crate was measured.** Plans in the tests are written by the tests. H2b's prover cannot take these surveys yet, because one sample function is missing (see "At the merge"). Dev-84 was not run.

## Speed

LLVM -O3 alone against -O3 behind the walker, n = 4096, i9-14900K. Lane counts were fixed beforehand: 8 for 4-byte elements, 16 for smaller ones.

| Kept, new data in every call | `keep8` | `keep16` | `keep32` | `push` (guard, `len == cap`, filter) |
|---|---|---|---|---|
| 0% | 1.00x | 1.00x | 1.00x | 1.61x |
| 5%, one layout | 0.94x | 0.99x | 0.98x | 3.57x |
| **5%, mean of 24 layouts** | **0.992x** | **0.982x** | **0.987x** | |
| **50%** | **13.8x** | **12.4x** | **13.6x** | **15.3x** |
| 95% | 0.94x | 1.05x | 1.00x | 4.18x |
| 100% | 0.99x | 1.00x | 1.02x | 2.13x |

- **Why layouts.** At 5% a filter runs LLVM's own loop. Its speed changes by up to 10% with its address and its registers, in LLVM's code as well as in ours. The two loops are the same instruction for instruction. If neither the trial nor the fast loop ever runs, `keep16` still shows the same 1 to 2% loss.
- **`keep16` sits on the bound**: 0.978x to 0.989x over eight runs. So the test asks for 0.98x of the three filters together and 0.97x of each one.
- **Data that repeats changes the picture**, because the processor learns it:

| Same calls again and again | `keep8` | `keep16` | `keep32` |
|---|---|---|---|
| 50%, 16 calls (the method of the `dynout` test) | 12.8x | 11.4x | 12.6x |
| 50%, 4 calls | 4.2x | 4.8x | 8.9x |
| 5%, 16 calls | 0.93x to 0.95x | 0.95x to 0.98x | 0.99x to 1.00x |

  With repeated data `keep8` misses 0.98x. For comparison, the old `dynout` engine by the same method: 0.82x to 0.83x at 5%, 12.6x to 12.7x at 50%.

**How `Backoff` decides.** One account for all loops, settled every 64 turns. Per block it cost a fifth of the loop. A plain filter first looks at 64 turns without storing: unless at least one in 8 is on the rarer side, LLVM's loop runs from turn 0. Filters with several ways out, like `push`, always pay, since LLVM does not unroll them. A filter whose data changes goes back to LLVM's loop once it has lost what it had earned.

## At the merge

1. **One line in `tools/test_evis_h1_ir_parity.py`**, function `surveyed`. The stub wrote no survey, the walker writes `vec/walker`, and the helper does not know that folder:
   ```python
   return {str(f.relative_to(d)): f.read_text() for f in sorted(d.rglob("*")) if f.is_file() and f.parent.name != "walker"}
   ```
   I ran both H1 suites with this line in a copy: soundness 18 of 18, parity 7 of 8.
2. **The eighth is `Entries.test_the_walker_is_not_there_yet`**, red by design. It expects "no walker yet".
3. **H2b and this survey do not fit together yet.** H2b's note says its prover expects a function `pare_walker_done_*` for each slot and cursor phi, the state behind the fast loop. This survey has none: it writes `pare_walker_<hash>_<lanes>` and its `enter` and `page` functions. I only learned of it at the end and may not look into H2b's worktree, so I did not guess its form. The rest of the ABI was never compared either. Mine is written above `sampleBlock` in `evis_vec_lower.cpp`, H2b's in the docstring of `walker_proofs.py`. Until this is done, that state is covered by the runs in this suite and not by a proof.
4. **The planner should write `min` of at least 64** for filters with one way out, so that the trial sees 64 turns.

## Differences to the spec and the fixture

- **More than the fixture has**: a cursor that lives in memory has `"at"` and `"bytes"` in place of `"phi"`, and `"kept"` entries can have a `"cursor"`. A reader that does not know these fails, it does not misread.
- **`rewind` is `"idempotent"`** for every loop with a stop and neither sums nor cursors. For `one_of_two` and `asked_first` the fixture says `"none"`. Both are safe.
- **Loops that come back after a cold path** (`push`) begin at any turn, so their first turn is a symbol. The test maps this to the fixture's form and then finds all nine turns equal. The six refusals match word for word.
- **A filter in place** with a stop is always refused. Without one it runs if the areas are apart or the output does not begin behind the input.
- **Also refused**: more than 4 sums, filters of 8-byte elements, filters with 4 lanes, `ctpop`, and filters without a branch that store in every turn (another thread could see it).

## Checks

Release build: no warnings with `-Wall -Wextra -Werror`, exports only `llvmGetPassPluginInfo`. The ASan and UBSan build has no complaints and gives the same surveys and code.

| Your list, final pass | Tests | Result |
|---|---|---|
| `test_evis_vec_walker` (new) | 30 | green |
| `test_evis_h1_soundness` | 18 | **red as it is**, green with the line above |
| `test_evis_wg_g1_integration` | 16 | green |
| `test_imports` | 2 | green |

What the new suite covers: 37 loops with 8, 16 and 32 lanes, those without a filter also with 4 (all memory compared, with a `PROT_NONE` page behind each area), overlap at every distance, I1 to I4 in the code of every loop plus seven spoiled versions that the check must catch, sample blocks run against the text of their turn, 11 Rust functions with real panics, messages, unwinding and drops, refusals, the hook for one function, sanitizers, and times.

Neighbours, run once: `plugin`, `dynout`, `coldexit`, `reduce`, `strided`, `e2_adapters` and `summary_engine_wiring` are green. Two are red, and not from this work:
- `Arbiter.test_subset_scan` in `test_evis_vec_bitops.py` fails the same way on `b0e7b47`.
- `Endings.test_a_region_that_is_never_left` in `test_evis_wave_f_soundness.py` was already in the H1 report.

Not run: Dev-84, `test_pare_opt_x86_ext`, the suites of Engine B.

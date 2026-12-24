# Wave H1: one home for Engine A's formulas, the last seven P0s, hooks for H2

Branch `feat/wave-h1-vec-ir-and-last-7-p0s`, from `wave-g-complete` `8961251`. Three commits, nothing pushed.

| Commit | What |
|---|---|
| H1a `18905da` | `evis_vec_ir.{h,cpp}` holds what the four walkers each had a copy of. Same output to the letter |
| H1b `79e6d16` | Seven P0s and three P1s fixed. Each has a witness that shows the hole on `8961251`, except P1-2 |
| H1c `0609d0b` | Refusal reasons in the surveys, types and stubs for H2, hooks for one function, golden turns |

All seven P0s are closed. Dev-84 was not run and no run time was measured, so what the extra refusals cost on real crates is unknown.

## The fixes (H1b)

| | Before | Now |
|---|---|---|
| P0-1 | The `vmovdqu` assembly did not say that it reads memory, so a store could move over it | It touches memory and has an effect |
| P0-2 | A block read `a[i+1]` past the end when the condition for it was false in the last turn | The turn says `"lookahead"` and the last turns stay with the loop. Refused if data can end the loop |
| P0-3 | A load in front of the loop was guarded by one condition, although its bytes had several | It needs all conditions of all its bytes |
| P0-4 | The page guard only looked at the high side of a block | Both sides, or a refusal. `page_queries` has two more claims |
| P0-9 | Loads were not frozen, so one undefined byte could have two values | Every load is frozen once. A freeze of a shift that may have no value is refused in all four walkers |
| P0-10b | The copy kernels were also used for Windows, which has another calling convention | Only for ELF and the System V convention |
| P0-11 | `select c, x, false` became `and`, which lets poison in | It stays a choice |
| P1-2 | Sums of offsets in `readable()` could wrap | Checked. `coldexit` has the 48-bit check. No witness: no loop of a sane size gets that far |
| P1-4 | The upper bound of a sum of many parts could wrap | Checked |
| P1-5 | `fits()` missed FMA in stop conditions and carried values | It looks at everything the loop calculates |

**Cost of the freezes.** The plain form of P0-9 made the 2059 sample blocks 8% longer (153386 to 165559 instructions), because LLVM moved the freeze in front of each `vpinsrb`. `freezeLanes` puts a shuffle and an arithmetic fence in front of it, which are no instructions. The blocks now have 151870 instructions, 1% less than before. 26 of them are still more than a tenth longer.

## For H2 (H1c)

- **`"refused"`** in the survey files of `vec`, `vec/coldexit` and `reduce`: function, loop and reason for each loop that was dropped without a word. On the sample loops that is 98, 297 and 108. It is a separate key, `"loops"` is as it was.
- **Types** in `evis_vec_ir.h`: `TurnPlan`, `BailoutGuard`, `StreamPlan`, `ReductionPlan`, `CursorPlan`, `StorePlan`, `CalleePlan`, `LoopWalker`, `lowerTurn`. H2 should not have to edit the header.
- **Stubs** `evis_vec_walker.cpp` and `evis_vec_lower.cpp`. A plan with `"walker"` is refused with "no walker yet"; `"cold"` and `"dynout"` go where they went before.
- **Hooks** `surveyReduceFunction`, `surveyColdExitFunction`, `surveyDynOutFunction`, `surveyWalkerFunction` work, but nothing calls them until H2c. The lines to add are `WIRED` in the parity test, which builds a library with them.
- **`tools/fixtures/walker_turns.json`**: 15 turns in JSON `v = 2`, 9 allowed and 6 refused. The allowed ones are also run on numbers against a Python loop.

## Checks

One pass over 17 suites with a warm cache, 389 s: 553 tests, 3 red.

| Your list | Tests | | Also run | Tests |
|---|---|---|---|---|
| `test_evis_h1_ir_parity` | 8 | | `test_evis_vec_strided` | 39 |
| `test_evis_h1_soundness` | 18 | | `test_evis_seq_plugin` | 44 |
| `test_evis_wg_g1_integration` | 16 | | `test_evis_subset_scan` | 41 |
| `test_evis_vec_plugin` | 29 | | `test_pare_opt_x86_ext` | 16, 2 red |
| `test_evis_vec_reduce` | 23 | | `test_pare_opt_x86_ext_ifconv` | 16 |
| `test_evis_vec_coldexit` | 76 | | `test_pare_opt_x86_ext_isa` | 45 |
| `test_evis_vec_dynout` | 67 | | | |
| `test_evis_vec_bitops` | 45 | | | |
| `test_evis_summary_engine_wiring` | 28 | | | |
| `test_evis_wave_f_soundness` | 40, 1 red | | | |
| `test_imports` | 2 | | | |

`libevis.so` builds without warnings and exports only `llvmGetPassPluginInfo`.

The parity test builds the library of `8961251` beside this one and compares surveys, sample blocks and whole lowered modules. All that differs is explained by ten `DELTAS`, and each of them occurs.

**The three red tests are not from H1:**
- `Endings.test_a_region_that_is_never_left` in `test_evis_wave_f_soundness.py` fails on `8961251` too.
- `Proofs.test_every_loop_is_planned_with_all_its_proofs` and `Exact.test_the_proved_library` in `test_pare_opt_x86_ext.py` fail because of one loop, `reversed8`. Z3 proves its entrance query, Bitwuzla does not finish, not in 200 s either. The `proofs.py` of `8961251` asks the very same query. It was hidden by the proof cache, and editing `proofs.py` empties that. **Expect both to turn red when this is merged.**

## Please look at

1. **One loop is lost**: `fp_bits` in `test_evis_summary_engine_wiring.py`. With frozen loads LLVM adds `y + x` instead of `x + y`, the bits of a NaN can differ, and the prover refuses. The test now expects the refusal.
2. **H1b is one commit**, as your message asks. The spec wants one per fix.
3. **P1-4 and P1-5 also refuse some loops** that were lowered before. The spec only allows that for P0-2, P0-4, P0-10b and the shifts, but both are loops that were wrong to accept.
4. **Two differences from the spec's header**: `ScalarEmitter` has no option to switch the freezes off, and `turnsUntil` is a function, not a template.
5. **One formal gap is left**: a value that the program freezes, that is carried to the next turn and also loaded again there gets two freezes. It only matters for memory that was never written.

# Wave H2.1: the walker is surveyed, proved and lowered from end to end

Branch `feat/wave-h2-glue`, one commit on top of `71b3f42`. Only the eight owned files and this report changed. Nothing is pushed.

A real survey of `libevis.so` now goes through `walker_planner`, Bitwuzla and Z3 into a plan, and `libevis.so` lowers that plan. All six combinations of the brief work that way, in IR and in Rust, with the same results, panics and drops as before. No obligation was dropped or relaxed. Every suite on the list passes.

**Three things you should know first**

1. **The shipped planner takes fewer loops than the prover can prove.** Rust: 12 proved, 11 accepted by the arbiter. IR: 29 proved, 14 accepted. The rest fail its rules about cost, mostly the one about short runs. One of your six is among them in Rust: `sum_kept`, the filter with a sum.
2. **`test_the_walker_is_not_there_yet` has a new name**, `test_the_walker_has_entries_of_its_own`, since the walker is there now.
3. **Dev-84 and real crates were not run.** All numbers here are from test loops and one Rust test program.

## The six combinations

Each one is surveyed by the real library, proved with empty caches, lowered, and run. No plan is written by hand.

| Combination | Loops in IR | Functions in Rust |
|---|---|---|
| `Vec::push` filter (`coldexit x dynout`) | `push`, `push16`, `push32`, `grown` | `push_new`, `push_cap`, `push_mut`, `push_checked` |
| `coldexit x reduce` | `checked_sum`, `sum_of_some`, `four_folds` | `sum_checked` |
| `dynout x reduce` | `kept_sum` | `sum_kept` |
| `bitops x coldexit`, `callee_inline x reduce` | `swapped`, `called_sum` | `swap_checked`, `sum_fits` |
| Stack slot with `lifetime.start/end` and a cold exit | `slot_ask`, `all_of_it` | `sum_checked` |
| A call only on the cold path | `told`, `grown` | `push_new`, `push_mut` |

| Class `Proved` in `test_evis_vec_walker.py` | Proved | Questions to both solvers | Time |
|---|---|---|---|
| `test_loops` (IR) | 29 of 37 loops | 4750, all `unsat` in both | 85 s |
| `test_rust` (rustc) | 12 of 18 loops | 2475, all `unsat` in both | 43 s |

- Both runs also ask 113 and 63 questions about turns. There `sat` in both solvers can mean "the data decides", which picks a case and claims nothing. Whatever a turn claims has to be `unsat`.
- `undefined` and `frozen` are static checks, as in H2b. `fold`, `compact`, `page` and `order` run where a loop has a sum, a filter, a data exit or a plain store.
- Memory ends at a `PROT_NONE` page. The Rust program prints 1546 lines with 72 panics, and they are the same with and without the walker.

**Not taken, 8 of the 37 loops in IR**

| Loops | Why |
|---|---|
| `retain8`, `retain32` | a filter in place |
| `one_of_two` | what the turn writes does not match the contract, because of a `freeze` |
| `looked_up` | not cheaper |
| `zeros`, `chosen_sum`, `more_folds`, `every_other` | LLVM vectorizes them itself |

## What was aligned

**C++ side**

- `sampleDone` writes `pare_walker_done_<x>_<W>_<phi>` for every slot and cursor phi, and `.._cell<i>` for every number that goes back into memory. Obligation 6 proves each one.
- Blocks now have `args`, `fold`, `units` and `done`, and leave out pointers that nothing uses. The comment above `sampleBlock` and the docstring of `walker_proofs.py` say the same.
- The survey also has `live`, the values from outside. The prover needs it, and only the fixture had it.
- Two changes in the code that is lowered: a load through assembly is frozen, and the number of turns uses `usub.sat`.

**Python side**

- **State in memory** (`at` and `bytes`, `cursor` in `kept`) is proved: what a turn leaves, what goes back, and that nothing else changes.
- **Loops that come back after a cold path** (`push`) are proved for any first turn. Both kinds of `rewind` are read.
- **`min` is at least 64** for filters with one way out. A test compares this number with the constant in C++.
- **New refusals**: a loop that goes on with something its last turn has loaded, and a table that may lie in a stack slot.

**Four problems that only real surveys showed**

| Problem | Fix |
|---|---|
| The entrance timed out for elements of 2 and 4 bytes: `shl` on one side, `* 2` on the other | `shl x, c` is read as `x * 2^c` |
| Bitwuzla timed out with three areas | conditions about other areas are left out, which can only make a proof harder |
| `beside` found a false counterexample, because it ignored the turns that are left to the loop | the walker has its own `beside_queries` that counts them |
| `order` did not know tables | it gets the whole turn |

## Checks

| Suite | Result |
|---|---|
| Release build, `-Wall -Wextra -Werror` | no warnings, exports only `llvmGetPassPluginInfo` |
| `test_evis_vec_walker.py`, with ASan/UBSan, `Proved` and timing | 35 of 35, run in three parts |
| `test_evis_walker_proofs.py`, with all mutants | 60 of 60 (52 old, 8 new) |
| `test_evis_h1_soundness.py` | 18 of 18 |
| `test_evis_h1_ir_parity.py` | 8 of 8 |
| `test_evis_wg_g1_integration.py` | 16 of 16 |
| `test_imports.py` | 2 of 2 |

- The new prover tests (class `Real`) take real surveys, check that they pass as they are, and then change one thing at a time. Every wrong one is refused.
- With the plan of the shipped `tools/evis_opt/plan.py`, the Rust program has all 11 entries lowered and prints the same.
- Speed did not change noticeably: filters at 5% kept are at 0.98x to 1.00x over 24 code layouts, and `push` at 50% kept is 12x to 16x.

## Open points in files that I may not edit

1. **`planner.Check.run` trusts `kept`.** I took a real survey of a loop that counts up a length in memory and emptied `kept`. The prover for plain blocks still accepts that turn, though nobody would put the length back. The plugin does write `kept`, so this matters only if the plugin is wrong. The walker refuses such a turn.
2. **`Count.pieces` in `proofs.py` never splits a condition.** It looks for the 1 of `x == 1` on the right, and z3 writes `1 == x`. This is not a hole, it only costs time. The walker has its own version, `conditions`.
3. **The arbiter and short runs.** 14 of the 15 loops in IR that it rejects fail the rule that data may end the loop at once and no turns are peeled. Whether that rule should be softer for the walker is for the owner of the arbiter to decide.

Two limits are unchanged: filters of 2- and 4-byte elements get 8 lanes, those of 1-byte elements 8 or 16.

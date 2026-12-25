# Prover hardening: coldexit, dynout, reduce, walker and the parsers

Branch `feat/fix-prover-hardening`, from `6483c9c`. Only the seven owned files, the new suite and this report changed. Nothing pushed.

## Result

Twelve bugs were found and fixed. One was a soundness hole, eight could stop the planning of a whole module, one made proofs on 3-byte strides slow, and two were about cache keys. The new suite `tools/test_evis_prover_hardening.py` has 35 tests. All pass now, and 21 of them fail on the code from before.

Line numbers are those after the fix. "Reproduced" means that I saw it happen on the old code.

## Bugs fixed

### Soundness

| # | Where | What was wrong | Now |
|---|---|---|---|
| 1 | `reduce_proofs.py:257` | `check` never called `planner.defined`. A live-in with a range but without `noundef` is poison outside the range, and the reduction was still called proved. Reproduced: 12 goals, "proved". | Refused: "a promise about a value that may be undefined" |

I did not see the plugin write such a contract. The witness is a real contract with one field changed.

### Crashes that end the plan for all loops of a module

A worker that dies of an exception is tried again, and then the run stops. So a loop that cannot be handled has to be refused, not raise.

| # | Where | What was wrong | Now |
|---|---|---|---|
| 2 | `coldexit_proofs.py:411` | `ld` had no `--unresolved-symbols=ignore-all`. Reproduced with the real plugin: a bounds-checked loop that stores 32 or 64 zero bytes per turn becomes a call of `memset`, and `ld` ended the whole coldexit planning. The other three provers had the flag. | Linked, then refused at the `CALL` |
| 3 | `coldexit_proofs.py:417`, `:420`, `:436` | Behind bug 2: `paths()` raised on a call, and `coldexit_planner.make` has no handler around the price. | A path ends at its first call and counts as 1000 instructions, so such a block is never the cheap one |
| 4 | `coldexit_proofs.py:368`, `dynout_proofs.py:352`, `reduce_proofs.py:269`, `walker_proofs.py:516` | `check` let `RecursionError` through. Reproduced for coldexit and dynout with a formula 1500 nodes deep. | Refused with a reason |
| 5 | `state_skip.py:340` | `plan_loop` built the entry outside its `try`, and did not catch `TypeError`, `AttributeError` or `RecursionError`. Reproduced with missing and wrong fields. | Every such loop is refused by itself |
| 6 | `subset_scan.py:96` | The same three exceptions in `one_turn`. | The same |
| 7 | `state_skip.py:374` | `cost()` raised `ValueError` for an empty or full set whose `bytes` field said otherwise. It runs before any loop is looked at, so one bad line ended the plan. | Such a set comes last and is refused |
| 8 | `state_skip.py:75`, `:99` | `members()` accepted sets that are not 32 bytes long. An empty set reached `min()` in `Run`. | `ValueError`, and "there is nothing to look for" |
| 9 | `subset_scan.py:136` | `price()` with no counter gave a negative cost (-1), which `CostVector` refuses with an exception. | Counted as one counter |

### Keys and time

| # | Where | What was wrong | Now |
|---|---|---|---|
| 10 | `coldexit_proofs.py:400`, `reduce_proofs.py:294` | The store of compiled blocks did not name the file that says how blocks are linked. A change like bug 2 would have kept using old machine code. | The file is part of the key |
| 11 | `dynout_proofs.py:659`, `:742`, `walker_proofs.py:766` | `range(...)` as a default. `machine.functions_of` cannot describe it and takes a new random text each time, the P13b fault. No key hashes these two modules today, so nothing was missed so far. | Tuples. Digests are equal within and across processes |
| 12 | `dynout_proofs.py:471`, `:497`, `:499`, `coldexit_proofs.py:635`, `walker_proofs.py:824` | `apart` in dynout and `beside` (a table next to what is written) in coldexit and walker still asked byte by byte. | Distances, as in `proofs.py`. The step from bytes to distances is proved each time |

Time for both solvers together:

| Question | before | now |
|---|---:|---:|
| dynout `apart`, 3-byte stride | 1.3 s | 0.05 to 0.12 s |
| `beside`, 3 bytes written per turn | 2.0 s | about 0.04 s |
| `beside`, 4-byte table entries | 6.2 s | about 0.04 s |

I found no 38 s query left in these files. The slowest one that remains is dynout `behind` at about 2 s for stride 3. It asks about numbers of turns, not addresses, so I left it.

## Checked and found in order

- **Calls between modules:** over 1,700 calls in the seven files were compared with the signatures as they are now. None is wrong, and no default is a dict or a list.
- **Proof keys:** every proof, refusal and turn of the four provers changes its key when a rule changes (`machine.rules_digest()`). Every file they load is in the key, or stands in the new suite with the reason why not.
- **Sets of bytes:** sizes 0, 1, 2, 31 to 33, 128, 252 to 256 and 4,000 states at once. `kernels.py` needed no change: it raises `ValueError` for no byte and for every byte, and its callers handle that.

## `again = 1` and states without a kernel

**The problem is real, and its cause is in C++.** `emitGatedRuns` in `evis_seq_byterun.cpp:676` (`Leave(Miss, B.getInt64(0), 0)`) charges a visit in a state without a kernel like a run that was too short. With `again = 1`, eight bytes in such a state use up a full credit, and the loop never comes back to its kernel.

**What I did in Python:** loops with a run that asks for a state now get `again = 4, ask = 4` (`state_skip.py:55`, `:63`, `:462`). All other loops keep `again = 1`, and `tuning()` is unchanged. Instructions for ten texts on three test loops:

| Text | rustc | 1 / 8 (before) | 4 / 4 (now) |
|---|---:|---:|---:|
| tags with long `href` | 44,966 | 40,730 | 7,958 |
| JSON, long strings | 36,604 | 38,238 | 10,499 |
| short tags | 27,494 | 27,534 | 14,337 |
| class and text | 24,864 | 24,951 | 15,772 |
| paragraphs | 39,170 | 5,564 | 3,815 |
| strings with escapes | 30,328 | 9,360 | 8,007 |
| long tags | 30,662 | 30,749 | 30,791 |
| JSON, short strings | 40,908 | 45,069 | 45,167 |
| plain text | 49,034 | 886 | 889 |
| **`key = value` with comments** | 59,534 | 6,983 | **11,814** |

**This is a trade-off, and real programs do not settle it.** The last line is 69% worse than before. JSON with short strings is 10% slower than rustc with either setting. On `csv_core`, `pulldown_cmark`, `roxmltree`, `semver` and `toml` the rule changes nothing: only `toml` gets other plan entries, and it counts 21,103,020 instructions with and without them. I did not count any other program.

To undo it, set `STATES = {}`.

## For the owners of other files

1. **`evis_seq_byterun.cpp:676`:** a miss should cost less than a failed run, or nothing. Then `STATES` can go.
2. **`evis_seq_byterun.cpp:634`:** a search peels `Peel + AgainTurns` turns, so `again = 1` cut searches of `state_skip` from 16 copies to 9. `subset_scan` still has 16. Not changed.
3. **`dynout_planner.py:83`, `:108`:** `price` and `width` go through `dynout_isa.reached`, which raises `Reject` on a call, and `make` has no handler. I found no real loop that gets there.
4. **`coldexit_planner.make`** has the same missing handler. Bug 3 avoids it from the outside.
5. **`ld` without the flag:** `bitops_proofs.py:307`, `pare_opt_parsers/proofs.py:208`, `pare_opt_x86/proofs.py:314`.
6. **External data symbols:** a block that names one still stops `ld`, in all four provers and with the flag. The plugin does not write such blocks: the address of an external table arrives as a number.

## Tests

All through `evis_slot.py --slots 2`, with the final code.

| Suite | Tests | |
|---|---:|---|
| `test_evis_prover_hardening.py` (new) | 35 | pass |
| `test_evis_walker_proofs.py` (all of it) | 70 | pass |
| `test_evis_subset_scan.py` (all of it) | 43 | pass |

These use the changed files too. They ran on the same code, but for some of them a comment in `state_skip.py` was reworded afterwards.

| Suite | Tests | |
|---|---:|---|
| `test_evis_vec_coldexit.py` | 76 | pass |
| `test_evis_vec_dynout.py` | 67 | pass |
| `test_evis_vec_reduce.py` | 23 | pass |
| `test_pare_opt_parsers.py`, `test_pare_opt_parsers_gate.py` | 42 | pass |
| `test_evis_wg_g1_integration.py`, `test_evis_wg_g2_regressions.py` | 35 | pass |
| `test_evis_vec_walker.py`, `test_evis_vec_bitops.py` | 80 | pass |
| `test_evis_lto_survey.py`, `test_evis_byterun.py` | 40 | pass |
| `test_evis_p11a_planner.py`, `test_evis_infra5.py` | 62 | pass |
| `test_evis_summary_engine_wiring.py` | 31 | **2 fail, as before** |

The two are `Callees.test_matrices` and `Callees.test_from_the_survey_to_the_plan`. Both say that `mat_inv2` is planned although it does not pay. They fail in the same way with the files of `6483c9c`, and the Wave H polish report lists this as open.

Not run: a full Dev-84 comparison, and wall-clock times.

# P12: hints planner, loop-free functions and worker recycling

Branch `feat/p12-hints-speed`, from `71b3f42`. Changed: `tools/pare_opt_hints/planner.py`, `tools/pare_contract/census.py`. New: `tools/test_evis_p12_hints_speed.py`, this report.

## Result

Both fixes are in, and all functions with a loop are asked about exactly as before. **The time goal (469 s to 180-220 s) is not reached, and these two fixes cannot reach it.** Loop-free functions take 4.5% of the planner's CPU time, not half of it, and fewer worker restarts gave no gain that could be measured.

| Split (newest survey, cold, 4 workers) | Regions asked | Wall | CPU | Hints / functions | Same bytes |
|---|---|---|---|---|---|
| Val, parent with 1.7 GB extra | 5313 -> 4961 | 92.1 -> 93.0 s | 340 -> 342 s | 129 / 38 | yes |
| Val-2 | 2957 -> 2832 | 72.2 -> 62.4 s | 255 -> 221 s | 62 / 26 | yes |
| Train | 4065 -> 3927 | 214.9 -> 238.3 s | 839 -> 934 s | 169 -> 167 / 46 | no, 2 functions ran out of time |

One run each on a machine that other tracks were using. Most of the difference on Val-2 is luck and no gain: the skipped regions take 2 s there, and 4 functions ran out of time in the old run but only 1 in the new one. On Train the new run had more company on the machine than the old one.

### Is the output the same?

- **What the workers are given: yes, on all three splits.** Contract, contracts below it, record, budget, scan result and switches of every job were compared. The new list is the old one without the loop-free functions, in the same order.
- **What comes back: yes, unless a proof runs into the 12 s limit, which is on the clock.** That was so before. On Train two loops of `ntt_dif_dit` (num_bigint) gave 9 hints in the old run and 8 in the new one. Both hit the limit in the new run, and one of them in the old run as well. With 100 s for each, old and new give the same 9, byte for byte.

## Where the time goes

Old code, cold, 4 workers, CPU seconds of each region:

| | Train | Val | Val-2 |
|---|---|---|---|
| All regions | 839.6 | 388.7 | 260.5 |
| Loops | 670.0 (79.8%) | 241.9 (62.2%) | 186.6 (71.6%) |
| Pieces between loops (`straight_block`) | 66.0 (7.9%) | 62.9 (16.2%) | 30.3 (11.6%) |
| Whole functions with loops | 55.7 (6.6%) | 66.6 (17.1%) | 41.6 (16.0%) |
| **Loop-free functions (Fix 1)** | **47.8 (5.7%)** | **17.3 (4.4%)** | **2.0 (0.8%)** |

The brief has 2,014 loop-free regions, 38 to 54% of all. In the newest surveys there are 138 of 4065 (Train), 352 of 5313 (Val) and 125 of 2957 (Val-2). I do not know how the number in the brief was counted.

## Fix 1: functions without a loop are skipped

`plan()` leaves a function out before the scan and before any solver if `everywhere` is off, no block of it is in a loop, and its record has no loop. The second condition matters because `looped` keeps every `version` hint wherever it is, and such a hint needs a loop in the record. `everywhere=True` asks about all functions as before.

- **Scan threshold.** The scan runs with more than 100 regions, and guesses made with it are other ones than without. So skipped regions still count for the threshold. Otherwise the hints of functions with loops could have changed.
- **Scan input.** The scanner now gets only the regions that are asked about, not the whole folder. It says the same about each.
- **Late functions.** A loop-free function can no longer run out of time, so `evis_opt/hints.py` keeps "no hints" for it for good. Before, 3 such regions on Train were late and were asked again in every run.
- **Summary.** `asked` is smaller, and `not_used` has a new line `region skipped: no loop in the function`. `functions` is what is identical, not the summary.

## Fix 2: workers of a large parent keep their solvers

A worker is replaced if it is beyond `most` and has grown by more than `most / 2` (was `most / 8`). That is the soft limit of the brief, `max(most, born + most / 2)`. `EVIS_WORKER_MAX_RSS_MB` works as before.

The hard limit of the brief, `max(2 * most, born + most)`, is never below the soft one, so a check for it could never decide anything. I left it out, and a test shows that a worker above it is always replaced. As before, nobody looks at the memory while a job is running.

On Val with a parent of 3.7 GB, 17 of 27 workers would have stopped for memory under the old rule, and 2 under the new one. In the comparison above that made 45 workers into 28. The price is up to 1 GB of its own for each worker instead of 256 MB.

## Tests

| Suite | Result |
|---|---|
| `test_evis_p12_hints_speed.py` (new) | 13 of 13. On the old code 10 of them fail |
| `test_evis_p10a_hints_cache.py` | 17 of 17 |
| `test_evis_infra6.py`, in four parts | 49 of 49 |
| `test_imports.py` | 2 of 2 |
| `test_evis_hints_plugin.py` | 55 of 55 |
| `test_evis_e2_adapters.py` | 51 of 51 |
| `test_evis_infra5.py` | 34, 2 of them skipped |
| `test_pare_opt_hints.py Planner` | 9 of 9 |
| `test_pare_opt_hints.py Hints NothingAsked Pass BothLayers Layouts` | 13 of 14. `Hints.test_nothing_without_a_loop` is **red, by design** |

The red test counts the hints that were proved for the loop-free function `straight` and then thrown away. They are no longer proved, so it is 0 and not 1. Its other check, which functions get hints, passes, and with the skip switched off the whole test passes. The file was off limits. At the merge, line 268 should become the following, with which it passes:

```python
self.assertEqual(plain["summary"]["not_used"][planner.NO_LOOP], 1)
```

Not run: a real Dev-84, and the class `RealCode` of `test_pare_opt_hints.py`, which builds a crate from outside the worktree.

## At the merge

- Both files are in the key of every plan, so all plans are made once more.
- Next lever, measured and not built: pieces between loops are proved even if no loop of the function gets a hint, and then all of it is dropped. Asking about them last would save at most 48.9 s on Train, 58.1 s on Val and 13.7 s on Val-2 (CPU). That is 8% of the total and nearly twice as much as Fix 1. Pieces that lie in an outer loop have hints of their own that count, so those must still be asked.
- To come near the goal, the loops themselves have to get cheaper. They are 62 to 80% of the time.

# Bugfix Track 6: benchmark harness and hints planner

Branch `feat/fix-bench-and-hints-infra`, base `6483c9c`, 25 December 2026. Local commit, not pushed.

| Fix | Result |
|---|---|
| 1. malloc stubs in `val_fresh.py` | The accounting of `train_cc.py` is now in `val_fresh.py`, once for both. One allocation of a C++ program counts once |
| 2. limit for large regions in the hints planner | 200 blocks, 4000 nodes, 384 KB. 0 hints lost in Dev-84 and `train_cc`, the `wall64` manifests of all three splits byte for byte the same, 9% of the planner's time gone |
| 3A. `dev84.shares()` | `[3, 2, 1]` for three splits and six workers, `[4, 2]` for two. Speed is modelled only, see below |
| 3B. `dev84.py --wall-only` | Skips everything for Callgrind. Without the flag nothing changes |
| 4. workers in `val_fresh.py` | 2 crates x 3 provers of six (was 3 x 2), and the last crate gets all six. C and C++ files share the same way. The clock stays alone |
| Extra: a race in `val_fresh.counted()` | Found by a new test, fixed |

**Before the merge:** Fix 3A turns two tests red in files that I may not edit. The two one-line edits are under Tests.

**Two things differ from the brief.** `128 KB` as a limit would have lost 58 hints, so the default is 384 KB and there is a third limit, on nodes. And `aho_corasick`, the reason for Fix 2,
is in no open split, so its speed-up is **not measured**.

## Fix 1: jumps to malloc

`operator new` in libstdc++ reaches `malloc` through a jump without a name. `shares` took that for two calls of the allocator from outside, and `operator delete` for three.
`stubs_named(text)` gives those jumps the name of `malloc` if all they call is the allocator. It moved word for word from `train_cc.py` to `val_fresh.py`, where `plain()` uses it;
`train_cc.py` now says `stubs_named = vf.stubs_named`. The tests have a C++ profile with a known answer, and one that goes through `plain()`.

The manifest, its hashes and the split were not touched: no `--freeze`, no `--run-evis`. So `alloc_ir_pct` of the C++ rows in the frozen manifest still has the old, too large
numbers until somebody freezes a new roster. Scores do not depend on it.

## Fix 2: regions that are too large

| Variable | Default | Largest region that gave a hint |
|---|---:|---:|
| `EVIS_HINTS_MAX_REGION_BLOCKS` | 200 | 104 (Val) |
| `EVIS_HINTS_MAX_REGION_NODES` | 4000 | 2,615 (Train) |
| `EVIS_HINTS_MAX_REGION_BYTES` | 393216 (384 KB) | 261,894 (Train) |

`0` is no limit, and anything that is not a number ends the run. Skipped regions are counted in the summary as `region skipped: too large`, and their function does not count as late.
The variables are part of the cache keys, like every `EVIS_*` variable, so a plan made with other limits is never taken for this one.

**How the limits were chosen.** Every region of the open splits was given to the planner once without limits: 16,272 of Dev-84 and 2,945 of the twelve `train_cc` libraries.

| Limits | Regions skipped | Time saved, of 1529 s | Hints lost |
|---|---:|---:|---:|
| 200 blocks, 128 KB (the brief's example) | 125 | 274 s | **58** |
| 200 blocks, 2000 nodes, 256 KB | 64 | 162 s | **3** |
| 200 blocks, 384 KB | 20 | 76 s | 0 |
| **200 blocks, 4000 nodes, 384 KB** | **29** | **134 s** | **0** |

Bytes alone say little. The loops of `num_bigint` have up to 222 KB and give 9 hints each, but have only about 320 nodes. Vector code written by hand is the opposite: thousands of nodes
in a few blocks. That is why there is a limit on nodes.

**Checks**

- The planner of `6483c9c` and the new one on the same contracts, `wall64`:

  | Split | Regions asked | Hints | Manifest | Time saved | Late functions |
  |---|---:|---:|---|---:|---:|
  | Train | 5345 -> 5340 | 169 | same bytes | 22 s of 817 s | 7 -> 6 |
  | Val | 6767 -> 6755 | 134 | same bytes | 64 s of 403 s | 5 -> 3 |
  | Val-2 | 4160 -> 4149 | 67 | same bytes | 46 s of 250 s | 5 -> 4 |

- 87 plans in the Dev-84 cache, both flavours, 2,062 hint entries: the largest region behind one has 222 KB and 104 blocks.
- `train_cc`: 21 hints, the largest region behind one has 51 KB, 40 blocks and 948 nodes.

**What is not shown.** `aho_corasick` occurs in no contract of Dev-84 and in none of the open lists. It is a dependency of the Val-Fresh package, so the 13 minutes most likely come from
the blind split, and I did not look there. Its regions of up to 328 KB are below the limit in bytes; only the limit on nodes can catch them. The open vector code (`simdutf8`) has about 40 bytes per
node, which would put the limit near 160 KB for such code, but that is an inference. If those regions still take long, `EVIS_HINTS_MAX_REGION_NODES=3000` also lost nothing here.

## Fix 3: `dev84.py`

**A. Shares.** With 630 : 465 : 465 and six workers everybody got two and the weights had no say. Now, if all shares come out equal although the weights differ, the longest job gets one worker
of the shortest: `[3, 2, 1]`, and `[4, 2]` for two splits. Four workers stay `[2, 2]`, and so does the case with more jobs than places.

A model with the seconds of the run of 24 December (which really took 1071 s) says what to expect. It depends on how much of the work can be shared:

| Shareable work | 3 splits, `[2,2,2]` | 3 splits, `[3,2,1]` | 2 splits, `[3,3]` | 2 splits, `[4,2]` |
|---|---:|---:|---:|---:|
| 100% | 879 s | 983 s | 637 s | 648 s |
| 90% | 934 s | 965 s | 736 s | 698 s |
| 70% | 1019 s | 970 s | 888 s | 864 s |

So `[3, 2, 1]` is somewhere between 12% slower and 5% faster, no clear gain. I built what was asked for. A full run with nothing in the cache would settle it; I made none.

**B. `--wall-only`.** The Callgrind build is not surveyed, planned, compiled or counted, and the report says so. That should be about half of the work with an empty cache (not timed).
Plans of such a run are good for later runs without the flag. `ahash` gets its expected result from the count step, so with this flag the plain program is asked
once instead, and both arms are still compared. `--wall-only` with only `--steps count` is refused.

## Fix 4: workers in `val_fresh.py`

`split(workers, jobs)` says how many compilers run at once and how many provers each may start. The product is never more than `--workers`.

| | Before, of six | Now, of six |
|---|---|---|
| Rust crates | 3 x 2 | 2 x 3 |
| The last crate, `workloads_fresh`, compiled alone | 2 | 6 |
| Two C or C++ files | 2 x 1 | 2 x 3 |

The last crate gets its workers from a small script, `evis.sh`, that cargo calls instead of `evis`. Workers are not in any key and change no result.
With `--mode final` the clock starts when all other threads are gone, on processor 0, one workload after the other; a test checks that.
A single heavy crate in the middle of the build still has three of six workers: cargo cannot give a compiler more later. The effect on a blind run is not measured.

**The race.** Both arms are counted at the same time. If evis changed nothing, both ask about the same program, wrote the same temporary file, and the second one ended with
`FileNotFoundError`. Now there is a lock, and the program is counted once.

## Tests

| Suite | Result |
|---|---|
| `test_evis_val_fresh.py` (mine) | 27 of 27 |
| `test_evis_p12_hints_speed.py` (mine) | 20 of 20 |
| `test_evis_p11b_pool.py` (mine) | 34 of 34 |
| `test_evis_dev84`, `train_cc`, `e2_adapters`, `p10a_hints_cache`, `tcb_h2b`, `antislp_outline`, `lto_survey`, `test_pare_opt_hints`, `test_pare_opt_hints_antislp`, `test_imports`, `infra6` (Parts only) | all pass |
| `test_evis_infra5` | 33 of 34, **red because of Fix 3A** |
| `test_evis_seq_fixes_and_cc` | 26 of 27, **red because of Fix 3A** |
| `test_evis_wg0b_dev84_speed` | 51 of 52, red on the base commit too |

The first two red tests say that three planners get two workers each out of six, which Fix 3A changes on purpose. They were green on `6483c9c`. The files are not in my list, so I did
not edit them. These edits make them green (tried on a copy in memory, several times):

```python
# tools/test_evis_infra5.py:546
self.assertEqual(sorted(at[s, "wall64"][2] for s in dc.SPLITS), [1, 2, 3], "three splits side by side")
# tools/test_evis_seq_fixes_and_cc.py:402
self.assertEqual((len(asked), overlap(asked), {x[1] for x in asked}), (3, 3, {1, 2, 3}), "six workers are three planners, and the longest has the most")
```

The real `evis` and `libevis.so` were also run through the new `evis.sh`, on a package of three toy crates: one change in each library, and the same program with one worker and with two.

Run as in the brief: through `evis_slot.py --slots 2`, one job at a time, two lanes with one worker each.

## Open

- Whoever merges this has to make the two edits above, or two suites are red.
- `test_evis_wg0b_dev84_speed`, `Planning.test_the_longest_first`: it expects Train first, but `PLANNING` says that Val-2 takes longest (630 s). Not my file either.
- One full Dev-84 run with nothing in the cache would show whether `[3, 2, 1]` pays.
- The next freeze of Val-Fresh will change `alloc_ir_pct` of the C++ rows.

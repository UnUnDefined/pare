# Wave G, Track 0b: only measure what changed

Branch `feat/wg-0b-dev84-speed`, on top of `WF-T0` (`1a4d304`). Seven files, nothing pushed.

## Result

All 84 workloads in `--mode dev`, 2 workers (`pare_slot.py --slots 2`), on a machine that other tracks were using. Seconds on the clock:

| What was run | Old harness | New harness | |
|---|---:|---:|---:|
| Small edit of the plan (one crate per split) | 239.0 | **19.2** | 12.4x |
| Another small edit, later, on a busier machine | not run | **38.0** | |
| The same again, nothing changed | 90.9 | **1.4** | 65x |
| Only the ids in the plan are new | not run | **2.7** | |
| A tenth of all plan entries is gone, 40 of 84 workloads recompiled | not run | **113.7** | about 2x |
| New C++ plugin, so everything is rebuilt | not run | **199.4** | about 1.2x |
| Nothing known, all 84 | 256.0 | **214.2** | 1.20x |
| `--force-all` | not there | **250.3** | |

"About" is against the 239 s that the old harness needs for any change: it always built and timed everything.

**What this means:** small plan edits now take 20 to 40 s instead of four minutes, so the 25 s goal is met only on a good day. After an edit of the C++ plugin you still wait more than three minutes. The reasons are under "Goals that were missed".

**Is the quick answer the right one?** Yes, in every comparison I made:

* 18 of 18 programs that were built selectively and then built again in full are bit-identical: 6 after the small edit, 6 after the random removal of a tenth of the entries, 6 from two later edits.
* Quick run against `--force-all`, small edit: 84 of 84 results, instruction counts and counts per function are equal. The same holds against the old harness.
* Times are never bit-exact. The mean over all 84 is 1.2039 (quick), 1.2047 (`--force-all`) and 1.2042 (old harness). Quick and full give the same verdict (faster, slower, no difference) for 72 of 84. Two runs of the old harness on the same programs agree on 71 of 84, so that is the noise of the machine.

## Where the time goes

| Phase | Old, small edit | New, small edit | Old, nothing known | New, nothing known |
|---|---:|---:|---:|---:|
| Build | 141.5 | 16.1 | 141.6 | 132.2 |
| Callgrind | 12.7 | 0.7 | 25.4 | 24.0 |
| Clock | 84.7 | 2.3 | 88.8 | 57.9 |

Every run now ends with three lines like these:

```
rebuilt: 3 of 84 workloads use a package that was compiled in this run
count: 3 measured, 13 unchanged_by_sha, 68 cached_by_sha
time: 3 measured, 13 unchanged_by_sha, 68 cached_by_sha
```

## How it works

**Build.** An arm starts from the earlier arm that leaves the least to do, with the same plugin, rustc, flags and environment. Every plan entry is assigned to the packages it is about, and only packages whose entries changed are compiled, plus the program itself. If anything is unclear (an unknown function, a damaged seed, a section that became empty, another plugin), everything is compiled. All Cargos share one pool of compilers through the jobserver of GNU make. In 294 looks at the running processes there were never more than 2 compilers with `--workers 2`. The pool is capped at 6 whatever `--workers` says.

**Digest.** For each workload, `dev84_select.py` follows the relocations from `work_<name>` through the program's object file and hashes all code, constants, unwinding data and relocations it reaches, plus every object file of the libraries it can use. As an independent check I asked `lld --gc-sections` which sections it keeps for each workload: 168 of 168 lists (84 workloads, two build types) are identical to mine.

**Clock.** Three rounds per link order, two more if the runs differ by over 4%. It stops from the third order on, by the rules of the brief. That took 2,655 processes for 71 workloads instead of 4,462 for 84. In a simulation (3,000 workloads per case) it is about as reliable as the old rule:

| Noise between orders | Says "different" though equal, old -> new | Finds a 2% gain, old -> new | Processes, old -> new |
|---|---:|---:|---:|
| 0.2% | 4.8% -> 5.0% | 100% -> 99.9% | 40.0 -> 20.2 |
| 0.6% | 5.0% -> 4.3% | 97.2% -> 95.7% | 44.1 -> 25.3 |
| 1.5% | 6.2% -> 6.9% | 49.6% -> 48.0% | 57.4 -> 36.9 |
| 3.0% | 6.3% -> 6.4% | 17.4% -> 17.8% | 59.5 -> 39.2 |

**`--mode final` and `--force-all`** never look anything up, never stop early, rebuild from the plain program, count both sides again and wait for a quiet machine. `--force-all` also reports an error if an earlier quick run made another program from the same plugin and plan. The plain program itself still comes from the cache.

## `evis_test.py`

| Fast tier, 2 workers | Seconds |
|---|---:|
| Before: `--jobs 2`, suites by name | 1,584 |
| Now: `--jobs auto`, slowest first | 1,116 |
| `--changed`, with the files of this track: 5 of 61 suites | **34** |

**Only part of 1,584 -> 1,116 is the new order.** In the second run the suites themselves were faster (2,232 s of work instead of 2,899 s), because caches were warm and I had shortened my own suite. With the times of the second run, the old order would have taken 1,283 s, so the order alone gives 1.15x. With 4 workers I calculate 724 -> 558 s, not measured. It cannot get below 435 s, since `test_pare_opt_x86_ext_isa` alone takes that long.

`--changed` helps for files at the edge. Of 61 suites it selects 5 for most files in `evis_bench`, about 9 to 28 for a typical planner file (`evis_opt` 12, `pare_opt_vec` 9, `pare_opt_x86` 27), and 57 for the core (`pare_contract`, `llvm-plugin`, `evis_cache`), where it saves next to nothing. If no suite uses a changed file, or a file was deleted, everything runs.

**The fast tier is not green: 41 of 45 pass.** None of the four is caused by the final code of this track:

* `test_evis_seq_plugin`, `test_evis_hints_plugin` and `test_pare_x86_loopsynth` failed in both runs. They use none of my files. I did not run them on the base commit, but the reports of `WF-T0` and Wave F Track 5 already list all three as red.
* `test_evis_arbiter_cli` fails if the first `python3` on `PATH` has no `z3`, since `bin/evis` takes that one. With the Python of the project first, 62 of 62 pass.

## Goals that were missed

| Goal in the blueprint | Measured | Why |
|---|---|---|
| Targeted rebuild in 8 to 15 s | 16.1 s and 31.3 s | 2 workers. The program of Val-1 alone takes 6 s per build type and is always recompiled. The second number is from the busier machine |
| Full rebuild in 35 to 42 s | 132.2 s | That figure is for 6 workers and I may use 2. The shared pool saves 7% here. **I have no number for 6 workers** |
| 72 to 79 of 84 unchanged after a plugin edit | 39 of 84 (13 like plain, 26 known) | Libraries are hashed whole. One changed function counts for every workload that uses the library |
| `--force-all` timing in 22 to 29 s | 99.9 s | The brief wants early stopping there, and its hard rules forbid it. I followed the hard rules |
| `evis_test.py --fast` in 18 to 24 s | see above | The fast tier has grown to 45 suites, and single suites take minutes |

## Where this differs from the brief

* **`lib.rmeta` is not in the digest.** The brief asks for the SHA of each `.rlib`. rustc writes the path of the plugin into `lib.rmeta`, so no library was ever equal to the plain one and nothing could have been skipped. The linker does not use that file. A test flips a bit in it and gets the same program.
* **The number in the name of an anonymous constant is left out** (`.Lanon.<hash>.305`). One constant less renumbers all later ones. The content counts.
* **`--jobs auto` has to be asked for.** The blueprint wants it as the default, but an existing test expects `--jobs 1`.
* **Flags and environment do not invalidate a time.** They prevent selective builds. Whether a workload is measured is decided by its code alone.

## What to keep in mind

* A cached time is shown again even if it was a poor one. `--force-all` replaces it.
* The digest covers what goes into the linker, not where the linker puts it. The clock averages over several orders. Callgrind can move a little: among 112 pairs with equal digests from earlier builds, one differed (`toml`, 16 of 21 million instructions).
* What `main` does before the clock starts is not covered, because neither tool measures it.
* Two arms per split and build type keep Cargo's folder as a seed: the newest of the whole program and the newest of an `--only` run. For Val-1 that is about 0.7 GB each.
* The first table was measured before two late changes (which seeds are kept, and how one argument is passed). The run with 38.0 s used the final code.
* The first run after the merge has no seed, so it builds everything once.
* `test_evis_dev84.py` checks that a time has at least 4 orders. The quick clock writes its orders under `adaptive`, so that check no longer covers it. The new suite does.
* `--changed` cannot see names that a suite puts together while it runs. Run everything before a merge.

## Mistakes I made on the way

* The first quick clock started at 4 orders instead of 3. The numbers above are from after the fix, and a test now counts the programs.
* `bzip2_compress` differed by 246 instructions between two copies of the same program. The path of my forced build was 25 letters longer, which moved the stack. Both paths now have the same length, and the count is equal.
* I broke `test_evis_e2_adapters` with a new argument. Found by the fast tier and fixed.
* Two `--only` runs pushed out the seed for the whole program, and the next small edit took 63.0 s. That is why the two kinds are now kept apart.
* Early on I ran two short checks (about 3 s each) and a few tiny helper scripts without `pare_slot.py`.

## Tests

| Suite | Result |
|---|---|
| `test_evis_wg0b_dev84_speed.py` (new), run twice | 42 of 42, both times |
| `test_evis_dev84.py`, full tier | 48 of 48 |
| `test_imports.py` | 2 of 2 |
| `test_evis_e2_adapters.py` | 50 of 50 |

The new suite builds a small program with two workloads and two libraries, really runs it under Callgrind and the clock, and checks among other things:

* One flipped bit in code, in a constant table, in a relocation or in a library changes the digest of the workload that can reach it, and not that of the other one.
* After such a flip in code, table or library, exactly that workload is counted and timed again, and both tools notice that its result is now wrong.
* `--mode final` and `--force-all` run every program the full number of times (24 x 7 and 6 x 5) and look nothing up, also if nothing changed.
* Damaged cache notes, damaged seeds and object files that cannot be read lead to a full measurement or a full build.
* `--changed` picks the right suites in a small Git checkout and never opens a file of a blind split.

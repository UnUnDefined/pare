# Wave E.1, Track 10: one scorecard for the 84 development workloads, one runner for all test suites

Branch `feat/e1-dev84`, based on `wave-d-complete` (`9abe5ac`), 2026-12-24. Only new files: `tools/evis_bench/{__init__,dev84_cache,dev84}.py`, `tools/evis_test.py`, `tools/test_evis_dev84.py` and this report.

## The short version

- One command compares a plugin, a plan or a flag with plain rustc on all 84 development workloads: instructions, time with a 95% interval, and the result of every program. The plain side is built and counted once per machine and then comes from a cache that all checkouts share.
- **15 workloads after a new change: 49 s with two compilers** (goal: 90 s). **All 84: 220 s.** The same change again: 100 s, all of it on the clock.
- A second link in another order of the functions takes 0.022 s (goal: 1 s).
- All 84 programs give the recorded result, except `ahash`, which has other code on processors with AES.
- `libpare_x86_lower.so` went through all steps, from survey to clock: `hex` x9.3 and `adler2` x5.5 in instructions.
- One runner for all test suites with a fast and a full tier. The fast tier passes 23 suites in 106 s with one worker. That is over the goal of 90 s, two suites side by side should meet it. 17 slow suites are only in the full tier.
- The code opens the manifests of Train, Val-1 and Val-2 and no others.

## How to use it

```bash
SLOT=/home/micah/work/pare-ood/pare_slot.py
# all 84, one change of a plugin
$SLOT --slots 2 -- python3 -B tools/evis_bench/dev84.py --plugin libevis.so --plan evis_plan.json
# 15 workloads, for a quick look
$SLOT --slots 2 -- python3 -B tools/evis_bench/dev84.py --profile smoke15 --plugin libevis.so --plan evis_plan.json
# a plugin of today: contracts and survey from the cache, then its own planner
$SLOT --slots 2 -- python3 -B tools/evis_bench/dev84.py --plugin target/pare-x86-lower/libpare_x86_lower.so --steps survey,plan,build,count,time,report
# before something is published
$SLOT --exclusive --pin-cpu 0 -- python3 -B tools/evis_bench/dev84.py --mode final --plugin ... --plan ...
# tests
$SLOT --slots 2 -- python3 -B tools/evis_test.py --fast --jobs 2
$SLOT --slots 4 -- python3 -B tools/evis_test.py --full --jobs 2
$SLOT -- python3 -B tools/evis_test.py --by-class --suite test_pare_x86_core       # where does the time go?
```

The workers come from `EVIS_WORKERS`, which the gate sets to the number of slots. Results are in `target/evis-dev84/results.{json,md}` and `target/evis-test/<tier>/results.json`.

## What was measured

All times on `ml-workstation` behind the shared gate, with other agents on the machine (load 5 to 7).

### The cache, cold and warm

| | cold | warm |
|---|---:|---:|
| plain programs of Train, both flavours, 1 compiler | 54.0 s | 0.1 s |
| plain programs of Val-1 | 129.9 s | 0.1 s |
| plain programs of Val-2 | 50.2 s | 0.1 s |
| Callgrind over all 84 plain workloads, 1 at a time | 26.7 s | 0.0 s |

So everything about `plain` costs 4.3 minutes once per machine and toolchain, and nothing afterwards, in any checkout. The blueprint expected 4 to 6 minutes for the builds and 8 to 10 for Callgrind. Callgrind was never the big part: each workload runs once, and only `image_gif` executes more than a billion instructions.

Two workloads (`--only base32,adler`), one new flag:

| step | first run | same change again |
|---|---:|---:|
| build, two flavours | 7.1 s | 0.07 s |
| count | 0.4 s | 0.0 s |
| link again, per order | 0.022 s | 0 |
| clock | 3.4 s | 3.3 s |
| all | 10.6 s | 3.5 s |

### How much noise is there?

`dev84.py --profile smoke15` without any change compares each plain program with itself. Of 15 workloads 0 were called faster or slower, the mean was x0.998, the half widths of the 95% intervals were 0.8% to 4.8%, and it took 18.7 s. (That was with `serde_json_parse` in the place of `tinyjson`.)

The better test is the comparison of all 84 below, which was timed twice, a few minutes apart and on different processors of the machine:

| 82 workloads, timed twice | |
|---|---:|
| difference between the two ratios, median | 0.8% |
| 90% of the workloads are within | 2.0% |
| largest (`diff_words`) | 4.3% |
| faster in one run and slower in the other | 0 |
| called faster or slower in both | 18 |
| called so in one of them only | 9 |
| the 38 with equal instruction counts: called different | 1 in each run (`tsz_encode`, `crc_sliced`) |

So a single row in dev mode is good for effects of about 3% and more. For less, or for a number that is published, use `--mode final`. That mode was tested for its settings and its stopping rule, but no full run of it was made here, because it needs the machine for itself.

### A real change on 15 and on 84 workloads

The change is one LLVM flag, `-unroll-threshold=30`. It touches much code and helps little, which is what a test of the scorecard needs. 2 slots, nothing of the changed side in the cache:

| | smoke15 | all 84 |
|---|---:|---:|
| build, 3 splits x 2 flavours | 31.7 s | 113.5 s |
| count (Callgrind) | 1.4 s | 13.6 s |
| link again, per order | 0.022 s | 0.023 s |
| clock | 15.9 s | 93.1 s |
| **all, new change** | **49.1 s** | **220.3 s** |
| all, same change again | not measured | 100.5 s (clock only, sum of the three splits) |
| instructions | x0.977 | x1.002 |
| time | x0.991 | x1.020 |
| faster, slower | 1, 3 | 10, 13 |
| results as recorded | 15 of 15 | 84 of 84 |

smoke15 meets its goal of 90 s. The times for all 84 are from the first run, the time ratios and results from the second one, see point 5 below.

### A real plugin

`libpare_x86_lower.so` of this branch on `--only adler2,hex`, with contracts, survey and plan made by the scorecard, 1 slot:

| workload | instructions prev -> newest | ms prev -> newest | result |
|---|---:|---:|---|
| hex | 5,546,248 -> 593,792 (x9.340) | 0.225 -> 0.024 (x9.549) | same |
| adler2 | 4,675,217 -> 851,057 (x5.493) | 0.179 -> 0.075 (x2.376) | same |

| step | seconds |
|---|---:|
| contracts and survey, all of Train, both flavours | 111.6 (0 the next time) |
| planner, 157 loops | 68.7 (every time) |
| build, count, clock | 10.7 |

After an edit in the lowering part the contracts stay, so the planner is now the longest step. It is not cached here, since it depends on its own Python code and on the proof cache.

## How it works

**Cache** (`~/.cache/evis-dev84-cache/`, 2 GB with all plain programs, 4.4 GB with the arms of this work).

| layer | folder | key |
|---|---|---|
| L1 | `sources/<split>/<key>/` | pinned commits, the program, `Cargo.toml`, `Cargo.lock` |
| L2 | `plain/<split>/<flavour>-<key>/` | L1, `rustc -vV`, `cc`, the processor (builds are for the native one), flags, the two wrapper scripts |
| | `arms/<split>/<flavour>-<key>/` | L2, the bytes of plugins and plans, flags, environment, the packages it is limited to |
| L3 | `callgrind/<split>/<sha256 of the binary>/<workload>.json` | the binary, the data, `valgrind --version` |
| L4 | `surveys/<split>/<key>/` | L1, `rustc -vV`, flags, modes, and `libevis.so.extract_key` or the bytes of `libpare_contract.so` |
| | `lowered/<split>/<key>/` | the same with both keys of `libevis.so`, or the bytes of the lowering plugin |

- An entry is made next to its place and renamed into it, so it is complete or not there. One process makes it, the others wait on its lock and then use it side by side. A maker that dies leaves nothing that anybody would take for an entry.
- The binary of an entry is hashed again every time a process starts to use it. On this machine that is not paranoia. A damaged entry is made again.
- `extract_key` and `lower_key` are read from files next to `libevis.so`. **The build script of `libevis.so` has to write them.** Without them the bytes of the plugin count, which is right but means new contracts after every edit.
- Contracts and the survey of a lowering plugin are two builds, not one. That is what keeps the contracts when only the lowering part changes.
- `prune` keeps the newest 12 arms per split and flavour and never touches one that is in use.

**Builds.** The options go through a wrapper around rustc as in `pare_thinlto/builds.py`, so symbols have the same names in all arms and a seed gives them the same order. Paths of the build folder are mapped to a fixed name, so a change that changes nothing gives the same program byte by byte. Then the count comes from the cache and the clock is skipped (`same program`).

**Seeding.** `seed_cargo_target` links the target folder of `plain` with `cp -al` and then replaces everything that Cargo writes in place by copies. A plain `cp -al` would let every arm write through its hard links into the shared cache. With `--only` or `--profile` only the packages that the chosen workloads can run are compiled with the change, and Cargo adds what depends on them.

**Clock.** `adaptive_layout.Clock` as it is: one processor, a process that was interrupted is repeated, an order counts with its 20% quantile. New is the rule for stopping: at least 4 orders, at most 6, and an end when the 95% interval is within ±1.5% or lies more than 1.5% away from 1.

**Results.** Every run on the clock has to print what the manifest says, and every count has to print what the plain program prints. Anything else is listed as wrong and the return code is 1. `ahash` is the one exception for the manifest: with AES instructions the crate has other code and another result, and there the plain program is the reference.

**Blindness.** The code reads `manifest.json` and `val2_manifest.json` and nothing else, refuses a catalog that is not 25 + 28 + 31, and a test runs it with a hook on every file and folder that Python opens.

## What was different from the blueprint

1. **Cargo has a new folder layout.** Cargo 1.99 keeps its notes in `build/<package>/<hash>/fingerprint`, not in `.fingerprint/`. With the old layout in mind nothing is found, Cargo says that everything is up to date, and the arm is the plain program: a perfect 1.000 for every plugin. The code knows both layouts now and stops if it finds neither.
2. **`Cargo.lock` is not the dependency graph.** It names optional dependencies that are off. `semver` seemed to need `serde`, so smoke15 compiled most of Train again. `cargo tree` gives the real graph.
3. **GNU `ld` was not in use for Rust.** This nightly links with its own `lld` already. The one from the LLVM 23.1 download is used for linking again, at 0.022 s per order.
4. **Callgrind is cheap here.** Its share of an iteration is seconds, so more workers help the builds, not the counts.
5. **Two workloads cannot be repeated in one process.** `bio_seq` adds to its counters and `libflate_decompress` appends to its output, so the second repetition computes something else, in the plain program too. The first run over all 84 called both wrong. The check of the results on the clock found this, the one under Callgrind cannot. They now run once per process, and a test names every workload that gets a `&mut`, so that a new one is looked at.

## The test runner

`tools/evis_test.py` runs every `test_evis_*.py` and `test_pare_*.py` in a process of its own, 40 suites today. It passes on `EVIS_TEST_TIER`, `EVIS_WORKERS` and the proof cache, sorts the table by time, compares each suite with its last passed run of the same selection, and returns 0 only if every suite ran to its end and passed. A suite that hits the limit, dies, or runs no test at all counts as failed. What a stopped suite had started is killed with it.

**The fast tier is a selection.** 24 of the 40 suites were still running after 60 s with one worker, so a tier of 90 s cannot hold them whole. The rules:

- A suite that reads `EVIS_TEST_TIER` decides for itself.
- For the others the table `FAST` in `evis_test.py` names the classes that take a few seconds, from measurements class by class. 18 suites have such a line.
- 17 suites are left out. In some no quick class was found, others take 20 to 45 s as a whole and were not timed class by class, two of them fail (see Open), and `test_pare_scan_fast` lacks its data. The runner lists them by name at the end of every fast run, so nobody takes the fast tier for the whole. `--suite NAME` runs them anyway.
- A new suite that is not in the table runs whole.

| fast tier, 1 worker | suites | seconds | result |
|---|---:|---:|---|
| `test_evis_dev84` | 1 | 6.6 | passed |
| part A | 9 | 28.0 | passed |
| part B | 7 | 36.2 | passed |
| part C | 6 | 35.1 | passed |
| **all** | **23** | **105.9** | **passed** |

The slowest are `test_pare_opt_x86` (class `Refusals`, 25 s) and `test_pare_contract` (three classes, 18 s). They were run in parts because the fast lane of the gate ends after 45 s. **So with one worker the fast tier misses its goal of 90 s by 16 s.** With `--slots 2 -- ... --fast --jobs 2` the two halves run side by side, which should take 55 to 60 s. That run was still waiting at the gate when this was written, so the number is an estimate. Without `test_pare_opt_x86` one worker needs 81 s, but then nothing in the fast tier would lower a loop.

`tools/test_evis_dev84.py` itself has 48 tests: the catalog, what each key depends on (extract or lowering part, compiler, plan, flags), one maker among 4 threads and among 4 processes, damaged and abandoned entries, seeding without writing into the source, the statistics, a program with a wrong result, blindness, the runner, and the whole way on `base32` and `adler2` with real programs:

| | cold | warm |
|---|---:|---:|
| scorecard on `base32,adler` | 11.4 s and 11.0 s | 3.7 s and 3.6 s |

It was run twice on the final code through `pare_slot.py`: 48 tests passed in 21.9 s and 48 in 21.4 s.

## Open

1. **The build script of `libevis.so` has to write `libevis.so.extract_key` and `libevis.so.lower_key`.** Until then every edit of the plugin makes new contracts: 112 s for Train alone.
2. **`libevis.so` has not been run through this yet.** Its variables are in the table `PLUGINS` with the names from the blueprint. `PLANNERS` has no line for it, so give a plan with `--plan` or a planner with `--planner`.
3. **`--mode final` needs one full run on a quiet machine** before its numbers are quoted.
4. **The planner is not cached** (69 s for Train). That belongs to the track that owns it.
5. **Tiers of the big suites.** When track E1-T3 is merged, its suites read `EVIS_TEST_TIER` and the runner leaves the choice to them. Their lines in `FAST` can then go.
6. **Failures that were there before.** Three suites do not pass on this branch, and none of its files are involved: `test_pare_thinlto` (`Hooks.test_fat_lto_is_seen_by_the_contract_plugin_alone`, it gets `(169, 0)` and expects `(0, 0)`), `test_pare_mixers_varlen` (`Wired.test_one_gate`), and `test_pare_scan_fast`, which wants the census in `target/pare-census/lib` that a new checkout does not have. The full tier shows all three as failed.
7. **The full tier was not run to its end**, so how long it takes is not known. 24 suites were still running after 60 s with one worker, and the queue at the gate was more than 40 jobs long.

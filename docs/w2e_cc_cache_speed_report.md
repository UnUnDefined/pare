# W2e C/C++ artifact reuse and build scheduling

Worktree `feat/w2e-cc-cache-speed` based on `86db0d9f9a00f9cf6f0dc721f0723fcc951622e0`, 2026-12-25. All 131 requested tests passed. Same-flag recompiles of the guarded C and C++ fixtures hit every artifact lookup and made zero observed solver checks. The heavy open training wrapper moved from job 19 to job 1 of 24. No Val-Fresh score was run and its ledger was left alone.

## Why the cache missed

Clang already wrote the resolved source filename into both the `; ModuleID` comment and `source_filename` of `raw.ll`. In the old driver, the argument to `opt` contained the random scratch directory. The same C source produced two different contract and survey names and two different guard module digests. A repeat sample had zero hits, six misses and five stores.

In `tools/evis_cli/cc.py`, discovery now runs `opt` with the private work directory as its working directory and the input argument `raw.ll`. The plugin path is made absolute first. The parent directory, Clang source handling, flags and scratch isolation stay unchanged. The guard, survey and planning passes see the same name. The cache uses the existing proof identities and signatures. Its artifact directory is `$EVIS_PROOF_CACHE/artifacts`, normally `~/.cache/evis-proof-cache/artifacts`.

### Saved plans and code generation

The first relative-path change exposed an absolute-path replay failure in the sanitizer guard test. The guard fingerprints the whole printed module, including its name. With `EVIS_KEEP` and retained guards only, the driver obtains the absolute-path binding from one extra guard draft in a temporary directory. It checks the two names, original guard fingerprints, full guard records apart from name and module digest, and draft IR byte for byte after the module comment. A mismatch fails closed. The arbiter emits the plan with that checked binding and the final apply uses the same absolute spelling as external replay. The extra draft does no proving and leaves no second survey in the saved tree.

The lock and kept plan agree. A saved guard's replay digest and apply log can still identify that particular directory. The contract and survey identities used for caching are stable. The bitcode handoff still uses `-preserve-bc-uselistorder` with `won.bc`, `llvm-dis` for saved `won.ll`, and the original `llc` options.

## Scheduling

- The shared queue takes counts first and prefers the longest eligible job within each group. A condition protects active workload/source pairs in Val-Fresh and active workload names in training. A busy pair waits while an independent wall job can run. Sorting alone would let a second worker race a lone count.
- Val-Fresh uses the count-first queue for builds with an available evis plugin. Compilers without a plugin retain the flat size/time order across flavours and can compile both flavours concurrently. This preserves the existing plain and simulated compiler tests. The original pool still controls prover allocation, cache locking, and link order.
- The latest valid positive `about.json` seconds for the same workload, arm and flavour are read across older build keys. A multi-file program's time is divided in proportion to estimated translation unit bytes. Timed jobs precede untimed jobs. Within the latter group local source and header bytes set the order. Size scans follow literal local includes, deduplicate cycles and fall back to available source bytes.
- Training estimates whole workloads. For header-only libraries it also counts the public headers in declared vendor include directories to cover headers selected through macros. This conservative estimate can include unused headers. Missing archives are not downloaded during sorting. Training retains the existing default saved surveys, replay markers, per-function Callgrind profiles and build keys.

A queue-only check used all 12 open training rows with the program builder replaced by a recorder. `stb_dxt_blocks` had a 2,012-byte wrapper, 35,322 bytes with directly or transitively included files, and 1,273,625 bytes with the public header set. Its previous count took 81.9 s. It ranked first both with history and with all timing lookups disabled and the vendor archive present. The old source-count order put it 19th. All 12 counts preceded wall work in the single-worker trace. The two-worker tests also cover a blocked pair and progress by an unrelated pair.

## Cache and binary checks

The new test runs the real entry points in separate Python processes with one planner worker, a temporary signing key and proof cache, the same source, different build directories and relative plugin/keep paths. It audits locks, compares the kept plan, inspects all emitted contract and survey module fields including the guard digest, and checks the installed object against `won.o`. A third compile disables keeping diagnostics. The test observes the cache API and Python solver calls without substituting proof answers.

| Fixture | First build, hits / misses / stores | Repeat, hits / misses / stores | Repeat without keep | Solver checks, first → each repeat |
| --- | --- | --- | --- | --- |
| C | 0 / 5 / 5 | 5 / 0 / 0 | 5 / 0 / 0 | 253 → 0 |
| C++ | 0 / 4 / 4 | 4 / 0 / 0 | 4 / 0 / 0 | 253 → 0 |

These are the final suite's process-local observations. Both first builds also had 96 observed Z3 check calls, falling to zero. These counters overlap. Neither repeat accessed the SMT cache. The comparison covers the compiled fixtures, including guarded code, with and without diagnostics. Changing target flags can change the proof questions.

## Timings on open inputs

I loaded the baseline `tools/evis_cli/cc.py` from Git revision `86db0d9` in a fresh interpreter for each control compile. The same checkout supplied the rest of the pipeline. Each arm used its own initially empty `EVIS_PROOF_CACHE` and `EVIS_CACHE_KEY`, a new output and keep directory per invocation, `EVIS_WORKERS=1`, `EVIS_DISCOVERY_MODE=compile`, strict libevis and the benchmark's exact `CC` flags. Both variants used the same source path. Each count used Skylake with native tuning and each wall build used the native target. Each compiler run included the initial Clang build. Times are elapsed seconds on a shared WSL2 machine. No machine-wide caches were cleared.

### Guarded loop

Using the new test's source as C and C++, I alternated the two drivers, primed both flavours, then measured three more count/wall pairs. This timing excludes interpreter setup and the profiler. Speedup is the ratio of medians.

| Input | Baseline repeats (s) | Fixed repeats (s) | Speedup |
| --- | --- | --- | --- |
| C count | 3.150, 3.118, 2.903 | 1.528, 1.699, 1.403 | 2.04× |
| C wall | 3.183, 2.857, 3.125 | 1.589, 1.677, 1.484 | 1.97× |
| C++ count | 2.110, 2.114, 2.073 | 1.492, 1.500, 1.391 | 1.41× |
| C++ wall | 2.179, 2.090, 2.088 | 1.454, 1.378, 1.520 | 1.44× |

Every repeat had zero artifact hits on the baseline and all hits on the new driver. On the first wall after count, C reused one of five lookups and C++ reused zero of four. Scheduling eliminates concurrent duplicate work within the queue, but distinct compiler targets still need their own proofs. In an earlier single-pair check C++ first builds took 6.164 s total on the baseline and 8.453 s with the change. The later priming pair took 4.253 s and 3.667 s respectively. Short cold runs were noisy.

### Open training wrapper

I compiled `stb_dxt_blocks.c` directly with the training manifest flags and include paths. The table includes interpreter setup and records successive compiles within each private cache. No benchmark executable was scored.

| Driver in run order | First count (s) | First wall (s) | Repeat count (s) | Repeat wall (s) |
| --- | ---: | ---: | ---: | ---: |
| Fixed, first cache | 494.871 | 125.601 | 3.890 | 3.542 |
| Baseline | 83.243 | 81.743 | 82.336 | 82.420 |
| Fixed, second cache | 7.669 | 2.745 | 2.411 | 2.420 |

The first fixed run's repeat pair was **22.2×** faster than the baseline pair. Each fixed repeat saw 9 hits, 0 misses and 0 stores. The baseline repeats had no hits. Both first builds in the initial fixed run and all four baseline builds logged planner timeouts in `pare_opt_x86_ext`. The fixed repeats avoided that work. Each compile still applied one change. The initial fixed count was much slower than the baseline. The second fresh cache did not reproduce that long first build. These runs isolate the proof directory, without controlling every lower-level cache, timeout or competing job. They do not establish a 2× cold or 3–5× repeat speedup across all C/C++ workloads.

### Object SHA-256

The original and fixed drivers agreed within every input/flag combination below, including the timeout cases. Each guarded loop had two applied entries. Matching hashes on these samples and the parity suite give evidence for the tested builds, with no claim of exhaustive equivalence.

| Input | SHA-256 |
| --- | --- |
| Guarded C, both targets | `49b62c189940659aae019847259703167d7f41e7d4233c3119c79461e3a9f61a` |
| Guarded C++, both targets | `e6ad7e1109f9571a48253b68b0316c841dc8abb499b357350afe52daf13b37f1` |
| stb count | `a811d97e7bae707710b720145c93aec6bde24d63977b966130103cc94bc046a7` |
| stb wall | `aeb23a5966d49cc35ace89693efa953fa829d27c8e139ed5ea57d61f1d5a9bc8` |

## Local verification

WSL2 `ml-workstation`, Python 3.12.16, Clang 23.1.0, libevis SHA-256 `b4bc75fdfbad455308f5bd167a706cc56e15b4a59d966a7b19acade3bb786a3c`. Each test and probe used the two-slot gate. For the final suite run from the worktree root in Bash I used the following commands.

```bash
set -e
export RUSTUP_TOOLCHAIN=nightly-2026-08-15 PYTHONDONTWRITEBYTECODE=1 EVIS_BUILD_JOBS=2
py=/home/micah/envs/simd-bridge/bin/python3
for test in cc_cache_speed val_fresh train_cc cc_guard_gate hint_unroll_pin seq_fixes_and_cc; do
    "$py" -B tools/evis_slot.py --slots 2 -- "$py" -B "tools/test_evis_${test}.py"
done
```

| Suite | Passed | Seconds inside unittest |
| --- | ---: | ---: |
| `test_evis_cc_cache_speed.py` | 7/7 | 20.426 |
| `test_evis_val_fresh.py` | 35/35 | 10.185 |
| `test_evis_train_cc.py` | 21/21 | 2.112 |
| `test_evis_cc_guard_gate.py` | 35/35 | 30.866 |
| `test_evis_hint_unroll_pin.py` | 6/6 | 6.583 |
| `test_evis_seq_fixes_and_cc.py` | 27/27 | 22.739 |

All six suites finished without failures or skips. The two existing benchmark test files, compiler plugins, proof implementations and other splits were unchanged.

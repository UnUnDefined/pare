# Wave E.1, Track 3: faster proofs

Date: 2026-12-24. Branch `feat/e1-fast-solver`, based on `d923131`. Not pushed.

## The short version

- **The whole copy proof takes 5.5 minutes in one process.** The blueprint measured 40 minutes (2,406 s) for it. Single distances are 2.5 to 7 times faster: distance 16 went from
  43.8 s to 6.2 s, distance 3 from 115.9 s to 20.6 s, distance 1 from 112.1 s to 44.2 s. Nothing is refuted (`bad == 0`).
- **The 53x of the brief needs one more change that is not in my files.** It stands for 45 s on six workers. See below.
- **Z3 needs 36% less time on the hard CRC-64 queries** with `SolverFor`. With both solvers side by side, those queries take 70 s, down from 127 s.
- **All 29 kernel proofs of `pare_opt_x86` from nothing: 369 s, down from 546 s.** When they are known: 1 s. One changed kernel asks for one new proof.
- **`EVIS_TEST_TIER=fast test_pare_opt_x86.py` passes in 75 s** with the kernel proofs known.
- **No proof got weaker.** Both solvers still have to say `unsat` to every query. Kernels broken on purpose are still refused.
- **Still open:** the contract tests' fast tier still takes 10 minutes in one process, the copy distances are not proved side by side, and the shared cache needs another try after the merge.

All times are from the shared workstation with one slot of the gate, while other tracks were running. Expect 10 to 20% of noise in single numbers.

## The copy proof

`copy_part(d)` proves the LZ77 copy kernel for one distance and every length. Each line is one run from nothing, without any cache.

| Distance | Queries before | Before | Queries now | Now | Factor | bad |
|---|---:|---:|---:|---:|---:|---:|
| 16 | 228 | 43.8 s | 235 | 6.2 s | 7.1 | 0 |
| 3 | 612 | 115.9 s | 635 | 20.6 s | 5.6 | 0 |
| 1 | 608 | 112.1 s | 631 | 44.2 s | 2.5 | 0 |

**About the 53x.** The blueprint compares 2,406 s for all 34 cases with an estimate of 45 s on six workers. I measured 332 s for all 34 on one, about 7 times less than its 2,406 s, which I did not
measure again. The rest has to come from proving the distances side by side. That loop is in `pare_opt_x86_ext/proofs.py` (`copy()`), which belongs to another track, and it still goes through them one by
one. Distance 1 alone takes 44 s, so 45 s in all is about the limit.

In distance 1, two short queries about addresses take Bitwuzla 6 to 7 s each, and about 230 queries about single bytes really need the memory.

What changed in `smt_verify.py`:

- **A bound that was missing.** The claim is about bytes below `bound`, so `at < bound` (or `j < bound`) is now a fact before memory is read. Many reads resolve by position then.
- **One instance is enough for untouched bytes.** That case gets the hypothesis at the byte itself, and none a period in front of it.
- **Hypotheses that cannot matter are left out.** If the goal has no vector in it, hypotheses about `*_ymm0` go. If it has no memory, those about `*_M` and `M0` go. Of the 635 queries for
  distance 3, 239 are now about bit-vectors alone (38 before).

Leaving out a hypothesis can lose a proof, but it cannot make one: what follows from fewer facts follows from all of them.

Every distance of both kernels was proved once with the new code: 52 cases, 21,481 queries, `bad == 0`. The AVX2 kernel took 332 s, the SSE kernel 158 s.

## The solvers

`pare_x86_core/solver.py` has one child process that answers one query after the other, where there was a new process for each batch. Bitwuzla and Z3 work on a query at the same time.

The 15 queries of the CRC-64 fold (msb, 128 bits, 5 MB of text):

| Engine | Time | Z3 alone | bad |
|---|---:|---:|---:|
| `d923131`: general Z3 solver, then Bitwuzla | 127.0 s | not measured | 0 |
| New, one after the other | 94.3 s | 59.9 s | 0 |
| New, side by side, general Z3 solver | 107.0 s | 102.9 s | 0 |
| **New, side by side, `SolverFor`** | **70.0 s** | **65.9 s** | **0** |

- **Text.** `Printer` writes arrays itself. It says `QF_ABV` only if there is an array in the query. Functions still go through Z3's own printer.
- **Crashes.** A child that dies is replaced, and the query is asked once more. If that one dies too, there is no proof. The same goes for a child that runs out of memory.
- **Limits.** 12 GB of address space, no core dumps, a new child after 4096 queries or when memory grows, and no child is left behind at exit.
- **Two threads per slot.** One slot of the gate now uses up to two threads while a proof runs. `EVIS_SOLVER_SERIAL=1` switches that off.
- **Z3's times in the cache are upper bounds.** Bitwuzla holds Python's lock while it works, so Z3's clock can stop late.

## What is remembered

**`pare_opt_x86/proofs.py`.** The brief says the key was the hash of the whole `pare_x86_lower.cpp`. It was not: at `d923131` it was already made from the kernel texts and the compiled bytes.
What it lacked, and has now:

- a key for each proof, so one changed kernel does not ask for all 29 again
- the assembled machine code instead of the assembly text, so a comment in a kernel changes nothing
- the exact versions of both solvers, and for the hardware check, the processor
- each proof is written down as soon as it is done, in one step

| All 29 proofs of `pare_opt_x86`, one slot | Before | Now |
|---|---:|---:|
| From nothing | 546.1 s | 368.7 s |
| Everything known (`ensure`) | not measured | 0.95 s |

**`pare_opt_parsers/proofs.py`** did hash two whole `.cpp` files. It now has the same kind of key. From nothing, its 19 proofs
take 110.7 s, hardly less than the 114.9 s before. In the two long ones I looked at, one solver does nearly all the work (Z3 6.2 of 7.2 s for the scan `eq1`, Bitwuzla 21.1 of 21.8 s for the copy), so
asking both at once gains little there. The scans of `pare_opt_x86` did not get faster either.

**Shared cache.** If `evis_cache` is in the tree and on, queries and whole proofs are looked up there first. I tried it against the version in `wt-e1-cache` as it was this morning: distance 16 took
3.9 s the first time and 0.04 s the second, with no query to a solver. Without the package, or with `EVIS_NO_PROOF_CACHE=1`, nothing is asked there and nothing is put there. An answer counts only if both solvers said the same.

## Planners and builds

- **Processes.** `EVIS_WORKERS`, then `PARE_WORKERS`, decide in all three packages and in both test files.
- **Pixel planner.** Formulas are proved side by side. A proof that failed is no longer remembered, because it may only have run out of time.
- **Pixel benchmark.** rustc runs once per program, and `lld` alone makes the other orders. The files are the same byte for byte in 16 of 16 cases.

| One more order of a decoder | rustc | `lld` alone |
|---|---:|---:|
| jpeg | 1.418 s | 0.023 s |
| webp | 1.309 s | 0.026 s |

## Fast and full tests

`EVIS_TEST_TIER=fast` or `--fast`. Without either, everything runs, as before. A misspelled tier is an error.

| File | What fast leaves out |
|---|---|
| `test_pare_opt_x86.py` | 17 of 21 polynomials, folds with a wrong constant, `FatLto`, the comparison with x86-model, changed plans, entries that do not fit, the old processor |
| `test_pare_contract.py` | `Rewriter`, `RealCrates`, `Calls`, `Discovery`, and `Deep` except `test_the_proof_cache` |

The last three in the first line are my choice: the brief did not name them for either tier, and they take most of the builds. For the contract tests I followed the brief's list of what is fast, where
`test_cache_tamper` is called `Deep.test_the_proof_cache`. I also kept `Frozen`, which is short and guards soundness.

`RealCrates` now never has more compilers than the gate gave it processes. Before, it was up to 15.

## Tests

Everything ran through `pare_slot.py` with one slot per job. "Rounds" are complete runs from start to end.

| What | Result | Time |
|---|---|---:|
| `test_evis_fast_solver.py`, two rounds, four jobs each | 43 tests, 1 skipped, no failure | 230 s and 228 s for the longest |
| `EVIS_TEST_TIER=fast test_pare_opt_x86.py`, four runs with known proofs | 28 tests, 8 skipped, no failure | 74 to 76 s |
| The same, first run, with proofs still to do | the same | 215 s |
| `test_pare_opt_x86.py`, full tier, by class | 28 tests, 1 skipped, no failure | 484 to 870 s for each of five jobs |
| `test_pare_opt_parsers.py` | 24 of 24, twice | 515 s, then 320 s |
| `test_pare_contract.py`, fast tier, one job | 166 tests, 74 skipped, no failure | 630 s |
| `test_pare_contract.py`, everything else, in parts | no failure | 589 s for the longest |
| `test_pare_x86_core.py` | 47 of 47 | 701 s |
| `test_pare_x86_codec_opt.py Proofs` | 7 of 7 | 171 s |
| `test_pare_opt_x86_v3_crc.py` | 24 of 24 | 359 s |
| `test_pare_opt_pixel.py`, two jobs | 19 of 19 | 53 s and 101 s |

The skipped test in the new file needs `evis_cache` in the tree. In the x86 file, 7 of the 8 belong to the full tier, and one needs benchmark programs that are not built here.
The full x86 tier ran once, all 21 polynomials included. `Tiers` got a third round, because the contract tests' tier changed after the first.

What the new file checks about soundness:

- **Broken kernels.** Nine copy kernels with a wrong store, mask, load or bound are refuted. Both solvers find a counterexample for each, also for a 32-bit counter that is wrong only from 4 GiB on.
- **One solver is not enough.** With a worker in which one solver always says `unsat`, or always `unknown`, nothing is proved.
- **The new text means the same.** 60 random claims over arrays, written by `Printer` and by Z3: same answers, and no input tells them apart.
- **One child for many queries.** 120 mixed queries get the same answers as from fresh solvers.
- **Keys.** Comments and a new function in `pare_x86_lower.cpp` change no key. One changed bit in the machine code changes the key of that proof.

## What was not done

- `profit.py` in `pare_opt_pixel` still runs rustc for each order. It is not in my list of files.
- The full tier of `test_pare_contract.py` ran in parts, never in one go. Every test in it passed once.
- **The fast tier of the contract tests is not fast yet:** 630 s in one process. The blueprint's 22 s count on answers from the shared cache, and `pare_contract/solvers.py` is not in my files.
- There is no "before" for the time of the test files. Only the proofs were timed with the old code.
- `evis_cache` was still being written in its own worktree when I tried it. After the merge, `Shared.test_the_real_one` in the new file has to pass.

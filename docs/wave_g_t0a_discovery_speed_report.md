# Wave G, Track 0a: faster cold discovery

Branch `feat/wg-0a-discovery-speed`, based on `1a4d304`. Only the owned files changed, nothing pushed.

## Result

**The goal of 3x to 8x is missed.** Cold discovery is 1.25x faster on integer regions and 1.33x on float loops. With four decorators in files that belong to others (hook 2 below) the integer number is 1.40x.

**The integer gain comes from two functions.** `mac3_u64` and `work_metro_keys` make up 4 of the 136 regions and went from 95.5 to 40.9 s. The other 132 went from 192.1 to 188.6 s (1.02x), and two runs of the old code differ by more than that. How much a whole corpus gains depends on how many such regions it has.

No proof was lost, two more were found. Every claim that is accepted still has `unsat` from both Bitwuzla and Z3.

| What | Before | Now | |
|---|---|---|---|
| Cold discovery, 136 integer regions | 287.5 s | 229.5 s | **1.25x** |
| The same with hook 2 (not in this branch) | 287.5 s | 205.5 s | **1.40x** |
| Cold discovery, 60 float loops | 43.1 s | 32.2 s | **1.33x** |
| Five x86 scan kernels, from an empty cache | 30.6 s | 17.0 s | 1.80x |
| 15 x86 proofs, no cache at all | 71.3 s | 70.3 s | 1.01x |
| Hard questions in text form, both solvers at once | 24.2 s | 16.6 s | 1.46x |
| 36 float claims that need real rounding, cold | 4.42 s | 4.09 s | 1.08x |
| The same, warm | 3.72 s | 0.35 s | 10.6x |
| 12 classes of loops with 17 copies | 0.82 s | 0.73 s | 1.13x |

How this was measured: one slot, `EVIS_NO_PROOF_CACHE=1` for discovery, budget 20 s per region. The integer regions are 120 random classes from Train and Val-2. Old and new ran side by side on a crowded host. "Before" is the mean of two runs (281.2 and 293.9 s), "Now" is one run. An earlier pair that did not run side by side gave 218.8 to 189.6 s (1.15x). The float numbers are means of two runs each (42.4 and 43.7, then 32.5 and 32.0 s).

| Goal of the brief | Reached? |
|---|---|
| Cold discovery 3x to 8x | **No** |
| 33.4 / 28.5 / 41.8% of the loops are copies (Train / Val / Val-2) | **No**: 19.6 / 17.3 / 25.1% need no search of their own |
| Second check of a copy below 5 ms | **No**: 18 ms on average for the 17 copies of the test, about 180 ms for the 16 copies among the 136 regions |
| Structural hash of 10,000 contracts below 40 ms | **No**: 160 ms |
| No false rejection | Yes, see "Audits" |
| Same text from Rust and Python on 500+ real questions | Yes, 1,500 |

## Where the time goes

The median region takes 0.22 s before and after. The 5 most expensive of the 136 regions cost 63% of the time, the 12 most expensive 80%. So what counts is why a few regions take 15 to 60 s:

| Region | Before | This branch | With hook 2 |
|---|---|---|---|
| `num_bigint` `mac3_u64` | 59.3 s | 19.8 s | 1.7 s |
| `work_metro_keys` | 34.0 s | 19.0 s | 3.3 s |
| `pulldown_cmark` `scan_link_label_rest` | 40.7 s | 39.6 s | 45.6 s |
| `texture2ddecoder` `CrnUnpacker` | 31.1 s | 31.0 s | 32.2 s |

* **The first two are not solver time.** Claims store formulas as nested lists, in which a part that is used twice is written twice. Terms share such parts. So writing a term as a list and reading it back can double the work at every step of a chain. `Paid` in `verify.py` now remembers what it has built, which gives the middle column. The rest sits in `laws.py`, `algebra.py` and `varlen.py`, which I do not own.
* **The last two are solver time.** `scan_link_label_rest` spends most of its time in 150 questions to which Bitwuzla says `unknown`, and those cost about six times what the counted clock charges. Nothing here makes a solver faster on a single question.

## What the parts of the brief give

* **Concrete refutation.** Discovery already tried 12 sample rows before it asked a solver. The 8 new edge rows recognise 32 of 337 false claims that got past the old 12, and cost what they save: 28.7 to 29.2 s (0.98x) on 63 regions. In float discovery it pays. On 20 loops Bitwuzla got 39 instead of 137 questions that have a counterexample, and all the time saved there was in the float plug-in.
* **Both solvers at once.** 1.46x on hard questions in text form. The short questions of discovery are still asked one after the other.
* **A kept Z3 for questions up to 30 ms.** 30.4 to 30.4 s (1.00x). It is built and tested, and off unless `EVIS_KEEP_Z3=1`.
* **`SolverFor("QF_FPBV")`.** 3.15 to 3.16 s on 21 exact float questions, so nothing. Do not use `QF_UFBV` there: it says `sat` to all 21, and all 21 are `unsat`.
* **A cache for exact float questions.** It works, but real float loops asked no exact question (159 of 159 were quick ones), so discovery does not notice it.
* **Numbers per query in the x86 printer.** The 1.80x above: the same question now has the same text, and is found again within one run.
* **Copies.** The 16 copies among the 136 regions took 3.2 s and take 2.9 s. Their claims are built and checked again, and that is most of what a cheap region costs.
* **Rust.** Text, both hashes and sample rows in one call, with the same result from Python if the library is missing. Discovery asks few questions in text form, so it gains nothing there.

## Differences from the brief

* The 8 edge rows stand behind the 12 old rows, not in front of them. Code that starts at row 0 to find candidates still meets the realistic inputs first.
* `KeptZ3` is off, see above.
* A copy can miss a second claim. In one of the 12 tested classes only a search of the copy itself finds `loop_family` "Named". The verdict on the copy is the same.
* `fast_reject.py` gives no opinion on unknown functions, floats and equality of arrays. Such questions go to the solvers as before.
* The entries that the brief wants in `_outside()` were already added by `hacks.py` when it is imported. So this closes no hole, but the key no longer depends on whether a process has imported `hacks`.

## Audits

| What was checked | Questions | Wrongly refused |
|---|---|---|
| Shared cache, `unsat` from both solvers | 3,059 | 0 |
| Closed float questions, against both solvers | 165 | 0 |
| Integer claims that both solvers prove | 53 | 0 |
| Operators of the x86 evaluator, against the solver | all it supports | 0 |
| Text and both hashes, Rust against Python, each twice | 1,500 | 0 differ |

Of 941 cached questions with a counterexample the filter recognises 400 without a solver. It only ever says `sat`. `unknown`, errors and disagreements are never stored.

One gap turned up when I read the change again, and is closed: the key of the new float cache looked for two unknowns with one name only in the text of Bitwuzla. It now looks in both texts, and does not store the answer if it finds any. The code is new on this branch.

## Tests

All on the final code, without the proof cache. The new suite ran twice.

| Suite | Result |
|---|---|
| `test_evis_wg0a_discovery_speed.py` | 45 of 45, twice (111 s and 110 s) |
| `test_evis_cache.py` | 36 of 36 |
| `test_evis_fast_solver.py` | 43 of 43 (one of them runs all of `test_pare_opt_x86.py` in its fast tier) |
| `test_pare_float_laws.py` | 31 of 31 (16 + 15, in two parts) |
| `test_pare_soundness_wd.py` | 44 of 44 |
| `test_imports.py` | 2 of 2 |
| Extra: `test_evis_accel.py` | 10 of 11, 1 skipped by the suite itself |
| Extra: `test_evis_blackboard_wiring.py Boards` | 3 of 3 |
| Extra: `test_pare_x86_core.py` | 47 of 47 |
| Extra: `test_pare_canonical_cache.py` | **39 of 40, one red, on the base commit as well** |

The red one is `Keys.test_a_file_is_edited_while_it_runs`. It copies `pare_contract` and `pare_alive2` to an empty folder, but `hacks.py` has imported `evis_contract` since Wave F. The fix is one more `copytree` in its `setUp`. The file is not mine.

Not run: `test_pare_mixers_varlen.py -k test_one_gate`, reported red by earlier tracks.

## Hooks for WG-G.1

None of these files belongs to this track, so none is changed here.

**1. Copies**, `census.py`, in `discover_all`, instead of the line with `in_processes(discover_one, ...)`:

```python
from pare_contract import monomorph_dedup as dedup
jobs = dedup.grouped(all_, [(*w, seen.get(w[0].key)) for w in asked])
known.update((e.key, r) for rows in in_processes(dedup.discover_class, jobs, WORKERS) for e, r in rows)
```

**2. Shared formulas.** Do this one first. For the two functions above it means 95.5 to 7.1 s, where this branch alone reaches 40.9 s.

| File | Import from `terms` | Decorator |
|---|---|---|
| `laws.py` | `read_once` | `@read_once` on `Model.formula` |
| `algebra.py` | `spelled_once` | `@spelled_once` on `Phrases.spell` |
| `varlen.py` | `read_once`, `spelled_once` | `@read_once` on `Coded.formula`, `@spelled_once` on `Scout.spell` |

They change no claim and no price: same proofs, same counted clock. `Formulas.test_real_claims_with_the_hooks` tests them on real claims.

**3. Optional.** `smt_cache._Question` can get the text and both hashes in one call from `canon_smt2.canonical_and_hashes`.

## Left for others

* **`isa_cover.py` fails on 41 of 60 float loops** and on 3 of the 136 integer regions, on the base commit as well (`ValueError: not enough values to unpack`). `Piece.__init__` runs the program even if `self.ok` is false. The fix is `self.got = self.run(self.tried) if self.ok else []`. Results with such an error are never kept in the proof cache, so these regions are searched again every time.
* The next real gain is the price of `unknown`. A limit in steps does not hold a kept Bitwuzla to its time.
* Stored x86 proofs are made again once after the merge, because their key contains the text of `pare_x86_core/*.py`.

Switches: `EVIS_NO_FAST_FILTER=1` (no concrete refutation), `EVIS_SOLVER_SERIAL=1` (one solver after the other), `EVIS_KEEP_Z3=1`.

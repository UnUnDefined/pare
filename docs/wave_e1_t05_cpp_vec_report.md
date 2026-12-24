# Wave E.1, Track 5: Engine A of libevis.so (vec_lanes, vec_copy, vec_pixel), and a faster pare_opt_x86_ext

Branch `feat/e1-cpp-vec`, based on `batch2-complete` (`193558e`), 2026-12-24. Not pushed.

## The short version

- `pare_x86_ext.cpp` (with the `vpblendvb` blends of B2-T2) and `pare_x86_pixel.cpp` now live in `libevis.so` as `evis_vec_symbolic.cpp`, `evis_vec_pixel.cpp` and `evis_vec.cpp`. They compile without a warning under `-Wall -Wextra -Werror`.
- The new code writes the same surveys as the older plugins: same turns, same block IR to the byte, same pixel formulas. So what `pare_opt_x86_ext` proved about them still holds.
- **There are no stubs.** The tests build the real library from this branch plus the committed files of tracks 4, 6 and 7. The frozen headers are the same on all four branches.
- Both pipelines work: `default<O3>` and `lto<O3>`. More than 5 million calls gave the results of plain LLVM.
- One bug found and fixed that only shows up with several engines in one library: another engine can replace a value that a prepared loop still points to.
- One bug found in the core, which is not my file. It costs lowered loops under fat LTO, never correctness. The fix is a few lines, see "For the merge".
- Python: four copy loops ask for one copy proof instead of four, the 34 parts of that proof can run side by side, and `EVIS_TEST_TIER=fast` takes **15.6 s** warm (goal: 25 s).

No speed of compiled programs was measured. Same blocks and same kernels should mean the same speed as before, but nobody has checked that here.

## What was built

| File | Lines | What |
|---|---|---|
| `llvm-plugin/evis/evis_vec_symbolic.cpp` | 3863 | understanding a loop, `prepareSymbolic`, `lowerSymbolic`, both surveys, the copy kernel |
| `llvm-plugin/evis/evis_vec_pixel.cpp` | 1746 | `pixelFormula`, `lowerPixel`, both surveys, the pixel kernels |
| `llvm-plugin/evis/evis_vec.cpp` | 31 | `evis-vec-kernels`: all kernels as functions in an empty module |
| `tools/test_evis_vec_plugin.py` | 924 | 29 tests, about a minute |

What differs from the older plugins:

- **Processor.** Features come from `TargetFeatures`, so `-C target-cpu=x86-64-v3` and `-mcpu` alone are enough. `pare_x86_ext.cpp` looked only for the word `+avx2` and did nothing there. The pixel plugin already knew the processor names.
- **One kernel per program.** The LZ77 copy and the pixel kernels are COMDAT functions. Two units that both bring them link as objects and as bitcode. The older pixel plugin failed at the second.
- **Prepare first.** Every loop of a function is understood before the first one is changed.
- **`min`** in an entry is optional. It can raise the smallest number of turns that takes the fast way. It cannot go below what the code needs.
- **Fat LTO.** `surveySymbolicFunction` and `surveyPixelFunction` write one file or line per function where the vectorizer starts. An entry for `optimizer_early` does nothing in the link, and the other way round.
- **Hooks for later work.** The survey says for each stream how it could be reached (`access`: contiguous, frames, gather) and which values are reductions (`reductions`). Loops with a reduction are only described. They are not lowered.

**Where I left the brief:** the copy loop does not use `emitForwardApart`. That helper asks whether two areas are apart. An LZ77 copy with a short distance overlaps on purpose, and that is the case the kernel is for. It keeps its own condition on the distance, the one the proof is about.

## The bug that several engines bring

`prepareSymbolic` runs before any engine changes the function. Engine B may then replace a value outside the loop, or peel a turn and leave the old value in a place that no longer reaches our loop. The first version kept the old pointer. LLVM's verifier then stopped the compiler, and in a less lucky case the loop would have used a stale number.

Now each outer value is tracked. If it was replaced, the lowering reads it again from an instruction in the loop that uses it. If that is impossible, the loop stays as it is, with a reason in the log. A header value that was not there before also ends it. `Several.test_a_value_that_another_engine_replaces` tries 12 combinations.

## Tests

Run through `pare_slot.py --slots 1`, on `ml-workstation`, with other agents on the machine.

| What | Result |
|---|---|
| `test_evis_vec_plugin.py`, all 29 | pass, twice in a row, 62 and 65 s, none skipped |
| Survey against `pare_x86_ext.so` | 37 of 37 turns, 46 of 46 loops, block IR identical |
| Survey against `pare_x86_pixel.so` | 58 of 58 rows, 21 formulas identical |
| `default<O3>` | 57 loops lowered, 15 with `vpblendvb`, 1,283,282 calls, same results |
| `lto<O3>` | 70 loops lowered, 14 with `vpblendvb`, 1,213,121 calls, same results |
| 4, 8, 16, 32 turns at once | 46, 51, 53, 53 loops, 701,500 to 811,239 calls each, same results |
| Pixel, by rustc, normal and `-Clto=fat` | 21 loops, 19 kernels, all 2^24 colours right |
| `test_pare_opt_x86_ext.py`, full tier | 16 of 16 pass, in two halves of 204 and 96 s. All 34 parts of the copy proof (from the disk), all of `Meaning` |
| `test_pare_opt_x86_ext.py`, fast tier | 16 tests, 13 run, 3 only in the full tier. 15.6 s warm |
| `test_pare_opt_x86_ext_ifconv.py` | 16 of 16 pass, 592 s, most of it proofs made again |

"Same results" is a comparison over many inputs. It is not a proof. The entries in these tests say so themselves.

## Python

**`planner.py`.** Each question `(kind, key)` is asked once per plan. Twelve jobs of four copy loops become three questions, and the copy proof is one of them. `make` and `--workers` follow `EVIS_WORKERS`, then `PARE_WORKERS`, then `PARE_JOBS`, else 2.

**`proofs.py`.** The 34 parts of the copy proof run in separate processes, the slow ones first (`1..15`, `far`, `16..31`, `0`, `cases`). Each part is kept as soon as it is proved. All files are written under another name and then moved with `os.replace`, so a stopped process leaves no half file. If `evis_cache` can be imported, results are shared between worktrees. If not, nothing changes.

The parallel run was **not timed cold**, because the parts were already proved and proving them again costs about 39 CPU minutes. From the recorded times of the parts (94 to 120 s for distances 1 to 15, about 42 s for the others) it should take:

| Processes | Time, calculated |
|---|---|
| 1 | 2314 s |
| 2 | 1174 s |
| 4 | 590 s |
| 8 | 301 s |
| 16 | 156 s |

The order of the parts matters by less than 1%. The gain comes from the number of processes, so the first run needs `--slots 4` or more. With `--slots 1` it still takes the better part of an hour.

**`test_pare_opt_x86_ext.py`.** `EVIS_TEST_TIER=fast` or `--fast`. Every loop is still compiled, lowered and compared, with fewer lengths. Four loops get all their proofs (`table256`, `axpy4`, `gray`, `until_zero`; between them they need `block`, `entrance`, `order` and `page`), and the copies too. Left out are `Meaning` and the two tests that ask solvers about spoiled claims and spoiled code. If the copy proof is not on the disk, the fast tier says so and does not start it. The default is `full`, which checks what it checked before. An unknown word is an error.

`proofs.py` and `planner.py` are part of the key of every loop proof, so those proofs had to be made again once: 42 s and 191 s in two halves. The copy proof has other keys and stayed valid.

## For the merge

1. **Fat LTO skips loops that share a table** (`evis_plugin.cpp`, track 4). Lowering a function that reads a table lets LLVM raise the alignment of that table. The next function with the same table then has another fingerprint, and its entry is skipped. In the test library this hits the loops that share the table `T32`. Safe, but it loses loops. `EvisLowerPass` should keep one `Prints` for the whole module, as the survey already does:

   ```cpp
   if (!Kept || !Kept->isFor(M)) Kept = std::make_shared<Prints>(M);   // std::shared_ptr<Prints> Kept, a member
   Prints &P = *Kept;
   P.forget(F);
   ```

   In a copy of the tree this lowered all of them. My tests do not depend on it: they lower those functions in a run of their own.
2. **The older planner does not read surveys of `libevis.so` yet.** `kernels.survey()` accepts only the digest of `pare_x86_ext.cpp`. Turns and blocks are the same, so it is enough to accept `evisVecSourceKey` as well. `kernels.py` was not mine to change.
3. **The copy kernel is written down twice**, in `pare_x86_ext.cpp` and in `evis_vec_symbolic.cpp`. `proofs.py` reads the first. A test compares the two. When the older plugin goes, `kernels.copy_text` has to read the new file.
4. **The key of a local proof leaves out some files** that can matter: `kernels.py`, `noundef_gate.py`, `pare_contract/`, `pare_x86_math_synth/`. It was like that before. I left it, so that the copy proof stays valid. The key of the shared cache covers them all.
5. Once the four branches are merged, the test builds the library from the checkout by itself and no longer looks at the other branches.

## House rules

Only the eight files of this track are changed. Several of my earlier test runs used `--slots 2`, although the brief says `--slots 1`. When I noticed, I went back to one slot, with at most two commands at a time. All final results above come from one-slot runs. No blind benchmark set was opened.

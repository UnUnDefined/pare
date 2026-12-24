# WG-5: summaries for the planners, router triggers for Wave G, and calls inside vector loops

Branch `feat/wg-5-summary-wiring-callee-inline`, on top of `wave-f-complete`. Ten files, listed at the end. Not pushed.

## Result

All three parts are built and tested. **The C++ part is not wired into `libevis.so` yet.** That needs edits in `evis_vec_symbolic.cpp`, which
another track owns. The tests make these edits to a copy and run the real library with them. The exact steps are under "For WG-G.1".

- **Calls:** 11 test loops that call a function go from the survey to an accepted plan by themselves. For each of them the turn, the block, the
  entrance and the order of memory accesses are proved. 1,089 runs gave the same bytes as LLVM's own code (NaNs, short lengths, overlapping areas).
- **Matrices:** the 4x4 `f64` inverse runs 8 turns at once and is 1.07x to 1.15x as fast as the call from 16 turns on. The 4x4 `f32` product is
  proved 8 at a time but slower (0.2x to 0.8x), so the cost rule refuses it.
- **Speed is only gained for functions that LLVM does not inline.** Small helpers that it would inline anyway gain little or lose (table below).
  I would not promise a change in Dev-84 from this.
- **Router:** no loop of the Wave G suites is missed. It skips 588 of 1,266 regions (46.4 %), before this change 602 (47.6 %). The goal was 40 %.
  These are the contracts of the router suite. **Dev-84 itself was not built or run here.**

## What was built

**1. Facts reach the planners** (`_context.py`, `vec.py`, `seq.py`, `hints.py`, `adapters.py`)

- `PlanContext` keeps `blackboards`, `summaries` and `summaries_by_fn`. A region that can come back to itself has no summary.
- `ctx.region(contract)` gives a `RegionContract` with `child_summaries` for everything the region runs.
- A planner gets `summaries=` and `blackboards=` if it has parameters of these names (`_context.knowing`). None has them today.
- The digest of all summaries is part of `_context.depends`.
- New in `adapters.py`: `from_callee_vec`, `from_subset_scan`, `from_coldexit`, `from_dynout`, `from_varint`. The front of a scan now counts its
  length test (2 uops) and the bytes of the peeled turns.

**2. Blackboard and router**

- The four new facts are there, and cursors and varints are no longer turned away as pointer chasing.
- New passes: `vec.coldexit`, `vec.dynout`, `seq.subset_scan`, `seq.varint`. Varint also looks at the outer loop of a nest.
- Every older pass is asked about at least as many regions as before.
- Two differences from the blueprint. `vec.lanes` had no gate for calls, so there was nothing to relax. And some triggers are wider than written there,
  because the literal ones miss loops that the planners take.

**3. Calls in Engine A** (`evis_vec_callee_inline.cpp`, 350 lines)

- The walker goes through the body of the function with the arguments of the turn. The function is neither changed nor copied.
- The rule is about shape only, with no names: defined here, no loop, at most 300 instructions and 16 blocks, no call in it except intrinsics, no
  panic, nothing volatile or atomic, no pointer made from a number, no stack of its own, and writes only through its arguments.
- The formula of the turn, with the function in it, is made again when a plan is applied and must have the hash that was proved. So a changed function
  makes the plan void, although the fingerprint of the caller is the same.
- On the Python side a call that is still in the contract is followed only if `summary_verify` and `noundef_gate` accept the function.
  Such loops are always compared with NaN payloads as observable.

## Speed

Median ns per turn in a C harness, with other jobs on the machine (load about 10). "Call" is the loop as LLVM leaves it if the function is not inlined.
"Free" is the same source where LLVM may inline.

| Loop | turns at once | vs call, n = 3 | n = 16 | n = 64 | n = 1000 | vs free, n = 1000 |
|---|---|---|---|---|---|---|
| int_level | 32 | 0.92 | 0.96 | 1.73 | 24.25 | 1.01 |
| int_rounds | 8 | 1.00 | 1.59 | 3.03 | 3.97 | 0.87 |
| fp_bits | 8 | 0.95 | 2.44 | 3.33 | 2.59 | 0.30 |
| fp_blend | 8 | 0.94 | 1.00 | 2.38 | 4.20 | 0.95 |
| fp_curve | 4 | 0.96 | 2.84 | 5.58 | 5.00 | 0.83 |
| fp_dot | 8 | 0.85 | 1.40 | 2.08 | 1.70 | 2.00 |
| out_turned | 8 | 0.96 | 1.87 | 3.71 | 4.84 | 1.37 |
| own_turned | 8 | 0.83 | 1.47 | 3.03 | 3.72 | 1.30 |
| out_spread (sret) | 32 | 0.83 | 0.96 | 1.31 | 3.18 | 0.24 |
| mat_inv4 (4x4 f64) | 8 | 0.99 | 1.10 | 1.15 | 1.07 | 1.07 |
| own_inv4 (4x4 f64) | 8 | 0.98 | 1.10 | 1.15 | 1.06 | 1.06 |
| *refused:* mat_mul4 (4x4 f32) | 8 | 0.84 | 0.37 | 0.21 | 0.45 | 0.18 |
| *refused:* mat_inv2 | 32 | 0.83 | 0.87 | 0.92 | 0.78 | 0.61 |

Three turns cost up to 17 % more, which is the test in front of the kernel. The "free" column does not happen by itself in the pipeline: the survey runs
after LLVM's inliner, so a function that was inlined is no longer a call there.

`mat_inv2` looked cheaper by its count of steps and was slower. LLVM packs such functions into vectors by itself. So if a turn stores 16 or more
adjacent bytes of results, the block must now need a third of the steps instead of two thirds. **This factor rests on two loops only.**

## Tests

| Suite | Result |
|---|---|
| `test_evis_summary_engine_wiring.py` | 22 of 22 |
| `test_evis_blackboard_router.py` | 49 of 49 |
| `test_evis_e2_adapters.py` | 51 of 51 |
| `test_imports.py` | OK |

- The four SW-4 mutants are refused with a reason: hidden global write, recursive or cyclic function, NaN bits that somebody looks at, function that may
  panic. Also refused: summaries with one wrong word, and turns with a wrong constant, a missing element or two swapped elements.
- The library with the wiring builds without a warning under `-Wall -Wextra -Werror`. ASan and UBSan report nothing on these loops.
- The adapter suite failed once near the end (2 errors), because the new cost rule was also asked about loops without calls. That is fixed, and my own
  suite and the adapter suite ran again afterwards.
- Not run: Dev-84, the older suites (as told), and anything on real crates.

## For WG-G.1

**Engine A.** All texts are in `WIRING` in `tools/test_evis_summary_engine_wiring.py`, as (old, new) pairs. Each old text occurs exactly once on this branch.

1. Move the block between `// >>>` and `// <<<` (`TurnHost`, `traceCallee`, `writesThrough`) from `evis_vec_callee_inline.cpp` to `evis_vec.h`, inside
   `evis::vec::detail`.
2. In `evis_vec_symbolic.cpp`:
   - put `struct Lent` in front of `Walker::call`, and let `call` use `detail::traceCallee` for all that is no intrinsic;
   - move `using Phis = ...` up to the line `// -- instructions`;
   - in `understand()` add `|| detail::writesThrough(I)` to `Writes`;
   - raise the limit of written bytes per turn from 64 to 128 (a 4x4 `f64` matrix has 128).
3. `build_evis.sh` finds the new file by itself. In the test, replace `WIRING` by an empty dict and drop `DECLARED`. If another track has changed one of these
   lines in the meantime, the test says which text it did not find.

**Plan format.** `seq_subset_scan` and `seq_varint_decode` have no place in `evis.plan.v1` yet. Until they have one, `seq.py` leaves these loops out and
says so in a note.

4. In `PLACES` in `tools/evis_opt/types.py`:
   `("evis_seq", "subset_scan"): (_LOW, "seq", "seq_subset_scan")` and `("evis_seq", "varint_decode"): (_LOW, "seq", "seq_varint_decode")`.
   In `tools/evis_opt/plan_schema.py` add both kinds to `KINDS["seq"]`. **Do not put them into `TIE_BREAK` alone:** `evis_plan.cpp` compares that list word
   for word with its own `kTieBreak` and then rejects every plan. The plugin side of both kinds is in the reports of WG-1 and WG-4b.
5. Move the four new fields of `FactBlackboard` from `blackboard.py` to `tools/evis_contract/types.py` and drop the subclass.
6. The surveys of WG-2 and WG-3 go to `C.surveyPath(Engine_Vec)` as their reports say. `vec.py` looks in `<survey>/vec/<family>`, then in `<survey>/<family>`.

**Worth doing in the prover** (not my files):

7. Sort operands by term id in `turns.OnZ3.call`, and let `strided_proofs.block` try the NaN lemmas. `vec.one_proof` does both now, but only for loops
   with calls. Without it the 4x4 inverse times out, with it the proof takes about 5 s.
8. Raise the stack in `proofs.py` from 1,016 to 4,088 bytes, as in `strided_proofs.py`.
9. Give the planners the parameters `summaries` and `blackboards`. Then `vec.following`, which replaces `planner.one_turn` while it runs, can go.

**To decide:** varint loops that store numbers (`decode_*`) cost 6 uops for a short input, and the arbiter allows 2. I left the number honest, so they are refused.

## What is open

- Planners for reductions, cold exits and moving outputs do not follow calls. Only `vec_lanes` does.
- Integer functions that shift a loop constant by odd amounts are not proved, inlined or not. `proofs.block_queries` does not say that the
  upper bits of such a constant are zero. With them set to zero the counterexamples go away, but some queries stay `unknown`.
- P1-05 of the Wave F review (size limit off for `vec_lanes`) is still open. It is about code size, not about wrong results.

## Files

New: `llvm-plugin/evis/evis_vec_callee_inline.cpp`, `tools/test_evis_summary_engine_wiring.py`, this report.
Changed: `tools/evis_contract/blackboard.py`, `tools/evis_contract/router.py`, `tools/evis_opt/_context.py`, `tools/evis_opt/adapters.py`,
`tools/evis_opt/hints.py`, `tools/evis_opt/seq.py`, `tools/evis_opt/vec.py`.

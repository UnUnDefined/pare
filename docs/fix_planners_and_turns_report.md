# Planner and turn hardening

Local branch `feat/fix-planners-and-turns`, based on `6483c9cf04ed`.

## Changes

- Cold-exit, dynout and reduction planning now report every selected survey loop. An empty `why` means a candidate was emitted. Plugin refusals, missing turns or processor samples, unusable blocks, missing entrances and failed proofs get reasons. Forced-width tests cover only loops that have a turn reference.
- Input errors stay with the affected loop. `TypeError`, `AttributeError` and `NameError` propagate from cost and proof code. A recursion failure on a shallow formula also propagates.
- Turn readers validate operand widths, backward references, byte-sized accesses, walker state and masks. Iterative traversal handles deep sums and concatenations. Loads can pick the correct byte range among streams sharing a root and stride. Signed integer conversion rounds once, and one-bit reversal is the identity.
- Byte classes check byte values and plugin table constraints. Decoding uses the validated rows, including when the caller supplied iterators.
- Dynout tracks runtime backoff only for expansions with a nonconstant predicate. It prices short exits, inline code, copy helpers and optional wide copies separately. Rows record the relevant environment switch. The cost model estimates code size and work.

## Verification

All **220 requested tests passed** with zero failures, errors or skips. Each suite ran separately under the two-slot gate in WSL with Python 3.12.16 and rustc 1.99.0-nightly (`d453bdd8f`).

| Suite | Passed | Seconds |
| --- | ---: | ---: |
| `test_evis_planners_hardening.py` | 54/54 | 281.584 |
| `test_evis_vec_reduce.py` | 23/23 | 170.280 |
| `test_evis_vec_dynout.py` | 67/67 | 463.316 |
| `test_evis_vec_coldexit.py` | 76/76 | 215.532 |

```bash
export PATH=/home/micah/envs/simd-bridge/bin:/home/micah/.cargo/bin:$PATH
export RUSTUP_TOOLCHAIN=nightly-2026-08-15-x86_64-unknown-linux-gnu
export PYTHONDONTWRITEBYTECODE=1 EVIS_NO_PROOF_CACHE=1 TMPDIR="$PWD/target"
for suite in planners_hardening vec_reduce vec_dynout vec_coldexit; do
    python3 tools/evis_slot.py --slots 2 -- /home/micah/envs/simd-bridge/bin/python3 -B "tools/test_evis_${suite}.py" || exit 1
done
```

A separate audit matched all 32 fixture loops by function and header, including duplicates. The saved plans contained 7 candidates and the other 25 rows had reasons. All three plans passed schema verification and the proof IDs matched the saved evidence. The walker `Rules` and `Turns` classes also passed 10/10.

The hardening suite checked backoff against lowered LLVM IR and estimated inline growth against eight compiled functions. Estimates ranged from 0.64× to 2.75× actual growth. The largest ratio was `moves` at 132 estimated bytes versus 48 measured.

## Separate baseline issue

Two tests from the handoff log in `test_evis_summary_engine_wiring.py` still fail with default settings on both the baseline and this branch. `Callees.test_from_the_survey_to_the_plan` and `Callees.test_matrices` expect `mat_inv2` to be absent. The walker offers an eight-lane candidate. Both tests pass with `EVIS_WALKER=0` as a diagnostic. The requested suites used the default walker setting. Walker selection policy and those tests were outside the allowed edits.

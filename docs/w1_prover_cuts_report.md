# W1: prover cuts

Branch `feat/w1-prover-cuts`, on top of `1ff9490`. Five changes that let the two solvers finish where they used to run out of time. `unsat` still needs Bitwuzla and Z3, for
every query and every lemma. Not pushed.

## Files, and a path that did not match

The brief lists `fp_lemmas.py`, `blackboard.py` and `float_laws.py` under `tools/pare_opt_x86_ext/`. They are not there. The functions it names (`spelled`, `ieee`, `lemmas`) are in
`tools/evis_contract/` and `tools/pare_contract/`, so I changed those files:

| File | Change |
|---|---|
| `tools/evis_contract/fp_lemmas.py` | x * 1.0 is x |
| `tools/pare_contract/float_laws.py` | states the lemma, both encoders accept "copy" |
| `tools/pare_opt_x86_ext/turns.py` | "copy" in blocks, order of `equal` and `unordered` |
| `tools/pare_opt_x86_ext/proofs.py` | the splits, and cuts for all blocks |
| `tools/pare_opt_x86_ext/strided_proofs.py` | uses the shared split, its own copy is gone |
| `tools/pare_opt_x86_ext/cuts.py` | new |
| `tools/pare_x86_core/solver.py` | a model ends the search of the other solver |
| `tools/test_evis_vec_cuts.py` | new, 50 tests |

`tools/evis_contract/blackboard.py` needed no change: it takes the lemma names from `fp_lemmas.py`. There is a test for that. No other file was touched.

## What works now

Real loops from the open Dev-84 cache, old code and new:

| Loop | Before | Now |
|---|---|---|
| `pvrtc` 2bpp, block of 16 | Z3 has no answer for 8 of the first 9 queries (4 s each) | Proved, 6.2 s |
| `pvrtc` 2bpp, block of 32 | not tried | Proved, 12.1 s |
| `cgmath` h3, blocks of 4 and 8 | Bitwuzla has no answer, 11 s a query | Proved, 0.4 and 1.1 s in the solvers |
| `lzfse_compress` h73, entrance | `monotone` and `strict` for 2359: no answer in 10 s | 18 of 18, 0.7 s |
| `diff` h34, entrance as in `proofs.py` | `inside 1`: no answer from Bitwuzla in 10 s | 16 of 16, 0.6 s |
| `try_from` (41cab613 h2), entrance | `monotone 254 64`: no answer | Proved |

I also compared the verdicts of both trees with 6 s a query: the smallest block of 11 loops with products or float comparisons, and the entrance of 90 loops. Nothing that was proved
before is lost. Blocks went from 8 to 10 (one more was not reached in time by the old code), entrances from 86 to 88.

## How

**x * 1.0 is x.** Both solvers prove it with real rounding at 16, 32 and 64 bits, and x * -1.0 is -x with it. The lemma has a direction. The source may take x for x * 1.0, as LLVM does.
Machine code that multiplies where the source only copies makes a quiet NaN of a signaling one, so that is refused. For this reason the operation stays in the formula and is only
looked through where the bits of a NaN don't matter. If the turn looks at those bits, the lemma is off.

**Order.** The operands of `equal` and `unordered` are sorted by `(hash, get_id)`. Outside the loose tier the smaller number also goes first, or two spellings of the same operand could
change places on one side only.

**Cuts.** Every largest sum below 64 bits with a product of two unknowns gets a symbol, one for each polynomial and width. The lemmas say that each sum is its polynomial. If any of them
is not `unsat` in both solvers, no cut is used. If the reduced query is not proved, the original one is asked and its answer counts. Names are chosen so that no symbol in the queries
begins with them. How the polynomial is found needs no trust.

**Splits.** `monotone`, `strict` and `exact` became `split`, `fits`, `share`, `least`, `monotone` and `strict`. `inside k` is now the version that `strided_proofs` had, in one place for
everybody, with the module's own `MOST`, which is what `most(turn)` picks. Tests put the lemmas back together with an unknown function in the place of each product, and both solvers
confirm that the old claims follow.

**Fail-fast.** When one solver has a model, the other one stops searching and only checks that model. So `sat` and `sat` still means that both agree. If the check fails, the search goes on
as before. With the old code a `cgmath` query that Z3 refutes in 0.2 s took 11 s, because
Bitwuzla used up its 10 s. One-byte mutants of the same block now take between 0.2 and 1.2 s a query, with `sat` from both. No process is left behind, and no text of a query changed because of it.

## Tests

All behind `tools/evis_slot.py --slots 2`, split by class and run side by side.

| Suite | Result |
|---|---|
| `test_evis_vec_cuts.py` | 50 of 50 (without the proof cache) |
| `test_evis_vec_plugin.py` | 29 of 29 |
| `test_evis_vec_walker.py` | 35 of 35 |
| `test_evis_vec_coldexit.py` | 76 of 76 |
| `test_evis_vec_fmuladd.py` | 14 of 14 |
| `test_pare_opt_x86_ext.py` | 15 of 16, **1 red, old** |
| `test_pare_x86_core.py` | 39 of 39 |
| `test_evis_fast_solver.py` | 43 of 43 |
| `test_evis_tcb_h2a_soundness.py` | 25 of 25 |
| `test_evis_h1_soundness.py` | 18 of 18 |

Not asked for, but they use the changed files: strided 39 of 39, blackboard router 49 of 49, blackboard wiring 45 of 45, p11b pool 34 of 34, reduce 23 of 23, dynout 67 of 67,
bitops 45 of 45, float laws 30 of 31 (**1 red, because of this change**).

**The two red tests**

1. `test_pare_opt_x86_ext.py Sanitized.test_the_plugin_is_clean` is red on `1ff9490` too, with the same message, twice on each side. It tests the C++ plugin, which I did not touch.
2. `test_pare_float_laws.py Lemmas.test_trust_is_said` is red because of this change. It says that x * 1.0 == x needs real rounding ("two encoders"). With the lemma it is
   "structural". The file is not mine to change. The fix is that one word in line 1052.

**Mutants of the prover.** I broke the prover in 21 places, one at a time. The new tests notice 20. The one that they miss changes nothing: without "far x is below 2^63" in `no wrap`,
`inside k` itself fails for the same steps.

## Open

- **`pvrtc` 4bpp is still not proved.** Three of its four colours are. For the last one the code multiplies bytes in lanes of 16 bits, and the source has 8 bits. A cut does not
  connect two widths. It would need sums that are cut off to be brought to one width first.
- `count 0` of `work_bspline` and `count 5` of `WireFormat::parse` still have no answer from Z3, as before.
- All proofs of this package are new once, because the files they depend on have changed.
- Dev-84 was not run, and no program was timed.

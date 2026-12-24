# Wave F, Track 1: reductions in the vector engine

Sums, xor, or, and, minima and maxima of whole numbers can now run W lanes at a time. The code finds these loops, proves them from the
contract down to the machine code, and lowers them. It is not wired into `libevis.so` yet. That is F.1, and the steps are at the end.

| | |
|---|---|
| Operations | add, xor, or, and, umin, umax, smin, smax at 8, 16, 32 and 64 bits |
| Test loops proved, lowered and run | 96 of 96 (8 operations x 4 widths x plain, conditional, with a store), and 15 of 15 other shapes |
| Real code | 18 reductions in 300 modules of the Rust toolchain's own library, all 18 proved and lowered |
| Solvers | Bitwuzla and Z3 both say `unsat` to every obligation |
| Never accepted | floating-point sums, and any loop that data can end |

The gain is in conditional minima and maxima, which LLVM leaves scalar. Plain sums and most conditional ones it vectorizes itself, and the
planner leaves those alone. So expect few loops: in the library above, 3 of 18 are left for us.

## What a loop has to look like

`phi' = op(phi, element)`, or the same behind a condition, written as `select` or as a branch. On the way that leaves the phi alone the element
is the identity. A loop may have up to four reductions, may write in the same turn, and may count up, down, or in 32 bits. `acc - x` is taken
as a sum of `-x`.

Refused, each with its reason in the survey: `x - acc`, products, division, floating point with or without fast-math flags, a store, address,
exit or other carried value that sees a reduction, a fifth reduction, and an exit that depends on data.

## The proofs

| | What is proved | Where |
|---|---|---|
| R0 | A turn of the layer 1 contract is `op(phi, element)` for each reduction, and does the rest as the plugin says. The same turn, done twice with other numbers in the reductions, has the same exits, stores and other carried values. No exit depends on data. | `reduce_proofs.check` |
| R1 | The operation is associative and commutative and has this identity, at this width | `laws` |
| R2 | The machine code of a block does `lane = op(lane, element of its turn)` and reads and writes nothing else | `block` |
| R3 | The machine code behind the loop is `op(.. op(init, lane 0) .., lane W-1)` | `fold` |
| R4 | After any number of blocks of any W, the fold is what the loop has after as many turns | `induction` |

The conditions in front of the loop and the order of turns use the proofs that `proofs.py` already had.

R3 needed an extra step. Neither solver can tell in time that 32 lanes in one order are the same as in another. So the lanes are first paired
in the order that LLVM uses. The two pairing rules hold for any number of lanes, and both solvers prove them again with every fold. The slowest
folds had no answer after 40 s, and now take under 5 s.

Not proved, only tested, as in the rest of this engine: that LLVM compiles block and fold in their place as it does alone, the branches around
them, and LLVM's own answers about which pointers are apart.

## Tests

`tools/test_evis_vec_reduce.py`, 23 tests, run twice without a failure. Both times no proof was taken from a cache.
One slot each, that is 65 s for one half and 171 s for the other.

- Every loop is compiled with the real `opt` and `llc`, proved, lowered and run against a scalar oracle, at the lengths 0, 1, 7, 8, 15, 16, 31,
  32, 33, 63, 64, 65 and 257. The data are 0, the least and the largest numbers, mixtures of them, and random ones. The arrays end at a page that
  may not be touched, so an access past the end stops the test.
- A counter in the fast loop shows that it runs exactly as many blocks as it should.
- What a turn reads and what it writes may overlap, at 29 distances: the result is that of the scalar loop.
- All 4, 8, 16 and 32 lane versions that fit in a register, for all operations and widths.
- Both solvers say `sat` for: subtraction and division (up to 32 bits) as an operation, 0 as the identity of and, smin, smax and umin, a fold without its last
  lane, a fold or a block of another operation, a turn whose store sees the reduction, a turn that does another operation.
- Refused outright: `fadd` with and without flags, two early exits, 11 other loops, changed plans, claims with something wrong in them, and
  instructions outside the table.
- `reduce_isa.py`: 476 forms of 29 instructions agree with this processor, all 29 rules agree in both solvers with the ones already in use,
  83 lines agree with x86-model, and it refuses a wrong claim for each. Six rules with a mistake are all caught.
- `tools/test_imports.py` passes. The C++ file compiles without a warning.

## Speed

Nanoseconds for a call from Python, least of 60 rounds, on a busy machine. About 285 to 320 of them are the call itself.

| Loop | 64 elements | 256 | 4096 |
|---|---|---|---|
| conditional umin, 16 bits: LLVM -O3 / ours | 334 / 325 | 402 / 324 | 1667 / 451 |
| conditional smax, 32 bits: LLVM -O3 / ours | 341 / 322 | 415 / 334 | 1694 / 597 |
| the four others, which LLVM vectorizes too | same | same | same, the one with a store 3 to 6% slower with ours |

Without the call that is about ten and five times for 4096 elements. The four others were forced for this test; the planner does not take them.
These are a first look, not a benchmark. No workload of the corpus was
measured.

## Differences from the blueprint

1. `VPHMINPOSUW` was not on the list, but LLVM uses it for minima and maxima of 8 and 16 bits. It has a rule now, proved against its
   definition by both solvers and checked like the others. It is the only one that the executor lacked.
2. The survey goes to `<survey>/reduce/`. In the usual folder the older planner would take these blocks for its own.
3. `lowerReduce` derives the turn again before it changes anything. If the turn is another one by then, the loop stays as it is.
4. The sample of a fold loads its vectors as volatile. Otherwise LLVM splits the load, and the code proved is not the code of the program.
5. The fast loop always leaves the last turn to the loop as it was. Values used after the loop come from there.
6. The rules for minima, maxima, comparisons and blends come from `ifconv_isa.py`, which had them already.

## Limits

- No table lookups, no elements with gaps (Track 2), no state at fixed addresses, no "last value" phis.
- The blueprint counts 24 refused loops in the Dev corpus with "a sum or state carried along". They were not looked at again here.
- Costs are counted instructions. An alias check is taken as 4, the guard as 9 like for the other vector blocks.

## For F.1

1. `build_evis.sh`: add `evis/evis_vec_reduce.cpp` to the sources and to `VEC_KEY`. Without the key, a change in this file does not make old plans
   invalid.
2. `evis_vec.cpp`: declare `surveyReduce`, `prepareReduce` and `lowerReduce` in `evis::vec::detail`. Entries of kind `vec_lanes` with
   `reductions` go to them, all others stay with `evis_vec_symbolic.cpp`. `WIRING` in the test file is this code, and the tests run it.
3. `planner.py` or `evis_opt/plan.py`: call `reduce_planner.make(contracts, survey)` and give its candidates to the arbiter. They are ordinary
   `evis_vec:lanes` candidates, and `plan_schema.py` takes them as it is.
4. `machine.py`, `meaning.py`: fold in `reduce_isa.py`. `meaning.formal` needs a line of its own for `vphminposuw`, see `reduce_isa.lines`.
5. Remove `WIRING` from the test once the library does this itself.

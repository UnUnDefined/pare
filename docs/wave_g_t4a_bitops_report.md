# Wave G, Track 4a: bit operations, saturation and constant division in the vector engine, and a gate for `seq_limbs`

Engine A can now lower `bitreverse`, `ctlz`, `cttz`, saturating sums and differences, and division and modulo by a constant. Until now one such
operation made it refuse the whole loop. The arbiter now accepts the `num_bigint` shape at 1.826x. Neither is wired into `libevis.so` yet. That is
WG-G.1, and the steps are at the end. The tests already run the real library with exactly these edits made to a copy.

| | |
|---|---|
| Operations | 11: `bitreverse`, `ctlz`, `cttz`, `{u,s}{add,sub}_sat` at 8, 16, 32, 64 bits; `udiv`, `urem`, `sdiv`, `srem` at 8, 16, 32 bits |
| Machine code proved for all inputs | 389 samples, 128 and 256 bit vectors, `unsat` from both Bitwuzla and Z3 |
| Rust loops proved, lowered, run | 66 of 66, 1954 queries `unsat` in both solvers |
| Refused, always | divisor 0, signed division by -1, 64-bit division, divisors that are not constant, odd sizes |
| Not measured | Dev-84 and any other real program |

**What to expect.** LLVM already vectorizes simple loops with these operations, and the planner leaves those alone. The tests force them. The gain is
in loops that LLVM leaves scalar and that Engine A refused because of one operation. How many of those the corpus has was not counted here.

## The proofs

| | What is proved | Where |
|---|---|---|
| D0 | The formula with the multiplier is `x / d` or `x % d`, for all `2^W` values of x | `theorem` |
| D1 | The bytes that `opt` and `llc` made do, in every lane, what the operation means, and read and write nothing else | `sample` |
| D2 | "x / d" in D0 is also what the solvers call `bvudiv`, `bvurem`, `bvsdiv`, `bvsrem` | `operator` |

The multiplier generator is not trusted. The plugin takes LLVM's, the proof computes its own, and D1 only holds if the machine code matches the formula
that D0 has proved. No divisor is written down anywhere outside the tests: 60 divisors chosen by chance or at the ends of the range also pass.

At 8 bits, and for powers of two, D0 asks the solvers about their own operator directly. At 16 and 32 bits that is too hard, so the quotient is defined by
Euclid (`x = q * d + r`, `r < d`) and the proof is a chain of about eight lemmas. D2 then ties Euclid back to the operator:

- 16 bits: the formula against the operator, for every divisor of the list.
- 32 bits: `bvudiv` and `bvurem` against Euclid, for every divisor of the list. The slowest one is 255, about 50 s. `bvsdiv` and `bvsrem` are then the
  same on `|x|` and `|d|` with a sign, also for every divisor.

D1 disassembles the bytes with `iced-x86` and runs them through the executor of this repository. Its rules for the instructions are what is compared with a second
formulation (both solvers), with this processor and with x86-model.

**Tested, not proved:** that LLVM compiles a block inside a loop as it does alone (as in the rest of this engine), vectors that are smaller or larger than
a register, and x86-model, which was compared on chosen numbers for 84 lines and not for all inputs.

## Wrong versions

Both solvers answer `sat` for each, and the input they find gives the wrong result on this processor.

| Mistake | Example |
|---|---|
| `M + 1` for `x / 57`, 32 bits | 4286412197 gives 75200214 instead of 75200213 |
| `M + 1` for `x / 10000`, 32 bits | 3208839999 gives 320884 instead of 320883 |
| `ctlz8(0) = 7` | 0 gives 7 instead of 8 |
| `sadd_sat` that wraps, 8, 16, 32 bits | `INT_MAX + 1` gives `INT_MIN` |
| Also | `M + 1` at 16 bits for 57 and 10000, a shift one too far, two swapped table entries, a wrong mask |

## The arbiter

- `STEADY_NESTED_OUTLINED = 1.75` holds only if the loop is nested, the kernel is a function of its own, data does not end the loop, and
  `short_exit_uops` is known and at most 2. Everything else in a nest still needs 2.0.
- `seq_limbs` with the numbers from `adapters.py` (46/8 uops against 10.5) is 1.826x and passes all five gates in a nest. Inline, with a data-dependent
  exit, with `short_exit_uops` of 3 or unknown, it is still refused.
- `seq_subset_scan`, `seq_varint_decode`, `vec_dynout` and `vec_dyn_copy` test the length first, so they need `short_exit_uops <= 2` and no peeled
  turns. The scan must be outlined and skip at least 10 bytes (`range`, `eq1`, `eq2`, `eq3`, `sign`) or 32 (any other class). The other three may have an
  entry of at most 12 uops if data can end the loop.

These are gates only. No timing of `num_bigint` was done in this track, so the 93.8% of instructions is the blueprint's number.

## Tests

`tools/test_evis_vec_bitops.py`, 42 tests in 20 classes, run twice without a failure, each time with an empty proof folder. Each run is about 7.5 minutes of
one CPU slot, split into 11 parts that may run side by side. The arbiter was corrected once after the first run, and its tests ran twice after that.

- Operations on one number, and divisions: every input at 8 and 16 bits. Saturation: every pair at 8 bits. All else: the ends, powers of two and random
  numbers.
- Loops at 13 lengths from 0 to 200, against LLVM's version, and those with one operation against plain integers too. The arrays end or begin at a page that
  may not be touched. Two of the loops have a saturated count as their end.
- 77 instructions: a second formulation of each agrees with the executor's rule in both solvers. 52,992 runs of 1,152 forms agree with this processor, and
  x86-model agrees on 84 lines and refuses a wrong claim for each. Eight rules with a mistake are all caught.
- The plugin under ASan and UBSan: samples, refusals, survey and lowering are clean. No warning under `-Wall -Wextra -Werror`.
- WD-01: every operand is frozen before its first use, and nothing uses it without the freeze.
- `test_evis_arbiter_cli.py`: 62 of 62, none skipped. Its two end-to-end tests need the proofs of the older kernels, so
  `tools/pare_opt_x86/proofs.py --no-model` ran once in this checkout. `test_evis_e2_adapters.py`: 50 of 50. `test_imports.py` passes.

## Instructions, against LLVM's own AVX2 code

Counted with loads, stores and constants, for 373 samples: 50 need fewer instructions than LLVM's, 26 need more, 297 the same. No time was measured.

| 256 bits | Ours | LLVM | | 256 bits | Ours | LLVM |
|---|---|---|---|---|---|---|
| `ctlz` 16 / 32 / 64 | 14 / 16 / 18 | 16 / 21 / 27 | | `udiv` 8 by 7 / 57 / 255 | 9 / 9 / 9 | 17 / 14 / **4** |
| `cttz` 16 / 32 / 64 | 14 / 16 / 18 | 16 / 19 / **15** | | `urem` 8 by 7 / 57 / 255 | 14 / 13 / 13 | 21 / 20 / **5** |
| `sadd_sat`, `ssub_sat` 32 | 11 | **10** | | `sdiv` 8 by 3 / 7 / -128 | 15 / 15 / 8 | **13** / 19 / **4** |
| `bitreverse`, all widths | 11 or 12 | the same | | division at 16 and 32 bits | the same | the same |

The 26 that need more: 21 divisions at 8 bits (by 3, -3, 5, 10, 35, 57, 255 and -128, 15 of them in 128-bit vectors), signed saturation at 32 bits, and
`cttz` at 64 bits.

## Differences from the blueprint

1. `bitreverse` is 6 instructions at 8 bits and 7 at wider ones, not 5: the two halves of a byte need a shift and two masks.
2. `ctlz` and `cttz` merge by minimum, not by compare and blend. Each half byte says where its first one would be, and the least answer wins.
3. Signed division by -1 is always refused, even if `INT_MIN` could be ruled out. InstCombine turns `x / -1` into `0 - x` before we see it.
4. The 16-bit product uses the `pmulh` intrinsics. Written as a wide product, InstCombine merges it with the next shift and `vpmulhw` is lost.
5. All 77 instructions had a rule in the executor already. `bitops_isa.py` is a second, independent formulation of them, and `install()` only adds the 11
   operations to `turns.Turn`.

## For WG-G.1

1. `evis_vec.cpp` and `evis_vec_symbolic.cpp`: make the edits in `GLUE` in the test file, word for word. They add the 11 operations to `Op`, `Names`, the bounds,
   `Walker` and `Maker`, and call `bitopsSamples` in `evis-vec-kernels`. The order of `Op` has to stay that of `BitopKind`.
2. `evis_vec.h`: move `BitopKind`, `BitopsOp` and the three declarations there (`DECLARED` in the test) and delete them from `evis_vec_bitops.cpp`.
   `build_evis.sh` needs nothing, it finds the new file by itself.
3. `turns.py`: call `bitops_isa.compute` in `Turn.compute` for the 11 operations. Until then every process that proves turns has to call
   `bitops_isa.install()`.
4. `proofs.py`: add `bitops_isa.py` and `bitops_proofs.py` to `HERE`. **Do not skip this:** without it, an edit in these files does not make old
   proofs of loops invalid. `HERE` is a default argument of `remembered` and is bound when the file is loaded, so change it in place.
   The test sets `EVIS_NO_PROOF_CACHE=1` for this reason and can stop doing so afterwards.
5. The four new kinds: add them to `types.PLACES`, `plan_schema.KINDS`, `plan_schema.TIE_BREAK` and `kTieBreak` in `evis_plan.cpp`. The plugin compares the last two
   word for word, so both change in one commit. The arbiter works before and after. The test patches `PLACES` with `WAVE_G`, which can then go.
6. `seq_subset_scan` has to put its class into `params["class"]` and set `idle_bytes`, `outlined=True` and `short_exit_uops=2`. Without a class it needs
   32 bytes, and without `idle_bytes` it is refused.
7. Then measure Dev-84. That is the first number that says what this is worth.

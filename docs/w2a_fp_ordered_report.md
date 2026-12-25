# Wave 2A: floating-point sums that keep their order

Date: 2026-12-25. Branch `feat/w2a-fp-ordered`, based on `86db0d9`. Engine A of `libevis.so`, its prover and its cost model.

## Verdict

**Loops like `sum += ((a[i] - b[i]) / s[i])^2` now run in lanes, with the additions in the order of the source. On my own test loops that
is 1.8 to 2.9 times as fast. The result is the same bit for bit, and both solvers prove it on the machine code of the block.**

Read this before quoting the numbers:

- **These are 12 loops that I wrote for this.** I have not run Dev-84, any blind split, or the 12 crates that the blueprint names. How many
  real loops gain from this is not known.
- **What pays is a division, a square root or a long body.** The blueprint expected three operations or several sums to be enough. That
  did not hold: `(a - b)^2` runs at 1.00x and four cheap sums at 0.86x to 1.02x. The planner rejects all of these, as it does `sum += a[i]`.
- **A plain dot product `a[i] * b[i]` is refused** even if the cost model is switched off. LLVM swaps the two operands of the
  multiplication there, so another one of two NaNs comes out, and the proof is about every bit. Nothing is lost: it would run at 0.99x.
- **C code needs `#pragma STDC FP_CONTRACT OFF`** (or no multiplication right in front of the sum). clang makes `fma(x, y, sum)` of
  `sum += x * y` by default. There the product is not a number of its own, so the loop is refused. rustc never does that.

## What it does

`phi = fadd(phi, x)`, `fsub(phi, x)` or `fmul(phi, x)` for `float` and `double`, in all turns or in some (`mask ? phi + x : phi`), up to four
of them in a loop, next to stores, integer sums and exits that depend on data. `x` must not depend on any carried value.

A block computes `x` for 4 (`double`) or 8 (`float`) turns at once. Then the lanes go into the one sum, lane 0 first. This is the block
of `((a - b) / s)^2`:

```
vmovupd (%rdi,%rax,8), %ymm0          vaddsd       %xmm0, %xmm1, %xmm1       lane 0
vsubpd  (%rsi,%rax,8), %ymm0, %ymm0   vshufpd      $1, %xmm0, %xmm0, %xmm2
vdivpd  (%rdx,%rax,8), %ymm0, %ymm0   vaddsd       %xmm2, %xmm1, %xmm1       lane 1
vmulpd  %ymm0, %ymm0, %ymm0           vextractf128 $1, %ymm0, %xmm0
                                      vaddsd       %xmm0, %xmm1, %xmm1       lane 2
                                      vshufpd      $1, %xmm0, %xmm0, %xmm0
                                      vaddsd       %xmm0, %xmm1, %xmm1       lane 3
```

- **The sum is one number, not a vector.** It begins with the number of the program, and what the block leaves is what the scalar loop goes
  on with. There is nothing to add up at the end.
- **A turn that does not count leaves the sum alone.** Adding `-0.0` instead would be cheaper, but makes a quiet NaN of a signaling one. A
  test holds that.
- **Several sums go lane by lane**, so that fewer registers are needed.
- **Short loops** leave after one compare and one jump, with no `ymm` register before it and no `vzeroupper` on the way. A test follows the
  jumps in the machine code of all 12 loops.
- The turn text says `"op": "fadd_ordered"` (or `fsub_ordered`, `fmul_ordered`) and `"strict_order": true`. The plan is
  `kind = "vec_lanes"` with `"fp_ordered": true`. Turn texts of all other loops are the same as before.

## The proof

`reduce_proofs.in_order` says what a block has to leave: `op(.. op(op(sum, x0), x1) .., xW-1)`. The operations are functions without a
meaning (`ieee_fadd_64_64_64` and so on): the solvers know that equal bits give equal bits, and nothing else. No law, no lemma that
`x + y` is `y + x`, no NaN taken for another NaN. The evidence of each block says `{"nan": "bit for bit", "lemmas": []}`.

With a mask, one question has a symbol for each of its W bits, so one `unsat` is about all 2^W masks. A test checks that each of them is possible.

| Wrong block | Bitwuzla, Z3 |
|---|---|
| Lanes added in pairs, `(x0 + x1) + (x2 + x3)` | sat, sat |
| Lane 3 before lane 0 | sat, sat |
| The sum behind its lane, `x + sum` | sat, sat |
| Turns that do not count are added, mask inverted, mask of the neighbour | sat, sat |
| One changed byte of machine code: other operation, other lane, other register | sat, sat |
| Any one byte changed, 67 places | 21 sat, sat; 40 refused before any solver; 6 mean the same |
| `sum += a[i]` | refused by the survey, and by the price if it had a block |

WD-01 holds for these loops too. Loads without `!noundef` are fine, because the block freezes them once for all uses. `undef` in the turn,
a `range` without `noundef`, and a block with a load that is not frozen are refused. No fast-math flag of the program gets into the lanes.

### What is not proved

The proof is about a sample: the block, compiled by itself. That LLVM compiles it the same way inside the loop has never been proved for any
engine (`not_proved_here` in the evidence). Here this matters in one way. **LLVM's code generator treats `x + y` and `y + x` as equal, and
may change the places in the final code. Then another one of two NaNs comes out. No number changes.** It does so in scalar code too: LLVM's
own loop of `polynomial64` leaves another NaN than the source.

I ran each loop on 510 inputs, many of them with NaNs. Every block that is proved gave exactly the bits of the source. The other ones differed
only in which NaN came out. Where the sample itself is swapped, both solvers say `sat` and there is no plan. That hits:

- `a[i] * b[i]` of two loads that nothing else uses,
- blocks that need more than eight vector registers, for example four sums over three shared numbers.

Accepting those needs the rule "any NaN for a NaN". LLVM itself works by that rule, but it is weaker than bit for bit, so I left it out.

## The price

The additions wait for each other in the block as they do in the loop. So what counts here is time, not the number of instructions.
`reduce_planner.waiting` compares the longest of three waits before and after: the chain of the sum, the divider, and everything else.
A masked loop gets no credit for work that only a turn needs that counts, because the loop jumps over it.

Cycles for each turn, 1000 turns, best of 3000 runs, on one performance core of the i9-14900K. On two others the gains were within 0.11 of these,
except in the last row at 50%, where the branch predictor decides (1.63x to 1.80x):

| Loop | LLVM | Lanes | Gain | Planned |
|---|---|---|---|---|
| `((a-b)/s)^2`, `double` | 4.04 | 2.08 | **1.94x** | yes |
| `sqrt(a*a + b*b)`, `double` | 6.03 | 3.07 | **1.96x** | yes |
| two divisions, `sum -= x`, `double` | 8.02 | 4.08 | **1.97x** | yes |
| two divisions, `product *= x`, `double` | 8.02 | 4.36 | **1.84x** | yes |
| two sums over one division | 4.04 | 2.16 | **1.87x** | yes |
| division, also stored / with an integer sum / with an early exit | 4.04 | 2.08 | **1.94x to 1.95x** | yes |
| `((a-b)/s) * (a/b)` and `((a/b)/s)^2`, `float` | 6.03 | 2.07 | **2.90x** | yes |
| masked, two divisions and a square root in every turn, 0, 50 and 100% kept | 14.33 | 7.23 | **1.98x** | yes |
| polynomial of degree 12 | 12.18 | 4.40 | **2.77x** | yes |
| `product *= x`, short body, `float` | 6.03 | 4.12 | 1.47x | no, just below the bar |
| `a*a`, `(a-b)^2` | 2.04 | 2.05 | 0.99x to 1.00x | no |
| masked, cheap body, `double` | 5.36 | 5.33 | 1.00x to 1.01x | no |
| masked, `product *= x`, `float` | 7.9 | 7.5 | 1.05x | no |
| four sums, cheap body | 4.05 to 4.17 | 4.08 | 0.99x to 1.02x | no |
| four sums, cheapest body | 2.55 | 2.98 | 0.86x | no |
| division only behind the mask, 0 / 50 / 100% kept | 1.3 / 9.9 / 18 | 5.5 | 0.24x / 1.8x / 3.3x | no |

The last row could win with a profile. Without one, 0.24x is too much to risk.

**The constants come from this one CPU**, where an addition takes two cycles in such a chain. With additions of four cycles, as on
older Intel cores, a loop with one `double` division gains less. I had no such machine to measure on.

## Tests

`tools/test_evis_vec_fp_ordered.py` has 36 tests, one of them only with `EVIS_TIMES=1`.

- **Real programs:** C through `evis-cc`, C++ through `evis-c++`, Rust through `evis rustc`, with the arbiter deciding. In each of them the
  plain sum and the dot product stay as they are.
- **Bits:** the lanes and LLVM's loop against an interpreter of the source that I wrote from the processor manual. Data with -0.0, denormal
  numbers, infinities, quiet and signaling NaNs, random bits, and `1.0 + 1e16 - 1e16 + 1.0`, which is 1.0 in order and 0.0 in pairs.
  Every array ends at a page that nobody may touch.
- **Sanitizers:** the plugin and the compiled loops with ASan and UBSan, 0 to 100 turns.

### Results

Release and ASan+UBSan builds: no warning with `-Wall -Wextra -Werror`. `nm -D --defined-only` shows `llvmGetPassPluginInfo` and nothing else.

| Suite | Result |
|---|---|
| `test_evis_vec_fp_ordered.py` | 36 of 36 |
| `test_evis_vec_reduce.py` | 23 of 23 |
| `test_evis_vec_walker.py` | 35 of 35 |
| `test_evis_vec_plugin.py` | 29 of 29 |
| `test_evis_vec_fmuladd.py` | 14 of 14 |
| `test_evis_walker_gaps.py` | 9 of 11, **2 red, as before** |
| `test_evis_cpp_fuzz_hardening.py`, Release and ASan | 54 of 54 |
| `test_evis_refusal_diagnostics.py` | 20 of 20 |

I also ran 25 other suites that use these files. 20 are green. Five have eight red tests between them: one in `walker_proofs`, one in
`p11a_planner`, and two each in `prover_hardening`, `wg_g1_integration` and `wg_g2_regressions`. **All ten red tests, those of
`walker_gaps` included, fail in the same way on `86db0d9`.**

`cpp_fuzz_hardening` needs the machine for itself. Its case `calls_again` has 5 s and takes 4.0 s with ASan, with this branch and with its
base. Next to other suites it can miss that limit, and here it did.

## Where I left the blueprint

- `FAddOrdered` and the other two are constants in `evis_vec_ir.h`, not enumerators, because `evis_vec.h` is frozen. A `static_assert` fails
  if somebody takes their numbers.
- There is a third operation, `fsub_ordered`. `sum - x` can leave another NaN than `sum + (-x)`.
- The recognizer is in `evis_vec_walker.cpp`. The formulas of `evis_vec_reduce.cpp` know no floating-point numbers, so only its comment changed. It
  still refuses all of these loops, and `FAddReassoc` with them.
- `reduce_isa.py` and `tools/evis_opt/vec.py` needed no change. All instructions had a model already, and `vec.py` passes the entry on.
- Also refused: two additions into one sum in a turn, a sum that is the second operand, and a sum that an address, a branch or a store looks at.

## Open

1. Which of the 12 crates have such loops, and what Dev-84 says.
2. Whether "any NaN for a NaN" is good enough. It would open dot products with a division next to them, and wide bodies.
3. A profile for masked loops whose work is all behind the mask.

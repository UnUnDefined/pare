# Layer 1: exact floating-point laws

Track 2, branch `feat/p2-float-laws`, based on `020c878`. New files: `tools/pare_contract/float_laws.py`, `tools/test_pare_float_laws.py`, this report. No existing file was changed. Not pushed.

## Result

| Share of executed instructions explained | Before | Now |
|---|---|---|
| nalgebra workload | 0.0% | **56.9%** (46.0 identified, 10.9 composed) |
| glam workload | 0.0% | **0.0%** |

- **nalgebra:** the axpy, map, max search and row loops are proved bit for bit. Not explained: the big outer loop (27.1%), whose existing self-check does not finish within 30 s, and loops with long bounds checks (16.0%).
- **glam:** all 16 results of `DMat4::inverse` (44.5% of the time) have a proved bit-exact formula. They do not count, because each has 13 or 14 kinds of operations and the integer side allows 4. I kept that limit. Another 54.8% has no complete contract.
- **Not a blind number.** The first run on this code gave 46.0% and 0.0%. It also had a mistake of mine: outer loops were scored without the contracts of their inner loops. I then added the claim for loops around loops, which gives the 56.9%.
- **No false claim is known to have got through.** Of 5,137 deliberately damaged claims, 274 were accepted, and an independent exact calculation finds none of those wrong. It is not a perfect judge, see Tests.

"Before" is what the existing plug-ins say about the same contracts, scored by `runtime_bench.score`. Coverage matches the published 100.0% and 44.5%.

## What is proved

Both Bitwuzla and Z3 have to refute every claim. Each has its own encoder, and the two share only the reader that checks widths.

| Claim | Says |
|---|---|
| `FloatLaw` | Everything a region does, as formulas: how carried values move, what is stored, when it leaves, what it returns |
| `FloatNest` | The same for a region that runs others, with a proved claim about each of them |
| `FloatIdentity` | One node equals a formula |
| `FloatDeadGuard` | A condition never goes the other way, by induction over the loop if needed |
| `FloatEqual` | Two formulas are equal for all inputs |

- **Equal means equal bits**, including both zeros, infinities and subnormals. The one exception is the one LLVM has: a NaN that comes out of arithmetic has no fixed sign or payload. A NaN that was loaded, negated or copied keeps its bits.
- **Order:** `order_sensitive` is True for every sum, product or fused chain, unless each operation carries both `reassoc` and `nsz`. It is also True if a turn may read or overwrite what another turn stored. The checker works it out from the proved formula, so a claim cannot hide it by spelling the sum another way.
- **Fast-math flags** are never used to prove anything.

## The false laws you listed

All refused for f32 and f64, each with an input on which exact arithmetic sees the difference:

| Law | Answer |
|---|---|
| `(a + b) + c == a + (b + c)` | refused |
| `fma(a, b, c) == a * b + c`, both directions, also inside a compiled dot product | refused |
| `x + 0.0 == x` | refused, fails for -0.0 |
| `x * 0.0 == 0.0` | refused, also when x is a number |
| `x == x` | refused; proved if x is not a NaN |
| `x + (-0.0) == x` | refused, because a NaN may change its bits; **proved if x is not a NaN** |

In total 52 true laws are proved, 46 false ones are refused with a confirmed counterexample, and 4 are refused because LLVM leaves a choice open (for example which zero `minnum` returns). That includes sign tricks, `copysign`, power-of-two scaling, `min` and `max`, and `x * x < 0.0`.

## Real code

Different regions with floating point. "Identified" and "composed" count as explained. "Formula too long" has a proved law that is over the limit.

| Crate | Regions | Identified | Composed | Formula too long | No law | Explained | Loops explained |
|---|---|---|---|---|---|---|---|
| matrixmultiply | 35 | 21 | 6 | 8 | 0 | 77% | 20 of 20 |
| ndarray | 224 | 91 | 12 | 87 | 34 | 46% | 68 of 88 |
| RustFFT | 67 | 32 | 0 | 26 | 9 | 48% | 23 of 33 |
| statrs | 620 | 228 | 14 | 287 | 91 | 39% | 164 of 322 |
| tiny-skia | 304 | 105 | 2 | 150 | 47 | 35% | 37 of 76 |
| faer-rs (Val), every fifth region | 306 | 178 | 16 | 76 | 36 | 63% | 127 of 135 |

These count regions, not running time. `hound` and `claxon` have no floating point here. Libraries like `libm` show up in several crates.

- **faer-rs:** I could build only the `faer` folder, because the whole workspace needs a package that is not on this machine. That gives 2,784 loops, 2,014 complete, not the 3,493 and 2,669 of the earlier report. I changed nothing in the prover after seeing these results.
- **Laws refused by the checker:** 12. Eight look at the bits of a number that may be a computed NaN (`libm`'s `round`, `roundf` and `jn::yn`, tiny-skia's `roots_valid_t`), so refusing is right. Four ran out of time.
- **Conditions that never change:** 234 proved in the Train crates, 156 of them about floating-point numbers. 147 of the 234 guard a panic. Example: the overflow checks in tiny-skia's `Rect::round` can never fire after its clamp. Another 31 proposed ones were refused, mostly for lack of time.

## Tests

`python3 -B tools/test_pare_float_laws.py`: 16 tests, run twice on the final code, all passed, 36 s and 38 s with 3 workers.

- **Encoders:** 7,672 results of 274 operators, computed with exact fractions, match in both solvers. One wrong bit is noticed every time. Not covered: `frem`, `crc32c` and two saturating shifts.
- **Damaged claims:** operators, widths, signs, predicates, constants, lanes, order and inputs, in the claims and in the contracts. 282 in the suite, 4,855 in two runs over real crates.
- **How good the judge is:** for damage that the solvers refute, it sees the difference within 40 random inputs in about 70% of cases. For accepted claims in the last run and the suite I gave it 3,000 inputs. So it supports the solvers and does not replace them.
- **Two accepted changes I checked by hand,** because they looked wrong: a reordered sum in `roundeven` sits in a branch where it cannot matter, and one `fma(0.0, x, y)` equals `0.0 * x + y` because that product is exact.
- **Names removed:** one region in six, 408 in total. 393 give the same answer, none a different one, and 15 hit the time limit and were not compared.
- I did not run the existing Pare test suites, since no existing file changed.

## Solver times

All questions from the five Train crates:

| Solver | Rounding as | Proved | Median | Slowest | No answer in time |
|---|---|---|---|---|---|
| Bitwuzla | unknown function | 54,361 | 0.3 ms | 0.9 s | 0 |
| Z3 | unknown function | 54,358 | 1.4 ms | 5.0 s | 3 |
| Bitwuzla | real | 78 | 27 ms | 0.2 s | 2 |
| Z3 | real | 25 | 0.2 to 0.4 s | 3.1 s | **53** |

- Z3 is the bottleneck as soon as real rounding matters. Once it ran 15 s against a limit of 8 s.
- In faer-rs, 10 of 306 regions hit the limit of 30 s per region.
- The limits are wall-clock time, so a question close to one can go either way between runs. I saw this in 2 regions. It can lose a proof, never add a wrong one.

Limits per question: 5 s with rounding as an unknown function, 8 s with real rounding, 3 s for dead conditions. Nearly everything closes in the first form, because the claims keep the order and operations of the code.

## What it cannot do

- **Swapping operands:** `a + b == b + a` is true, but Z3 does not prove it in 8 s, so it is refused. Formulas keep the operand order of the code. `minimum` and `minimumnum` can be swapped.
- **Harder arithmetic:** anything that needs real f64 `fdiv`, `sqrt` or `fma` reasoning in Z3 will often time out. A timeout counts as refused.
- **`frem`** is an unknown function, since the solvers' remainder is a different operation.
- **Branchy code:** there is no floating-point version of the integer side's "cases". This is the main reason functions stay unexplained.
- **Nested loops** are always marked as order sensitive, even when the rows are independent.
- **Not described:** when a load happens, and the contract's separate view of a function as its caller sees it.
- **Trusted:** the plugin's extraction, LLVM's alias analysis (listed in `requires`), and default rounding with subnormals on.

## Merging into `hacks.py`

1. In `_judge`: `if type(candidate.claim) in float_laws.CLAIMS: return float_laws.verify_extra_claim(region, candidate)`, before the floating-point refusal.
2. Add `float_laws.CLAIMS` to `hacks.CLAIMS`.
3. Add `*float_laws.PLUGINS` to `hacks.everything()`.
4. In `census.verdict`, read `FloatLaw` like `Law` and `FloatNest` like `CompositionalLaw`.

`float_laws` imports `hacks`, so the import in `hacks.py` has to be inside the functions, and `from_words` needs the new claims too. I tried this on a scratch copy: the normal discovery then gives the same verdicts on the nalgebra and glam regions as above (without the big outer loop). `isa_cover` reports a `ValueError` on three of those regions, and it does so without my change as well.

## One slip

My first command left a stray `.git_probe` file in the worktree. I removed it before writing any code.

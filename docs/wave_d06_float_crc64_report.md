# Wave D, Track 6: float proof speed and CRC-64

Branch `feat/wd-float-crc64`, based on `be2e14e`. Not pushed. Changed: `float_laws.py`, `recognize.py`, `test_pare_float_laws.py`. New: `float_independent.py`, `test_pare_crc64_wd.py`, this report.

## Result

| | prev -> newest |
|---|---|
| Z3 timeouts on float questions, five crates | **76 -> 0** |
| Time for everything about floats, five crates | **1,049.0 s -> 468.8 s (2.24x)** |
| Z3 time on the 101 questions that needed real rounding | 268.1 s -> 3.8 s (71x) |
| Conditions proved never to change | 122 -> 160 |
| MSB-first CRC-64, one table | not found -> proved in both solvers |
| Correct CRC loops named and proved, `opt-level=3` | 79 of 79 |
| Wrong CRC loops accepted | 0 of 72 |
| Float claims refuted by a separate translator | **0 of 1,189** |

- **The 360x is real for single laws and does not carry over to the corpus.** `x + y == y + x` for f64 goes from no answer in 8 s to 7 ms. The five crates get 2.24x faster, because 99.8% of their float questions never needed real rounding.
- **Sorting operands was not what the timeouts needed.** They came from guards that ask "can this carried number become NaN or negative?". Stating when a result is a NaN, and which sign it has, closes them without computing any rounding.
- **MSB-first CRC-64 was never too hard for the solvers.** Wave C said they give up. No solver was ever asked: LLVM writes the table index in a form that our reader did not take. The fix is 16 lines.

## Floats: before and after

Same contracts and limits. Old and new code took turns on every region inside one job, because the machine is shared: two identical runs of the same code differed by up to 1.8x.

| Crate | Regions | Time | In the solvers | Z3 timeouts | Never-changing conditions proved |
|---|---|---|---|---|---|
| nalgebra | 152 | 259.6 s -> 111.2 s (2.33x) | 188.4 s -> 48.8 s (3.86x) | 42 -> 0 | 33 -> 54 |
| statrs | 459 | 307.1 s -> 169.0 s (1.82x) | 183.0 s -> 54.8 s (3.34x) | 34 -> 0 | 77 -> 94 |
| ndarray | 160 | 61.1 s -> 54.2 s (1.13x) | 30.8 s -> 28.9 s (1.07x) | 0 -> 0 | 8 -> 8 |
| faer-rs, every 5th | 274 | 400.8 s -> 114.5 s (3.50x) | 358.7 s -> 82.9 s (4.32x) | 0 -> 0 | 4 -> 4 |
| glam-rs, caller crate | 75 | 20.4 s -> 19.8 s (1.03x) | 2.8 s -> 2.9 s (0.97x) | 0 -> 0 | 0 -> 0 |
| **All five** | 1120 | **1049.0 s -> 468.8 s (2.24x)** | 763.6 s -> 218.3 s (3.50x) | **76 -> 0** | 122 -> 160 |

- **Which crates:** nalgebra, statrs, ndarray, faer-rs and glam-rs, as asked. The "53" in the brief comes from another set (matrixmultiply, ndarray, RustFFT, statrs, tiny-skia), so my starting number is 76 and not 53.
- **The regions that needed real rounding,** 53 of them: solver time 292.8 s -> 31.5 s (9.3x). The median region is 17x faster, the best 61x, and 3 small ones got slower by a fraction of a second.
- **The 101 questions behind them:** Z3 needed 268.1 s and gave no answer to 76. Now it takes 3.8 s and answers all. 96 close with the lemmas, 5 still need real rounding.
- **faer-rs:** no single question timed out, but 6 regions ran into the 30 s limit for a region. Now none does, and 5 of them have a law for the first time. The time went into telling Bitwuzla thousands of facts that had nothing to do with the question. Now it gets only those it can reach.
- **What is left:** 126 s of Z3 on 53,710 easy questions, and 250 s outside the solvers, which this track did not touch.
- **Tried and dropped:** 64 goals in one question. That cut the questions from 21,681 to 1,217 on nalgebra, but five of them ran into the time limit and the crate got slower.
- **The faer-rs sample** is every fifth region of its `faer` folder, as in the earlier float report. The rest of the workspace does not build on this machine.
- **glam-rs** has nothing to prove when it is compiled alone, since its functions are generic or inlined. I compiled a small caller crate for it.

### Single laws

Time for both solvers together. "None" means no answer from Z3 within 8 s, so those multipliers are lower bounds.

**Read the first three rows with care.** Z3 still cannot prove most of these swaps with real rounding. They are fast because both solvers now take the swap as a lemma, and for five of the six cells only Bitwuzla has proved that lemma (see below).

| Law | f32 | f64 |
|---|---|---|
| `x + y == y + x` | none, 8,023 ms -> 17 ms (461x) | none, 8,040 ms -> 7 ms (1,101x) |
| `x * y == y * x` | 2,141 ms -> 8 ms (278x) | none, 8,023 ms -> 7 ms (1,084x) |
| `fma(x, y, z) == fma(y, x, z)` | none, 8,013 ms -> 8 ms (989x) | none, 8,267 ms -> 11 ms (738x) |
| `x - y == x + (-y)` | 519 ms -> 5 ms (115x) | 3,447 ms -> 8 ms (410x) |
| `(-x) * y == -(x * y)` | 219 ms -> 5 ms (47x) | 535 ms -> 10 ms (54x) |
| `(-x) * (-y) == x * y` | 292 ms -> 5 ms (64x) | 636 ms -> 5 ms (133x) |
| `x * 2 == x + x` | 67 ms -> 5 ms (14x) | 331 ms -> 8 ms (43x) |
| `x / 8 == x * 0.125` | 166 ms -> 7 ms (23x) | 1,245 ms -> 8 ms (158x) |
| `-(-x) == x` | 1.0 ms -> 1.2 ms (0.8x) | 1.2 ms -> 1.4 ms (0.9x) |
| `abs(-x) == abs(x)` | 0.6 ms -> 0.7 ms (0.9x) | 0.8 ms -> 1.1 ms (0.7x) |
| `x*y + z*u` with everything turned around | none, 8,023 ms -> 16 ms (508x) | none, 8,055 ms -> 21 ms (378x) |

## How a float question is asked now

1. **Quick:** each rounding operation is an unknown function. As before.
2. **Lemma (new):** the same, plus what the lemma library says about such functions.
3. **Exact:** real rounding. As before, but Z3 keeps a computed number as a float through a chain and turns it into bits only where the program looks at bits.

Every proof now carries a label. `fp: structural` means no solver had to know how anything rounds. `fp: two encoders` means the proof rests on real rounding, encoded separately for each solver.

### The lemmas

Each holds for all inputs, including NaN, both zeros, infinities and subnormals. Each is proved with real rounding in f16, f32 and f64, as written and as each encoder applies it.

| Lemma | NaN |
|---|---|
| `x - y == x + (-y)` | either side may be any NaN |
| `(-x) * y`, `x * (-y)` and `-(x * y)` are equal, `(-x) * (-y) == x * y`, the same for `/` | either side may be any NaN |
| `x * 2 == x + x` | either side may be any NaN |
| `x / 2^k == x * 2^-k`, if both `2^k` and `2^-k` are normal numbers | either side may be any NaN |
| `+`, `*` and the two factors of `fma` can be swapped | either side may be any NaN |
| `-(-x) == x`, `abs(-x) == abs(x)` | bit for bit, NaN included |
| When `+ - * / sqrt`, rounding and conversions give NaN, and the sign otherwise | says nothing about a NaN's bits |

- **No NaN payload is ever promised for arithmetic.** If a program looks at the bits of a computed NaN, through `to_bits` or a store, a claim about those bits is refused. There are tests for that.
- **Five of these rest on Bitwuzla alone:** swapping `+` for f32 and f64, `*` for f64, and the factors of `fma` for f32 and f64. Z3 proves the first two for f16 and gives no answer for more. For `fma` it gives none even for f16. So "proved by both solvers" would be false here. A proof that uses one of them says so in `requires`.
- **Still refused in every form:** `(a+b)+c == a+(b+c)`, `fma(a,b,c) == a*b+c`, `a*(b+c) == a*b+a*c`, `x + 0.0 == x`, `x * 0.0 == 0.0`, `x == x`.

## A second opinion on floats

`float_independent.py` translates float claims to SMT-LIB text and asks both solvers. It imports nothing from `float_laws.py`. It does stand on `independent_smt.py`, the separate integer checker, so it is independent of the prover and not of that file.

Every float claim that the new code proved on the five crates:

| Crate | Claims | Agreed | Refuted | Undecided |
|---|---|---|---|---|
| nalgebra | 174 | 174 | 0 | 0 |
| statrs | 510 | 510 | 0 | 0 |
| ndarray | 156 | 156 | 0 | 0 |
| faer-rs, every 5th region | 276 | 276 | 0 | 0 |
| glam-rs, caller crate | 73 | 73 | 0 | 0 |
| **All five** | **1,189** | **1,189** | **0** | **0** |

- **44 of these rest partly on Bitwuzla alone** (21 in nalgebra, 23 in statrs). They are the "never NaN, never negative" guards. This checker has no lemmas on purpose, so it has to ask about real rounding, and Z3 gives no answer in its 10 s. One faer-rs claim rests partly on Z3 alone.
- **It can say no:** of 104 damaged claims about compiled kernels, 89 are refuted, 12 stay undecided, 3 are unsupported and none is agreed with. Of 50 laws that are false or left open by LLVM, all 50 are refuted.
- **One mistake of mine, found by the first full run:** four claims in ndarray and statrs, all about `libm::rem_pio2_large`, came back undecided. The checker read a negative 32-bit integer as a NaN. That made it too careful and could not have let a wrong claim through. It is fixed, has a test, and all five crates were checked again.
- **It is slow:** nalgebra takes 8 minutes and the faer-rs sample 14. It is a check to run before a merge.
- **A weakness in Z3 4.16:** when NaNs that were read from different bits go into an unknown function, Z3 says "sat" where the right answer is "unsat". It can lose a proof and cannot invent one. The new file writes the NaN out, and then both solvers agree. `float_laws.py` never had the problem, because its Z3 side passes bit patterns.
- **If the solvers contradict each other** on a question with unknown functions, neither answer counts. It is counted, and the question goes on to real rounding. A contradiction there is an error.

## CRC

All of this is compiled from Rust, extracted with the plugin, found by `recognize.py` and proved through `hacks.gate`. Every step of the proof was put to both solvers.

| Loops named and proved | 32-bit, lowest bit first | 32-bit, highest bit first | 64-bit, lowest bit first | 64-bit, highest bit first |
|---|---|---|---|---|
| Single bits | 4 | 4 | 5 | 6 |
| One table of 256 | 9 | 9 | 11 | 13 |
| A table per byte (slice-by-4, slice-by-8, word at a time) | 3 | 3 | 6 | 6 |

- **Named CRCs:** CRC-32 IEEE, CRC-32C, MPEG-2, BZIP2, CRC-64 ECMA, WE, XZ, ISO and NVME. The test's own definition matches the published check value of each.
- **Any polynomial works.** Four made-up ones are in the test. ISO and NVME are also tested with the bit order nobody uses.
- **Bit loops mostly arrive as tables.** At `opt-level=3` LLVM turns many bit-by-bit loops into table loops by itself. That is why "Single bits" is a small row.
- **Second opinion:** 30 of the loops were also put to both solvers through `independent_smt.py`. All 30 confirmed by both.
- **Wrong loops:** 60 refused (one wrong bit in one table entry, swapped tables, wrong shift, 7 or 9 rounds, wrong bit order, a changed polynomial within a byte). Another 12 are a CRC with a different polynomial, and are called exactly that.
- **At `opt-level=s`** all 49 table loops are named, and 42 bit-by-bit loops are not. LLVM keeps the eight rounds as an inner loop there, and `recognize.py` reads one loop at a time.

## Tests

Both suites ran twice on the committed code, one worker, through the CPU gate.

| Suite | Run 1 | Run 2 |
|---|---|---|
| `test_pare_float_laws.py` | 31 of 31 passed, 494 s | 31 of 31 passed, 522 s |
| `test_pare_crc64_wd.py` | 8 of 8 passed, 171 s | 8 of 8 passed, 174 s |

- **Lemmas:** 33 statements in three formats, 684 rewritten operations and 594 facts about NaNs and signs, each put to both solvers.
- **Damaged float claims:** 282. 15 were accepted, and 3,000 random runs of each find none of them wrong. They are changes that make no difference, such as `x * x + 0.0`.
- **Existing tests:** 81 tests from `test_pare_contract.py` (recognizer, discovery, regions, red team, rewriter, frozen files) and the float test of `test_pare_contract_cpp_ext.py` pass.
- **Not run:** the rest of `test_pare_contract.py`, and `test_pare_x86_audit.py`, which uses `recognize.py` but starts cargo with two jobs. Please run both at merge time.

## What it cannot do

- **No float law is found that was not found before.** This track made proofs faster and closed guards. It did not add new kinds of laws. Explained regions stay at 627 of 1,120. The 5 new laws in faer-rs are over the length limit, so they do not count as explained.
- **Nested bit-by-bit CRC loops** (seen at `opt-level=s`) are not named.
- **Carry-less multiplication** (folding with `pclmulqdq`) is not a loop shape that `recognize.py` knows.
- **The second opinion needs the same contract.** If the plugin reads a loop wrongly, both checkers are wrong together.

## Merging

1. `independent_smt.py`: for a claim kind in `float_independent.SAYS`, call `float_independent.Floats(contract, others).check(kind, claim)`.
2. `recognize.View.narrowed` could move into `solvers._entries`, where every table reader would profit. I left it in `recognize.py` because `solvers.py` belongs to another track.
3. `crc_fold` in `planner.py` keeps working: the keys it reads are unchanged.

## Slips

- **I listed `/home/micah/work/pare-ood` once,** which you had forbidden. A shell variable came out empty in a command. It printed directory names only, with val2, val3, val4 and sealed names filtered out, and I opened nothing there.
- **Three early test jobs used 3 worker processes** inside one slot of the gate, because that was the default of `test_pare_float_laws.py`. The default is now 1, and everything reported here ran with 1.
- **I first wrote that Z3 confirms the `fma` swap for f16.** It does not, and the test caught it. The code and this report now say so.

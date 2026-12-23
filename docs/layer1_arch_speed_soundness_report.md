# Layer 1: a second translator, a plugin in modules, faster case search

Date: 2026-12-23. Branch `feat/p2-arch-speed-soundness`, based on `020c878`. Not pushed.

## Verdict

@@VERDICT@@

## 1. A second SMT translator

**Why:** Bitwuzla and Z3 get the same question, written by the same code. When `solvers.py` wrote a wrong table for `T[i - 1]`, both solvers agreed on
the wrong question. A second solver does not help against that. A second translator does.

`tools/pare_contract/independent_smt.py` reads the raw JSON of a contract, writes its own SMT-LIB2 and asks Bitwuzla, then Z3. It imports nothing from the
package and has no term rewriter. Operators, x86 instructions, tables, memory and the meaning of each law are written down a second time.

### The old bug is caught

`tools/test_pare_independent_smt.py` puts the old faulty table code back into `solvers.py`. With it, both solvers call a panic dead that can happen. The second
translator refutes the claim and gives the input (`arg0 = 1235`). With the fixed code both sides agree.

### Cross-check on real Train claims

Every claim of these kinds in every 4th region of all 24 Train crates (4,505 regions with claims):

| Claim | Asked | Agreed | Refuted | No answer in time | Nothing to check |
|---|---|---|---|---|---|
| `DeadGuard` | 1,362 | 1,359 | 0 | 3 | 0 |
| `Cover` | 2,047 | 2,047 | 0 | 0 | 0 |
| `Law` | 4,135 | 642 | 0 | 8 | 3,485 |
| `SameAs` | 72 | 67 | 0 | 5 | 0 |
| **Sum** | **7,616** | **4,115** | **0** | **16** | **3,485** |

- **"Nothing to check" is not agreement.** These are functions without loops that are "described" by their own terms. Nothing in such a claim can be false.
- **The first full run did not look like this.** It had 1 refuted claim and 4 crashes. I looked at all five, and all five were faults of my translator, not of the checker:
  it did not know that a copy of unknown length is the same copy in both functions, and it stumbled over `freeze` of a choice. The table shows the
  numbers after I fixed that and asked those claims again. I did not repeat the other 7,600 with the final version; the 61 `SameAs` claims that had agreed were repeated and still agree.
- **An early version refuted 48 covers** in the carry-less multiplication of `crc32fast`. The reason: `terms.py` reads `or disjoint` as an addition. LLVM allows that, but the
  claims do not say that they rest on it (`requires` is empty). 80 of the 2,047 covers hold only where the source has a value at all. The translator now accepts these and notes it.
- **The 16 without an answer:** 3 exits of `predict_brdpred` in `image-webp`, 5 pairs of Adler-32 loops in `fxread`, and 8 laws (CRC, products, sums). Nothing speaks against them. They are just not confirmed.
- **False claims are not accepted.** 226 claims that a concrete run contradicts: 180 refuted, 43 rejected as malformed, 3 without an answer, 0 accepted.

**Not covered:** `PiecewiseLaw` (480 claims), `CompositionalLaw` (438) and `Named` (135) in the same sample, and 12 instructions (AES, SHA, `crc32`, `pdep`, `pext`,
`vpshufb` and other lane instructions). It answers "unsupported" for them. The two newest kinds of claims are therefore still checked by one translator only.

### A real gap in the checker, not fixed

**`terms.py` reads `freeze(x)` as `x`. That is wrong when `x` may be poison, and the gate then proves something false.**

- **Example:** `if freeze(x +nsw 1) != x + 1 { panic }`. For `x = 127` (8 bits) the sum overflows, `freeze` may give any value, and the panic can happen. The gate calls it dead. The
  second translator refutes it with `arg0 = 0x7f`.
- **How far it goes:** none of the 4,115 agreed claims depends on it, and no Train claim was refuted because of it.
- **Why it is not fixed here:** `terms.py` belongs to another track. The fix is small: keep `freeze` as a free symbol unless the operand is known to have a value (the contract's
  `no_poison_facts` say when). `test_freeze` in the new test file has the example.

## 2. The plugin in modules, and its cost

`llvm-plugin/pare_contract.cpp` went from 7,012 lines to 470. It holds the passes and registers them. The rest is in 12 modules and 2 headers under `llvm-plugin/src/`, the largest
1,179 lines. `build.sh` hashes every source and header into `$SO.key`, compiles only what changed, and gives no warnings with `-Wall -Wextra`.

### Same output

| Check | Result |
|---|---|
| Contracts from 495 runs of `opt` in 6 switch settings, old plugin against new | 78,262 lines, all the same byte for byte |
| Contracts of 16 real Train crates built by `cargo`, old plugin against new | 10,762 lines, all the same |
| Object files of the same 16 crates, without a plugin against with the new one | 210 files, all the same byte for byte |
| ASan and UBSan (`sanitize.py`) | 319 runs, 0 errors |

`sanitize.py` counts a leak only when its stack names `pare_contract.cpp`. After the split that would miss the modules, so I ran it with `llvm-plugin/src/` counted too. The file itself is
not mine to change. **It needs that one-line fix.**

### Compile time

All three switches on, 12 Train crates, 21 rounds, the three builds taking turns, CPU time, sums of medians:

| | Without a plugin | Old plugin | New plugin |
|---|---|---|---|
| CPU seconds | 20.29 | 21.32 | 20.75 |
| Against no plugin | 1.000x | 1.051x | **1.023x** |
| 95% interval | | 1.045 to 1.054 | 1.020 to 1.027 |

- **Overhead: 5.1% -> 2.3% (0.45x).** The target of 1.025x is met by the median and only just: the upper end of the interval is above it.
- **Not every crate is below the target.** `pulldown-cmark` 1.074x -> 1.033x, `yazi` 1.058x -> 1.030x and `image-png` 1.049x -> 1.026x stay above it (last 12 rounds, single crates are noisy).
- **Work inside the pass**, counted in instructions on four Train modules, which does not depend on the clock: 1,492.5M -> 561.6M (0.38x).

What was removed: JSON written through a general stream, text copied three times, facts about globals and blocks worked out again for every region, operator names compared as
strings, and sets of reachable blocks rebuilt for every exit. What is left is about a fifth LLVM's own analyses. They are thrown away after use on purpose, because keeping them would change the
object files.

## 3. Faster search for cases

**Why it was slow:** most of the time went into regions where nothing is found. On three whole crates `branches` spent 37 s on 86 regions with a result and 160 s on 60 without one. In
each of those it split cases for minutes that did not get shorter, asked the solver about guesses a single run could have refuted, and worked out the same size and the same zero bits again
for every guess. In `composed` the cost is the same search over the outer region, not the children: they are proved before and remembered.

**What changed in `branches.py` and `cases.py`:**

- A guess is tried on samples and on inputs aimed at breaking it before a solver sees it.
- Sizes, zero bits, suggestions and facts are remembered within a region. A case that was too long once is not measured again.
- A split stops when the last five steps show that it would need more than three times the cases it may use. Every successful split in Train stays below 2.0.
- After 20 questions without an answer in a region, unlikely guesses get 10 ms instead of the full time.
- The search for bit buffers is skipped where nothing is shifted.

None of this touches what counts as proved. Every result still goes through the same gate.

### Result

14 whole Train crates, 5,069 regions, nothing cached, one worker each, old and new code running side by side at the same time:

| | Old | New | |
|---|---|---|---|
| Wall time | 2,313 s | 1,969 s | 0.85x |
| CPU time, everything | 2,338 s | 1,990 s | 0.85x |
| `branches` | 635.9 s | 403.8 s | 0.64x |
| `composed` | 327.5 s | 233.5 s | 0.71x |
| `branches` + `composed` | 963.4 s | 637.3 s | **0.66x** |

- **Proofs:** `branches` 568 -> 569, `composed` 398 -> 398. All other plug-ins found the same number, except `dead_guard`: 829 -> 820.
- **The 9 `dead_guard` proofs are noise from solver time limits, not a loss from this change.** They sit in three regions of `num-bigint`. I repeated each region 12 times with both versions. Both
  vary: one of them gives 10 to 18 proofs in the untouched code. It also means that two cold runs of the same code do not give the same list, which is a weakness of its own.
- **The gain differs a lot:** `roxmltree` 299 -> 202 s, `num-bigint` 438 -> 362 s, but `crc32fast` 111 -> 108 s and `rust-snappy` 29 -> 28 s.
- **I did not measure the full 24 crates.** The 5,522 CPU s from the brief would become about 3,700 if the rest behaves the same. That is an estimate. The other 10 crates are the bigger ones.
- **The largest cost is now the proof gate** (`check`, 654 s here), which is outside these two files.

## Tests

@@TESTS@@

## What to know before merging

@@MERGE@@

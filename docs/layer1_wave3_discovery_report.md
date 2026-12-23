# Layer 1, Wave 3: discovery that sees cases, bit buffers and calls

Date: 2026-12-23. Branch `feat/layer1-wave3-speed-deep`, based on `6466479` (`feat/ood-unified`). Earlier reports:
`docs/layer1_general_discovery_report.md`, `docs/layer1_call_summaries_report.md`.

## Verdict

Discovery now explains hot code that has several cases, reads from a bit buffer, or calls other functions. Explained means: a proved
description in which every formula is short. In the 12 workloads, 64.8% of the executed instructions are explained, up from 40.0%.

**The speed target for cold runs was missed.** You asked for under 90 s and 1,200 CPU seconds. A cold run takes 431 s and
7,579 CPU seconds, about twice as fast as before. The part that existed before got 3.8 times cheaper, and the new search spent most of
what that saved. A warm run takes 1 s.

"Before" is the base commit, measured again on this machine with the same 10,336 regions of the same 24 Train crates.

| Measure | Before | After |
|---|---|---|
| Executed instructions explained, mean of 12 workloads | 40.0% | **64.8%** |
| The same, counting only code LLVM left scalar | 53.4% | **68.1%** |
| Complete loops explained | 4,041 of 6,081 (66.5%) | **5,164 (84.9%)** |
| The same, only loops with more than 50 instructions | 101 of 927 (10.9%) | **377 (40.7%)** |
| Complete functions without loops explained | 981 of 1,372 (71.5%) | **1,233 (89.9%)** |
| Complete whole functions with loops explained | 0 of 806 | **524 (65.0%)** |
| Cold run, wall time | 923.6 s | **431.2 s (2.1x)** |
| Cold run, CPU time | 16,380 s | **7,579 s (2.2x)** |
| CPU time of the steps that existed before | 16,380 s | **4,283 s (3.8x)** |
| Warm run, nothing changed | not available | **1.0 s (2.6 s with start-up)** |
| Wrong claims accepted, of 51,332 damaged ones | | **0** |
| Damaged contracts accepted without a proof that nothing changed, of 21,087 | | **0** |

Your prompt named 677 s and 12,026 CPU seconds as the starting point. That was for 7,222 regions, before calls were merged.

Read this before quoting the numbers:

- **64.8% is not one kind of claim.** 40.1% is described by one short formula per value, as before. 10.7% is
  described case by case, 14.0% as a composition of parts that are each described. The old, strict number hardly moved.
- **12 workloads are few.** Four regions make up nearly all of the gain: `qoi_encode`, `qoi_decode`, `image_gif` and `uuid::try_parse`.
- **A description is not a speedup.** No faster code was generated and nothing was timed.
- **Fast paths are counted apart, everywhere.** Where only the fast path of a region is known, nothing is claimed about the whole.

## What is new

| Claim | Says | Rules |
|---|---|---|
| `PiecewiseLaw` | A region does one of 2 to 12 things, and which one depends on these conditions | The cases cover everything. They do not overlap, or have a stated order. Each can happen. In each case every formula has at most 4 kinds of operations, 16 in total |
| `bit_buffer` | A register and a counter work together as a store of bits, lowest or highest bit first | Register and counter are proved to move together. Works for whole loops and inside a case |
| `CompositionalLaw` | The code around calls and inner loops is short, and every part it runs is explained by its own proof | Lists its parts in `composed_of`. It is never called `identified` |

All of them go through the same gate as before: validate the contract, prove what it says about itself, and prove the claim with Bitwuzla and
Z3 both answering `unsat`. The search (`branches.py`, `bits.py`) is allowed to guess. The checker (`cases.py`, `laws.py`) is not.

A case may give names to up to 8 intermediate values. **That is a real loosening, and you should know it:** each named value has its own
limit of 4 kinds of operations, and all names together 16. 97 of the 1,826 new claims about complete regions need names, and so does `qoi_encode`.

Example, `qoi_encode`, found from the contract alone: 7 cases, 6 names, at most 14 kinds of operations in a case. In 5 of the cases the
index into the table of recent colors is `3*r + 5*g + 7*b + ...` modulo 64. That is the hash of the QOI format.

### The six targets

| Target | Result |
|---|---|
| `qoi_encode` | **Explained**, 7 cases, 100% of the workload |
| `qoi_decode` | **Explained** as a composition with cases, 99.6% of the workload |
| `semver::identifier` | **Both loops explained**, 11 and 3 cases |
| `weezl::advance` | **Main loop explained** in the workload (46.8%). In the crate build, which has other target features, the search runs out of time. A second loop (23.7%) has no contract, because of undefined values |
| `roxmltree::_normalize_attribute` | **Only the fast path explained**, by cases. It is 71.2% of the workload and is not part of the 64.8% |
| `yazi_decompress::inflate` | **Not explained.** One turn decodes a whole DEFLATE symbol. Even with 64 cases, some still need 38 kinds of operations where 4 are allowed |

Of the call targets, `uuid::try_parse` is explained as a composition of three calls to `decode_hex32`, and so is the outer loop of `adler2`.

## Breadth

Distinct regions of 24 Train crates. The levels do not overlap: each region counts once, at its best level.

| Complete regions | All | One formula per value | By cases | Composed | **Explained** | Before | Only the shape | Nothing |
|---|---|---|---|---|---|---|---|---|
| Loops | 6,081 | 4,088 | 408 | 668 | **5,164 (84.9%)** | 4,041 | 610 | 307 |
| Functions without loops | 1,372 | 1,006 | 217 | 10 | **1,233 (89.9%)** | 981 | 7 | 132 |
| Whole functions with loops | 806 | 1 | 0 | 523 | **524 (65.0%)** | 0 | 0 | 282 |

| Only the fast path is known | All | One formula per value | By cases | Composed | **Explained** | Before | Only the shape | Nothing |
|---|---|---|---|---|---|---|---|---|
| Loops | 780 | 413 | 101 | 92 | **606 (77.7%)** | 395 | 77 | 97 |
| Functions without loops | 859 | 633 | 162 | 11 | **806 (93.8%)** | 577 | 2 | 51 |
| Whole functions with loops | 438 | 93 | 16 | 205 | **314 (71.7%)** | 86 | 0 | 124 |

- **Trivial ones are in there.** 144 of the explained loops only count or never change anything, and 593 of the 1,233 functions
  without loops have at most one operation.
- Bit buffers were found in 144 complete regions and 23 fast paths.
- 417 panics that LLVM had kept are proved unreachable in complete regions, and 199 more on fast paths.
- 13 regions say less than before. 5 went from one formula to cases, and 8 lost a description that only gave the shape.

## Runtime

Instructions executed, counted by callgrind, percent of the code outside libc. Only complete regions count, except in the last column.

| Workload | Before | One formula per value | By cases | Composed | **Explained** | Fast path only, explained |
|---|---|---|---|---|---|---|
| adler2 | 99.8 | 99.8 | 0.0 | 0.1 | **99.9** | 0.0 |
| siphasher | 81.7 | 81.7 | 0.0 | 0.0 | **81.7** | 0.0 |
| uuid | 45.6 | 45.6 | 0.0 | 21.2 | **66.8** | 7.5 |
| http | 51.3 | 51.3 | 0.0 | 0.1 | **51.4** | 6.2 |
| semver | 32.6 | 32.6 | 25.9 | 0.4 | **58.9** | 17.8 |
| roxmltree | 3.2 | 4.0 | 0.8 | 0.1 | **4.9** | 71.6 |
| pulldown_cmark | 24.5 | 24.5 | 1.5 | 0.0 | **26.0** | 2.5 |
| qoi_decode | 0.4 | 0.4 | 0.0 | 99.6 | **100.0** | 0.0 |
| qoi_encode | 0.0 | 0.0 | 100.0 | 0.0 | **100.0** | 0.0 |
| yazi_compress | 77.8 | 77.8 | 0.0 | 0.1 | **77.9** | 0.0 |
| yazi_decompress | 37.3 | 37.3 | 0.1 | 0.0 | **37.4** | 0.0 |
| image_gif | 26.1 | 26.1 | 0.0 | 46.8 | **72.9** | 0.2 |
| **Mean, equal weight** | **40.0** | 40.1 | 10.7 | 14.0 | **64.8** | 8.8 (was 6.7) |

71.3% of the instructions are in a complete contract at all, so 64.8% is close to the ceiling. More needs contracts for more code first.

Hot and still not explained:

| Workload | Share | Region | Why |
|---|---|---|---|
| yazi_decompress | 60.8 | `inflate` L10 | too much happens in one turn, see above |
| image_gif | 23.7 | `weezl` `advance` L1 | no contract, undefined values |
| pulldown_cmark | 15.5 | `parse_line` L0 | no contract, it allocates |
| yazi_compress | 12.2 + 4.2 | `deflate` L0, `emit_block` L11 | only the fast path has a contract, and nothing was found for it |
| roxmltree | 5.4 | `skip_name` L0 | shape only, UTF-8 decoding in the loop |

## Speed

| CPU seconds | Before | After |
|---|---|---|
| `check_self` with `settle` | 8,152 | 1,974 |
| Laws of loops (`algebra`) | 3,491 | 857 |
| Dead guards | 2,585 | 945 |
| Instructions (`isa_cover`) | 551 | 263 |
| Functions without loops (`straight_line`) | 307 | 71 |
| Old loop families | 227 | 61 |
| Codecs and tables | 139 | 41 |
| New: cases and bit buffers | | 1,336 |
| New: across calls | | 1,960 |
| **All** | **16,380** | **7,579** |

What made the old part cheaper:

- **Samples first.** All plug-ins share one set of concrete inputs per region. A guess that one input refutes never reaches a solver.
- **Solvers through their native interface**, with sessions that stay open. SMT-LIB text remains as the reference. The tests put about 1,900
  questions both ways: 1,841 got the same answer, 57 were not answered in time one way or the other, none got two different answers.
- **One term store per region**, so a goal that two claims share is proved once.

**The proof cache** is off unless you pass `--cache DIR` or set `PARE_CONTRACT_CACHE`. The key covers the contract, everything the contract
runs, the code of the verifier and the versions of the solvers. Entries carry a checksum. In the tests, a changed entry is
thrown away and the proof is done again.

Two things about the word "cold". The cache is empty at the start, but the workers share what they prove during the run. And with
`--scalar-only`, which leaves out the 3,589 regions in functions that LLVM vectorized, a cold run takes 264.5 s and 4,556 CPU seconds.
That is not close to the target either.

About half of the time that is left is solver time, and the rest has no single hot spot. I do not see another factor of 6 without giving up something:
fewer cases, one solver instead of two, or no new claims.

## Why I believe it

1. **Tests.** All 151 pass twice in a row (321 s and 352 s), and so does `tools/test_imports.py`. The 122 old ones, with all 21 red-team traps
   and the 2 checker holes of Wave 2, are among them.
2. **Second opinion.** `census.py audit` runs every proved claim on concrete numbers, with its own reading of what each claim means. 14,522 claims
   on 2.29 million samples: no contradiction. 5,958 of the claims could not be compared with anything, mostly because the
   claim is the formula of the contract itself.
3. **Damage.** The audit then changes one thing in each claim. Of 51,332 damaged claims the gate refused 46,662. It accepted 4,670, and no
   sample contradicts any of them. They are mostly true as well, for example because the changed table entry is never read.
4. **Damaged contracts.** Of 21,087 contracts with a changed call, panic or fast path, 21,061 were refused. For the other 26 it is proved that
   the change makes no difference.
5. **The rewriter is checked.** Every rule is proved by both solvers at 1, 8, 16, 32 and 64 bits. With `--strict-smt`, 269 real regions were
   proved again with every single rewriting step put to both solvers: 117,037 steps, **0 disagreements**. 426 of 427 claims were
   proved again, one ran out of time, and 69 steps were not settled in time.
6. **No names.** 120 real regions of 14 crates with every name replaced: the same 245 claims.
7. **Train only.** No held-out target was read, listed or built. The Train checkouts are clean.

## What went wrong on the way

- **The full audit first reported 33 wrong claims.** All 33 were mistakes in the audit, not in the checker. It tried turns that never
  happen, misread what a formula means next to a law, and took mere suggestions for claims. For the most worrying one, a missing panic in `miniz_oxide`,
  I asked both solvers directly: that panic cannot happen. My smaller samples had shown none of this.
- **`qoi_encode` came and went between runs.** The search depended on how busy the machine was. Fixed, and it was found in all three
  runs since. The search still has limits in milliseconds, so a few regions can differ from run to run.
- **Strict mode skipped one kind of claim**, comparisons of two functions. Fixed and tested.
- **Formulas in reports could mislead.** `x & 63` was printed as `x`. The proofs were right, the text was not. Now two terms with the same text
  have the same value, checked on about 101,000 terms.
- **A "sum" that adds nothing** was reported in `triple_accel`. It is called constant now.

## Limits

- **The cold target was missed**, by a factor of about 5 in wall time and 6 in CPU time.
- **One turn at a time.** Whether a turn reads what an earlier one stored is stated in `requires`, not solved.
- **"Composed" is weaker than it sounds.** It says that the parts are explained and the code around them is short. It does not
  say in one sentence what the whole function computes.
- **Conditions stay.** Read `requires`: that a loop ends, or that a bit buffer holds enough bits, is often taken for granted.
- **Loops that are short in one case but have a value without a law** get no claim. That is about 2% of the regions.
- **Lost proofs.** The new dead-guard search finds 1,291 proofs where the old one found 1,309. It finds new ones, but some old ones are gone.
- **Budgets.** 19 regions ran out of time in some plug-in (104 before). For 21 regions the contract could not be proved, so nothing is said about them.
- **Unseen crates.** Nothing here was tried on held-out code. How far this generalizes is not known.

## Commands

```
python3 -B tools/test_pare_contract.py
python3 -B tools/pare_contract/census.py coverage
python3 -B tools/pare_contract/census.py discover [--cache DIR] [--scalar-only] [--every N] [crate ...]
python3 -B tools/pare_contract/census.py audit [--every N]
python3 -B tools/pare_contract/census.py audit --strict-smt --every 36
python3 -B tools/pare_contract/census.py names
python3 -B tools/pare_contract/census.py runtime [--cache DIR]
```

The discovery, audit and runtime numbers are from commit `2252140`. The commit after it only changes strict mode, the name check and tests; those two
checks and the test suite were run on it.

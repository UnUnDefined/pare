# Layer 1: the five tracks as one system, scored on all 53 workloads

Date: 2026-12-23. Branch `feat/integrate-all-5`, based on `a7803c0`. The numbers are from commit `9f5e676`. Not pushed.

## Verdict

The five tracks work together now. All 53 workloads are scored again with undefined values, floating point, the code between loops,
Wave 3 discovery and `pare-scan` switched on.

| Share of executed instructions, mean over workloads | Train (25), before | after | Val (28), before | after |
|---|---|---|---|---|
| Region with a complete contract | 71.0% | **72.0%** | 35.9% | **42.2%** |
| Complete piece between loops, counted apart | not counted | **5.2%** | not counted | **13.7%** |
| Only the fast path has a contract, counted apart | 14.2% | 14.3% | 21.4% | 22.1% |
| Region without a contract | 6.5% | 3.1% | 25.1% | 9.0% |
| **Explained**, complete regions only | 34.2% | **50.8%** | 13.8% | **19.7%** |
| of it one law or one name for everything | 34.2% | 34.5% | 13.8% | 14.0% |
| of it by cases | did not exist | 7.5% | did not exist | 4.3% |
| of it a composition of explained parts | did not exist | 8.8% | did not exist | 1.4% |
| Explained pieces, counted apart | not counted | 3.8% | not counted | 11.7% |
| Explained fast paths, counted apart | 10.0% | 10.5% | 8.6% | 9.8% |
| Explained code that LLVM left scalar | 22.8% | **30.7%** | 7.3% | **11.2%** |

"Before" is Wave 2 (`tools/pare_bench/baseline.json`). No row is added to another one unless it says so.

What this means:

- **Val is still far behind Train.** 19.7% explained against 50.8%. Val gained 5.9 points, Train 16.6.
- **On Val the contracts improved more than the understanding.** Regions with a complete contract went up by 6.3 points, and another 13.7% of the
  instructions now lie in complete pieces between loops. That shrank "no contract" from 25.1% to 9.0%.
- **"One law or name for everything" hardly moved** (Train +0.3, Val +0.2). The gain in explained comes from the two weaker kinds of claims
  that Wave 3 added: descriptions by cases, and compositions of parts.
- **Cold discovery is only 10% faster** than on the merged branch. Details are below.
- **Seven of the 28 Val workloads have nothing explained** in complete regions: `xxh64`, `ahash`, `nalgebra`, `glam`, `seahash`, `unsigned_varint` and `bmp`.
- **The checker had a soundness bug, now fixed.** See the next section.
- **A description is not a speedup.** No faster code was generated.

## One soundness bug found and fixed

**The checker proved something false, and it could do so since the first version of Layer 1** (`51971d8`). It is fixed in `9f5e676`.

- **What went wrong:** for a table read at `T[i - 1]` the solvers were given a table full of zeros. The offset starts at 2^64 - 1, and the code that wrote the
  table down forgot that it wraps around. Both solvers get the same table, so asking two of them did not help.
- **What it did:** in `png::adam7::expand_pass_splat` an exit that can be taken was proved to be dead. Code that relied on it would have been wrong.
- **How it was found:** the full audit changed a proved claim into a wrong one and the gate accepted it, once in 93,656 tries.
- **How far it went:** I checked all 5,050 dead guards that had been proved on the new contracts with 20,122 more sets of concrete runs. One was wrong, in that same
  function. After the fix, 28,198 such checks on both sets of contracts find none.
- **Tests:** one compares the solvers' table with real reads for 300 random tables, one has a panic that can happen behind `T[i - 1]`. Both fail without the fix.

Discovery, scores, the audit and every test that uses the checker were run again after the fix. Two rows of the next table were not, and say so. The mean scores of the 53 workloads did not change by it.

**The fix is only on this branch.** `feat/ood-unified` and every older branch with Layer 1 still have the bug.

## Cold and warm discovery

24 Train crates, 18 workers, nothing else running. "Old contracts" are the ones the merged branch wrote before the new switches, so the first four rows
answer the same questions.

| Run | Regions | Wall time | CPU time | Claims a solver refused |
|---|---|---|---|---|
| Merged branch `a7803c0` | 10,545 | 544.8 s | 9,619 s | 7,158 |
| New code, without `pare-scan`, before the table fix | 10,564 | 531.6 s | 9,372 s | 7,272 |
| New code, with `pare-scan`, before the table fix | 10,564 | 484.3 s | 8,543 s | 1,813 |
| **New code, with `pare-scan`** | 10,564 | **490.0 s** | **8,572 s** | **1,819** |
| New code, with `pare-scan`, all new contracts | 21,683 | 691.1 s | 12,241 s | 2,893 |
| The same again, from the cache | 21,683 | **1.7 s** | 1 s | 0 asked |

- You asked for `924 s -> 431 s -> ???`. The 431 s is from the Wave 3 report. The same code took 545 s when I measured it here, with 2% more regions. I do not know
  where the rest comes from, so I only compare runs of the same night: **545 s -> 490 s**.
- **Why so little?** The scanner takes 11 s and removes three quarters of the refused claims. But refused claims were cheap. Most of the time goes into
  proofs that succeed, and into the search for cases and compositions, where the scanner has no say.
- With twice as many regions the cold run takes 1.4 times as long.

**Is any proof lost?** None that repeats.

- Without the scanner 4,427 instruction covers and 3,960 dead guards are proved. The scanner rules out none of them. On the new contracts it lets
  everything through that is proved: 7,588 covers and 5,066 dead guards.
- Every plug-in works against a clock, so two runs never prove exactly the same. The run with the scanner has 24 proofs fewer in 18 regions and 104 more in others. I repeated the 18
  on their own, three times. In 16 the proof came back. The other two are compositions at the edge of the time limit, and they fail just as often without the scanner.
- One real loss showed up on the way, a dead guard in `ryu::format64`. The plug-in did not know that the scanner had already tried enough inputs. Fixed.

## Every workload

Percent of executed instructions outside libc. "Complete" is a complete contract of the region. "Pieces" are complete contracts of code between loops, counted apart.
"Fast path" means that only the fast path is described. "Explained" is about complete regions only, and "of it one law" is the strict part. "Scalar explained" is explained code that LLVM left scalar.

### Train

| Workload | Complete, before | after | Pieces | Fast path, before | after | Explained, before | after | of it one law | Scalar explained, before | after |
|---|---|---|---|---|---|---|---|---|---|---|
| adler2 | 99.9 | 99.9 | 0.0 | 0.0 | 0.0 | 99.8 | 99.8 | 99.8 | 0.0 | 0.0 |
| siphasher | 82.2 | 82.2 | 0.0 | 0.0 | 0.0 | 82.2 | 82.2 | 82.2 | 82.2 | 82.2 |
| uuid | 66.8 | 66.8 | 0.4 | 7.5 | 7.5 | 45.6 | **66.8** | 45.6 | 0.0 | **21.2** |
| http | 53.4 | 53.4 | 17.5 | 6.2 | 6.2 | 51.3 | 51.3 | 51.3 | 34.7 | 34.7 |
| semver | 58.9 | 58.9 | 5.2 | 17.8 | 17.8 | 32.6 | **58.9** | 32.6 | 32.6 | **58.9** |
| roxmltree | 11.2 | 11.2 | 9.3 | 71.6 | 71.8 | 2.9 | **4.4** | 3.6 | 2.4 | 3.1 |
| pulldown_cmark | 31.0 | 31.0 | 35.5 | 11.8 | 11.8 | 23.4 | **24.8** | 23.4 | 22.9 | 23.6 |
| qoi_decode | 100.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.4 | **100.0** | 0.4 | 0.0 | 0.0 |
| qoi_encode | 100.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | **100.0** | 0.0 | 0.0 | 0.0 |
| yazi_compress | 79.7 | 79.7 | 0.0 | 16.4 | 16.4 | 77.4 | 77.4 | 77.4 | 77.4 | 77.4 |
| yazi_decompress | 99.7 | 99.7 | 0.1 | 0.0 | 0.0 | 37.1 | 37.1 | 37.1 | 1.3 | 1.3 |
| image_gif | 72.8 | **97.5** | 0.4 | 0.2 | 0.6 | 26.0 | **72.7** | 26.0 | 26.0 | **72.7** |
| lz4_compress | 100.0 | 100.0 | 0.0 | 0.0 | 0.0 | 46.0 | **52.7** | 52.7 | 46.0 | **52.7** |
| lz4_decompress | 2.4 | 2.4 | 8.1 | 88.5 | 88.5 | 2.4 | 2.4 | 2.4 | 2.4 | 2.4 |
| csv_core | 77.0 | 77.0 | 14.7 | 0.0 | 0.0 | 72.9 | 73.8 | 72.9 | 72.9 | 73.8 |
| xml_rs | 8.7 | 8.7 | 15.9 | 24.7 | 24.7 | 0.0 | **8.5** | 0.0 | 0.0 | **7.5** |
| json_rust | 60.4 | 60.4 | 15.2 | 6.9 | 6.9 | 55.5 | 56.2 | 55.5 | 55.1 | 55.1 |
| hex | 100.0 | 100.0 | 0.0 | 0.0 | 0.0 | 100.0 | 100.0 | 100.0 | 66.7 | 66.7 |
| base32 | 98.2 | 98.2 | 0.0 | 0.0 | 0.0 | 0.0 | **37.4** | 0.0 | 0.0 | **37.4** |
| sha1 | 99.9 | 99.9 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| murmur3 | 92.7 | 92.7 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| num_bigint | 99.2 | 99.2 | 0.3 | 0.4 | 0.4 | 47.0 | **94.9** | 47.0 | 47.0 | **94.9** |
| postcard | 43.0 | 43.0 | 7.5 | 41.2 | 41.2 | 25.6 | **36.0** | 25.6 | 0.0 | 0.0 |
| hound | 50.0 | 50.0 | 0.0 | 50.0 | 50.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| claxon | 87.0 | 87.0 | 0.3 | 12.5 | 12.5 | 27.2 | **33.5** | 27.2 | 0.0 | **2.6** |
| **mean** | 71.0 | **72.0** | 5.2 | 14.2 | 14.3 | 34.2 | **50.8** | 34.5 | 22.8 | **30.7** |

### Val

| Workload | Complete, before | after | Pieces | Fast path, before | after | Explained, before | after | of it one law | Scalar explained, before | after |
|---|---|---|---|---|---|---|---|---|---|---|
| fst_build | 17.5 | 18.1 | 27.1 | 27.6 | 27.6 | 9.7 | **13.2** | 10.3 | 9.7 | **13.2** |
| fst_query | 20.6 | 20.6 | 33.3 | 0.0 | 0.0 | 20.6 | 20.6 | 20.6 | 0.0 | 0.0 |
| toml | 41.3 | 41.3 | 20.8 | 12.0 | 12.0 | 38.9 | **40.9** | 38.9 | 15.1 | **16.4** |
| url_parse | 41.6 | 41.6 | 12.3 | 16.9 | 19.1 | 10.5 | **34.2** | 10.5 | 10.3 | **29.1** |
| percent_encoding | 39.8 | 39.8 | 17.0 | 25.2 | 25.2 | 5.4 | **39.8** | 5.4 | 5.4 | **39.8** |
| serde_json_parse | 29.7 | 29.7 | 29.4 | 0.0 | 0.0 | 24.6 | 25.1 | 24.6 | 24.6 | 25.1 |
| serde_json_write | 39.9 | 39.9 | 42.6 | 1.5 | 1.5 | 39.9 | 39.9 | 39.9 | 2.6 | 2.6 |
| jpeg_decoder | 84.3 | 84.3 | 3.3 | 9.4 | 9.4 | 14.3 | **23.8** | 14.3 | 14.3 | 14.3 |
| bzip2_compress | 99.9 | 99.9 | 0.0 | 0.0 | 0.0 | 43.3 | **60.9** | 43.3 | 1.9 | 1.9 |
| bzip2_decompress | 38.1 | 38.1 | 51.0 | 0.0 | 0.0 | 13.5 | 13.5 | 13.5 | 3.1 | 3.1 |
| ruzstd | 22.7 | 22.7 | 6.8 | 51.7 | 51.7 | 0.6 | 1.5 | 0.6 | 0.3 | 1.2 |
| xxh64 | 88.6 | 88.6 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| xxh3_keys | 16.2 | 16.2 | 0.0 | 20.9 | 20.9 | 16.2 | 16.2 | 16.2 | 0.0 | 0.0 |
| ahash | 1.1 | 1.1 | 0.0 | 95.3 | 95.3 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| bio_seq | 32.6 | 32.6 | 46.6 | 0.1 | 0.1 | 0.4 | **25.8** | 0.4 | 0.3 | **10.7** |
| seq_io | 12.3 | 12.3 | 13.6 | 0.0 | 0.0 | 6.9 | **12.2** | 12.2 | 0.0 | 0.0 |
| itoa | 55.4 | 55.4 | 2.7 | 0.0 | 0.0 | 41.0 | **55.4** | 41.0 | 41.0 | **55.4** |
| rkyv | 27.2 | 27.2 | 0.1 | 47.8 | 64.4 | 24.7 | **27.2** | 24.7 | 0.0 | 0.0 |
| nalgebra | 0.5 | **100.0** | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| glam | 0.0 | **44.5** | 0.7 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| libflate_decompress | 56.3 | 56.3 | 38.1 | 0.9 | 0.9 | 36.0 | **55.9** | 36.0 | 36.0 | **55.9** |
| tinyjson | 23.4 | 24.1 | 18.4 | 29.9 | 29.9 | 1.1 | **6.3** | 1.1 | 0.8 | **6.0** |
| urlencoding | 32.9 | **64.7** | 0.0 | 34.5 | 34.5 | 32.9 | 32.9 | 32.9 | 32.9 | 32.9 |
| seahash | 86.6 | 86.6 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| unsigned_varint | 48.7 | 48.7 | 0.0 | 51.3 | 51.3 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| humantime | 13.2 | 13.2 | 8.8 | 24.4 | 24.4 | 1.5 | 1.6 | 1.6 | 1.5 | 1.6 |
| bmp | 30.9 | 30.9 | 0.0 | 69.0 | 69.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| wildmatch | 4.4 | 4.4 | 12.2 | 81.1 | 81.1 | 4.4 | 4.4 | 4.4 | 4.4 | 4.4 |
| **mean** | 35.9 | **42.2** | 13.7 | 21.4 | 22.1 | 13.8 | **19.7** | 14.0 | 7.3 | **11.2** |

- Proof time for all regions of the benchmark: 1,200 CPU s for 532 regions before, 922 CPU s for 1,167 regions now, 236 s by the clock with 4 workers.
- The largest gains on Train are `qoi_encode`, `qoi_decode`, `num_bigint`, `image_gif` and `base32`. On Val they are `percent_encoding`, `bio_seq`, `url_parse`, `libflate` and `bzip2_compress`.
- `nalgebra` and `glam` now have contracts, but they compute with floating point, and no law is tried about that.
- I ran the benchmark four times. All means of the table agree to 0.1 points except two. With 16 workers instead of 4 the strict share of Train drops by 1.9 points, because one
  loop of `num_bigint` needs 4 s for its proof and gets described by cases instead. One loop of `rkyv`, fast path only, is explained in some runs and not in others (0.6 points of
  the Val fast paths). The search follows the counterexamples of the solvers, and those depend on timing.

## Coverage of the 24 Train crates

| | Merged branch | Now |
|---|---|---|
| Loops with a complete contract | 2,969 of 4,273 (69.5%) | **3,120 (73.0%)** |
| Innermost loops | 74.7% | **78.1%** |
| Functions without loops | 774 of 2,594 (29.8%) | **805 of 2,605 (30.9%)** |
| Whole functions with loops | 335 of 1,143 (29.3%) | **370 (32.4%)** |
| Loops, fast path only, counted apart | 413 (9.7%) | 439 (10.3%) |
| Pieces between loops, counted apart | none | 5,153 of 5,154 |

With `--plain` the plugin works as before, and its numbers are exactly those of the merged branch.

## What was wired together

**Undefined values.** The hole Track 2 warned about is closed: two undefined values are never the same symbol, and one inside a loop is new in every turn.
`undef - undef == 0` is refused, and there is a test for it that fails with the old code. Two uses of one node still count as one value. That is right for replacing code, but it is no statement about the binary.

**Floating point.** The checker takes every result for any value at all. So a float region can be complete, and dead guards and instructions among its integers can be proved. A law or a name for the whole region is refused.

**Pieces between loops** go through every plug-in and the gate. All tables count them apart.

**`pare-scan`** runs first in `census.py discover` and `hacks.py` if it is built (`--use-scan`, `--no-scan`). Dead guards and pieces that a run refuted are not asked about. It has no say in what is true: a scanner that lies
in every answer is part of the tests, and it adds no proof.

**12 more instructions** in `isa.py` (55 now), checked against x86-model in 83 cases with 0 wrong. **`isa_cover.py` does not search for them.** A search for `pext` with a run-time mask does not finish in 61 s with both solvers,
`vpmulhrsw` occurs 0 times in 28,563 candidates on Train, and the rest work on whole vectors. A claim may name them and gets proved or refused.

## Bugs fixed

| Bug | Fix |
|---|---|
| A table read at `T[i - 1]` was all zeros for the solvers | See above |
| `roles` pointed past the last node in 5 contracts | A summary that was given up had written into them. All 54,829 contracts of the census and the benchmark pass validation now, 0 problems |
| `llvm.is.constant` made regions incomplete | The answer is 1 only for a number that is already there. Otherwise it is an open bit, because LLVM may still learn the answer later. Neither 0 nor 1 would be safe |
| Ranges of `bool`, `char` and enums were missing | Loads, arguments of inlined calls and results of calls that LLVM knows to be in a range are promises in `assumes` now, only where a value outside is undefined behaviour at once |
| `[eip + disp]` was read as `[rip + disp]` | `x86sem.py` refuses it. The test fails without the fix |
| `binary_check.py` called a function that Wave 3 had moved | Found by running it. It also declines floating point now |
| `dead_guard` learned nothing about a loaded `bool` | Two legal values were too few samples for it. They are all there are |

**The 7 functions Track 5 could refute without promises:**

| Function | Now |
|---|---|
| yazi `set_level` | Proved in both builds, no promise needed |
| yazi `stream_into_buf`, `stream_into_vec` | No counterexample any more, but **no proof either**: it runs out of time after 70 s |
| getopts `size_hint` | **Still refuted.** LLVM only says that the stored number would be poison. Turning that into a promise would be a lie |

## Checks

| Check | Result |
|---|---|
| Plugin build from nothing | No warning, same bytes as the one tested |
| `sanitize.py` (ASan, UBSan) | 319 runs, 0 errors |
| Object code with and without the plugin | Same bytes in every mode |
| `cargo build`, `test`, `clippy -D warnings`, `fmt --check` | Pass, 42 tests |
| `test_imports.py` | Pass |
| `test_pare_contract.py` | 156 of 156 |
| `test_pare_contract_cpp_ext.py` | 53 of 53 |
| `test_pare_scan_fast.py` | All equal, on old and new contracts |
| `test_pare_x86_audit.py` | 21 of 21 |
| `test_pare_x86_core.py` | 47 of 47 |
| `tools/pare_bench/test_bench.py` | 17 of 17 |
| The four kernel packages that use `x86sem.py` | 63, 41, 46 and 64 tests pass |
| `census.py audit`, every proved claim of the new contracts | 0 of 93,906 damaged claims accepted wrongly. 32,618 proved claims, 0 contradicted by a run. For 14,681 of them, mostly trivial ones, a run has nothing to compare |
| `census.py audit --strict-smt --every 60`, 330 regions with nothing left to the rewriter | 0 disagreements. 553 of 569 claims proved again, the rest not settled in the time given |
| `census.py names` | 0 of 120 regions get another answer when every name is replaced |
| `schema.validate` on all contracts | 0 problems |

- **One error did not come back.** In one run a test of `Discovery` died in a place where the program cannot fail. The same calculation repeated about 100,000 times gave no error, and the class passed afterwards. This machine's processor
  is known to make such mistakes, so I blame it, but I cannot prove that.
- **I changed one test's rule.** `test_pare_scan_fast.py` failed because the scanner does not propose 140 laws, 139 of them bit buffers, which are newer than the scanner. Nothing uses its laws to drop anything. The test now counts laws of kinds it does not look for,
  and still insists on every dead guard and every instruction.

Val was only measured. No rule was written for a Val crate or function. No sealed test set was opened, and no checkout was changed.

## What is still open

1. **Two solvers are not two checks of what they are asked.** They share the code that writes the question down. The audit covers for that only as far as its samples reach. A second,
   separate translation would close the gap.
2. **Hashes.** `sha1`, `murmur3`, `xxh64`, `seahash` and `ahash` have contracts, but nothing explains them.
3. **Laws for floating point.** They would open `nalgebra` and `glam`.
4. **Cold discovery.** The next gain has to come from the search for cases (`branches`, 2,961 CPU s) and from compositions (2,561), not from filtering.
5. **Calls that cannot be described.** They are the main reason for regions with no contract on Val.
6. **Compile time.** Track 2 measured 1.048x with all switches on, over the limit of 2.5%. I did not measure it again.

## How to repeat it

```
bash llvm-plugin/build.sh && cargo build --release --offline --bins
python3 -B tools/pare_contract/census.py coverage                    # new contracts; add --plain for the old kind
python3 -B tools/pare_contract/census.py discover --cache DIR        # cold the first time, warm after that
python3 -B tools/pare_contract/census.py audit
python3 -B tools/pare_bench/runtime_bench.py --split both --fresh --against tools/pare_bench/baseline.json
```

The full result is in `tools/pare_bench/unified.json`. Track 5's list `CANDIDATE_ISA_SPECS` is gone, its entries are ordinary ones in `isa.py`.

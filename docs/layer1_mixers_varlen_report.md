# Layer 1: mixers and variable-length loops

Date: 2026-12-23. Branch `feat/p2-mixers-varlen`, based on `020c878`. Not pushed. Track 1 of 7.

## Verdict

I tried the two new kinds of claims on all 113 benchmark loops that had no explanation and make up at least 0.1% of a workload. 49 are proved now. The baseline is `target/pare-bench-runtime/results.json`,
reproduced exactly before anything was added.

| Share of executed instructions, mean over workloads | Train (25), before | after | Val (28), before | after |
|---|---|---|---|---|
| **Explained, whole loops and functions** | 50.83% | **56.97%** | 19.65% | **30.87%** |
| Explained fast paths, counted apart | 10.52% | 10.61% | 10.38% | **18.97%** |
| Explained pieces between loops, counted apart | 3.81% | 3.81% | 11.70% | 11.70% |

The rows are never added up. A fast path is a loop whose rare way out was cut off, so a claim about it says nothing about the rare turns.

- **Hash functions are done**, apart from the straight-line ones. `seahash`, `xxh64` and `murmur3` started at 0 and are now between 83% and 93%.
- **`ahash`, `wildmatch` and most of `bmp` are fast path only.** Their whole-loop numbers hardly moved, or not at all.
- **Three hot loops of the named targets did not work**: `urlencoding` L1, `hound` L1 and `ruzstd` L1. See below.
- **"Explained" got a little weaker.** 11 of the 49 loops passed only because one case is now enough. See below.
- **The plug-ins are not wired in.** The benchmark does not run them by itself yet.
- **No faster code was generated.** These are descriptions.

## The target workloads

| Workload | Split | In a whole contract | Whole, before | after | Fast path, before | after |
|---|---|---|---|---|---|---|
| xxh64 | Val | 88.59 | 0.00 | **88.59** | 0.00 | 0.00 |
| murmur3 | Train | 92.72 | 0.00 | **92.72** | 0.00 | 0.00 |
| seahash | Val | 86.59 | 0.00 | **83.30** | 0.00 | 0.00 |
| hound | Train | 49.99 | 0.00 | **49.98** | 0.00 | 0.00 |
| unsigned_varint | Val | 48.69 | 0.00 | **48.69** | 51.31 | 51.31 |
| bmp | Val | 30.88 | 0.00 | **30.88** | 21.62 | **68.99** |
| ruzstd | Val | 22.66 | 1.54 | **6.94** | 16.51 | **33.11** |
| ahash | Val | 1.05 | 0.00 | 1.05 | 0.00 | **95.25** |
| wildmatch | Val | 4.37 | 4.37 | 4.37 | 0.00 | **81.05** |
| urlencoding | Val | 64.74 | 32.91 | 32.91 | 34.51 | 34.51 |
| lz4_decompress | Train | 2.43 | 2.37 | 2.37 | 88.51 | 88.51 |

`urlencoding` and `lz4_decompress` gained nothing. What could be proved there was explained before.

Gains outside the targets, whole loops: `bzip2_decompress` 13.45 to 34.54, `humantime` 1.64 to 10.54, `bzip2_compress` 59.96 to 67.59, `url_parse` 34.16 to 41.52,
`fst_build` 13.18 to 18.05, `serde_json_parse` 25.06 to 29.62, `json_rust` 56.15 to 60.42, `num_bigint` 94.90 to 98.21, `tinyjson` 6.30 to 8.32. The rest is under 2 points.

## What was built

**`MixerLaw`** (`mixers.py`, 13 loops). The carried values fall into lanes that do not touch each other. Each lane goes through a short program, which is
read off the code and not looked up. One lane of `xxh64`: `w *= 0xc2b2..; s += w; s = rotl(s, 31); s *= 0x9e37..`. It also proves where the data lies: 4 loads, 8 bytes apart, 32 bytes per turn.
The last incomplete block of `murmur3` is a case of its own.

**`VarlenLaw`** (`varlen.py`, 36 loops). For loops that take a different amount of data each turn. It has words for "how many bytes belong together" and "put
them together". `unsigned_varint` becomes `sum = 31*sum + decode<7 bits each, lowest first>(...)`, with the cursor moving by the number of bytes, for all 1 to 10 bytes.
`wildmatch` is two UTF-8 decoders and 7 cases.

`RoundLaw` and `find_rounds` are gone. `sha1` stays out, as decided.

## Where "explained" is weaker than before

| Loosening | How much rests on it |
|---|---|
| One case is enough. Before, a description by cases needed two | 11 loops use nothing else that is new. They are worth 0.95 points on Train, 2.06 on Val, and 1.69 of the Val fast paths |
| A new word such as `decode` counts as one operation | all variable-length codes: 2.39 points on Val, and 2.89 of the Val fast paths |
| A lane program has its own limit, 10 steps per carried value and 40 per lane | all mixers: 3.88 points on Train, 6.38 on Val |
| Up to 8 intermediate values may get a name first | `ruzstd` L4 needs 7 names, `ahash` 5. That is closer to a tidy listing of the code than to a law |

Many of these claims carry conditions, as older ones do: the loop is not proved to end, or loads are described as they find memory. They are listed in `requires`.

## Can the proofs be trusted?

Every equation is proved by Bitwuzla and by Z3. Whatever a claim itself supplies is proved a second time on the raw contract, without the term rewriter.

| Check | Result |
|---|---|
| All 49 claims, every number, operator and condition changed and every part left out: 16,210 changed versions | **0 false claims accepted.** 15,666 refused, 544 accepted that are still true |
| The same in the test suite, on 45 claims (12 small loops, 33 from real crates), two runs with other random changes | 0 false accepted out of 5,317 and 5,302. 183 and 175 accepted that are still true |
| Other names for all functions, modules, files and globals | same claims, same proofs, for all 45 claims of the test suite |
| Compiled code against the claim, run by hand | equal: two mixers and two variable-length codes with made-up constants |
| A loop that is wrong for one input in 2^64 | refused. No sample finds that input, the solvers do |
| The new test file, 18 tests | passed twice in a row on the committed code. The first full run failed two tests. Both were faults of the tests, no proof was wrong |
| The existing suite, `test_pare_contract.py` | **154 of 156 pass in one run with 3 workers, 2 fail.** Both pass when run alone. They are old faults of that suite, see below |
| Contracts of fast paths that hide their way out | refused, or the change was proved to mean nothing |

- **544 changed claims did pass, because they are still true.** The gate proves a changed claim from scratch and does not know that it was changed. By kind:
  276 name another node that has the same value or makes no difference in that case, 83 change a one-bit constant from 1 to 3, which is 1 again after cutting,
  159 leave out a condition, a name or a hint that the rest already covers, 26 are small things such as xor for add where one side is 0. None is an entry of a table.
- **16,210 sounds stronger than it is.** Two loops with very long claims (`yazi` `find_match` and `serde_json` `skip_to_escape`) make up 8,405 of them, and many changes there
  fail on form, such as a wrong width or a formula that got too long, before anything has to be proved.
- The second opinion shows 4,158 of the refused versions to be false. For the others the refusal stands alone. It is separate code that runs contracts on plain integers: a sample, not a proof.
- The search has time limits, so on a busy machine it can end at another claim that is also true. It happened once, for one loop of `urlencoding`. So the names test
  compares proofs of the same claim strictly, and lets the search itself try up to three times.
- **The two failures of the existing suite** come from jobs that leave something switched on in their worker process. It shows with 3 workers, the limit of this sprint,
  because then no worker is fresh any more. `test_every_rule_in_both_solvers` fails the same way on `020c878` without my files: line monitoring stays off for lines seen before.
  `test_prove_has_no_counterexample` breaks because `job_strict_same` (line 2567) sets `STRICT_SMT` and never resets it. Not fixed, since that file was not mine to edit.
- The tests run small loops from this repo and 33 loops from real crates. They need `target/scratch/targets.json`, which is not in git. Without it the real-crate tests say so and skip.

## Still open

| Loop | Share | Why |
|---|---|---|
| `urlencoding` L1 | 31.83 whole | a null-pointer test and a capacity test multiply the five natural cases |
| `hound` L1 | 49.98 fast | five sample formats in one turn, conditions with 9 to 11 kinds of operations |
| `ruzstd` L1 (sequences) | 18.24 fast | not even tried: 5,082 nodes and 37 exits in one turn, and the plug-ins stop at 4,000 nodes |
| `ruzstd` `update_state_triple` | 14.76 whole | a function without a loop. These laws are about loops |
| `yazi_decompress` L10 | 60.78 whole | a whole DEFLATE symbol per turn. Ran out of time at 150 s |
| `base32` L1 | 60.76 whole | too long, and it needs a word for counting padding |
| `sha1` | 98.99 whole | out of scope by decision |
| `jpeg_decoder` L0 | 46.70 whole | needs a word for clamping, and the function it calls has no claim |
| `claxon` L0 | 53.04 whole | a whole decoder in one turn |

## What is left to do for whoever merges this

- **Wire it in.** `hacks.gate`, `census.py`, `pare-scan` and `runtime_bench.py` do not know these claims. `hacks.py` was off limits for this track. It needs both plug-ins in
  `everything()`, both laws in `CLAIMS` and `WHOLE`, and `hacks.gate` has to hand them to `varlen.verify_extra_claim`.
- Functions that contain these loops may then become explained as compositions. That is not measured and not in the numbers.
- Two new files in the package change the hash of the checker, so the next benchmark run proves everything again.
- It is slow in places: one loop of `num_bigint` takes two minutes for 0.16% of the runtime.

Run it: `python3 -B tools/test_pare_mixers_varlen.py -v` (about 12 minutes), `--coverage` for the numbers above (6 minutes), `--audit` for every claim they count (about 16 minutes). Three workers each.

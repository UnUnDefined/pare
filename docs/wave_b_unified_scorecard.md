# Wave B: unified scorecard

Date: 2026-12-23. Branch `feat/wave-b-wire-and-quiet-bench`, based on `c3fb5f2`. All results come from the checker of commit `7ba05ee`. No code was changed after Val-2 was opened.

**How to read the numbers:** always `prev -> newest (multiplier)`, and the multiplier is newest divided by prev. For what is explained, above 1x is better. For instructions and time, below 1x is better.
Track 7 wrote its ratios the other way round.

## The short version

- **The `freeze` hole is closed.** A second translator refuted 0 of 2,448 claims from the new runs. Runs on concrete inputs contradicted 0 of 2,928 proofs. Both numbers cover every proof of the runs.
- **Blind Val-2: 29.3% -> 36.1% explained (1.232x).** Most of that is the weakest kind of claim. Without it the step is **29.3% -> 31.3% (1.068x)**. That is the number I would quote.
- **Val-1 looked twice as good** (19.7% -> 32.8%), because Wave A picked its work from Val-1 hotspots. Mixers are the largest gain there and explain nothing on Val-2.
- **Blind speedup: none.** The safe default finds no loop to replace in Val-2 and changes nothing (1.000x). With every proved rewrite on, Val-2 gets 1.3% slower, and one program needs 62% more time.
- **On the known splits it is the old story.** Layer 2B: Train 0.892x time, which is mostly `hex` and `adler2`, and Val-1 0.996x. Layer 2A: two programs 3% to 4% faster, no gain on average on Val-1.
- **Every rewritten program computed the right result.** All 84 workloads, every build, every timed run.
- **Compile overhead: 1.045x -> 1.021x** of CPU time. **Discovery got slower: 922 -> 1,279 CPU seconds (1.39x)** on Train and Val-1, because there are more kinds of claims to look for.
- **One self-test is red** because of my wiring (part 6). It affects no number here, and the fix is one line that waits for your word.
- **More explained code has not meant faster code so far.** Wave C should treat them as two goals.

## 1. The four debts

| Debt | What was wrong | Now | Check |
|---|---|---|---|
| `freeze` in terms.py | `freeze(x +nsw 1)` was read as `x + 1`. If the addition overflows, LLVM may pick any value, so a panic that can really happen was "proved" dead | A freeze stands for any value wherever its operand may be poison. Where the operand cannot be poison it is still the operand | The example from the brief is refused with `nsw`, and proved without the flag or with a proved fact that it never overflows. The old code called the live panic dead |
| Hashes of the C++ sources | Three places hashed or matched only `pare_contract.cpp`, which since Track 4 is a small file that includes the rest | All of `llvm-plugin/src/` is included | Leaks in `src/` count in `sanitize.py` |
| `isa_cover.py` on floating point | A silent `ValueError` ended the plug-in for the region | Such loads are skipped | No plug-in errors in the runs below |
| Two tests that depended on the order of work | State was left behind in a worker that is used again | The state is reset | 162 of 162 with 6 workers and with 3 (one test is new) |

`val2_bench.py` needed no change for the hash: it calls the function in `runtime_bench.py`.

**What `freeze` still does not cover.** Loads, arguments and results of calls count as real values. Poison that a contract does not show is not seen (an element inserted past the end of a vector,
`!range` without `!noundef`). pare-scan and `fingerprint.py` still read a freeze as its operand. They only suggest and rule out guesses, and never prove anything.

## 2. Wiring

- **One gate.** `hacks.gate` judges all claims. Mixers, varlen and float laws are handed to their own checkers, which use both solvers.
- **Separate columns.** `one law`, `cases`, `composed`, `mixers`, `varlen`, `one case` and `float law` add up to `explained`. `old kinds` is what is left without the four new ones, also not inside a
  composed claim. That is the number to compare with earlier reports.
- **`one case` stands apart** because it is the weakest word: a VarlenLaw that needs no cases, in words that each count as one operation. A test loop that was written so that nobody could explain it
  passes with it: three values get names, and the rest is short in terms of those.
- **`firm` is new.** A composed claim can have a `one case` inside, and then the `composed` column hides it. `firm` is `explained` without any region that rests on one. On `hound` that is the whole gain.
- **Small tables (H2) are off** unless `--tables` is given. Dead branches and loop copies (H1, H3) are as they were.

**The merge had broken varlen, and git could not see it.** Track 4 sped up the case search in a class that Track 1's search is built on. Two things went wrong together:

1. Every varlen search crashed. The subclass had its own copy of the constructor and did not get two new fields. It calls the parent's constructor now.
2. A new memo for the length of formulas did not know about varlen's shorter readings. That cost the largest loop of `ahash` its explanation. Varlen measures anew now.

After both fixes all 33 real loops from Track 1's list are explained again, by the kind of claim they had there. The tests for those loops had been skipped since the merge, because the file they need was not in git.
`test_pare_mixers_varlen.py --targets` writes it now.

**The wiring broke one thing too, and the full test run found it.** `census.py audit` crashed on a composed claim with a new kind of claim inside. It now proves such a part again and compares
everything around it with concrete runs. The new kinds have judges of their own, in their tests.

## 3. How much is explained

Shares of the executed instructions outside libc, every workload with the same weight. `prev` is `020c878` for Train and Val-1, and `val2_baseline.json` for Val-2.

| | Train (25) | Val-1 (28) | **Val-2, blind (31)** |
|---|---|---|---|
| **Explained** | 50.83% -> 57.00% (1.121x) | 19.68% -> 32.76% (1.665x) | **29.34% -> 36.14% (1.232x)** |
| **Firm: without anything that rests on one case** | 50.83% -> 54.81% (1.078x) | 19.68% -> 28.42% (1.444x) | **29.34% -> 31.34% (1.068x)** |
| Old kinds only | 50.83% -> 50.83% (1.000x) | 19.68% -> 19.37% (0.984x) | 29.34% -> 29.10% (0.992x) |
| Fast paths, counted apart | 10.52% -> 10.61% (1.008x) | 9.79% -> 18.96% (1.938x) | 11.37% -> 11.53% (1.014x) |
| Pieces, counted apart | 3.81% -> 3.81% (1.000x) | 11.70% -> 11.82% (1.010x) | 6.34% -> 6.48% (1.024x) |
| Explained in code LLVM left scalar | 30.74% -> 34.72% (1.130x) | 11.19% -> 17.52% (1.565x) | 15.51% -> 20.19% (1.302x) |
| Whole contracts | 71.95%, unchanged | 42.24%, unchanged | 54.52%, unchanged |
| Workloads where at least half a point more is explained | 6 | 14 | 9 |

What `explained` is made of now, in points:

| | One law | Cases | Composed | Float law | Mixers | Varlen | One case | Sum |
|---|---|---|---|---|---|---|---|---|
| Train | 34.51 | 7.51 | 9.99 | 0.02 | 3.88 | 0.08 | 1.00 | 57.00 |
| Val-1 | 14.00 | 3.96 | 1.42 | 2.03 | 6.38 | 0.64 | 4.33 | 32.76 |
| **Val-2** | 25.41 | 1.70 | 2.02 | 2.02 | **0.00** | 0.23 | **4.77** | 36.14 |
| Val-1, fast paths | 3.95 | 4.31 | 1.52 | 0.00 | 0.00 | 2.90 | 6.28 | 18.96 |
| Val-2, fast paths | 3.46 | 6.27 | 1.64 | 0.00 | 0.00 | 0.00 | 0.16 | 11.53 |

**What the blind split says:**

- **Half of the Val-1 gain does not carry over.** +13.1 points on Val-1, +6.8 on Val-2. For `firm` it is +8.7 against +2.0. Wave A chose what to build by looking at Val-1 hotspots, so Val-1 is not blind any more.
- **Mixers explain nothing on Val-2.** On Val-1 they are the largest gain, and almost all of it is two hash crates. The hashes in Val-2 had one law before already, or pass only as one case.
- **70% of the Val-2 gain is one case.** It is true and proved, and it says little.
- **Float laws do generalize.** 2.02 points on Val-2 against 2.03 on Val-1, on crates nobody had looked at.
- **Fast paths did not move.** +9.2 points on Val-1, +0.2 on Val-2.

By paradigm on Val-2. This table and the means are all I took from the split. The numbers per workload are in `val2_wave_b.json`, and whoever builds Wave C should not open it, or Val-2 is burnt as well.

| Paradigm | Workloads | Whole | Explained | Firm | Float law | Varlen | One case | Fast paths | Pieces |
|---|---|---|---|---|---|---|---|---|---|
| Hashes and checksums | 5 | 87.6 | 64.5 -> 76.2 (1.18x) | 64.5 | 0.0 | 0.0 | 11.7 | 0.0 -> 0.0 | 0.0 -> 0.0 |
| Floating point, geometry, DSP | 4 | 91.9 | 18.9 -> 34.6 (1.83x) | 34.6 | 15.6 | 0.0 | 0.0 | 3.3 -> 3.3 | 0.8 -> 1.5 |
| Compression and varint codecs | 6 | 33.1 | 30.0 -> 30.0 (1.00x) | 28.7 | 0.0 | 0.0 | 1.3 | 18.3 -> 18.3 | 9.4 -> 9.4 |
| Parsers and serializers | 6 | 28.6 | 20.8 -> 24.9 (1.20x) | 22.0 | 0.0 | 1.2 | 2.7 | 12.3 -> 12.7 | 12.3 -> 12.5 |
| Text, encoding, diff, matching | 5 | 44.4 | 28.3 -> 36.9 (1.30x) | 28.3 | 0.0 | 0.0 | 8.6 | 11.1 -> 11.7 | 11.2 -> 11.2 |
| Image and binary formats | 5 | 58.5 | 13.0 -> 17.4 (1.34x) | 13.0 | 0.0 | 0.0 | 4.5 | 20.0 -> 20.0 | 1.4 -> 1.4 |

**Small print:**

- Largest movers on Val-1: `xxh64` +88.6 and `seahash` +83.3 (mixers), `nalgebra` +56.9 (float law), `unsigned_varint` +48.7 and `bmp` +30.9 (one case). On Train: `murmur3` +92.7 (mixers), `hound` +50.0 (rests on one case).
- `old kinds` fell a little because of `jpeg_decoder`: a proof by cases did not finish in its time and `one case` took its place (9.5 points). The same happened once on Val-2. Solver limits are in seconds, so single regions can change sides between runs.
- The official run on Train and Val-1 gave the same shares as a trial run before it, for each of the 53 workloads.

### Second opinions on the new proofs

| | Proofs | Refuted | Agreed | Rest |
|---|---|---|---|---|
| Separate translator and Z3 (`independent_smt.py`), Train and Val-1 | 1,604 | **0** | 969 | 629 laws without a formula, 4 undecided, 2 not supported |
| The same, Val-2 | 844 | **0** | 532 | 312 laws without a formula |
| Runs on concrete inputs, Train and Val-1 | 1,917 | **0** | 1,189 | 728 have nothing to compare, or could not be run |
| The same, Val-2 | 1,011 | **0** | 666 | 345 the same |

- These are all proofs of the runs above, not a sample.
- `independent_smt.py` reads only dead checks, covers, laws and equal contracts. **The new kinds are checked by runs alone**: 13 mixers, 50 varlen laws, 52 float laws and 2 float nests, with 4.5 million comparisons and no contradiction.
- The runs first contradicted 11 laws. All 11 were formulas a plug-in had suggested, and the checker had dropped them and reported its own. My script judged the suggestion. **They are still in the `claim` field of the saved proofs**, so whoever reads
  that field has to pass it through `audit.used` first.

## 4. Does it make programs faster?

One process at a time, the workload on CPU 0, load average 0.6 to 1.4, except for the first minute or two (2.6 falling to 1.5, left over from the jobs before). Windows was in use and took about half a core for a browser, chat
programs and an editor. I did not close anything. Everything was timed in two full passes. The median difference between them is 0.3%. Six of 284 pairs differ by 3% to 9%, all in programs that run less than 0.2 ms.

**The floor is higher than the intervals say.** The 95% intervals cover the noise between runs. They do not cover where the linker puts the code. Programs with exactly the same instruction count differ by up to 8% between
two builds (`wildmatch`, `urlencoding`), and do so in both passes. **So a difference below about 5% in one workload is no evidence for a hint or a kernel**, however narrow its interval is.

### Layer 2A: compiler hints (H1 and H3, small tables off)

404 hints on Train and 373 on Val-1, none of them a table. 400 rounds (250 for `roxmltree`, `num_bigint` and `jpeg_decoder`), medians of paired ratios. These are the 21 workloads whose instruction count changed.
**Placebo** simplifies the same functions again without any hint. What it gains needs no proof.

| Workload | Split | Instructions, native -> hints | Placebo | Time in ms, native -> hints | 95% interval | Placebo, time | Second pass |
|---|---|---|---|---|---|---|---|
| yazi_decompress | Train | 6,135,841 -> 5,281,841 (0.861x) | 1.006x | 0.291 -> 0.279 (0.960x) | 0.957 to 0.964 | 0.994x | 0.955x |
| yazi_compress | Train | 9,424,879 -> 8,256,691 (0.876x) | 1.002x | 0.705 -> 0.705 (1.002x) | 0.999 to 1.005 | 1.002x | 0.999x |
| hound | Train | 13,299,952 -> 12,519,946 (0.941x) | 0.941x | 0.716 -> 0.695 (0.964x) | 0.960 to 0.968 | 0.971x | 0.965x |
| url_parse | Val-1 | 11,387,350 -> 10,728,875 (0.942x) | 0.942x | 0.487 -> 0.505 (1.037x) | 1.033 to 1.041 | 0.992x | 1.038x |
| jpeg_decoder | Val-1 | 118,285,351 -> 112,624,071 (0.952x) | 1.001x | 5.183 -> 5.021 (0.968x) | 0.965 to 0.971 | 1.004x | 0.967x |
| libflate_decompress | Val-1 | 5,761,646 -> 5,526,093 (0.959x) | 0.959x | 0.361 -> 0.359 (0.994x) | 0.992 to 0.997 | 0.998x | 0.997x |
| lz4_compress | Train | 1,560,486 -> 1,507,650 (0.966x) | 0.995x | 0.166 -> 0.164 (0.986x) | 0.982 to 0.993 | 1.010x | 0.991x |
| serde_json_write | Val-1 | 10,322,252 -> 10,015,504 (0.970x) | 0.970x | 0.583 -> 0.611 (1.058x) | 1.053 to 1.063 | 0.970x | 1.048x |
| bmp | Val-1 | 5,956,874 -> 5,809,421 (0.975x) | 1.000x | 0.277 -> 0.276 (0.993x) | 0.989 to 0.995 | 0.993x | 0.990x |
| claxon | Train | 7,239,618 -> 7,141,286 (0.986x) | 0.986x | 0.402 -> 0.398 (0.991x) | 0.990 to 0.993 | 0.993x | 0.991x |
| fst_query | Val-1 | 26,227,226 -> 25,951,285 (0.989x) | 0.989x | 1.433 -> 1.435 (1.002x) | 1.000 to 1.005 | 0.989x | 1.002x |
| num_bigint | Train | 62,100,540 -> 61,705,503 (0.994x) | 0.997x | 3.194 -> 3.185 (0.997x) | 0.995 to 0.998 | 1.020x | 0.997x |
| tinyjson | Val-1 | 28,047,395 -> 27,939,489 (0.996x) | 0.996x | 1.583 -> 1.532 (0.967x) | 0.965 to 0.970 | 1.033x | 0.968x |
| bzip2_compress | Val-1 | 44,268,151 -> 44,143,382 (0.997x) | 0.992x | 4.174 -> 4.240 (1.014x) | 1.012 to 1.017 | 1.007x | 1.015x |
| toml | Val-1 | 21,047,381 -> 20,988,293 (0.997x) | 0.997x | 1.537 -> 1.548 (1.002x) | 1.000 to 1.004 | 0.997x | 1.005x |
| http | Train | 8,030,686 -> 8,017,353 (0.998x) | 1.000x | 0.317 -> 0.326 (1.031x) | 1.028 to 1.034 | 1.016x | 1.028x |
| json_rust | Train | 3,053,347 -> 3,050,201 (0.999x) | 1.000x | 0.140 -> 0.138 (0.987x) | 0.983 to 0.992 | 0.990x | 0.986x |
| roxmltree | Train | 237,075,343 -> 236,872,555 (0.999x) | 0.999x | 11.923 -> 11.332 (0.950x) | 0.947 to 0.953 | 0.949x | 0.951x |
| rkyv | Val-1 | 2,487,986 -> 2,485,982 (0.999x) | 1.000x | 0.159 -> 0.159 (0.998x) | 0.996 to 1.001 | 0.996x | 0.997x |
| nalgebra | Val-1 | 734,840 -> 736,839 (1.003x) | 1.003x | 0.041 -> 0.042 (1.010x) | 1.005 to 1.014 | 1.010x | 1.012x |
| bzip2_decompress | Val-1 | 17,579,908 -> 17,703,141 (1.007x) | 1.026x | 1.589 -> 1.598 (1.012x) | 1.006 to 1.016 | 0.999x | 1.010x |

| Mean | Placebo | Hints without loop copies | All hints |
|---|---|---|---|
| Train, instructions, all 25 | 0.997x | 0.995x | **0.984x** |
| Val-1, instructions, all 28 | 0.996x | 0.993x | **0.992x** |
| Train, time, the 9 that changed (two passes) | 0.994x / 0.992x | 0.993x / 0.993x | **0.985x / 0.985x** |
| Val-1, time, the 12 that changed (two passes) | 0.999x / 1.000x | 0.993x / 0.992x | **1.004x / 1.004x** |

- **What is left on a quiet machine:** `yazi_decompress` 0.960x and `jpeg_decoder` 0.968x, where the placebo does nothing. Both come from loop copies (H3). They are near the floor, but Track 6 saw the same two at the same size.
- **`hound`, `roxmltree`, `url_parse` and `serde_json_write` are not wins of a proof.** The placebo has the same instruction counts.
- **`yazi_compress` still runs 12% fewer instructions in the same time.**
- **Val-1 is slower on average because of two programs,** `url_parse` (1.037x) and `serde_json_write` (1.058x). All arms execute the same number of instructions there, and without loop copies the same programs are at 0.997x and 0.979x. So this is
  most likely where the code landed, and it shows how little these means can carry.
- `bzip2_decompress` was 1.043x in Track 6's busy runs and is 1.012x now.
- All 212 runs of the check gave the right result.

### Layer 2B: x86 kernels, functions chosen by a profile

Both sides are built with `-C target-cpu=native`. 41 paired rounds. What to keep was chosen by instruction counts on the same workloads, so this is the best case.

| Workload | Split | Instructions, native -> Pare | Time in ms, native -> Pare, medians | 95% interval | Second pass |
|---|---|---|---|---|---|
| hex | Train | 5,546,248 -> 593,792 (0.107x) | 0.235 -> 0.047 (0.198x) | 0.188 to 0.208 | 0.204x |
| adler2 | Train | 4,675,217 -> 851,057 (0.182x) | 0.175 -> 0.079 (0.439x) | 0.417 to 0.455 | 0.425x |
| num_bigint | Train | 58,907,055 -> 44,860,521 (0.762x) | 3.193 -> 2.734 (0.855x) | 0.851 to 0.859 | 0.857x |
| http | Train | 8,079,686 -> 6,225,010 (0.770x) | 0.327 -> 0.301 (0.927x) | 0.912 to 0.952 | 0.944x |
| json_rust | Train | 3,053,347 -> 2,659,119 (0.871x) | 0.135 -> 0.125 (0.922x) | 0.919 to 0.938 | 0.931x |
| pulldown_cmark | Train | 13,874,447 -> 12,538,049 (0.904x) | 1.003 -> 0.973 (0.968x) | 0.958 to 0.984 | 0.968x |
| roxmltree | Train | 237,025,000 -> 236,340,400 (0.997x) | 11.255 -> 11.236 (0.993x) | 0.989 to 1.000 | 0.996x |
| serde_json_write | Val-1 | 10,322,252 -> 9,561,820 (0.926x) | 0.610 -> 0.515 (0.846x) | 0.834 to 0.857 | 0.837x |
| toml | Val-1 | 21,073,831 -> 19,697,375 (0.935x) | 1.550 -> 1.473 (0.955x) | 0.945 to 0.966 | 0.949x |
| url_parse | Val-1 | 11,387,350 -> 10,875,902 (0.955x) | 0.494 -> 0.495 (0.996x) | 0.983 to 1.019 | 1.014x |
| fst_build | Val-1 | 34,028,592 -> 33,660,112 (0.989x) | 2.812 -> 2.817 (1.008x) | 0.997 to 1.014 | 1.004x |
| ruzstd | Val-1 | 9,684,431 -> 9,676,149 (0.999x) | 0.551 -> 0.546 (0.996x) | 0.987 to 1.003 | 0.988x |

| Mean | Instructions | Time (two passes) | Time of the workloads without a kernel |
|---|---|---|---|
| Train (25) | 0.828x | **0.892x / 0.892x** | 0.996x / 0.994x |
| Val-1 (28) | 0.993x | **0.996x / 0.996x** | 1.005x / 1.005x |

Without `hex` and `adler2` Train is at 0.982x in time. On Val-1 `serde_json_write` and `toml` are real, and the rest is flat.

### Layer 2B without a profile, and the first look at Val-2

Both arms were fixed in the code before Val-2 was opened, from what Track 7 wrote: "Without a profile, scans should stay off by default." **Safe** is every proved kernel except scans. **All** is everything that is proved.

| | Loops replaced | Workloads with other counts | Instructions | Time (two passes) | Right results |
|---|---|---|---|---|---|
| Train, safe | 9 | 4 of 25 | 0.845x | 0.898x / 0.894x | 25 of 25 |
| Train, all | 157 | 10 of 25 | 0.829x | 0.888x / 0.885x | 25 of 25 |
| Val-1, safe | 1 | 1 of 28 | 1.000x | 1.001x / 0.999x | 28 of 28 |
| Val-1, all | 122 | 12 of 28 | 1.002x | 1.015x / 1.014x | 28 of 28 |
| **Val-2, safe** | **0** | 0 of 31 | **1.000x** | **1.001x / 1.001x** | 31 of 31 |
| **Val-2, all** | **49** | 6 of 31 | **1.004x** | **1.013x / 1.015x** | 31 of 31 |

- **On Val-2 only scans were proved.** None of its loops matches the hex, Adler, limb or CRC-32C kernel, so the safe default has nothing to do.
- **Two workloads carry the loss.** `urlencoding` on Val-1 (0.194 -> 0.338 ms, 1.744x) and one parser on Val-2 (1.621x) have searches that stop after a few bytes. The best scan gains are `serde_json_write` (0.830x) and
  `json_rust` (0.925x). On Val-2 the best is 0.931x, in a program that executes 1.5% more instructions.
- "Right" means the same checksum as the native build, and as the recorded one. The exception is `ahash`, whose native build gives another value than the recorded one with and without Pare, because it uses AES
  instructions when it finds them.
- As in part 3, I name no Val-2 workload. The numbers are in `wave_b_wallclock.json`.

## 5. Compile time and discovery time

**The contract plugin,** all switches on, 12 Train crates, 11 rounds, one job on CPU 0. No plugin, the plugin of `020c878` and the one of today take turns:

| | No plugin | prev (`020c878`) | Newest | Newest against prev |
|---|---|---|---|---|
| CPU time, sum of medians | 16.83 s | 17.58 s (1.045x) | 17.19 s (**1.021x**) | 0.977x |
| 95% interval | | 1.041 to 1.058 | 1.016 to 1.031 | 0.967 to 0.980 |
| Wall time | 16.64 s | 17.52 s (1.053x) | 17.17 s (1.032x) | 0.980x |

Track 4 had 1.051x -> 1.023x. Its report does not list its 12 crates, so mine are probably not the same ones. `roxmltree` (1.037x) and `pulldown-cmark` (1.030x) are the most expensive.

**Discovery,** all executed regions:

| | prev (`020c878`) | Wave B, cold | Wave B, with a proof cache | Everything on disk |
|---|---|---|---|---|
| Train and Val-1, 1,167 regions, CPU | 922 s | 1,279 s (**1.387x**) | 823 s (0.63x of cold) | 0 s |
| the same, wall | 236.5 s, 4 workers | 218.1 s, 6 workers | 140.0 s | 0.4 s |
| Val-2, 594 regions, CPU | 490 s | 542 s (**1.106x**) | 401 s (0.75x of cold) | 0 s |
| the same, wall | 168.9 s, 3 workers | 96.7 s, 6 workers | 72.0 s | 0.2 s |

- The wall times look better only because there were more workers. CPU time is the fair comparison.
- Against the merged Wave A (`c3fb5f2`, 806 CPU seconds on the same machine) it is 1.59x. That version did not look for the new kinds.
- The cold runs for this table were done again after the official ones (1,307 and 533 CPU seconds). The cache columns are relative to those.

Where the 1,279 seconds went:

| Plug-in | CPU | Found something | Ran out of time | Another plug-in explains the region | Found nothing |
|---|---|---|---|---|---|
| composed | 340 s | 55 s | 163 s | 12 s | 111 s |
| varlen | 309 s | 82 s | 102 s | 89 s | 36 s |
| branches | 130 s | 45 s | 0 s | 26 s | 59 s |
| algebra | 125 s | 54 s | 41 s | 3 s | 26 s |
| mixers and float laws together | 22 s | 12 s | 0 s | 2 s | 7 s |

The rest is the check of the contracts (151 s), dead guards, codecs and small things.

## 6. Tests

All on the commit that made the results, never more than 6 workers:

| Suite | Result |
|---|---|
| `test_pare_contract.py` | 162 of 162 with `--workers 6` (337 s) and with `--workers 3` (474 s) |
| `test_pare_contract_cpp_ext.py` | 53 of 53, twice. A run before that had one impossible failure, see part 7 |
| `test_pare_mixers_varlen.py` | 21 of 21 |
| `test_pare_float_laws.py` | 18 of 18 |
| `test_pare_independent_smt.py` | 15 of 15 |
| `test_pare_std_summaries.py` | 13 of 13 |
| `test_pare_opt_hints.py` | 31 of 31 |
| `test_pare_opt_x86.py` | 19 of 19, none skipped once the benchmark had run |
| `test_imports.py`, `test_bench.py` | 2 of 2, 17 of 17 |
| `llvm-plugin/sanitize.py` | 319 runs, 0 ASan or UBSan errors, `llvm-plugin/src/` counted |
| `cargo test --workspace --offline` | all pass |
| `tools/pare_bench/test_val2_bench.py` | **18 of 19, one error**, see below |

No checkout has changes.

**One test is red, and I left it red.** `test_val2_bench.py` was not on the list, and I ran it only after the blind run. `test_complete_and_blind` stops with `KeyError: 'float law'`: it looks for today's columns in
`val2_baseline.json`, which is older than they are. My wiring caused that. No score depends on it, and I recomputed all saved means of all three splits from the workloads. The brief allows no code changes after Val-2 was seen, so the fix
is not in the branch. It is one line, line 211: `for s in set(bench.SHARES) & set(r["mean"]):`. With it 19 of 19 pass in a copy.

## 7. What went wrong

- **The processor.** The first official run on Train and Val-1 stopped because one job crashed twice, and so did one of the timing runs for discovery. It was the same region of `nalgebra` both times, so I first took it for a bug. The job alone, 126 more
  times: 0 crashes in 108 tries with six at once, 1 crash in 18 tries with one at a time, and the crashes are in different places every time. That fits the known defect of this machine and does not prove it.
  Both runs were started again from zero.
- **One silent wrong result.** A test failed because a list contained a value that the line before had just excluded, in a single thread with fixed random numbers. It passed in all three other runs of the same code.
- **Is the scorecard affected?** I do not think so. The official run and a trial run gave the same shares for all 53 workloads, a wrong "proved" would need both solvers to fail on the same question, and the cross-check in part 3 found nothing.
- **I broke the 6-worker rule twice,** for about a minute with up to 10 processes and for 22 seconds with 9, when two jobs overlapped. Nothing crashed. After that a lock handed out the worker slots.
- **`docs/layer1_arch_speed_soundness_report.md` was merged with three placeholders** (`@@VERDICT@@`, `@@TESTS@@`, `@@MERGE@@`). I left it alone. It needs its author.

## 8. What I would do in Wave C

Chosen from Train and Val-1, plus the means of Val-2. Order is by what I expect per day of work.

**Run speed**

1. **Make scans safe without a profile.** The proofs exist, only the default is missing. Read the first bytes (about 16) one at a time and switch to vectors after that, with the threshold chosen on Train. Today two workloads spoil it: without `urlencoding`
   the "all" arm would be at 0.994x on Val-1, and without its worst parser at 0.998x on Val-2. The gains that would become the default are `serde_json_write` 0.83x, `json_rust` 0.93x, `http` 0.94x and `toml` 0.97x.
   Done when no Train workload is above 1.02x. Expect single programs to win and the blind mean to stay near 1.00x.
2. **A CRC-32 kernel with carry-less multiplication,** behind a length test. CRC-32 is 30% of the instructions in `libflate_decompress` and 27% in `yazi_compress`. Discovery finds the law already, and CRC-32C has been lowered before. The most it can give is 0.70x and 0.73x
   on those two, or 0.987x on the mean of each split.
3. **A law and a kernel for clamped colour conversion.** One scalar loop is 47% of `jpeg_decoder`, and today it only has a shape. This is the largest single loop, and also the most work: the law has to be found first.

I would not put more into dead branches (H1). The placebo saves more than half as many instructions (Train 0.997x against 0.995x, Val-1 0.996x against 0.993x), and the rest is below what the clock can show. Loop copies (H3) can stay as they are: both programs that gain on the clock gain from them.

**Compile and discovery speed**

4. **Stop hopeless searches early.** The 20 slowest of 1,167 regions take 37% of the CPU time (on Val-2, 20 of 594 take 63%). `composed` spends 274 of its 340 seconds on searches that find nothing or run out of time, so remember which parts have failed.
   `varlen` spends 89 seconds on regions that already have a stronger claim, and skipping those saves 7% at once.
5. **Count solver limits in steps, not in seconds.** Then a region cannot change sides because the machine was busy.
6. **Leave the plugin alone.** 2.1% is fine, and the worst crate is at 3.7%.

**Coverage,** if explaining more stays a goal of its own

7. Executed code without a whole contract is the largest gap. On Val-1 22.1% has only its fast path covered and 9.0% is declined, mostly for calls to outside functions. On Val-2 17.3% has only the fast path, and 5.3% is precompiled std.
8. Tighten `one case`, or leave it out of the headline and quote `firm`.

**Before any of that**

9. **A new blind split.** Val-2 has been scored, and this session has seen its timings by workload. It is good for a regression check and no longer for a blind claim.
10. **Let a crashed job run a third time and log it.** One bad core should not end a 4-minute run. The better fix is the processor itself: until it is replaced or its clock is limited, more than 6 workers can bring the whole workstation down.

## 9. How to repeat it

Set `RUSTUP_TOOLCHAIN=nightly-2026-08-15` and use the Python in `envs/simd-bridge`. Run one thing at a time.

```
# part 3
python3 -B tools/pare_bench/runtime_bench.py --split both --fresh --workers 6 --against tools/pare_bench/unified.json
python3 -B tools/pare_bench/val2_bench.py --fresh --workers 6 --against tools/pare_bench/val2_baseline.json

# part 4, Layer 2A: record, plan --fresh, arms, check, count, then time
python3 -B tools/pare_opt_hints/bench_hints.py plan --fresh --split both
taskset -c 2 python3 -B tools/pare_opt_hints/bench_hints.py time --split val --rounds 400 --only WORKLOADS

# part 4, Layer 2B with a profile, then without one
python3 -B tools/pare_opt_x86/bench_x86.py --split both --steps count,wall
taskset -c 2 python3 -B tools/pare_opt_x86/bench_x86.py --split val --steps time --rounds 41
python3 -B tools/pare_opt_x86/bench_x86.py --blind --split val2 --steps build
taskset -c 2 python3 -B tools/pare_opt_x86/bench_x86.py --blind --split val2 --steps time --rounds 41

# part 5, discovery: delete proofs/ and proof-cache/ under target/pare-bench-runtime for a cold run
python3 -B tools/pare_bench/runtime_bench.py --split both --discover-only --workers 6
```

The scripts put the timed program on CPU 0 themselves. The compile timing and the cross-check of all proofs were scripts of this session and are not in git. Their results are.

Data: `tools/pare_bench/wave_b_results.json` (Train and Val-1), `val2_wave_b.json` (Val-2) and `wave_b_wallclock.json` (parts 4 and 5, both passes).

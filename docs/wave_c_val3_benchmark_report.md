# Layer 1: Val-3, the second blind benchmark

Date: 2026-12-23. Branch `feat/wc-blind-val3`. Baseline measured on `be2e14e`, with the same checker as Wave B.

> **If you work on discovery or on an optimization, stop after "Layer 2 on Val-3".** The rest names crates and
> workloads. Do not open `val3_manifest.json`, `val3_bench.py` or `val3_targets/`. Ask for the means instead.

## Verdict

Val-3 has 19 crates and 31 workloads that nobody has tuned Pare on. On this new code Pare explains **35.2%** of the
executed instructions. Without the weakest kind of claim (`one case`) it is **26.1%**. **The second number is the one to quote.**

| Share of executed instructions, mean over workloads | Train (25) | Val-1 (28) | Val-2 (31) | **Val-3 (31)** |
|---|---|---|---|---|
| Region with a complete contract | 72.0% | 42.2% | 54.5% | 58.2% |
| Complete piece between loops | 5.2% | 13.7% | 9.6% | 10.0% |
| Only the fast path has a contract | 14.3% | 22.1% | 17.3% | 10.4% |
| Around the loops of a described function | 1.9% | 7.3% | 5.0% | 8.2% |
| Region without a contract | 3.1% | 9.0% | 5.6% | 6.2% |
| No region | 3.5% | 5.6% | 8.0% | 7.1% |
| **Explained**, complete regions only | 57.0% | 32.8% | 36.1% | 35.2% |
| of it one law or one name | 34.5% | 14.0% | 25.4% | 11.8% |
| of it by cases | 7.5% | 4.0% | 1.7% | 5.9% |
| of it a composition | 10.0% | 1.4% | 2.0% | 1.0% |
| of it mixers | 3.9% | 6.4% | 0.0% | 0.0% |
| of it varying length | 0.1% | 0.6% | 0.2% | 2.3% |
| of it float laws | 0.0% | 2.0% | 2.0% | 5.2% |
| of it one case, the weakest claim | 1.0% | 4.3% | 4.8% | 8.8% |
| **Firm**: explained without any `one case` | 54.8% | 28.4% | 31.3% | 26.1% |
| Explained by the kinds from before Wave B | 50.8% | 19.4% | 29.1% | 18.6% |
| Complete, floating point, no law | 0.0% | 0.0% | 2.4% | 0.0% |
| Complete, long formulas only | 3.6% | 5.6% | 10.5% | 6.2% |
| Complete, only a part proved | 3.6% | 0.2% | 0.6% | 6.6% |
| Explained pieces, counted apart | 3.8% | 11.8% | 6.5% | 5.5% |
| Explained fast paths, counted apart | 10.6% | 19.0% | 11.5% | 5.2% |
| Code that LLVM left scalar | 62.9% | 52.9% | 54.8% | 73.4% |
| Explained code that LLVM left scalar | 34.7% | 17.5% | 20.2% | 20.8% |

The first six rows add up to 100. "Explained" counts only regions with a complete contract where every law is proved.

What this says:

- **Blind code is explained about as well as in Val-2.** Firm is 26.1% here and 31.3% there. The difference of 5.2 points means
  nothing yet: its 95% interval goes from -21.6 to 11.4.
- **The gap to Train is real.** Firm is 28.7 points below it (95% interval 10 to 46).
- **The margin is wide.** Another choice of similar crates would give between 15.5% and 38.5% firm (95% interval).
- **Mixers explain next to nothing on either blind split** (0.0% on Val-2 and Val-3 after rounding, 6.4% on Val-1, whose hotspots they were made for).
- **More of this code is scalar**: 73.4% against 54.8% in Val-2. That leaves more for an optimizer to work on.

Use Val-3 for before and after on the same workloads. That comparison does not have the wide margin, because the crates stay
the same.

## By kind of code

Percent of executed instructions, mean over the workloads of each kind.

| Kind | Workloads | Whole | Pieces | Fast path | Around | Declined | No region | **Explained** | **Firm** | One law | Expl. pieces | Expl. fast | Float, no law | Scalar | Scalar, expl. |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Hashes and checksums | 4 | 65.7 | 1.3 | 0.0 | 19.4 | 13.3 | 0.2 | **32.2** | 32.2 | 29.2 | 1.1 | 0.0 | 0.0 | 99.9 | 32.2 |
| Floating point, geometry, DSP | 5 | 59.5 | 2.6 | 12.1 | 22.7 | 2.6 | 0.4 | **29.8** | 29.8 | 1.7 | 0.8 | 0.1 | 0.0 | 94.4 | 29.6 |
| Compression and varint codecs | 6 | 73.0 | 11.6 | 7.7 | 0.0 | 2.4 | 5.3 | **42.4** | 27.0 | 13.8 | 3.4 | 7.7 | 0.0 | 68.2 | 25.8 |
| Parsers and serializers | 6 | 13.5 | 29.0 | 20.0 | 3.0 | 13.2 | 21.3 | **12.8** | 12.8 | 9.7 | 16.0 | 12.2 | 0.0 | 74.5 | 11.1 |
| Text, encoding, diff, matching | 5 | 79.7 | 1.3 | 9.2 | 5.6 | 0.6 | 3.5 | **72.4** | 34.9 | 15.5 | 1.0 | 1.7 | 0.0 | 40.7 | 25.1 |
| Image and binary formats | 5 | 65.3 | 8.4 | 9.6 | 3.2 | 5.7 | 7.9 | **23.7** | 23.7 | 4.4 | 8.0 | 6.5 | 0.0 | 68.7 | 4.4 |
| **Mean of the 31 workloads** | 31 | **58.2** | **10.0** | **10.4** | **8.2** | **6.2** | **7.1** | **35.2** | **26.1** | **11.8** | **5.5** | **5.2** | **0.0** | **73.4** | **20.8** |

- **Text** is explained best, but half of that is `one case`. **Parsers** are worst: only 13% of their work has a complete contract.
- **Floating point** gets nearly all of its share from the float laws of Wave B.
- **Image and binary formats** have complete contracts for 65% of their work, and laws for 24%.

What stands in the way of a contract, as a mean share of the executed instructions (some regions have several reasons):
code between loops 5.2%, a call out of the module 2.5%, Rust's precompiled library 1.9%, atomics together with calls 1.4%, calls out of the module and into undescribed functions 0.8%, a callee without a complete contract 0.8%.

## Layer 2 on Val-3

Both programs run end to end on this split with one command (`val3_bench.py --x86 --hints`). This was a test of the wiring, with 3 rounds
and a busy machine, so only the instruction counts below mean something. The times do not.

| Build | Instructions, geometric mean, plain -> newest | Workloads that changed | Best and worst workload |
|---|---|---|---|
| Layer 2B, `safe` | 1.000 -> 1.000 (1.000x) | 0 of 31 | 1.000x, 1.000x |
| Layer 2B, `all` | 1.000 -> 1.006 (1.006x) | 7 of 31 | 0.999x, 1.125x |
| Layer 2A, hints | 1.000 -> 0.991 (0.991x) | 15 of 31 | 0.873x, 1.018x |

Below 1x is better. All results were right in every build.

- **Layer 2B gains nothing on blind code**, as on Val-2. `safe` finds no loop to replace, and `all` makes the programs a little worse.
- **Layer 2A saves 0.9% of the instructions**, and 1.0% against its own placebo build. Most of it comes from two workloads.
  Whether that is faster needs a run with more rounds on a quiet machine.

---

**Everything below names the crates.**

## The crates

19 crates, all pure Rust, each at a fixed commit in `/home/micah/work/pare-ood/val3_targets/`.

| Crate | Version | Commit | Licence | What it does | Workloads |
|---|---|---|---|---|---|
| **Hashes and checksums** | | | | | |
| naive-cityhash | 0.2.0 | `8d2a9ef` | MIT/Apache-2.0 | hash (CityHash) | `city_pages`, `city_words` |
| fletcher | 1.0.0 | `2d941b4` | MIT | checksum (Fletcher) | `fletcher` |
| ascon-hash | 0.4.0 | `72d45d8` | Apache-2.0 OR MIT | cryptographic hash (Ascon) | `ascon` |
| **Floating point, geometry, DSP** | | | | | |
| freeverb | 0.2.0 | `f614874` | MIT | signal processing (reverb) | `reverb_hall`, `reverb_plate` |
| delaunator | 1.1.0 | `4cee88d` | ISC | geometry (triangulation) | `delaunay` |
| fastnoise-lite | 1.1.1 | `785f37a` | MIT | noise (simplex, Perlin, cells) | `terrain`, `caves` |
| **Compression and varint codecs** | | | | | |
| lzss | 0.9.1 | `512b916` | MIT | compression (LZSS) | `lzss_compress`, `lzss_decompress` |
| arcode | 0.2.4 | `e4fb881` | MIT | entropy coding (arithmetic coder) | `arith_encode`, `arith_decode` |
| density-rs | 0.16.6 | `5893894` | MIT OR Apache-2.0 | compression (hashed dictionaries) | `density_compress`, `density_decompress` |
| **Parsers and serializers** | | | | | |
| jotdown | 0.10.0 | `5c0d252` | MIT | parser and HTML writer (Djot markup) | `djot` |
| bendy | 0.6.1 | `94cef14` | BSD-3-Clause | parser and writer (Bencode) | `bencode_encode`, `bencode_decode` |
| fasteval | 0.2.4 | `1e5154b` | MIT | parser and evaluator (formulas) | `formula_compile`, `formula_eval` |
| tl | 0.7.8 | `604f644` | MIT | parser (HTML) | `html` |
| **Text, encoding, diff, matching** | | | | | |
| bs58 | 0.5.1 | `e4a65a9` | MIT/Apache-2.0 | text encoding (base 58) | `base58` |
| rapidfuzz | 0.5.0 | `9118921` | MIT | string similarity | `fuzzy_words`, `levenshtein` |
| rust-stemmers | 1.2.0 | `af9d47d` | MIT/BSD-3-Clause | stemming (Snowball) | `stem_english`, `stem_russian` |
| **Image and binary formats** | | | | | |
| qrcodegen | 1.8.0 | `9a217d4` | MIT | image codec (QR codes) | `qr_codes` |
| adpcm | 0.1.2 | `7c76c19` | MIT OR Apache-2.0 | audio codec (IMA ADPCM) | `adpcm_encode`, `adpcm_decode` |
| yasna | 0.6.0 | `3c7f2ba` | MIT OR Apache-2.0 | binary format (ASN.1 DER) | `der_write`, `der_read` |

How they were chosen:

- **New.** No repository, crate or package is in Train, Val-1 or Val-2, and none is a dependency there. The other way round, nothing
  that Val-3 links is a crate of those splits. Helper packages in the same repository count too, which ruled out `cityhasher`,
  `etherparse`, `htmlparser` and `midly`.
- **No x86 code by hand**, by the scan in `corpus.py`, in the crates and in all their linked dependencies. That ruled out `biquad`
  (through `libm`) and `lzokay` (through `zerocopy`).
- **Not famous**, so that they are unlikely to be in a sealed set. **I could not check this against the sealed list**, because
  looking at it is forbidden. Someone who may see it should compare the 19 names once.

`rust-stemmers` is pinned to its release 1.2.0, because the newest commit does not compile.

## Every workload

Percent of the instructions executed outside libc. "ms" is wall-clock time of the plain release build.

| Workload | M instr. | ms | Whole | Pieces | Fast path | Around | Declined | No region | **Explained** | Firm | One law | Expl. pieces | Expl. fast | Scalar, expl. |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **Hashes and checksums** | | | | | | | | | | | | | | |
| `city_pages` | 14.5 | 0.53 | 61.5 | 5.2 | 0.0 | 1.0 | 31.4 | 0.8 | **31.0** | 31.0 | 29.8 | 4.4 | 0.0 | 31.0 |
| `city_words` | 6.3 | 0.36 | 5.3 | 0.0 | 0.0 | 75.7 | 19.1 | 0.0 | **0.0** | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| `fletcher` | 8.8 | 0.40 | 97.8 | 0.1 | 0.0 | 1.1 | 1.0 | 0.0 | **97.8** | 97.8 | 87.0 | 0.0 | 0.0 | 97.8 |
| `ascon` | 7.6 | 0.47 | 98.2 | 0.0 | 0.0 | 0.0 | 1.8 | 0.0 | **0.0** | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| **Floating point, geometry, DSP** | | | | | | | | | | | | | | |
| `reverb_hall` | 34.0 | 1.17 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | **70.0** | 70.0 | 0.0 | 0.0 | 0.0 | 70.0 |
| `reverb_plate` | 25.6 | 0.90 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | **69.1** | 69.1 | 0.0 | 0.0 | 0.0 | 69.1 |
| `delaunay` | 12.4 | 0.98 | 15.4 | 12.9 | 60.5 | 0.0 | 8.9 | 2.2 | **10.1** | 10.1 | 8.6 | 3.9 | 0.5 | 9.0 |
| `terrain` | 20.3 | 1.49 | 16.8 | 0.1 | 0.0 | 81.8 | 1.3 | 0.0 | **0.0** | 0.0 | 0.0 | 0.1 | 0.0 | 0.0 |
| `caves` | 19.7 | 1.25 | 65.5 | 0.0 | 0.0 | 31.7 | 2.7 | 0.0 | **0.0** | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| **Compression and varint codecs** | | | | | | | | | | | | | | |
| `lzss_compress` | 75.0 | 3.24 | 99.4 | 0.4 | 0.1 | 0.0 | 0.0 | 0.1 | **99.3** | 7.2 | 7.2 | 0.2 | 0.1 | 0.0 |
| `lzss_decompress` | 15.4 | 0.99 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | **50.9** | 50.9 | 50.9 | 0.0 | 0.0 | 50.9 |
| `arith_encode` | 20.0 | 2.06 | 23.0 | 28.1 | 27.8 | 0.0 | 2.5 | 18.7 | **23.0** | 23.0 | 16.2 | 15.0 | 27.8 | 23.0 |
| `arith_decode` | 31.2 | 2.34 | 21.8 | 40.9 | 18.3 | 0.0 | 12.2 | 6.7 | **21.7** | 21.7 | 8.7 | 5.0 | 18.3 | 21.7 |
| `density_compress` | 14.0 | 2.71 | 93.6 | 0.0 | 0.0 | 0.0 | 0.0 | 6.4 | **0.0** | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| `density_decompress` | 13.0 | 2.32 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | **59.2** | 59.2 | 0.0 | 0.0 | 0.0 | 59.2 |
| **Parsers and serializers** | | | | | | | | | | | | | | |
| `djot` | 23.6 | 1.75 | 29.3 | 41.0 | 11.1 | 3.8 | 3.6 | 11.1 | **27.0** | 27.0 | 11.8 | 17.8 | 8.3 | 22.8 |
| `bencode_encode` | 10.8 | 0.90 | 0.8 | 6.0 | 22.9 | 0.0 | 52.0 | 18.3 | **0.8** | 0.8 | 0.8 | 6.0 | 22.9 | 0.8 |
| `bencode_decode` | 12.7 | 0.94 | 13.4 | 22.8 | 40.8 | 3.9 | 5.7 | 13.4 | **13.4** | 13.4 | 13.2 | 22.5 | 2.2 | 13.4 |
| `formula_compile` | 15.9 | 2.11 | 16.6 | 36.1 | 9.7 | 0.0 | 5.7 | 31.9 | **16.6** | 16.6 | 16.6 | 30.5 | 8.2 | 16.6 |
| `formula_eval` | 13.6 | 0.61 | 0.0 | 47.8 | 19.9 | 0.0 | 1.7 | 30.6 | **0.0** | 0.0 | 0.0 | 7.0 | 19.9 | 0.0 |
| `html` | 16.3 | 1.14 | 20.8 | 20.0 | 15.8 | 10.5 | 10.4 | 22.5 | **19.0** | 19.0 | 15.7 | 11.9 | 11.8 | 13.0 |
| **Text, encoding, diff, matching** | | | | | | | | | | | | | | |
| `base58` | 19.9 | 1.28 | 97.8 | 0.4 | 0.4 | 0.1 | 0.5 | 0.9 | **97.7** | 6.8 | 6.8 | 0.1 | 0.4 | 0.0 |
| `fuzzy_words` | 26.9 | 1.43 | 69.5 | 0.0 | 30.1 | 0.0 | 0.0 | 0.4 | **53.2** | 35.6 | 0.0 | 0.0 | 0.0 | 0.0 |
| `levenshtein` | 63.6 | 2.48 | 99.9 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | **89.4** | 10.2 | 0.4 | 0.0 | 0.0 | 3.7 |
| `stem_english` | 37.5 | 1.92 | 65.5 | 2.8 | 6.6 | 15.9 | 1.1 | 8.1 | **58.6** | 58.6 | 32.6 | 1.7 | 3.8 | 58.6 |
| `stem_russian` | 17.0 | 0.85 | 65.9 | 3.3 | 9.1 | 11.8 | 1.7 | 8.2 | **63.3** | 63.3 | 37.4 | 3.0 | 4.1 | 63.3 |
| **Image and binary formats** | | | | | | | | | | | | | | |
| `qr_codes` | 8.7 | 1.02 | 99.0 | 0.0 | 0.7 | 0.1 | 0.0 | 0.2 | **93.6** | 93.6 | 1.0 | 0.0 | 0.4 | 0.0 |
| `adpcm_encode` | 12.8 | 0.93 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | **0.0** | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| `adpcm_decode` | 12.9 | 0.39 | 99.9 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | **0.0** | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| `der_write` | 8.1 | 0.51 | 21.1 | 24.6 | 9.0 | 0.0 | 17.1 | 28.1 | **20.9** | 20.9 | 17.7 | 23.4 | 9.0 | 17.6 |
| `der_read` | 8.7 | 0.60 | 6.3 | 17.2 | 38.2 | 15.8 | 11.4 | 11.1 | **4.2** | 4.2 | 3.5 | 16.4 | 23.3 | 4.2 |
| **Mean** | | | **58.2** | **10.0** | **10.4** | **8.2** | **6.2** | **7.1** | **35.2** | **26.1** | **11.8** | **5.5** | **5.2** | **20.8** |

- **Nothing explained** in `city_words`, `ascon`, `terrain`, `caves`, `density_compress`, `formula_eval`, `adpcm_encode`, `adpcm_decode`.
- **Much time in libc**, which these shares leave out: `formula_compile` 45%, `bencode_encode` 40%, `der_read` 35%, `bencode_decode` 35%, `der_write` 29%.

## How it is measured

- **Same code as Val-2.** `val3_bench.py` loads a private copy of `val2_bench.py` and gives it other crates and workloads. Build,
  counting, provers and score are those of `runtime_bench.py`.
- **Wall clock** runs each workload in 11 processes of 10 counted rounds, and stops if one bit of a result differs from the manifest.
- **Noise of the clock.** The same build against itself gave 1.000x overall. 28 of 31 workloads were within 1.9%, and the worst was 4.3% off, with other
  jobs running (load about 7). Treat a change below 5% in one workload as noise under such load.
- **Inputs** are fixed: files from the pinned checkouts, or generated from a fixed seed. No threads, no clock, no C math functions.
- **Blind by default.** Names of functions that are not explained are neither printed nor saved. `--show-hotspots` shows them, and
  using it on Val-3 means the split is spent.

## What was checked

| Check | Result |
|---|---|
| Self-tests (`test_val3_bench.py`) | 23 of 23 pass, before and after the commit |
| `--check`: pins, licences, overlap, x86 code in crates and dependencies | No problems |
| Second coverage run, all 784 regions proved from nothing | Same `explained` and `firm` in every workload. One region got another kind of claim, see below |
| Checksums | Same in every round, in separate processes, and in all builds of layer 2 |
| `--x86` and `--hints` | Both finished, 0 wrong results |
| Checkouts | At the pinned commits, 0 changed files |

**The one difference between the two coverage runs.** A region with 2.3% of `qr_codes` was explained as `varying length` in the first run
and `by cases` in the second. Five more proofs of it all said `by cases`, as in the baseline. It moves two of the smaller rows by 0.1
points. I do not know the cause. A solver question that ran into its limit of 2 seconds on the busy machine would explain it.

## What I changed after seeing a score

**Two crates.** The first full run had `biquad` and `lzokay`. The x86 scan needs the final lock file, which that run
writes, so it failed only afterwards. I replaced them with `freeverb` and `lzss`. The rule forced the swap, not the score, but the score moved:

| | First run | Now |
|---|---|---|
| Whole | 58.0% | 58.2% |
| Explained | 31.3% | 35.2% |
| Firm | 25.2% | 26.1% |
| Kinds from before Wave B | 22.1% | 18.6% |

Most of the gain in "explained" is one workload, `lzss_compress`, where 92% of the work is a single `one case` claim. That is
one more reason to quote "firm".

## Limits

- 31 workloads are few. One of them can move the mean by 3 points.
- Two workloads of one crate are not independent. The intervals account for that.
- 2 of 784 regions reached the time limit of 20 s for some prover. On a busier machine a proof near a limit could be lost.
- Instructions are not time. Use `--wallclock` or layer 2 for speed.
- I saw scores of single workloads while building this, so I should not work on discovery with this knowledge.

## How to use it

```
python3 -B tools/pare_bench/val3_bench.py --fetch                 # clone what is missing
python3 -B tools/pare_bench/val3_bench.py --against tools/pare_bench/val3_baseline.json     # coverage, about 5 minutes
python3 -B tools/pare_bench/val3_bench.py --x86 --hints           # both optimizations, one command
python3 -B tools/pare_bench/val3_bench.py --wallclock --flags="-Zllvm-plugins=/path/to/pass.so" --env PARE_MODE=ir
python3 -B tools/pare_bench/val3_bench.py --check                 # pins, overlap, x86 code, clean checkouts
python3 -B tools/pare_bench/test_val3_bench.py                    # needs one finished coverage run
```

All of these use at most 2 workers unless told otherwise.

**The layer 2 programs do not know `val3` when called directly.** I was not allowed to edit them, so `val3_bench.py` adds the split when it
starts them. If you want `--split val3` in the programs themselves, this is the change:

```diff
--- a/tools/pare_opt_x86/bench_x86.py
+++ b/tools/pare_opt_x86/bench_x86.py
@@ -352,3 +352,3 @@
     a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
-    a.add_argument("--split", default="both", choices=("train", "val", "val2", "both"))
+    a.add_argument("--split", default="both", choices=("train", "val", "val2", "val3", "both"))
     a.add_argument("--steps", default=None, help="count,wall,time, or with --blind build,time")
@@ -358,7 +358,6 @@
     steps, ok, everything = (a.steps or ("build,time" if a.blind else "count,wall,time")).split(","), True, {}
-    if a.split == "val2":
+    if a.split in ("val2", "val3"):
         if not a.blind:
-            raise SystemExit("Val-2 is measured with --blind and no other way: the other mode chooses by what it sees")
-        import val2_bench  # from here on corpus.py and runtime_bench.py know the split
-        val2_bench.prepare()
+            raise SystemExit("A blind split is measured with --blind and no other way: the other mode chooses by what it sees")
+        __import__(f"{a.split}_bench").prepare()  # from here on corpus.py and runtime_bench.py know the split
     if a.blind:
--- a/tools/pare_opt_hints/bench_hints.py
+++ b/tools/pare_opt_hints/bench_hints.py
@@ -259,3 +259,3 @@
     p.add_argument("crates", nargs="*")
-    p.add_argument("--split", choices=("train", "val", "both"), default="both")
+    p.add_argument("--split", choices=("train", "val", "val3", "both"), default="both")
     p.add_argument("--arm", action="append")
@@ -266,2 +266,4 @@
     a = p.parse_args(argv)
+    if a.split == "val3":
+        __import__("val3_bench").prepare()  # from here on corpus.py and runtime_bench.py know the split
     splits, arms = corpus.SPLITS if a.split == "both" else (a.split,), a.arm or ["native", "placebo", "facts", "hints"]
```

Files: `tools/pare_bench/val3_manifest.json`, `val3_bench.py`, `test_val3_bench.py`, `val3_baseline.json`. The Rust workloads are
inside `val3_bench.py` and the lock file is inside the manifest.

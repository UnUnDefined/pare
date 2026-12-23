# Layer 1: Val-2, a new blind benchmark

Date: 2026-12-23. Branch `feat/p2-blind-val2`. Baseline measured on `020c878`.

> **If you work on discovery or on an optimization, stop after "Verdict" and "By kind of code".** The rest names crates and
> workloads. Do not open `val2_manifest.json`, `val2_bench.py` or `val2_targets/`. Ask for the means instead.

## Verdict

Val-2 has 19 crates and 31 workloads that nobody has tuned Pare on. On this new code Pare explains **29.3%** of the
executed instructions. On Train it is 50.8%, on Val-1 19.7%.

| Share of executed instructions, mean over workloads | Train (25) | Val-1 (28) | **Val-2 (31)** |
|---|---|---|---|
| Region with a complete contract | 72.0% | 42.2% | 54.5% |
| Complete piece between loops | 5.2% | 13.7% | 9.6% |
| Only the fast path has a contract | 14.3% | 22.1% | 17.3% |
| Around the loops of a described function | 1.9% | 7.3% | 5.0% |
| Region without a contract | 3.1% | 9.0% | 5.6% |
| No region | 3.5% | 5.6% | 8.0% |
| **Explained**, complete regions only | 50.8% | 19.7% | 29.3% |
| of it one law or one name | 34.5% | 14.0% | 25.4% |
| of it by cases | 7.5% | 4.3% | 1.9% |
| of it a composition | 8.8% | 1.4% | 2.0% |
| Complete, but floating point | 0.0% | 4.2% | 9.5% |
| Complete, long formulas only | 3.6% | 6.3% | 6.4% |
| Complete, only a part proved | 8.5% | 0.8% | 2.5% |
| Explained pieces, counted apart | 3.8% | 11.7% | 6.3% |
| Explained fast paths, counted apart | 10.5% | 9.8% | 11.4% |
| Code that LLVM left scalar | 62.9% | 52.9% | 54.8% |
| Explained code that LLVM left scalar | 30.7% | 11.2% | 15.5% |

The first six rows add up to 100. "Explained" counts only regions with a complete contract where every law is proved. The intervals come from
redrawing the crates at random.

What this says:

- **The gap to Train is real.** Val-2 is 21 points below it (95% interval 3 to 39).
- **Val-2 is not clearly easier than Val-1.** It is 9.7 points higher, but the 95% interval goes from -2.9 to 23.6.
- **The 29.3% has a wide margin.** Another choice of similar crates would give between 19.0% and 41.4% (95% interval).
- **The baseline repeats exactly.** Two runs with all proofs done from nothing gave the same shares for every workload.

Use Val-2 for before and after on the same workloads. That comparison does not have the wide margin, because the crates stay
the same.

## By kind of code

Percent of executed instructions, mean over the workloads of each kind.

| Kind | Workloads | Whole | Pieces | Fast path | Around | Declined | No region | **Explained** | One law | Expl. pieces | Expl. fast | Float | Scalar | Scalar, expl. |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Hashes and checksums | 5 | 87.6 | 0.0 | 0.0 | 12.4 | 0.0 | 0.0 | 64.5 | 64.5 | 0.0 | 0.0 | 0.0 | 65.9 | 34.9 |
| Floating point, geometry, DSP | 4 | 91.9 | 1.5 | 3.3 | 1.4 | 1.3 | 0.5 | 18.9 | 18.9 | 0.8 | 3.3 | 73.0 | 8.6 | 0.0 |
| Compression and varint codecs | 6 | 33.1 | 9.4 | 37.6 | 0.0 | 7.8 | 12.0 | 30.0 | 24.5 | 9.4 | 18.3 | 0.0 | 62.0 | 22.7 |
| Parsers and serializers | 6 | 28.6 | 14.1 | 20.3 | 5.2 | 9.9 | 21.9 | 20.8 | 15.0 | 12.3 | 12.3 | 0.0 | 68.1 | 9.5 |
| Text, encoding, diff, matching | 5 | 44.4 | 28.3 | 15.1 | 1.6 | 5.5 | 5.1 | 28.3 | 22.5 | 11.2 | 11.1 | 0.2 | 52.8 | 19.2 |
| Image and binary formats | 5 | 58.5 | 1.5 | 20.0 | 9.4 | 7.1 | 3.6 | 13.0 | 8.0 | 1.4 | 20.0 | 0.0 | 58.0 | 3.5 |
| **Mean of the 31 workloads** | 31 | **54.5** | **9.6** | **17.3** | **5.0** | **5.6** | **8.0** | **29.3** | **25.4** | **6.3** | **11.4** | **9.5** | **54.8** | **15.5** |

- **Hashes** are explained best. **Image and binary formats** are worst, although 58% of their work has a complete contract.
- **Floating point** has the most complete contracts (92%) and few laws. No law is tried on most of that code, by design.
- **Parsers** mostly fail earlier: only 29% of their work has a complete contract.

What stands in the way of a contract, as a mean share of the executed instructions (a region can have several reasons):
Rust's precompiled library 5.3%, a callee without a complete contract 3.1%, code between loops 2.7%, a call out of the module 2.2%, an unsupported call 0.9%.

---

**Everything below names the crates.**

## The crates

19 crates, all pure Rust, each at a fixed commit in `/home/micah/work/pare-ood/val2_targets/`.

| Crate | Version | Commit | Licence | What it does | Workloads |
|---|---|---|---|---|---|
| **Hashes and checksums** | | | | | |
| metrohash | 1.0.7 | `8a05133` | MIT | hash (MetroHash) | `metro_blocks`, `metro_keys` |
| crcxx | 0.3.1 | `900b1c6` | Apache-2.0 | checksum (CRC, table driven) | `crc_sliced`, `crc_frames` |
| sha2-const | 0.1.3 | `b7ce02d` | MIT OR Apache-2.0 | cryptographic hash (SHA-2) | `sha2` |
| **Floating point, geometry, DSP** | | | | | |
| microfft | 0.6.0 | `c325450` | MIT | signal processing (FFT, f32) | `fft_spectrum`, `fft_filter` |
| cgmath | 0.18.0 | `ff840cb` | Apache-2.0 | linear algebra (matrices, quaternions) | `cgmath_scene` |
| bspline | 1.1.0 | `190e5f8` | MIT | interpolation (B-splines) | `bspline` |
| **Compression and varint codecs** | | | | | |
| lzfse_rust | 0.2.1 | `9919a0b` | MIT OR Apache-2.0 | compression (LZFSE) | `lzfse_compress`, `lzfse_decompress` |
| tsz | 0.1.4 | `b3e2dce` | MIT | time series bit codec (Gorilla) | `tsz_encode`, `tsz_decode` |
| vbyte | 0.2.1 | `d3e23f2` | MIT OR Apache-2.0 | variable-length integers | `vbyte_compress`, `vbyte_decompress` |
| **Parsers and serializers** | | | | | |
| configparser | 3.3.1 | `ebfec59` | MIT OR LGPL-3.0-or-later | parser (INI) | `ini` |
| simple-dns | 0.13.1 | `9da8e4c` | MIT | parser and writer (DNS packets) | `dns_build`, `dns_parse` |
| resp | 1.0.3 | `c14d021` | MIT/Apache-2.0 | parser and writer (Redis protocol) | `resp_encode`, `resp_decode` |
| simplecss | 0.2.2 | `8a29c42` | Apache-2.0 OR MIT | parser (CSS) | `css` |
| **Text, encoding, diff, matching** | | | | | |
| daachorse | 5.1.0 | `7e94aa1` | MIT OR Apache-2.0 | multi-pattern matching (Aho-Corasick) | `daachorse_build`, `daachorse_find` |
| punycode | 0.4.1 | `89fe5b3` | MIT | text encoding (Punycode) | `punycode` |
| difflib | 0.4.0 | `f035fb8` | MIT | diff and similarity | `diff_lines`, `diff_words` |
| **Image and binary formats** | | | | | |
| elf | 0.8.0 | `5702acc` | MIT/Apache-2.0 | executable format (ELF) | `elf` |
| pcx | 0.2.5 | `7f60e52` | MIT OR Apache-2.0 OR WTFPL | image codec (PCX) | `pcx_encode`, `pcx_decode` |
| texture2ddecoder | 0.1.2 | `551fcbf` | MIT OR Apache-2.0 | texture decoding (BC7, ETC2) | `bc7`, `etc2` |

How they were chosen:

- **New.** No repository, crate name or package name is in Train or Val-1, and none is a dependency there. That ruled out
  `lzma-rs`, `rmp`, `yaml-rust2`, `similar`, `textwrap`, `euclid`, `kdtree` and others. No code of a Train or Val-1 crate is linked.
- **No x86 code by hand**, by the same scan as in `corpus.py`, dependencies included. That ruled out `crc-any`, `xoodyak` and
  `blake2-rfc`.
- **Not famous**, so that they are unlikely to be in a sealed set. **I could not check this against the sealed list**, because
  looking at it is forbidden. Someone who may see it should compare the 19 names once.

Two licence notes: `sha2-const` and `vbyte` state their licence in `Cargo.toml`, but their repositories have no licence file.
`configparser` is MIT or LGPL, and we use it under MIT.

## Every workload

Percent of the instructions executed outside libc. "ms" is wall-clock time of the plain release build.

| Workload | M instr. | ms | Whole | Pieces | Fast path | Around | Declined | No region | **Explained** | One law | Expl. pieces | Expl. fast | Scalar, expl. |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **Hashes and checksums** | | | | | | | | | | | | | |
| `metro_blocks` | 12.0 | 0.74 | 99.5 | 0.2 | 0.0 | 0.3 | 0.0 | 0.0 | **96.5** | 96.5 | 0.2 | 0.0 | 48.3 |
| `metro_keys` | 10.8 | 0.74 | 55.4 | 0.0 | 0.0 | 44.6 | 0.0 | 0.0 | **1.9** | 1.9 | 0.0 | 0.0 | 1.9 |
| `crc_sliced` | 19.5 | 1.35 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | **99.9** | 99.9 | 0.0 | 0.0 | 0.0 |
| `crc_frames` | 7.2 | 1.63 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | **99.4** | 99.4 | 0.0 | 0.0 | 99.4 |
| `sha2` | 22.8 | 1.08 | 83.1 | 0.0 | 0.0 | 16.8 | 0.0 | 0.0 | **25.1** | 25.1 | 0.0 | 0.0 | 25.1 |
| **Floating point, geometry, DSP** | | | | | | | | | | | | | |
| `fft_spectrum` | 9.5 | 0.49 | 97.2 | 0.0 | 0.0 | 2.8 | 0.0 | 0.0 | **35.1** | 35.1 | 0.0 | 0.0 | 0.0 |
| `fft_filter` | 8.9 | 0.47 | 97.0 | 0.0 | 0.0 | 3.0 | 0.0 | 0.0 | **40.6** | 40.6 | 0.0 | 0.0 | 0.0 |
| `cgmath_scene` | 4.8 | 0.46 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | **0.0** | 0.0 | 0.0 | 0.0 | 0.0 |
| `bspline` | 20.9 | 0.78 | 73.5 | 6.2 | 13.3 | 0.0 | 5.2 | 1.9 | **0.0** | 0.0 | 3.2 | 13.3 | 0.0 |
| **Compression and varint codecs** | | | | | | | | | | | | | |
| `lzfse_compress` | 78.8 | 5.73 | 51.1 | 40.2 | 0.0 | 0.0 | 8.0 | 0.8 | **32.7** | 32.7 | 40.1 | 0.0 | 0.3 |
| `lzfse_decompress` | 18.9 | 0.75 | 12.7 | 0.0 | 87.3 | 0.0 | 0.0 | 0.0 | **12.0** | 4.7 | 0.0 | 0.0 | 0.8 |
| `tsz_encode` | 18.6 | 1.43 | 0.0 | 0.0 | 65.1 | 0.0 | 25.5 | 9.3 | **0.0** | 0.0 | 0.0 | 65.1 | 0.0 |
| `tsz_decode` | 11.9 | 0.55 | 66.3 | 1.0 | 28.5 | 0.0 | 0.0 | 4.2 | **66.3** | 40.9 | 1.0 | 0.0 | 66.3 |
| `vbyte_compress` | 39.1 | 3.98 | 0.0 | 15.3 | 13.6 | 0.0 | 13.3 | 57.8 | **0.0** | 0.0 | 15.3 | 13.6 | 0.0 |
| `vbyte_decompress` | 5.8 | 0.53 | 68.7 | 0.0 | 31.3 | 0.0 | 0.0 | 0.0 | **68.7** | 68.7 | 0.0 | 31.3 | 68.7 |
| **Parsers and serializers** | | | | | | | | | | | | | |
| `ini` | 8.1 | 0.67 | 58.6 | 9.9 | 3.0 | 10.2 | 4.1 | 14.2 | **37.6** | 29.1 | 3.4 | 1.6 | 2.4 |
| `dns_build` | 8.3 | 0.95 | 37.1 | 13.4 | 33.6 | 0.0 | 9.9 | 6.1 | **36.8** | 20.7 | 11.2 | 3.0 | 36.8 |
| `dns_parse` | 6.6 | 0.54 | 1.9 | 26.8 | 47.1 | 0.0 | 10.9 | 13.4 | **0.7** | 0.7 | 25.0 | 35.2 | 0.7 |
| `resp_encode` | 2.6 | 0.38 | 0.0 | 13.6 | 11.1 | 0.0 | 19.1 | 56.2 | **0.0** | 0.0 | 13.5 | 11.1 | 0.0 |
| `resp_decode` | 6.5 | 0.64 | 4.6 | 18.9 | 21.9 | 0.0 | 14.0 | 40.5 | **4.6** | 4.5 | 18.9 | 20.7 | 4.6 |
| `css` | 29.7 | 2.00 | 69.4 | 2.0 | 5.0 | 21.2 | 1.2 | 1.3 | **45.3** | 35.0 | 1.6 | 2.6 | 12.2 |
| **Text, encoding, diff, matching** | | | | | | | | | | | | | |
| `daachorse_build` | 21.3 | 3.26 | 51.6 | 18.0 | 22.2 | 0.4 | 3.9 | 3.9 | **51.6** | 27.5 | 17.9 | 19.3 | 26.8 |
| `daachorse_find` | 17.2 | 2.09 | 98.1 | 0.4 | 0.0 | 0.0 | 0.0 | 1.4 | **47.8** | 47.8 | 0.4 | 0.0 | 47.8 |
| `punycode` | 4.5 | 0.69 | 21.5 | 16.2 | 39.3 | 0.0 | 12.0 | 11.1 | **12.8** | 12.8 | 11.6 | 32.0 | 11.6 |
| `diff_lines` | 26.9 | 1.86 | 37.3 | 40.1 | 6.5 | 7.5 | 3.0 | 5.8 | **19.0** | 17.9 | 6.8 | 1.3 | 9.8 |
| `diff_words` | 72.2 | 4.91 | 13.3 | 66.9 | 7.5 | 0.1 | 8.6 | 3.6 | **10.2** | 6.5 | 19.0 | 2.7 | 0.1 |
| **Image and binary formats** | | | | | | | | | | | | | |
| `elf` | 29.3 | 1.16 | 67.8 | 5.5 | 0.0 | 0.0 | 9.0 | 17.7 | **7.9** | 7.9 | 5.4 | 0.0 | 7.8 |
| `pcx_encode` | 18.4 | 0.83 | 0.0 | 0.1 | 99.8 | 0.0 | 0.0 | 0.1 | **0.0** | 0.0 | 0.1 | 99.8 | 0.0 |
| `pcx_decode` | 54.6 | 2.23 | 62.0 | 1.9 | 0.0 | 9.5 | 26.5 | 0.1 | **39.7** | 31.9 | 1.8 | 0.0 | 7.1 |
| `bc7` | 48.0 | 4.27 | 76.6 | 0.0 | 0.0 | 23.4 | 0.0 | 0.0 | **10.0** | 0.0 | 0.0 | 0.0 | 2.5 |
| `etc2` | 16.7 | 0.69 | 85.9 | 0.0 | 0.0 | 14.1 | 0.0 | 0.0 | **7.2** | 0.0 | 0.0 | 0.0 | 0.0 |
| **Mean** | | | **54.5** | **9.6** | **17.3** | **5.0** | **5.6** | **8.0** | **29.3** | **25.4** | **6.3** | **11.4** | **15.5** |

- **Nothing explained** in `cgmath_scene`, `bspline`, `tsz_encode`, `vbyte_compress`, `resp_encode` and `pcx_encode`.
- **Much time in libc**, which these shares leave out: `vbyte_compress` 59%, `resp_encode` 56%, `resp_decode` 45%, `dns_parse` 38%, `daachorse_build` 34%, `punycode` 33%, `ini` 29%, `dns_build` 25%.

## How it is measured

- **Coverage** uses `runtime_bench.py` itself: same build, same Callgrind counting, same `pare-scan` and provers, same score.
  `val2_bench.py` only supplies other crates and workloads.
- **Wall clock** (`--wallclock`) builds without the plugin, or a second build with your flags beside it. The two builds take turns.
  Each workload runs in 11 processes of 10 counted rounds. The run stops if one bit of a result differs from the manifest.
- **Noise of the clock.** The same build against itself gave 1.002x overall. Of the single workloads, 90% were within 1.6% and the
  worst was 2.9% off. The machine was busy with other jobs then (load about 10). Treat a change below 3% in one workload as noise.
- **Inputs** are fixed: real files from the pinned checkouts, or generated from a fixed seed. No threads and no clock.
- **Blind by default.** Names of functions that are not explained are neither printed nor saved. `--show-hotspots` shows them, and
  using it on Val-2 means the split is spent.

## What was checked

| Check | Result |
|---|---|
| Self-tests (`test_val2_bench.py`) | 19 of 19 pass on the final state |
| Two coverage runs, all 594 regions proved from nothing | Same shares in every workload |
| Checksums | Same in every round, in separate processes, and in every build tried |
| Checkouts | At the pinned commits, 0 changed files |
| `corpus.py check` on Train and Val-1 | No problems, as before |

## What I changed after seeing a score

Two things. Both were faults of the benchmark:

- **`css` had an unrealistic input.** One 60 KB sheet made the parser spend 92% of its work on counting lines for error messages.
  It now reads 160 sheets of about 1 KB, as in SVG files. This **lowered** the mean explained share from 30.9% to 29.4%.
- **The checksum had a hole.** One wrong value was always noticed, but certain pairs of wrong bits in neighbouring values could
  cancel. A self-test found it. The checksum is stronger now, and the baseline was measured again. It moved the mean by 0.02 points, and only the six workloads that call that function in their measured part.

## Limits

- 31 workloads are few. One of them can move the mean by 3 points.
- Two workloads of one crate are not independent. The intervals account for that.
- 3 of 594 regions reached the time limit of 20 s for some prover. On a slower or busier machine a proof near the limit could be lost.
- Instructions are not time. Use `--wallclock` for speed.
- I saw per-workload scores while building this, so I should not work on discovery with this knowledge.

## How to use it

```
python3 -B tools/pare_bench/val2_bench.py --fetch                 # clone what is missing
python3 -B tools/pare_bench/val2_bench.py --against tools/pare_bench/val2_baseline.json     # about 3 minutes
python3 -B tools/pare_bench/val2_bench.py --wallclock --flags="-Zllvm-plugins=/path/to/pass.so" --env PARE_MODE=ir   # about 1 minute
python3 -B tools/pare_bench/val2_bench.py --check                 # pins, overlap, x86 code, clean checkouts
python3 -B tools/pare_bench/test_val2_bench.py                    # needs one finished coverage run
```

`PARE_MODE=ir` stands for whatever your pass reads. All of these use at most 3 workers unless told otherwise.

Files: `tools/pare_bench/val2_manifest.json`, `val2_bench.py`, `test_val2_bench.py`, `val2_baseline.json`. The Rust workloads are
inside `val2_bench.py` and the lock file is inside the manifest, so that no other file in the repository had to be added.

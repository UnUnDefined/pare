# Wave D, Track 10: Val-4, a blind benchmark

Date: 2026-12-23. Branch `feat/wd-blind-val4`. Everything was measured on `be2e14e`.

| | |
|---|---|
| Crates / workloads | **19 / 32** |
| Own tests of the crates | **100% pass** (4,538 passed, 0 failed) |
| Layer 1, explained | **31.1%** of the executed instructions, mean over workloads |
| Layer 1, firm | **22.3%** |
| Layer 2, instructions, native / Pare, geometric mean | kernels safe **1.0000x**, kernels all **0.9982x**, hints **1.0059x** |

More than 1 is better in the last row. Quote firm, and quote instructions: the times of this run are not reliable (below the line).

**Scoring after the merge**, from the repository root. These commands print means only:

```
G=/home/micah/work/pare-ood/pare_slot.py
$G -- python3 -B tools/pare_bench/val4_bench.py --against tools/pare_bench/val4_baseline.json
$G -- python3 -B tools/pare_bench/val4_bench.py --x86
$G -- python3 -B tools/pare_bench/val4_bench.py --hints
```

The first two take about 25 minutes each. The last one took over three hours, and `--hints --resume` goes on with a run that was stopped.

If you work on discovery or on an optimization, stop here. Do not open `val4_manifest.json`, `val4.rs`, `val4.lock`,
`val4_baseline.json` or `val4_targets/`, and do not use `--per-workload` or `--show-hotspots`.

# === BLINDNESS DIVIDING LINE — DO NOT READ BELOW UNTIL WAVE D MERGE ===

## The crates

| Crate | Kind | What it does | Version | Commit | Licence | Own tests |
|---|---|---|---|---|---|---|
| [`markdown`](https://github.com/wooorm/markdown-rs) | text | Markdown to HTML (CommonMark and GFM) | 1.0.0 | `1506572f9b` | MIT | 172, 11 ignored |
| [`sqlparser`](https://github.com/apache/datafusion-sqlparser-rs) | text | SQL lexer and parser | 0.63.0 | `85b1a6f222` | Apache-2.0 | 1590, 7 ignored |
| [`minijinja`](https://github.com/mitsuhiko/minijinja) | text | template engine | 3.1.0 | `92956d06cd` | Apache-2.0 | 335, 1 ignored |
| [`minicbor`](https://github.com/twittner/minicbor) | codec | CBOR | 2.3.1 | `0432e74b1c` | BlueOak-1.0.0 | 255 |
| [`z85`](https://github.com/decafbad/z85) | codec | base 85 of ZeroMQ | 3.0.7 | `171235cd9f` | MIT/Apache-2.0 | 13 |
| [`quoted_printable`](https://github.com/staktrace/quoted-printable) | codec | quoted-printable of MIME | 0.5.2 | `b22a680c5e` | 0BSD | 14 |
| [`etherparse`](https://github.com/JulianSchmid/etherparse) | codec | network packets | 0.21.2 | `bb30178b36` | MIT OR Apache-2.0 | 1288 |
| [`wyhash`](https://github.com/eldruin/wyhash-rs) | hash | hash (wyhash) | 0.6.0 | `acb4e4f5bb` | MIT OR Apache-2.0 | 12 |
| [`crc64`](https://github.com/badboy/crc64-rs) | hash | checksum (CRC-64, table driven) | 2.0.0 | `bf5c8997ba` | BSD-3-Clause | 5 |
| [`lz-str`](https://github.com/adumbidiot/lz-str-rs) | compression | LZ78 for strings | 0.2.1 | `dc1d9cb87c` | MIT OR Apache-2.0 | 20 |
| [`lzokay-native`](https://github.com/arma-tools/lzokay-native-rs) | compression | LZO1X (LZ77) | 0.2.1 | `e39c4095f8` | MIT | 19, 1 ignored |
| [`huffman-compress`](https://github.com/niklasf/rust-huffman-compress) | compression | Huffman coding | 0.7.0 | `77c6f2c45a` | MIT OR Apache-2.0 | 7 |
| [`earcutr`](https://github.com/frewsxcv/earcutr) | media | triangulation of polygons | 0.5.0 | `c1897dd01d` | ISC | 64 |
| [`resize`](https://github.com/PistonDevelopers/resize) | media | scaling of images | 0.8.9 | `d4a9403b34` | MIT | 17 |
| [`dasp`](https://github.com/rustaudio/dasp) | media | sound processing | 0.11.0 | `e4d535324f` | MIT OR Apache-2.0 | 329 |
| [`kurbo`](https://github.com/linebender/kurbo) | media | Bezier curves | 0.13.2 | `da6747a941` | Apache-2.0 OR MIT | 291, 7 ignored |
| [`divsufsort`](https://github.com/fasterthanlime/stringsearch) | structure | suffix arrays | 2.0.0 | `d1678f30e8` | MIT | 11 |
| [`radix_trie`](https://github.com/michaelsproul/rust_radix_trie) | structure | radix trie | 0.3.1 | `35e5db9a78` | MIT | 63 |
| [`levenshtein_automata`](https://github.com/tantivy-search/levenshtein-automata) | structure | automata for fuzzy search | 0.2.1 | `7060ab853c` | MIT | 33, 3 ignored |

## Layer 1 by kind of code

| Kind | Workloads | Whole | Explained | Firm | One law | Fast path only | Declined | No region |
|---|---|---|---|---|---|---|---|---|
| Text, markup, queries, templates | 4 | 17.0 | 12.7 | 12.7 | 8.7 | 25.3 | 12.0 | 18.0 |
| Encodings and wire formats | 8 | 32.3 | 21.0 | 9.9 | 9.1 | 33.4 | 14.2 | 7.5 |
| Hashes and checksums | 3 | 95.2 | 68.6 | 33.3 | 33.3 | 0.0 | 0.3 | 4.2 |
| Compression | 6 | 55.9 | 31.5 | 29.4 | 25.2 | 18.2 | 3.6 | 5.4 |
| Images, sound, geometry | 6 | 47.0 | 18.5 | 18.5 | 2.6 | 32.5 | 0.7 | 8.2 |
| Data structures and search | 5 | 62.7 | 54.3 | 39.4 | 33.6 | 3.7 | 0.9 | 5.3 |
| **all, equal weight** | 32 | 48.2 | 31.1 | 22.3 | 16.9 | 21.6 | 6.0 | 7.9 |

## Layer 1 by workload

Percent of the instructions outside libc. ms: fastest rounds, median of the processes, plain release code.

| Workload | Crate | ms | Minstr | Whole | Explained | Firm | Pieces | Fast | Around | Declined | No region | Left scalar |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `markdown_html` | `markdown` | 14.8 | 124 | 19.9 | 16.0 | 16.0 | 11.8 | 47.4 | 0.4 | 10.2 | 10.3 | 81.4 |
| `sql_parse` | `sqlparser` | 10.8 | 76 | 15.1 | 6.1 | 5.9 | 28.2 | 24.0 | 3.1 | 6.5 | 23.0 | 58.2 |
| `jinja_compile` | `minijinja` | 7.0 | 74 | 23.7 | 21.2 | 21.2 | 27.7 | 17.4 | 3.8 | 7.0 | 20.4 | 55.3 |
| `jinja_render` | `minijinja` | 7.3 | 79 | 9.1 | 7.7 | 7.7 | 35.6 | 12.4 | 0.3 | 24.2 | 18.3 | 55.4 |
| `cbor_encode` | `minicbor` | 7.0 | 66 | 0.0 | 0.0 | 0.0 | 3.9 | 70.1 | 0.0 | 26.0 | 0.0 | 100.0 |
| `cbor_decode` | `minicbor` | 10.4 | 118 | 1.0 | 1.0 | 1.0 | 14.5 | 50.0 | 0.0 | 4.7 | 29.8 | 72.7 |
| `z85_encode` | `z85` | 8.2 | 120 | 67.2 | 0.0 | 0.0 | 3.3 | 0.0 | 0.0 | 29.5 | 0.0 | 32.8 |
| `z85_decode` | `z85` | 7.9 | 183 | 64.5 | 64.5 | 64.5 | 4.3 | 0.0 | 8.6 | 22.6 | 0.0 | 100.0 |
| `qp_encode` | `quoted_printable` | 8.6 | 187 | 0.0 | 0.0 | 0.0 | 16.4 | 65.8 | 0.0 | 3.8 | 14.0 | 80.7 |
| `qp_decode` | `quoted_printable` | 9.9 | 194 | 1.0 | 1.0 | 1.0 | 4.4 | 81.0 | 0.0 | 1.1 | 12.5 | 91.8 |
| `packets_build` | `etherparse` | 6.9 | 16 | 62.2 | 50.7 | 5.6 | 3.2 | 0.0 | 6.1 | 26.0 | 2.5 | 11.5 |
| `packets_parse` | `etherparse` | 10.4 | 92 | 62.7 | 50.7 | 7.1 | 13.7 | 0.0 | 22.4 | 0.2 | 1.0 | 38.3 |
| `wyhash_blocks` | `wyhash` | 5.6 | 79 | 98.2 | 98.2 | 0.0 | 0.0 | 0.0 | 1.0 | 0.8 | 0.0 | 40.8 |
| `wyhash_words` | `wyhash` | 7.4 | 69 | 87.3 | 7.9 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 12.7 | 0.0 |
| `crc64_stream` | `crc64` | 6.4 | 74 | 99.9 | 99.8 | 99.8 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 |
| `lzstr_compress` | `lz-str` | 16.5 | 265 | 54.0 | 20.9 | 8.3 | 16.3 | 7.7 | 17.9 | 0.3 | 3.8 | 30.5 |
| `lzstr_decompress` | `lz-str` | 6.0 | 43 | 38.9 | 38.9 | 38.9 | 22.8 | 12.4 | 0.0 | 14.1 | 11.9 | 88.1 |
| `lzo_compress` | `lzokay-native` | 42.9 | 763 | 97.2 | 96.7 | 96.7 | 0.0 | 0.0 | 2.7 | 0.0 | 0.0 | 0.6 |
| `lzo_decompress` | `lzokay-native` | 6.1 | 82 | 0.2 | 0.2 | 0.2 | 35.0 | 45.2 | 0.0 | 5.8 | 13.7 | 100.0 |
| `huffman_encode` | `huffman-compress` | 24.6 | 240 | 56.1 | 32.4 | 32.4 | 4.3 | 35.1 | 0.0 | 1.4 | 3.0 | 100.0 |
| `huffman_decode` | `huffman-compress` | 11.8 | 86 | 88.7 | 0.0 | 0.0 | 2.4 | 8.8 | 0.0 | 0.0 | 0.0 | 100.0 |
| `earcut` | `earcutr` | 23.5 | 293 | 88.4 | 3.6 | 3.6 | 0.1 | 9.5 | 0.8 | 0.1 | 1.3 | 35.5 |
| `resize_photo` | `resize` | 6.5 | 166 | 97.2 | 92.0 | 91.9 | 0.1 | 0.0 | 0.2 | 0.3 | 2.1 | 0.4 |
| `audio_resample` | `dasp` | 6.8 | 148 | 25.9 | 0.0 | 0.0 | 0.0 | 74.1 | 0.0 | 0.0 | 0.0 | 100.0 |
| `audio_loudness` | `dasp` | 6.3 | 63 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| `curve_measure` | `kurbo` | 6.6 | 48 | 41.0 | 0.0 | 0.0 | 44.0 | 4.3 | 1.6 | 2.1 | 7.0 | 50.3 |
| `svg_paths` | `kurbo` | 7.3 | 89 | 29.9 | 15.5 | 15.5 | 16.5 | 7.2 | 6.1 | 1.4 | 39.0 | 41.5 |
| `suffix_sort` | `divsufsort` | 5.8 | 47 | 93.6 | 84.8 | 83.7 | 4.4 | 0.8 | 0.2 | 0.4 | 0.8 | 0.0 |
| `trie_insert` | `radix_trie` | 6.7 | 65 | 57.6 | 42.0 | 7.5 | 8.4 | 2.4 | 19.7 | 1.3 | 10.6 | 84.9 |
| `trie_find` | `radix_trie` | 11.2 | 112 | 62.9 | 45.8 | 6.9 | 7.1 | 0.4 | 21.5 | 0.8 | 7.3 | 85.1 |
| `typo_build` | `levenshtein_automata` | 8.2 | 22 | 13.7 | 13.4 | 13.4 | 75.6 | 0.6 | 0.0 | 2.2 | 7.9 | 0.7 |
| `typo_find` | `levenshtein_automata` | 8.2 | 99 | 85.6 | 85.6 | 85.6 | 0.0 | 14.4 | 0.0 | 0.0 | 0.0 | 100.0 |

## Layer 2 by workload

Instructions of the native build divided by those of the build with Pare. More than 1 is better.

| Workload | Kernels, safe | Kernels, all | Hints | Placebo of the hints |
|---|---|---|---|---|
| `markdown_html` | 1.000 | 0.999 | 1.000 | 1.000 |
| `sql_parse` | 1.000 | 1.000 | 1.007 | 1.006 |
| `jinja_compile` | 1.000 | 0.969 | 0.998 | 0.999 |
| `jinja_render` | 1.000 | 0.999 | 1.002 | 1.001 |
| `cbor_encode` | 1.000 | 1.000 | 1.000 | 1.000 |
| `cbor_decode` | 1.000 | 1.000 | 1.000 | 1.000 |
| `z85_encode` | 1.000 | 1.000 | 1.000 | 1.000 |
| `z85_decode` | 1.000 | 1.000 | 0.959 | 1.000 |
| `qp_encode` | 1.000 | 1.000 | 1.000 | 1.000 |
| `qp_decode` | 1.000 | 0.998 | 1.000 | 1.000 |
| `packets_build` | 1.000 | 1.000 | 1.000 | 1.000 |
| `packets_parse` | 1.000 | 1.000 | 1.006 | 1.006 |
| `wyhash_blocks` | 1.000 | 1.000 | 1.000 | 1.000 |
| `wyhash_words` | 1.000 | 1.000 | 1.097 | 1.000 |
| `crc64_stream` | 1.000 | 1.000 | 1.129 | 0.972 |
| `lzstr_compress` | 1.000 | 1.000 | 1.000 | 1.000 |
| `lzstr_decompress` | 1.000 | 1.000 | 1.000 | 1.000 |
| `lzo_compress` | 1.000 | 1.000 | 0.992 | 0.999 |
| `lzo_decompress` | 1.000 | 0.991 | 1.000 | 1.000 |
| `huffman_encode` | 1.000 | 1.000 | 1.078 | 1.000 |
| `huffman_decode` | 1.000 | 1.000 | 1.000 | 1.000 |
| `earcut` | 1.000 | 1.000 | 1.038 | 1.000 |
| `resize_photo` | 1.000 | 1.000 | 1.000 | 1.000 |
| `audio_resample` | 1.000 | 1.000 | 1.000 | 1.000 |
| `audio_loudness` | 1.000 | 1.000 | 1.000 | 1.000 |
| `curve_measure` | 1.000 | 1.000 | 1.000 | 1.000 |
| `svg_paths` | 1.000 | 0.988 | 1.003 | 1.002 |
| `suffix_sort` | 1.000 | 1.000 | 0.994 | 0.995 |
| `trie_insert` | 1.000 | 1.000 | 0.970 | 1.000 |
| `trie_find` | 1.000 | 1.000 | 0.966 | 1.000 |
| `typo_build` | 1.000 | 1.000 | 1.000 | 1.000 |
| `typo_find` | 1.000 | 1.000 | 0.968 | 1.000 |

Geometric means: kernels safe 1.0000x (0 workloads changed), all 0.9982x (7 changed), hints 1.0059x (20 changed), placebo 0.9994x. 57 loops were proved for kernels: scan 57. 722 hints were planned and 720 applied. All results were the recorded ones in every build.

Times, for the record only (9 rounds, load 9, up to 13 agents on the machine): kernels safe 1.001x, all 0.966x, hints 1.010x, placebo 0.993x. Do not quote them. The clock has to be taken again on a quiet machine.

## How the crates were chosen

About 115 candidates from crates.io were looked at, by kind of code. A script asked each of them the same questions, and the answers
decided. No Pare score was known at that time, and no crate, version or workload was changed after one was.

- No name in common with the 118 crates of Train, Val-1, Val-2 and Val-3, neither the crate nor anything it links.
- Not a dependency of any Train or Val-1 crate, dev-dependencies and lock files included.
- No x86 code in the crate, in the 31 packages linked from the 19 repositories, or in the 25 packages from the registry that are locked with
  them. The scan looks for `core::arch`, `asm!`, `_mm...` calls, `cpuid`, `std::simd`, the words `sse` and `avx`, and any use of
  `target_feature`. The last one alone ruled out several good candidates.
- The commit is the one that crates.io recorded for the published version, with two exceptions. The package of `sqlparser` has no such
  record, there it is the tag, and its `src` is identical to the published one. `dasp` is pinned at a later commit of the same version,
  the release of `dasp_window` 0.11.1, because `dasp_window` 0.11.0 does not compile on this nightly.
- All of its own tests pass. `sqlparser` 0.64.0 failed one of its own (`parse_tuple_element_access`, 3 of 3 times), so 0.63.0 was taken.

What this check cost: everything that links `memchr`, `libm`, `hashbrown`, `zerocopy`, `half` or `bytemuck` is out. So Val-4 has less of the
newest and most tuned Rust code than real programs do.

## The workloads

32 workloads, 5.6 to 42.9 ms per round. Inputs come from a fixed generator or from files that the crates ship (the Canterbury corpus,
the queries of TPC-H, polygons of maps, readme files). Every decoder is checked against its input, packets by their
checksums, the suffix array by comparing neighbours. Each result is a 64-bit digest of the whole output, and it is
compared with the recorded one in every run of every build.

Files are read before the first round. No workload starts a thread or opens a file or a socket while it works, and a test checks that.

## The crates' own tests

4,538 tests pass, none fails, 30 are ignored by the crates themselves. They run in exports, so the checkouts stay clean. Three crates do not
build their tests as they are, for reasons outside of their own code:

- `markdown`: a dev-dependency (`swc_common`) needs `serde` 1.0.219 or older. The export pins it, and with it
  five others (`serde_json`, `semver`, `camino`, `cargo-platform`, `env_logger`) whose newer versions ask for a newer `serde`.
- `lz-str`: the lock file from 2022 pins a `proc-macro2` that this nightly cannot compile. The export resolves anew.
- `dasp`: the tests are in the members of the workspace. All run except the package `examples`, which needs a sound card library.

## Limits

- **The sealed list was not consulted**, because this session must not touch it. Somebody who may read it should compare the 19 names.
- **What this session saw of the other splits.** To learn the file format it printed the first four crate entries and three workload entries of
  `val2_manifest.json`, and the first 30 lines of the Val-2 report (means only). The mean scores of Val-2 and Val-3 were
  known to it from notes of earlier sessions. It opened no file of Val-3 and no checkout of either.
  The selection did not use any of it beyond the list of names to avoid.
- With 19 crates the mean of a split moves by several points by chance. Compare Val-4 with its own baseline, not with Val-2 or Val-3.
- Two private helper packages share a name with one in a Train repository (`benchmarks`, `ensure_no_std`). They are not linked. The check
  lists them by name, so that a third one would be noticed.
- `minijinja-js`, a binding next to `minijinja`, asks for the WebAssembly feature `atomics`. It is neither x86 code nor linked.
- The prover has a budget of 20 s of clock time per region and plug-in. 6 regions went over it on the loaded machine. A quiet machine may
  explain a little more with the same code, so take the baseline again before calling a difference below one point progress.
- `--hints` took over three hours on the loaded machine, most of it in two crates. `sqlparser` alone needed 28 minutes in the recording build,
  37 in the placebo build and 77 with hints. The likely reason (read from the code, not profiled): to fingerprint a function the plug-in prints
  every instruction, and each print walks all globals of the module. `--hints --resume` goes on with a run that was stopped.
- The hints baseline was itself taken in pieces, because its process was stopped by a time limit during the third of four builds. The steps and
  their order are those of `--hints`. The placebo build was continued by cargo, the build with hints ran in one go.
- Curves use `hypot` and similar functions of the C library, and what is executed there is not counted.
- `bench_x86.py` and `bench_hints.py` do not accept `--split val4` themselves. `val4_bench.py --x86` and `--hints` call them instead.

## Files

`tools/pare_bench/val4_bench.py`, `val4.rs`, `val4.lock`, `val4_manifest.json`, `val4_baseline.json`, and `tools/test_val4_bench.py`.
The classes of the test do not depend on each other and may run at once, each in a CPU slot of its own.

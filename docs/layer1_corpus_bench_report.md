# Layer 1: a benchmark weighted by what really runs, for Train and Val

Date: 2026-12-22. Branch `feat/par-corpus-bench`, measured on the merged Wave 2 state `6466479`. Earlier report:
`docs/layer1_call_summaries_report.md`.

## Verdict

There is now one command that runs 53 real workloads (25 Train, 28 Val), counts every executed instruction, and says
how much of it we describe and how much of that we understand. This is the first such number for Val.

| Share of executed instructions, mean over workloads | Train (25) | Val (28) |
|---|---|---|
| In a region with a complete contract | **71.0%** | **35.9%** |
| Only its fast path has one, not counted above | 14.2% | 21.4% |
| All laws proved, short formulas ("known") | **34.2%** | **13.8%** |
| All laws proved, long formulas ("shape") | 7.6% | 9.5% |
| Code that LLVM left scalar | 62.9% | 52.9% |
| Of that scalar code: complete contract | 68.9% | 39.1% |
| Of that scalar code: known | 36.2% | 13.8% |

What this says:

- **Extraction is much weaker on Val, and that is real.** The 13 workloads that are new to the Train benchmark reach
  70.6%, about the same as the twelve old ones (71.3%). Val is 35 points below them (95% interval 13 to 55).
- **For "known" the picture is less certain.** The twelve old Train workloads have 39.9%, the 13 new ones 29.0%, Val
  13.8%. The gap between the 13 and Val is 15 points with an interval from -2 to 34, so it could be chance.
- **The largest obstacles on Val are calls, code between loops, and floating point.** Details are below.

The intervals come from redrawing the workloads at random. They cover the choice of workloads, not the choice of crates.

## The corpus

`tools/pare_bench/manifest.json` lists every crate with its split, domain, exact commit, version and `hand_x86`.

| | Train | Val |
|---|---|---|
| Crates | 56 | 24 |
| With a checkout here | 49 | 24 |
| Added now | 8 | 8 |
| With x86 code written by hand (`hand_x86`) | 13 | 5 |
| Workloads | 25, over 22 crates | 28, over 23 crates |

Seven Train crates have no checkout on this machine. They are listed because earlier harvests used them.

| Added to Train | Version | Commit | Domain |
|---|---|---|---|
| lz4_flex | 0.15.0 | `0aeeb7c` | compression (LZ4) |
| rust-csv (csv-core) | 0.1.13 | `05612e8` | parser (CSV) |
| xml-rs | 1.4.0 | `4550475` | parser (XML events) |
| json-rust | 0.12.4 | `0775592` | parser and writer (JSON) |
| hex | 0.4.3 | `e25a870` | text encoding |
| base32 | 1.0.0 | `a14db4d` | text encoding |
| sha1_smol | 1.0.1 | `f9d88bd` | cryptographic hash |
| murmur3 | 0.6.1 | `6ca05ad` | hash |

| Added to Val | Version | Commit | Domain |
|---|---|---|---|
| libflate | 2.3.3 | `f140f84` | compression (deflate) |
| tinyjson | 2.5.1 | `2311a07` | parser and writer (JSON) |
| urlencoding | 2.1.4 | `a617c89` | text encoding (percent) |
| seahash | 4.1.0 | `74c0218` | hash |
| unsigned-varint | 0.8.0 | `10d55e5` | variable-length integers |
| humantime | 2.4.0 | `997ff56` | date and time text |
| bmp | 0.5.0 | `0425dad` | image codec |
| wildmatch | 2.7.0 | `df84b98` | text matching |

lz4_flex and rust-csv were already assigned to Train, only without a checkout.

**Hand-written x86.** The flag is compared with a scan of the sources, so it cannot drift unnoticed. None of the 16 new
crates has any. The flagged ones are:

- Train: BLAKE3, bitpacking, crc32fast, highway-rs, httparse, matrixmultiply, num-bigint, pulldown-cmark, rust-base64,
  rust-lapper, rust-snappy, RustFFT, tiny-skia. num-bigint uses only carry intrinsics and one division, no SIMD.
- Val: aHash, glam-rs, jpeg-decoder, rkyv, xxhash-rust.

**Overlap.** No repository and no package name is in both splits. Suggested crates that did not fit the hygiene rules
were replaced. Three crates of the other split are linked as dependencies, and no workload executes them: `itoa` in the
Train program, `crc32fast` and `matrixmultiply` in the Val program.

One older leak is worth knowing. Some Val code is a dependency of Train crates: `itoa` (http, uuid, nom, rust-snappy),
`serde_json` (rust-snappy, nom, uuid), `nalgebra` (statrs) and `libbz2-rs-sys` (fastq-rs). A Train census that counts
dependencies has therefore already seen some of it.

## Results by workload

All numbers are percent of the executed instructions outside libc. `*` marks workloads of newly added crates.

- **Whole**, **fast path only**, **around loops**, **declined** and **no region** add up to 100. "Around loops" is the
  code around the loops of a function that is described as a whole. "No region" is code between loops that no contract
  covers, or Rust's precompiled library.
- **Known**, **shape** and **part** are parts of "whole". "Part" means the plug-ins found something, but not every law.
- **Scalar by LLVM** is the share in functions that LLVM left without vector code. The last column is how much of the
  whole workload is both scalar and known.

### Train

| Workload | M instr. | Whole | Fast path only | Around loops | Declined | No region | **Known** | Shape | Part | Scalar by LLVM | Known, of all, scalar |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `adler2` | 4.7 | 99.9 | 0.0 | 0.1 | 0.0 | 0.0 | **99.8** | 0.0 | 0.0 | 0.0 | 0.0 |
| `siphasher` | 5.1 | 82.2 | 0.0 | 14.7 | 3.0 | 0.0 | **82.2** | 0.0 | 0.0 | 100.0 | 82.2 |
| `uuid` | 1.8 | 66.8 | 7.5 | 8.4 | 17.3 | 0.0 | **45.6** | 0.0 | 21.2 | 46.0 | 0.0 |
| `http` | 6.2 | 53.4 | 6.2 | 0.0 | 14.2 | 26.2 | **51.3** | 0.0 | 0.0 | 71.5 | 34.7 |
| `semver` | 5.2 | 58.9 | 17.8 | 6.5 | 6.5 | 10.3 | **32.6** | 0.4 | 25.3 | 99.0 | 32.6 |
| `roxmltree` | 213.3 | 11.2 | 71.6 | 3.4 | 1.0 | 12.9 | **2.9** | 7.7 | 0.0 | 85.1 | 2.4 |
| `pulldown_cmark` | 12.9 | 31.0 | 11.8 | 3.3 | 30.5 | 23.5 | **23.4** | 0.0 | 1.9 | 79.0 | 22.9 |
| `qoi_decode` | 95.9 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | **0.4** | 0.0 | 0.0 | 0.0 | 0.0 |
| `qoi_encode` | 127.8 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | **0.0** | 0.0 | 0.0 | 0.0 | 0.0 |
| `yazi_compress` | 9.1 | 79.7 | 16.4 | 3.6 | 0.0 | 0.3 | **77.4** | 0.0 | 0.0 | 100.0 | 77.4 |
| `yazi_decompress` | 4.5 | 99.7 | 0.0 | 0.1 | 0.1 | 0.0 | **37.1** | 0.6 | 60.8 | 2.3 | 1.3 |
| `image_gif` | 1630.2 | 72.8 | 0.2 | 0.3 | 25.7 | 1.0 | **26.0** | 46.8 | 0.0 | 99.7 | 26.0 |
| `lz4_compress` * | 1.4 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | **46.0** | 6.7 | 47.2 | 100.0 | 46.0 |
| `lz4_decompress` * | 2.2 | 2.4 | 88.5 | 0.0 | 8.6 | 0.4 | **2.4** | 0.0 | 0.0 | 99.9 | 2.4 |
| `csv_core` * | 6.2 | 77.0 | 0.0 | 0.0 | 8.9 | 14.1 | **72.9** | 4.1 | 0.0 | 100.0 | 72.9 |
| `xml_rs` * | 123.9 | 8.7 | 24.7 | 0.2 | 27.3 | 39.2 | **0.0** | 8.5 | 0.0 | 31.1 | 0.0 |
| `json_rust` * | 2.5 | 60.4 | 6.9 | 0.0 | 9.5 | 23.2 | **55.5** | 0.7 | 0.0 | 82.3 | 55.1 |
| `hex` * | 5.9 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | **100.0** | 0.0 | 0.0 | 66.7 | 66.7 |
| `base32` * | 13.0 | 98.2 | 0.0 | 0.4 | 0.0 | 1.4 | **0.0** | 98.2 | 0.0 | 37.8 | 0.0 |
| `sha1` * | 5.3 | 99.9 | 0.0 | 0.0 | 0.0 | 0.0 | **0.0** | 0.9 | 0.0 | 100.0 | 0.0 |
| `murmur3` * | 2.1 | 92.7 | 0.0 | 6.9 | 0.4 | 0.0 | **0.0** | 0.0 | 92.7 | 100.0 | 0.0 |
| `num_bigint` | 61.4 | 99.2 | 0.4 | 0.0 | 0.2 | 0.3 | **47.0** | 1.0 | 0.0 | 99.8 | 47.0 |
| `postcard` | 4.1 | 43.0 | 41.2 | 0.0 | 8.6 | 7.2 | **25.6** | 10.4 | 0.0 | 4.3 | 0.0 |
| `hound` | 11.0 | 50.0 | 50.0 | 0.0 | 0.0 | 0.0 | **0.0** | 0.0 | 29.3 | 0.0 | 0.0 |
| `claxon` | 7.1 | 87.0 | 12.5 | 0.0 | 0.1 | 0.3 | **27.2** | 3.7 | 0.3 | 68.9 | 0.0 |
| **Mean, equal weight** | | **71.0** | **14.2** | **1.9** | **6.5** | **6.4** | **34.2** | **7.6** | **11.2** | **62.9** | **22.8** |

### Val

| Workload | M instr. | Whole | Fast path only | Around loops | Declined | No region | **Known** | Shape | Part | Scalar by LLVM | Known, of all, scalar |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `fst_build` | 21.8 | 17.5 | 27.6 | 2.7 | 15.6 | 36.5 | **9.7** | 2.9 | 0.0 | 96.6 | 9.7 |
| `fst_query` | 26.2 | 20.6 | 0.0 | 36.0 | 41.6 | 1.7 | **20.6** | 0.0 | 0.0 | 0.0 | 0.0 |
| `toml` | 14.4 | 41.3 | 12.0 | 0.0 | 18.9 | 27.8 | **38.9** | 1.0 | 0.0 | 61.6 | 15.1 |
| `url_parse` | 10.9 | 41.6 | 16.9 | 1.8 | 15.0 | 24.7 | **10.5** | 30.3 | 0.0 | 84.5 | 10.3 |
| `percent_encoding` | 8.1 | 39.8 | 25.2 | 0.0 | 29.3 | 5.7 | **5.4** | 0.0 | 34.4 | 96.3 | 5.4 |
| `serde_json_parse` | 8.1 | 29.7 | 0.0 | 0.0 | 13.7 | 56.7 | **24.6** | 5.1 | 0.0 | 82.7 | 24.6 |
| `serde_json_write` | 9.4 | 39.9 | 1.5 | 0.0 | 18.7 | 40.0 | **39.9** | 0.0 | 0.0 | 33.6 | 2.6 |
| `jpeg_decoder` | 108.4 | 84.3 | 9.4 | 0.8 | 4.2 | 1.3 | **14.3** | 68.4 | 0.0 | 67.3 | 14.3 |
| `bzip2_compress` | 43.3 | 99.9 | 0.0 | 0.1 | 0.0 | 0.0 | **43.3** | 15.6 | 0.7 | 12.7 | 1.9 |
| `bzip2_decompress` | 17.5 | 38.1 | 0.0 | 10.9 | 51.0 | 0.0 | **13.5** | 5.3 | 15.5 | 30.0 | 3.1 |
| `ruzstd` | 8.9 | 22.7 | 51.7 | 12.8 | 0.2 | 12.6 | **0.6** | 4.2 | 1.8 | 80.6 | 0.3 |
| `xxh64` | 0.4 | 88.6 | 0.0 | 9.8 | 1.6 | 0.0 | **0.0** | 0.0 | 0.0 | 62.8 | 0.0 |
| `xxh3_keys` | 1.0 | 16.2 | 20.9 | 49.3 | 13.6 | 0.0 | **16.2** | 0.0 | 0.0 | 34.5 | 0.0 |
| `ahash` | 0.5 | 1.1 | 95.3 | 3.7 | 0.0 | 0.0 | **0.0** | 0.0 | 1.1 | 0.0 | 0.0 |
| `bio_seq` | 14.4 | 32.6 | 0.1 | 0.0 | 56.0 | 11.3 | **0.4** | 21.7 | 1.6 | 10.9 | 0.3 |
| `seq_io` | 2.3 | 12.3 | 0.0 | 31.8 | 50.5 | 5.4 | **6.9** | 5.3 | 0.0 | 22.3 | 0.0 |
| `itoa` | 7.4 | 55.4 | 0.0 | 27.0 | 17.6 | 0.0 | **41.0** | 0.0 | 14.4 | 100.0 | 41.0 |
| `rkyv` | 0.9 | 27.2 | 47.8 | 0.0 | 17.1 | 8.0 | **24.7** | 2.5 | 0.0 | 0.2 | 0.0 |
| `nalgebra` | 0.7 | 0.5 | 0.0 | 0.0 | 99.5 | 0.0 | **0.0** | 0.0 | 0.0 | 0.0 | 0.0 |
| `glam` | 2.2 | 0.0 | 0.0 | 0.0 | 99.8 | 0.2 | **0.0** | 0.0 | 0.0 | 0.0 | 0.0 |
| `libflate_decompress` * | 5.1 | 56.3 | 0.9 | 0.0 | 42.2 | 0.6 | **36.0** | 0.0 | 0.0 | 99.4 | 36.0 |
| `tinyjson` * | 23.1 | 23.4 | 29.9 | 5.3 | 26.6 | 14.9 | **1.1** | 15.3 | 1.2 | 43.9 | 0.8 |
| `urlencoding` * | 4.0 | 32.9 | 34.5 | 0.0 | 31.8 | 0.7 | **32.9** | 0.0 | 0.0 | 99.3 | 32.9 |
| `seahash` * | 0.2 | 86.6 | 0.0 | 12.0 | 1.4 | 0.0 | **0.0** | 0.0 | 0.0 | 1.4 | 0.0 |
| `unsigned_varint` * | 5.4 | 48.7 | 51.3 | 0.0 | 0.0 | 0.0 | **0.0** | 48.7 | 0.0 | 100.0 | 0.0 |
| `humantime` * | 16.6 | 13.2 | 24.4 | 1.4 | 21.4 | 39.5 | **1.5** | 9.0 | 2.7 | 60.6 | 1.5 |
| `bmp` * | 4.8 | 30.9 | 69.0 | 0.0 | 0.1 | 0.0 | **0.0** | 30.9 | 0.0 | 100.0 | 0.0 |
| `wildmatch` * | 14.1 | 4.4 | 81.1 | 0.0 | 14.6 | 0.0 | **4.4** | 0.0 | 0.0 | 100.0 | 4.4 |
| **Mean, equal weight** | | **35.9** | **21.4** | **7.3** | **25.1** | **10.3** | **13.8** | **9.5** | **2.6** | **52.9** | **7.3** |

## Top remaining hotspots

### Train: described, but no law

| Workload | Share | Where | What we have |
|---|---|---|---|
| `qoi_encode` | 100.0 | main loop, inlined | nothing |
| `qoi_decode` | 99.6 | `Decoder::decode_to_vec`, `decode.rs:46` | nothing |
| `sha1` | 99.0 | `Sha1State::process`, 1,263 instructions | not proved within 20 s |
| `lz4_decompress` | 88.5 | main loop, inlined | shape of the fast path |
| `roxmltree` | 71.2 | `_normalize_attribute`, `parse.rs:1233` | shape of the fast path |
| `yazi_decompress` | 60.8 | `inflate`, `decode.rs:339` | part |
| `base32` | 60.8 | `decode_buf` | shape |
| `claxon` | 53.0 | `decode_rice2_partition`, 874 instructions | nothing |
| `hound` | 50.0 | loop over `write_sample`, inlined | shape of the fast path |
| `num_bigint` | 47.0 | `montgomery`, 21 instructions | nothing |
| `image_gif` | 46.8 | `weezl` decode, loop L2 | shape |
| `postcard` | 40.1 | decode loop, `de.rs:56` | nothing, fast path only |

### Train: no contract

| Workload | Share | Where | Why |
|---|---|---|---|
| `xml_rs` | 38.4 | `PullParser::dispatch_token` | code between loops |
| `image_gif` | 24.7 | `weezl` decode, loop L1 | `undef_value` |
| `pulldown_cmark` | 16.6 | `FirstPass::parse_line` | allocator calls |
| `xml_rs` | 14.6 | lexer loop, `lexer.rs:311` | call to `Lexer::dispatch_char` |
| `csv_core` | 14.1 | `Reader::read_field` | code between loops |
| `uuid` | 11.9 | parse loop | incomplete callee; `black_box` in the workload |

### Val: described, but no law

| Workload | Share | Where | What we have |
|---|---|---|---|
| `ahash` | 95.3 | main loop, inlined | part of the fast path |
| `seahash` | 83.3 | `State::hash`, `buffer.rs:47` | nothing |
| `wildmatch` | 81.1 | match loop, `lib.rs:167` | nothing, fast path only |
| `unsigned_varint` | 51.3 | encode loop | shape of the fast path |
| `xxh64` | 49.8 | `xxh64`, `xxh64.rs:69` | nothing |
| `unsigned_varint` | 48.7 | decode loop, `decode.rs:72` | shape |
| `bmp` | 47.4 | `read_pixels` | nothing, fast path only |
| `jpeg_decoder` | 46.7 | `color_convert_line_ycbcr` | shape |
| `urlencoding` | 34.5 | `append_string`, `enc.rs:102` | shape of the fast path |
| `percent_encoding` | 34.4 | `PercentDecode::next` | part |

### Val: no contract

| Workload | Share | Where | Why |
|---|---|---|---|
| `glam` | 55.3 | main loop | floating point, call to `DMat4::inverse` |
| `bzip2_decompress` | 51.0 | `decompress`, loop L18, 2,017 instructions | `llvm.is.constant` |
| `glam` | 44.5 | `DMat4::inverse` | floating point |
| `libflate_decompress` | 41.8 | `read_compressed_block` | calls: vector growth, error handling |
| `urlencoding` | 31.8 | `decode_binary`, `dec.rs:47` | `undef_value` |
| `fst_query` | 31.3 | lookup loop, `node.rs:183` | call to `Node::new` |
| `serde_json_write` | 27.6 | string serializer | code between loops |
| `nalgebra` | 27.1 | main loop | floating point |
| `seq_io` | 24.0 | record loop | atomic load, incomplete callees |

Val should stay a check. Work on ideas from the Train lists, then look at whether the Val means move. If the plug-ins are
tuned on names from the Val lists, the Val number stops telling us anything about new code.

### What stands in the way of a contract

Mean share of a workload in which the reason occurs. A region can have several reasons, so the rows overlap.

| Reason | Train | Val |
|---|---|---|
| Call to code outside the module | 4.5 | 9.9 |
| Callee without a complete contract | 2.8 | 8.2 |
| Code between loops | 5.3 | 7.7 |
| Floating point | 0.0 | 6.7 |
| Indirect call | 0.2 | 3.4 |
| Rust's precompiled library | 1.1 | 2.5 |
| Atomic memory access | 0.4 | 1.8 |
| Unsupported intrinsic (`llvm.is.constant`) | 0.0 | 1.8 |
| `undef_value` | 1.0 | 1.2 |

`llvm.is.constant` looks like the cheapest item. The plugin runs after optimization, where the answer is settled.
It matters for one workload only, though.

## A bug in the plugin, for whoever owns `llvm-plugin`

5 of 11,738 contracts say they are complete but do not pass `schema.validate` ("bad node reference"). In the ones
examined, `accounting.roles` names nodes past the end of `body.nodes`, as if the roles are not renumbered when nodes are
dropped. All five are functions without loops:

- `claxon::frame::Block::new` (46 nodes, the roles name 47 to 49)
- `ruzstd` `DecodeBuffer::read` and `FrameDecoder::read`
- `bio_seq` `Seq<text::Dna>::from(Vec<usize>)`
- `fst` `UnfinishedNodes::pop_empty`

The benchmark counts such a region as declined and prints its name. `region.load`, which `census.py` uses, would stop
with an error. The effect on the numbers is below 0.1 points. I did not change the plugin.

## What was checked

| Check | Result |
|---|---|
| Twelve old workloads against the published Wave 2 numbers | Same means: 71.3 whole, 11.0 fast path, 39.9 known (published 40.0). Largest difference in one workload: 0.5 points |
| All proofs done again from nothing (before the last fix to `jpeg_decoder`) | Every mean unchanged to 0.1 points |
| Self-test, twice in a row on the final state | 15 of 15 pass both times: every workload runs, checksum not zero and as expected, Callgrind counts repeat, shares add up to 100, one thread only |
| Corpus check | Every checkout at its pinned commit, flags match the sources, no overlap |
| Changes in existing Train and Val checkouts | None |

Three measurement errors turned up on the way and are fixed. The first two gave wrong shares without any error message:

- `jpeg-decoder` moves its inverse DCT to worker threads for images wider than 128 pixels, and Callgrind does not count
  other threads. The benchmark now relabels the photo as 128 pixels wide. It decodes to the same samples inside the
  blocks, on one thread.
- `black_box` is inline assembly. Inside a loop it makes the crate's own code look impossible to describe. It is now
  outside the crate code in the two workloads where it mattered most (`xxh3_keys`, `csv_core`). `uuid` still has it, as
  in the published benchmark.
- `HashMap` picks random seeds, so counts of three workloads changed a little from run to run. The seeds are now fixed.

## Limits

- 25 and 28 workloads are few. One workload can move a mean by up to 4 points.
- Each workload counts the same, whatever its length. Inputs are small and made for the purpose.
- Callgrind counts instructions, not time. Native times are in the output, but repeated runs of the same code differ by
  6 to 7%.
- 11 of 532 regions ran into the limit of 20 s for some plug-in, among them `sha1`. A faster checker would raise the
  numbers a little without knowing more.
- Regions below 0.1% of every workload are not handed to the provers.
- `faer-rs` has no workload: floating point, and its x86 kernels are in a dependency. libflate's compressor has none
  either, because of a dependency that must stay out of both splits. `glam-rs` works as a dependency, but its own
  workspace does not build because a git submodule was never fetched.

## How to use it

```
python3 -B tools/pare_bench/runtime_bench.py --split both                  # build, profile, prove, report
python3 -B tools/pare_bench/runtime_bench.py --split both --discover-only --against tools/pare_bench/baseline.json
python3 -B tools/pare_bench/test_bench.py                                  # self-test
python3 -B tools/pare_bench/corpus.py check                                # pins, flags, overlap, clean checkouts
```

With 4 workers:

| Run | Time |
|---|---|
| Complete run, proofs already stored | about 1 minute |
| `--discover-only`, checker unchanged | 1 s |
| `--discover-only` after any change in `tools/pare_contract` | about 5 minutes, since every proof has to be redone |
| Quick look after such a change: `--discover-only --min-share 1 --budget 5` | about 1.5 minutes, slightly low |

So re-scoring takes seconds only while the checker is unchanged. The quick look came out 0.4 to 0.5 points low on
"known" and up to 2.8 points low on "shape".

After a merge that changes the plugin, use the complete run, because the contracts themselves change. After one that
changes only the plug-ins of the checker, `--discover-only` is enough. The plug-ins and their verdicts are read through
`census.py` at run time, so new ones count without a change here.

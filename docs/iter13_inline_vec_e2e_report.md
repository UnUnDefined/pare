# Iter 13 Track 3 — MIR-proven slice extents in pare-rustc

Measured on 2026-12-21, branch `feat/iter13-inline-vec-plumb`, base `5350e26ce856d14ab14183661309347e0f119f1a`. All sources came from Train-50. All edits are confined to the Pare worktree.

## Findings

LLVM 23 added **seven loops in seven functions across three production libraries**. Both strict arms had the same seven wins. Of 1,519 functions with 2,163 confirmed slice facts, 169 had a matching loop load. Bitpacking alone accounted for 1,431 facts. Both solvers proved 197 trial extents per arm. LLVM declined 158 functions and the native-definition comparison rejected 4 more. No library-local field candidate survived all the checks. Local support worked on linked Rust tests.

The largest instruction reductions came from long GFF fields and radix conversion. The XML, HTTP, YAML and parser controls give a sense of the limits. **BCE did not unlock any additional production library loops** in this sample. An isolated indexed Rust example below did require both passes. No handwritten scanner, assembly leaf, crate identification or special predicate is used by the pass.

At 128 bits, 4,096-byte GFF fields took **5,399 → 2,628 ns** and little-endian conversion of 4,096 digits took **1,470 → 785 ns**. The paired median speedups were **2.055×** and **1.879×**. Titled Markdown references improved by **1.067×**. Full README rendering and suffix construction had interquartile ranges spanning parity. On the same long GFF input, 256 bits reached **2.363×**, but it regressed to **0.919×** at 16 bytes. These are workload measurements on one machine.

There is no across-the-board timing guarantee. At 128 bits the XML and WebP controls measured **0.963×** and **0.970×**, while the header control measured **1.084×**. The corresponding library objects matched native byte for byte and their Ir counts were unchanged. The benchmark links all dependencies into one ELF. Link layout moved even for the identical header parser, whose entry address changed from 0x80400 to 0x80420. These control shifts cannot be credited to vectorizing those crates. The combined arm increased deflate Ir by 0.22% with six BCE sites and no new vector loop in that library.

## What the driver does

1. Select the feature with `PARE_ENABLE=1 PARE_MODE=ir PARE_INLINE_VEC=1`. The legacy default for BCE is `auto`. Set `PARE_BCE=0 PARE_SIMD=0` to isolate this pass. Roundtrip and explicit plans retain their own behavior. Use a fresh Cargo target directory for each arm so an earlier build cannot satisfy a new pass configuration.
2. The object-producing invocation retains the user's debug level. For explicit partitions the wrapper compensates for textual IR naming with `-Zfewer-names=yes` unless the caller specified a policy. Default non-LTO builds retain the wrapper's save-temps partitioning. An independent, private rustc invocation emits optimized IR and MIR together with `-Cdebuginfo=2 -Zmir-include-spans=yes`. This costs an extra compilation. It confines debug instrumentation to the analysis build.
3. SIMD runs first. BCE operates on its actual input, with a fresh proof on the paired IR when BCE changed the normal build. Inline vectorization runs before LoopSynth, object generation and the existing machine-code stage. Other transformations keep their own effects. An incompatible definition from an earlier pass causes this trial to be discarded. LTO uses the driver's final module selection. The only eligible slice facts are from the current rustc's MIR. Upstream bitcode alone cannot supply them.
4. Each trial is performed on the paired compilation. Debug metadata is stripped with LLVM after locating the insertion points. Proved assumptions and width preferences are confined to trial functions. The pipeline is `loop-vectorize,instcombine,simplifycfg`, with the existing small common-destination byte-switch lowering where applicable. The live target machine starts from x86-64 and respects rustc's per-function target attributes.
5. Both vector instruction count and vector loop-header count must rise. Count `vector.body` and numbered headers, excluding `vector.body.interim`. LLVM verifies the edited IR. The driver imports only successful definitions into the normal module, requiring matching original definitions, including attributes and reachable metadata, after LLVM slot numbering and normalization of predecessor order. Mismatches retain the original. The combined IR is parsed and verified again. There is no transfer of a pointer/length manifest between invocations.
6. The per-CGU `.pare-ir.json` records counts, preference, timings, input hashes and a per-function list with proof digests, rejected trials, load widths and vector counts. The top-level `inline_vec_emission_ns` measures the private compile separately. The debug IR budget defaults to 128 MiB per CGU. `PARE_INLINE_VEC_MAX_MIB=0` disables that budget. The final 50-library audit used 32 CGUs for the three largest debug modules and skipped 0 CGUs.

### Proof boundary

Rust validity, same-build type information and correct compiler debug records are premises. The driver assumes stable source, dependencies and macro expansion across the two rustc invocations. The proof does not establish allocator provenance from integer arithmetic. The live pass never reads a user manifest or infers a slice from adjacent parameters.

* A definition must agree with its DISubprogram linkage or unmangled symbol. Match MIR path, receiver and binding spans to the definition. Check formal slot, original binding, DISubroutineType, DILocalVariable and both 64-bit fragments at offsets 0 and 64. Reject conflicting fragments, inline frames, later assignments, missing attributes and ambiguous overloads. Non-slice parameters do not have to be scalars. The accepted elements are the eight fixed-width integer types through 64 bits, usize, isize, f32 and f64, plus UTF-8 str. Unresolved element types are skipped.
* A local is restricted to an immutable borrowed slice field or a width-preserving str-to-bytes view of one. Check the MIR copy, unique binding, lexical scope, receiver extent and field offset/type, two defined nonvolatile loads, a nonnull pointer, and the debug point immediately following the second load. Both operands must dominate the loop preheader. The assume is placed after the defining loads at that point. Conditional creation cannot justify a fact at entry. Writes, possible invalidators, raw reconstruction, and unproved owners such as reallocatable buffer locals are rejected. This deliberately leaves many parser locals uncovered.
* For element size `w`, Rust supplies `len <= floor(ISIZE_MAX / w)` and `valid_bytes >= zext128(len) × w`. Bitwuzla and Z3 independently refute a counterexample where that widened product exceeds either bound or differs from the zero-extended wrapping i64 product actually passed to LLVM. A timeout or unknown result provides no proof. These are extent checks. The rest of LLVM's transformation correctness remains part of the trusted compiler.

### Identity and negative results

The first small object fixture matched, but a real archive comparison found that requesting LLVM IR changed anonymous constant names and the ELF string table. Explicitly retaining native naming fixed this. The final comparison extracted each `.rcgu.o` by name with `ar p` and compared complete SHA-256 digests against native. **20/20 unchanged objects matched** across the 11 dependency libraries at 128 bits, 256 bits and BCE + 128 bits. The zero-win integration fixture includes anonymous constants and a rejected rolling hash. It checks native object bytes with default partitioning, one and three requested CGUs and full debug info.

The claim covers untouched objects. Separate rustc metadata (`.rmeta`) can differ. The driver re-emits a mixed CGU, so the guarantee for other functions inside that unit is preservation of the original IR definition. Instruction layout and link addresses can still move. LLVM 23 also emitted invalid use-list directives for some ptrtoint constants and inline assembly. The driver omits these optional directives in an analysis view, leaving the original dump alone. A default-partition test caught this on disassembly of the private bitcode too. The fix covers both disassemblies. Nine additional linked checks with the explicit CGU flag omitted passed, including the composition, guard and identity tests.

## What vectorized

Each entry gained one vector loop in each measured production arm. The first new byte load was 16 lanes at preference 128 and 32 lanes at preference 256. The bare symbol names below omit build-specific mangling. Full linkage names appear in the module reports.

| Train source | Rust function | Public workload |
| --- | --- | --- |
| pulldown-cmark | `pulldown_cmark::scanners::scan_blank_line` | Titled reference with trailing whitespace |
| pulldown-cmark | `pulldown_cmark::scanners::scan_closing_metadata_block` | YAML-style metadata in Markdown |
| num-bigint | `num_bigint::biguint::BigUint::from_radix_be` | 32 base-16 digits |
| num-bigint | `num_bigint::biguint::BigUint::from_radix_le` | 4,096 base-16 digits |
| rust-bio | `bio::data_structures::suffix_array::suffix_array` | Suffix array with a sentinel |
| rust-bio | `bio::io::gff::gff3_encode` | GFF3 attribute value |
| rust-bio | `bio::io::gff::gff3_encode_column` | GFF3 source column |

I reran the seven original functions without injecting assumptions. The selected pipeline, bare `loop-vectorize`, and a variant adding `loop-simplify,loop-mssa(licm),gvn` ahead of the selected pipeline all produced zero new vector headers. No global forcing flags, vectorization metadata overrides or changes to unrolling were required. Some functions already contained vector instructions. In particular, the suffix-array control changed its vector instruction count without adding a loop, which is why the second gate matters.

* LLVM trial wins in `scan_interrupting_container_extensions_fence`, `calamine::xlsx::offset_range`, `fdeflate::huffman::build_table` and `yaml_rust2::yaml::parse_f64` failed the native-definition comparison. An earlier build with changed naming accepted the spreadsheet function, increasing formula Ir by 0.42%. The final parity-preserving build discarded it.
* LLVM analysis remarks for `http` included a strided fault-only-first load and already vectorized or disabled loops. The XML Unicode path had loop live-outs, induction and trip-count obstacles. Several Markdown loops had non-predicable control flow, opaque calls or unsupported live-outs. A dereferenceability fact does not remove any of those obstacles. Broad generic functions that were never instantiated in the selected library could not be counted. The nom control runs a generic parser instantiated in the harness.
* In the linked composition test, a guard requires `b.len()/2 >= s.len()`. The loop validates `b[i]` and exits early on a byte in `s[i]`. BCE alone eliminates the redundant panic edge. Inline vectorization alone leaves it scalar. Together they emit a packed comparison. Separate loop-versioning experiments with a variable prefix still failed LLVM's early-exit scalar-epilogue check. Enabling vectorization metadata did not remove that legality constraint.

## Train-50 audit

The two arms were inline only and BCE followed by inline. Both used strict mode, no template SIMD, no LoopSynth, release optimization and native CPU selection. Slash-separated values give those arms in order. A single value applies to both. `Fn` counts functions with a scalar load from a matched slice in a recognized innermost loop. `Early` counts multi-exiting loops, including panic paths. `Single` counts single-exiting loops. These conservative CFG classifications exclude loops removed, inlined beyond recognition or already vectorized by rustc. `UNSAT` counts proved trial facts. `BCE` counts planner sites in the combined arm. `Wins` counts functions with new committed vector loops. Each arm covered 143 library CGUs with 223 multi-exit loops and 113 single-exit loops. The combined arm had 49 BCE sites.

`Build s` is elapsed Cargo time for a fresh selected-library compile with warm dependencies. Concurrent jobs and Cargo lock waits are included. These are throughput audit timings, unsuitable for estimating a build slowdown. Summing the separately instrumented intervals across all 50 libraries gives 132.0 / 121.6 seconds for the private rustc invocation and 228.2 / 240.3 seconds for IR analysis, trial and import. The sums include overlapping work and the combined arm includes any repeated BCE proof on private IR. A zero-win object still incurs compilation cost. `Lib` shows upstream release library tests passed in each arm. `Full` gives the complete package test count when run and includes library tests. A dash means the package-only run was omitted. Zero means the library test command ran but contained no tests. All listed final test runs had zero failures.

| Train source | Revision | Facts | Fn | Early | Single | UNSAT | BCE | Wins | Build s | Lib | Full |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| adler2 | `89a031a0f4` | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0.2 | 6 | – |
| arrow-rs | `84c8e82d85` | 0 | 0 | 0 | 0 | 0 | 5 | 0 | 39.1 / 48.3 | 271 | – |
| bitpacking | `bb6341a3e1` | 1431 | 4 | 0 | 4 | 4 | 0 | 0 | 163.9 / 101.2 | 26 | – |
| BLAKE3 | `3d2992d47c` | 13 | 0 | 0 | 0 | 0 | 0 | 0 | 5.6 / 14.8 | 49 | – |
| bstr | `cb7e1d4074` | 10 | 7 | 8 | 0 | 7 | 0 | 0 | 2.3 / 2.7 | 48 | 244 |
| calamine | `89850f232f` | 54 | 14 | 22 | 3 | 14 | 2 | 0 | 11.7 / 15.0 | 134 | 466 |
| candle | `e3e84bdddd` | 204 | 31 | 39 | 9 | 32 | 8 | 0 | 115.7 / 229.7 | 26 | – |
| ciborium | `00279e48e7` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1.8 / 1.9 | 1 | – |
| clap | `275db34ea9` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.3 | 0 | 936 |
| claxon | `5fcd0c1cf6` | 8 | 5 | 0 | 7 | 6 | 1 | 0 | 69.5 / 1.2 | 33 | – |
| crc32fast | `3daff451e5` | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0.9 / 4.6 | 12 | – |
| exrs | `9a7e27a88f` | 29 | 13 | 11 | 5 | 14 | 0 | 0 | 14.6 / 14.1 | 72 | – |
| fastq-rs | `4b510b2230` | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 15.3 / 1.4 | 12 | – |
| fdeflate | `a13ea98691` | 27 | 7 | 31 | 3 | 10 | 6 | 0 | 4.0 / 17.3 | 18 | 18 |
| fxread | `ab8ca904f2` | 3 | 1 | 1 | 0 | 1 | 0 | 0 | 56.8 / 115.9 | 68 | – |
| highway-rs | `72c05958f7` | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 1.0 / 1.1 | 11 | – |
| hound | `9a11bf0f82` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.6 | 41 | – |
| http | `fcb93d90bb` | 5 | 4 | 3 | 3 | 4 | 0 | 0 | 2.2 / 2.3 | 149 | 437 |
| httparse | `d84af96289` | 11 | 3 | 3 | 0 | 3 | 0 | 0 | 0.7 | 99 | – |
| image-gif | `a5f89ddc2b` | 6 | 1 | 1 | 0 | 1 | 0 | 0 | 2.8 / 2.3 | 7 | – |
| image-png | `6f79aaacd1` | 24 | 6 | 10 | 14 | 8 | 0 | 0 | 3.9 / 5.5 | 102 | – |
| image-webp | `9a82a7fd62` | 69 | 5 | 17 | 5 | 8 | 1 | 0 | 118.0 / 116.1 | 34 | 67 |
| lz4_flex | `f0be2c9aad` | 17 | 2 | 4 | 0 | 2 | 0 | 0 | 0.9 / 1.5 | 21 | – |
| lzma-rs | `1f14478def` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.8 / 0.9 | 32 | – |
| matrixmultiply | `07f968c20e` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2.4 / 2.8 | 14 | – |
| ndarray | `53df84ade3` | 2 | 0 | 0 | 0 | 0 | 1 | 0 | 12.7 / 13.9 | 84 | – |
| needletail | `e91d6f1849` | 10 | 4 | 4 | 1 | 4 | 0 | 0 | 2.8 / 17.3 | 44 | 61 |
| nom | `51c3c4e44f` | 5 | 0 | 0 | 0 | 0 | 0 | 0 | 5.3 / 4.7 | 208 | 594 |
| num-bigint | `41f0b035d1` | 30 | 12 | 11 | 36 | 16 | 0 | 2 | 14.9 / 14.4 | 17 | 204 |
| petgraph | `926546ca7a` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 126.3 / 101.2 | 1 | – |
| postcard | `0b0a0401f5` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.4 / 33.3 | 5 | – |
| prost | `894f4a7f9c` | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0.9 | 413 | – |
| pulldown-cmark | `a9dc6d9364` | 29 | 10 | 17 | 0 | 10 | 3 | 2 | 11.0 / 17.3 | 67 | 1458 |
| qoi | `81c14c4b63` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.4 | 0 | 25 |
| rmp | `cf880019f7` | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0.5 / 108.5 | 0 | 194 |
| roaring-rs | `59b856672f` | 17 | 6 | 6 | 0 | 8 | 0 | 0 | 9.1 / 9.4 | 236 | – |
| roxmltree | `0aa28fcc12` | 10 | 1 | 1 | 0 | 1 | 6 | 0 | 3.0 / 8.8 | 176 | 347 |
| rust-base64 | `0695a61d83` | 17 | 3 | 4 | 0 | 3 | 0 | 0 | 1.0 / 1.8 | 290 | – |
| rust-bio | `1493d647a9` | 43 | 10 | 20 | 2 | 12 | 0 | 3 | 21.1 / 24.4 | 518 | 691 |
| rust-csv | `05612e87e6` | 11 | 0 | 0 | 0 | 0 | 0 | 0 | 1.6 / 8.3 | 141 | 321 |
| rust-lapper | `ee23f0663b` | 16 | 8 | 0 | 12 | 16 | 0 | 0 | 0.5 | 27 | – |
| rust-snappy | `29fcab5364` | 8 | 2 | 1 | 2 | 2 | 3 | 0 | 0.9 / 3.3 | 0 | 2 |
| RustFFT | `02ef21d4cd` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 116.7 / 100.1 | 219 | – |
| semver | `9e60e4c214` | 14 | 4 | 5 | 0 | 4 | 0 | 0 | 124.8 / 101.0 | 0 | 38 |
| siphasher | `83bbc84706` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.3 | 13 | – |
| statrs | `55dfea2d53` | 5 | 3 | 0 | 7 | 3 | 0 | 0 | 8.0 / 17.5 | 836 | – |
| tiny-skia | `3f723f61b2` | 1 | 1 | 1 | 0 | 1 | 8 | 0 | 8.4 / 20.9 | 62 | 219 |
| uuid | `a6f3723917` | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0.6 / 0.7 | 62 | – |
| yaml-rust2 | `7085bdd1b2` | 7 | 1 | 1 | 0 | 1 | 0 | 0 | 8.4 / 15.3 | 10 | 577 |
| yazi | `e5af2b6218` | 12 | 1 | 2 | 0 | 2 | 5 | 0 | 27.0 / 11.4 | 9 | 16 |

The sweep and performance harness built source copies under the worktree’s ignored target directory. The separate legacy LTO control also read two Train-50 repositories directly, with all Cargo output redirected to the worktree. I checked all 41 available source repositories using `git status --porcelain -uall` before and after. **Zero dirty files**. The nine harvest-only inputs were fetched as archives at the exact recorded Train-25 revisions. They have no upstream checkout to dirty. Missing QOI and YAML test fixtures came from their pinned submodule revisions. The selected packages include arrow-arith, candle-core and roaring. For needletail the normal combined cdylib/rlib build bypasses the wrapper. The library audit explicitly requested an rlib.

The library suite passed **4,724 tests per arm** across all 50 packages. The 20 full package runs passed **6,915 per arm**, with 35 ignored. Do not sum the two totals. Test binaries are separate CGUs from production libraries. Some codec test harnesses elicited extra trials. Their sites are excluded from the production totals. These sweeps ran throughout implementation. I rebuilt all 50 libraries with native naming and reran the full packages for the three production winners and calamine after the parity fix.

For clap, unadjusted release mode had 20 builder test failures under native rustc and each Pare arm. The tests expect debug assertion panics. The passing full runs kept release optimization, enabled debug assertions and set the Snapbox compilation root. Incremental compilation was disabled for the nested example builds because their hashed CGU names are unsupported by this driver. The CSV integration tests insist on a directory called `debug`. A runner copies the unchanged release test executable there with a link to the release examples. No snapshots or upstream tests were changed. The Hound and LZMA builds used locally unpacked ALSA and liblzma development files.

### Extraction comparison

Separate one-CGU optimized builds with the same paired MIR and IR for both extractors. This comparison used named debug IR, so these are diagnostic counts. The live table above is authoritative for the driver. The previous code rejected every non-scalar companion argument and dropped overloaded leaf names. Matching debug fragments directly avoided ABI offset guesses even with sret, structs, methods and generic companion arguments.

| Library | Old functions | New functions | Proved | Multi-exit | Single-exit |
| --- | --- | --- | --- | --- | --- |
| pulldown-cmark | 9 | 27 | 10 | 17 | 0 |
| http | 3 | 5 | 4 | 3 | 3 |
| semver | 0 | 14 | 4 | 5 | 0 |
| roxmltree | 1 | 9 | 1 | 1 | 0 |
| calamine | 23 | 54 | 14 | 22 | 3 |
| yazi | 2 | 10 | 2 | 2 | 0 |
| fdeflate | 8 | 18 | 10 | 31 | 3 |
| nom | 0 | 5 | 0 | 0 | 0 |
| num-bigint | 5 | 20 | 16 | 11 | 36 |
| tiny-skia | 0 | 1 | 1 | 1 | 0 |
| image-webp | 26 | 35 | 8 | 17 | 5 |
| yaml-rust2 | 4 | 7 | 1 | 1 | 0 |

## End-to-end measurements

The benchmark calls unmodified dependency APIs. All arms use one CGU, release optimization, LTO off and `-Ctarget-cpu=native -Ctarget-feature=-gfni,-avxvnni`. Valgrind 3.22 rejected a VEX vpdpwssd in simd-adler32 with AVX-VNNI enabled. The rerun disabled those features identically for timing and profiling. The five builds took 44.08 s native, 49.82 s roundtrip, 63.00 s inline 128, 77.52 s combined and 64.72 s inline 256, concurrently with separate targets. The inserted pass uses no CPU dispatch. Its default policy hints 128 for early exits and 256 for single-exit-only candidates, subject to the target. `PARE_INLINE_VEC_WIDTH=128` or `256` pins the preference. Neither hint guarantees a profitable result.

Data generation and checksums occur outside `workload`. The harness uses the project's Markdown README, a generated 128-space reference definition, metadata and lists, GFF3 fields of the indicated length, DNA suffix construction, two radix conversions, shared spreadsheet formula expansion, the attributes XML benchmark, YAML records, a lowercase header, a delimiter parser, and deterministic grayscale data for compression, WebP encoding and Base64 decoding. GFF uses one attribute to avoid randomized iteration. An exploratory 64-reference document exhibited variable map collision costs. The reported reference workload parses a single titled reference per call. The initial 64-key trial was excluded because its Ir counts did not repeat. All arms agree on the output checksums. These checks cover the measured inputs.

### Callgrind

Two matched runs per arm, collection toggled around `workload`, fixed executable path per workload. All 18 workloads reproduced exact instruction counts and checksums. Callgrind records confirm calls into each of the seven winning functions, including the reference and metadata scanners. Each delta uses both identical baseline counts. Ir counts executed instructions.

| Workload | Calls | Native = roundtrip Ir | 128 Ir (Δ) | BCE + 128 Ir (Δ) | 256 Ir (Δ) | Checksum |
| --- | --- | --- | --- | --- | --- | --- |
| markdown | 2 | 812,857 | 812,821 (-0.004%) | 812,821 (-0.004%) | 812,821 (-0.004%) | `a349e0f3321c441c` |
| references | 128 | 1,592,329 | 1,481,737 (-6.945%) | 1,481,737 (-6.945%) | 1,472,649 (-7.516%) | `82b29a8e04425b2b` |
| metadata | 4 | 2,066,969 | 2,067,169 (+0.010%) | 2,067,169 (+0.010%) | 2,067,209 (+0.012%) | `904e05fd876bdfe8` |
| gff32 | 128 | 1,946,094 | 1,872,238 (-3.795%) | 1,872,238 (-3.795%) | 1,866,734 (-4.078%) | `ff8485c829c08cbf` |
| gff4096 | 16 | 2,271,849 | 962,137 (-57.650%) | 962,137 (-57.650%) | 863,913 (-61.973%) | `b864c0f6bac6a23f` |
| suffix | 2 | 2,299,784 | 2,280,226 (-0.850%) | 2,280,226 (-0.850%) | 2,279,138 (-0.898%) | `6c0f6faf4ab697a5` |
| be32 | 512 | 445,598 | 378,014 (-15.167%) | 378,014 (-15.167%) | 374,430 (-15.971%) | `f37e297b0b410145` |
| le4096 | 16 | 639,581 | 348,941 (-45.442%) | 348,941 (-45.442%) | 330,541 (-48.319%) | `03c4df6c70431325` |
| formula | 128 | 615,974 | 615,974 (+0.000%) | 615,974 (+0.000%) | 615,974 (+0.000%) | `bd82aa519cfef0e8` |
| xml | 1 | 39,084,939 | 39,084,939 (+0.000%) | 39,057,917 (-0.069%) | 39,084,939 (+0.000%) | `2f818a473b56346d` |
| yaml | 2 | 3,665,788 | 3,665,681 (-0.003%) | 3,665,654 (-0.004%) | 3,665,701 (-0.002%) | `bef751df4bb4a88b` |
| header | 1024 | 1,445,022 | 1,445,022 (+0.000%) | 1,445,022 (+0.000%) | 1,445,022 (+0.000%) | `f615bcc5b105b871` |
| nom | 128 | 1,709,581 | 1,709,581 (+0.000%) | 1,709,581 (+0.000%) | 1,709,581 (+0.000%) | `750a98996a4b9cbc` |
| deflate | 4 | 4,358,120 | 4,358,120 (+0.000%) | 4,367,784 (+0.222%) | 4,358,120 (+0.000%) | `1e2f63e2da4cbb5b` |
| webp | 2 | 1,527,446 | 1,527,446 (+0.000%) | 1,527,446 (+0.000%) | 1,527,446 (+0.000%) | `4cf84ecc53a96704` |
| base64 | 16 | 2,743,293 | 2,743,293 (+0.000%) | 2,743,293 (+0.000%) | 2,743,293 (+0.000%) | `bb5dacde5c51ab25` |
| gff16 | 128 | 1,834,637 | 1,801,741 (-1.793%) | 1,801,741 (-1.793%) | 1,856,653 (+1.200%) | `4aac88f0ddf1bf1f` |
| gff64 | 128 | 2,084,328 | 1,928,552 (-7.474%) | 1,928,552 (-7.474%) | 1,916,904 (-8.033%) | `70d446c50b6a413f` |

### Pinned time

The harness checks `ps aux` for the other track and CPU-0 affinity commands, yielding when busy. After calibration and warmup it rotates and reverses five arms for 22 interleaved rounds on CPU 0. The table gives median nanoseconds per call. Subsequent ratios are medians of within-round baseline / candidate with inclusive quartiles. Greater than one is faster. Shared-VM scheduling and code layout can move wall time even when a specific library's bytes match.

| Workload | Calls/round | Native ns | Roundtrip ns | 128 ns | BCE + 128 ns | 256 ns |
| --- | --- | --- | --- | --- | --- | --- |
| markdown | 640 | 19,336.3 | 19,522.0 | 19,131.2 | 19,464.6 | 20,177.4 |
| references | 16384 | 602.2 | 601.2 | 561.9 | 572.6 | 574.3 |
| metadata | 256 | 21,638.7 | 22,000.9 | 21,748.9 | 21,939.0 | 22,000.1 |
| gff32 | 32768 | 352.8 | 352.5 | 324.0 | 324.9 | 314.7 |
| gff4096 | 1024 | 5,399.3 | 5,405.2 | 2,627.8 | 2,605.8 | 2,251.9 |
| suffix | 128 | 44,951.1 | 45,556.4 | 44,238.3 | 44,742.6 | 44,609.1 |
| be32 | 360448 | 34.4 | 33.7 | 29.1 | 29.0 | 28.8 |
| le4096 | 8192 | 1,470.0 | 1,473.1 | 784.7 | 808.5 | 768.2 |
| formula | 57344 | 202.4 | 204.1 | 200.5 | 199.6 | 199.3 |
| xml | 5 | 1,983,609.9 | 1,998,889.4 | 2,041,910.8 | 2,059,390.2 | 2,027,176.7 |
| yaml | 102 | 95,278.4 | 94,148.6 | 93,531.8 | 93,043.7 | 92,880.7 |
| header | 196608 | 66.1 | 66.1 | 60.8 | 61.4 | 62.8 |
| nom | 32768 | 369.5 | 372.2 | 368.4 | 365.7 | 367.4 |
| deflate | 240 | 40,674.9 | 40,683.4 | 39,794.4 | 40,395.0 | 39,948.7 |
| webp | 384 | 34,947.2 | 35,601.5 | 36,299.8 | 36,096.1 | 35,485.8 |
| base64 | 3072 | 4,739.8 | 4,788.5 | 4,806.6 | 4,743.9 | 4,795.4 |
| gff16 | 40960 | 288.0 | 288.1 | 278.6 | 282.1 | 313.7 |
| gff64 | 32768 | 396.9 | 393.3 | 338.4 | 336.6 | 329.6 |

| Workload | Arm | vs native | vs roundtrip |
| --- | --- | --- | --- |
| markdown | 128 | 1.015 [0.993, 1.034] | 1.014 [1.000, 1.029] |
| markdown | BCE + 128 | 0.998 [0.972, 1.038] | 1.003 [0.989, 1.012] |
| markdown | 256 | 0.972 [0.952, 0.983] | 0.971 [0.955, 0.992] |
| references | 128 | 1.067 [1.056, 1.085] | 1.070 [1.051, 1.086] |
| references | BCE + 128 | 1.057 [1.042, 1.072] | 1.052 [1.033, 1.066] |
| references | 256 | 1.056 [1.036, 1.078] | 1.052 [1.035, 1.070] |
| metadata | 128 | 1.009 [0.977, 1.035] | 1.014 [0.998, 1.036] |
| metadata | BCE + 128 | 0.985 [0.968, 1.011] | 1.005 [0.985, 1.024] |
| metadata | 256 | 0.982 [0.966, 0.996] | 0.986 [0.973, 1.010] |
| gff32 | 128 | 1.087 [1.080, 1.103] | 1.086 [1.062, 1.103] |
| gff32 | BCE + 128 | 1.073 [1.048, 1.100] | 1.084 [1.051, 1.093] |
| gff32 | 256 | 1.112 [1.109, 1.127] | 1.114 [1.109, 1.123] |
| gff4096 | 128 | 2.055 [2.027, 2.099] | 2.079 [2.049, 2.114] |
| gff4096 | BCE + 128 | 2.082 [2.044, 2.103] | 2.069 [2.049, 2.135] |
| gff4096 | 256 | 2.363 [2.322, 2.403] | 2.377 [2.328, 2.401] |
| suffix | 128 | 1.014 [0.999, 1.031] | 1.023 [1.003, 1.059] |
| suffix | BCE + 128 | 1.011 [0.986, 1.024] | 1.016 [1.002, 1.053] |
| suffix | 256 | 1.010 [0.984, 1.032] | 1.030 [1.012, 1.063] |
| be32 | 128 | 1.173 [1.158, 1.191] | 1.164 [1.144, 1.184] |
| be32 | BCE + 128 | 1.180 [1.166, 1.191] | 1.164 [1.151, 1.176] |
| be32 | 256 | 1.188 [1.177, 1.218] | 1.175 [1.161, 1.203] |
| le4096 | 128 | 1.879 [1.855, 1.902] | 1.876 [1.861, 1.899] |
| le4096 | BCE + 128 | 1.830 [1.806, 1.860] | 1.837 [1.804, 1.865] |
| le4096 | 256 | 1.913 [1.900, 1.957] | 1.924 [1.899, 1.954] |
| formula | 128 | 1.020 [0.991, 1.050] | 1.030 [0.981, 1.060] |
| formula | BCE + 128 | 1.007 [0.989, 1.023] | 1.022 [1.005, 1.043] |
| formula | 256 | 1.022 [1.005, 1.046] | 1.030 [1.010, 1.061] |
| xml | 128 | 0.963 [0.942, 0.997] | 0.977 [0.955, 0.999] |
| xml | BCE + 128 | 0.972 [0.949, 0.997] | 0.971 [0.954, 1.013] |
| xml | 256 | 0.976 [0.963, 1.004] | 0.978 [0.964, 1.004] |
| yaml | 128 | 1.008 [0.994, 1.042] | 1.004 [0.984, 1.012] |
| yaml | BCE + 128 | 1.026 [1.003, 1.042] | 1.024 [0.997, 1.036] |
| yaml | 256 | 1.027 [1.007, 1.059] | 1.021 [1.000, 1.038] |
| header | 128 | 1.084 [1.071, 1.116] | 1.086 [1.065, 1.105] |
| header | BCE + 128 | 1.080 [1.061, 1.100] | 1.074 [1.065, 1.089] |
| header | 256 | 1.054 [1.041, 1.068] | 1.052 [1.035, 1.069] |
| nom | 128 | 0.999 [0.988, 1.010] | 1.008 [0.996, 1.017] |
| nom | BCE + 128 | 1.009 [0.999, 1.017] | 1.015 [1.004, 1.020] |
| nom | 256 | 1.006 [1.000, 1.011] | 1.012 [0.992, 1.023] |
| deflate | 128 | 1.027 [0.983, 1.053] | 1.009 [0.987, 1.046] |
| deflate | BCE + 128 | 1.019 [0.976, 1.040] | 1.012 [0.970, 1.045] |
| deflate | 256 | 1.018 [0.955, 1.035] | 0.999 [0.943, 1.031] |
| webp | 128 | 0.970 [0.947, 0.989] | 0.981 [0.974, 0.998] |
| webp | BCE + 128 | 0.968 [0.945, 0.991] | 0.982 [0.969, 1.004] |
| webp | 256 | 0.988 [0.971, 1.008] | 1.003 [0.990, 1.010] |
| base64 | 128 | 0.995 [0.987, 1.008] | 0.996 [0.989, 1.031] |
| base64 | BCE + 128 | 1.004 [0.991, 1.025] | 1.015 [0.996, 1.028] |
| base64 | 256 | 1.000 [0.980, 1.008] | 1.003 [0.993, 1.020] |
| gff16 | 128 | 1.035 [1.014, 1.061] | 1.034 [1.017, 1.063] |
| gff16 | BCE + 128 | 1.018 [0.990, 1.029] | 1.017 [0.996, 1.027] |
| gff16 | 256 | 0.919 [0.905, 0.927] | 0.916 [0.907, 0.935] |
| gff64 | 128 | 1.168 [1.142, 1.194] | 1.158 [1.141, 1.183] |
| gff64 | BCE + 128 | 1.189 [1.166, 1.200] | 1.176 [1.150, 1.186] |
| gff64 | 256 | 1.208 [1.188, 1.229] | 1.198 [1.158, 1.216] |

## Reproduction and checks

WSL ml-workstation, Intel Core i9-14900K, x86_64-unknown-linux-gnu, nightly-2026-08-15 rustc 1.99.0-nightly d453bdd8f, LLVM 23.1.0 and matching llc, Python 3.12.16, Bitwuzla 0.11.1 and Z3 4.16.0.0. The following commands assume the pinned environment and populated Cargo cache. Fetch missing dependencies in the disposable copies and make liblzma and ALSA development files visible to pkg-config.

```sh
cargo build --release --locked
work="$PWD/target/inline-vec-run"
for step in prepare sweep libraries upstream build identity control ir wall; do
    python benchmarks/inline_vec_e2e_bench.py "$step" "$work" || exit 1
done
```

The local evidence from this run is in `target/iv13`. See `verified/libraries`, `verified/identity.json`, `verified/ir.json`, `verified/wall.json`, `verified/control.json`, `sweep`, `upstream`, `revisions.json` and `checks`. The benchmark saves raw round order, timings, repeated counts and the paths to the driver reports. These generated files are ignored by Git.

* Passed `cargo fmt --check`, `cargo clippy --locked --all-targets -- -D warnings`, `cargo test --locked` and `./target/release/pare-fast --verify-all`. The verifier checked 85 axiom-free dual-AnTT certificates.
* Passed `test_pare_inline_vec.py` (51), `test_pare_inline_vec_e2e.py` (50), `test_pare_bce.py` (173), `test_pare_driver_bce.py` (15), `test_pare_loopsynth_e2e.py` (33) and the 18 LLVM rewrite unit tests. The LLVM rewrite main program also passed using its Train-50 source constants redirected in memory to the pinned bstr and image-png checkouts. That exercised 244 and 118 upstream tests respectively.
* The default run of `test_pare_lto_roundtrip.py` passed 11 checks and skipped its opt-in performance comparison. With `PARE_TRAIN_TARGETS` set, the 144-round `href_escape_urls` native/roundtrip ratio missed the ±1.5% interval twice, at 1.0315× using the copied inputs and 0.9825× using the original paths. The corresponding 96-round fill ratios were 1.0035× and 0.9968×. All checksums agreed. The legacy test clears InlineVec. I built the same two roundtrip benchmarks with the driver from `5350e26` and the current driver. Both complete ELFs were identical across driver versions, with SHA-256 prefixes `c9efcabc526f` and `b015e1bf3631` respectively. See `checks/lto-binary-compare`.
* With `PARE_BENCH_BEFORE` set to the base-driver executables, the first URL run measured 0.9879× for the base driver and 0.9877× for this driver. Both were within tolerance. The legacy Pare build for tiny-skia then aborted with a glibc allocator assertion. I repeated the comparison with crash tracing. Graphics passed at 1.0066×. The URL check **failed** at 0.9725×, with the base binary also outside tolerance at 0.9822×. Checksums agreed. The opt-in timing suite was not consistently green. The comparison logs are `checks/lto-with-base` and `checks/lto-final`.
* One combined-mode build terminated with SIGSEGV in the Python linker process. It failed during compilation, before a test binary ran. The isolated rerun, the full 50-test rerun and two stress batches of 12 and 40 combined builds with `PYTHONFAULTHANDLER=1` all passed, including execution at all 14 lengths. I could not reproduce the crash or establish its cause. See `checks/new-inline_vec_e2e`, `checks/checked-inline_vec_e2e`, `checks/stress` and `checks/repeated`.
* Linked coverage includes both widths across 12 element types, raw pointers, reallocation, same-name methods, a conditional slice, a borrowed string, feature removal, mixed passes, LTO, and anonymous-constant object identity. Every requested length from 0 through 4,096 was exercised. Linux guard tests put the slice end against a protected page for all 4,096 start offsets plus an empty slice. The test binaries passed no-hit, first, midpoint and last-hit cases.

### Compiler crash investigation

I replayed the planner on the 16 graphics CGUs with Python’s debug allocator and four different malloc perturbation values. All four runs completed. I also ran Memcheck on the graphics planner and a separate scan fixture with the InlineVec trial. The two logs (`checks/vg-skia` and `checks/vg-probe`) recorded 23 and 162 distinct allocator mismatch contexts respectively, with no reported invalid reads or writes. Undefined-value checking was disabled. In this LLVM build, the disassembly of `LLVMDisposeBuilder` jumps to `_ZdaPv`, which jumps to `_ZdlPv` and then `free`. The allocator labels alone do not establish the cause of either crash. These diagnostics do not exclude a memory bug.

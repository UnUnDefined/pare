# Iteration 13 · LoopSynth in the Rust compilation pipeline

Measured on 2026-12-21 in WSL on an Intel Core i9-14900K. The worktree starts at Pare `6abc8adb7b74b15b45a7f1a5fc2581c33f2a029a`. Rust nightly `2026-08-15` reports `1.99.0-nightly d453bdd8f` and LLVM 23.1.0. The pass is opt-in.

## Results

- BigUint multiplication improved by 1.55× at 4,096 bits and 1.52× at 16,384 bits. At 4,096 bits the measured instruction count fell 17.47%. Recursive `mac3` took 90.20% of native instructions there. The ADX MAC leaf took 66.41% of the rewritten run.
- Raising a 1,024-bit integer to the fifth power gave 1.56× and 19.80% fewer instructions. Operand width is the input width.
- The 16,384-bit addition ran 1.45× faster while executing 12.21% more instructions. The 1,024-bit addition regressed by about 3%. Tiny operands can still pay dispatch and code-layout costs.
- HTTP header parsing improved by 3.38× for 96 bytes and 8.62× for 1,024 bytes. The short and 256-byte controls stayed near parity. Callgrind recorded the AVX2 leaf only for 96 and 1,024 bytes. The fast path depends on the input address as well as its length.
- Neither XML workload reached the AVX2 leaf in Callgrind. The timing changes are small and cannot be attributed to SIMD execution. The disassembly detector's earlier 78 candidates and the IR results below have different inclusion rules.

## Experiment

The harness builds a standalone Cargo consumer of the untouched Train path dependencies `num-bigint`, `http` and `roxmltree`. Release builds use one CGU and `-Ctarget-cpu=native`. The arms are ordinary rustc, Pare IR roundtrip and Pare IR LoopSynth. SIMD, BCE and x86opt are off for this comparison. All arms run the same API calls with outputs passed through `black_box`. No benchmark calls an assembly symbol.

The BigUint operands have deterministic full-width data. The HTTP cases parse custom lowercase names through `HeaderName::from_lowercase`, including allocation and validation. The larger names are stress cases. XML uses the upstream `attributes.xml` and `huge.xml` with `Document::parse_with_options` and DTD support enabled. Timed XML work includes counting descendants. Output checksums cover result limbs, parsed names or the XML traversal including text and attributes.

Wallclock is nanoseconds per operation. Each case uses a fixed repetition count calibrated for about 15 ms per sample, two unreported warmup rounds, and 22 CPU-0 rounds alternating ABC and CBA. The process check found no competing CPU-0 benchmark at launch. Each cell gives the median with the inclusive first and third quartiles. Ratios are the median of paired baseline time divided by LoopSynth time. A value above one favors LoopSynth.

| Workload | Reps | Native ns | Roundtrip ns | LoopSynth ns | vs native | vs roundtrip |
|---|---:|---:|---:|---:|---:|---:|
| mul256 | 540160 | 29.0 [28.6, 29.3] | 28.8 [28.7, 29.2] | 28.9 [28.7, 29.6] | 0.995 [0.985, 1.014] | 0.998 [0.986, 1.007] |
| mul1024 | 99012 | 151.1 [149.7, 154.0] | 150.6 [149.7, 152.1] | 115.5 [114.3, 116.9] | 1.318 [1.285, 1.335] | 1.308 [1.285, 1.327] |
| mul4096 | 8090 | 1,895 [1,883, 1,933] | 1,896 [1,885, 1,915] | 1,225 [1,211, 1,244] | 1.548 [1.523, 1.589] | 1.552 [1.534, 1.574] |
| mul16384 | 713 | 18,582 [18,517, 18,947] | 18,619 [18,367, 18,900] | 12,178 [12,073, 12,474] | 1.524 [1.498, 1.561] | 1.525 [1.492, 1.556] |
| add256 | 545430 | 28.1 [27.9, 28.4] | 28.0 [27.8, 28.3] | 28.3 [27.8, 28.5] | 1.000 [0.982, 1.016] | 0.994 [0.979, 1.014] |
| add1024 | 463842 | 33.5 [32.9, 33.8] | 33.2 [33.0, 33.7] | 34.2 [33.9, 34.6] | 0.973 [0.963, 0.995] | 0.973 [0.954, 0.985] |
| add4096 | 315103 | 49.4 [49.0, 50.4] | 49.6 [49.1, 50.4] | 40.3 [39.9, 41.0] | 1.231 [1.215, 1.252] | 1.240 [1.211, 1.262] |
| add16384 | 61267 | 160.2 [158.6, 161.9] | 160.4 [159.4, 162.5] | 110.8 [109.5, 112.6] | 1.446 [1.418, 1.465] | 1.457 [1.430, 1.471] |
| pow256 | 78889 | 194.0 [190.4, 196.2] | 192.2 [190.3, 196.0] | 177.8 [176.4, 181.3] | 1.083 [1.068, 1.096] | 1.073 [1.066, 1.094] |
| pow1024 | 10437 | 1,384 [1,373, 1,399] | 1,387 [1,376, 1,398] | 889.9 [877.3, 895.5] | 1.562 [1.544, 1.574] | 1.567 [1.545, 1.584] |
| pow4096 | 972 | 15,822 [15,627, 16,036] | 15,771 [15,652, 15,870] | 10,389 [10,301, 10,454] | 1.524 [1.495, 1.546] | 1.518 [1.505, 1.527] |
| pow16384 | 100 | 151,033 [148,774, 152,243] | 150,161 [148,037, 151,788] | 108,507 [107,574, 110,180] | 1.379 [1.350, 1.416] | 1.378 [1.373, 1.395] |
| attributes | 6 | 2,165,849 [2,138,804, 2,221,703] | 2,147,062 [2,102,815, 2,254,417] | 2,171,239 [2,132,295, 2,235,750] | 0.993 [0.982, 1.022] | 0.994 [0.972, 1.030] |
| huge | 5 | 2,530,930 [2,476,894, 2,590,373] | 2,509,537 [2,477,085, 2,630,426] | 2,463,147 [2,402,131, 2,609,739] | 1.023 [0.997, 1.053] | 1.030 [1.009, 1.047] |
| hdr16 | 778934 | 19.1 [18.8, 19.3] | 19.0 [18.8, 19.4] | 19.3 [18.8, 19.8] | 0.997 [0.968, 1.017] | 0.983 [0.969, 1.013] |
| hdr64 | 536763 | 29.1 [28.7, 29.5] | 29.0 [28.6, 29.2] | 29.4 [28.9, 29.9] | 0.998 [0.983, 1.004] | 0.984 [0.975, 1.001] |
| hdr96 | 197021 | 68.5 [67.5, 69.7] | 67.6 [66.6, 69.0] | 20.4 [20.2, 20.7] | 3.375 [3.279, 3.432] | 3.301 [3.276, 3.350] |
| hdr256 | 112080 | 148.6 [144.3, 151.0] | 150.0 [147.2, 151.9] | 142.6 [141.0, 148.7] | 1.028 [0.991, 1.062] | 1.051 [1.015, 1.066] |
| hdr1024 | 32440 | 472.3 [463.3, 482.8] | 478.6 [463.0, 492.2] | 54.2 [52.9, 57.0] | 8.618 [8.281, 8.909] | 8.618 [8.365, 9.095] |

## Dynamic instructions

Callgrind 3.22.0 collected `Ir` inside the harness's `workload` function. This includes input preparation and the checksum run while excluding result formatting. Every entry was repeated twice with identical counts and matching checksums across all arms, including the wallclock executions. XML required a separate build of all three arms with `-Ctarget-feature=-gfni` because Valgrind stopped on a GFNI instruction. All other counts and every wallclock measurement use full native features. The two controls have identical counts, so one delta column covers both.

| Workload | Reps | Native Ir | Roundtrip Ir | LoopSynth Ir | Δ vs both | Checksum |
|---|---:|---:|---:|---:|---:|---|
| mul256 | 2048 | 1,586,950 | 1,586,950 | 1,681,204 | +5.939% | `4fdac8dad82576e8` |
| mul1024 | 512 | 1,702,485 | 1,702,485 | 1,619,379 | -4.881% | `79d925c11b2607de` |
| mul4096 | 128 | 4,067,320 | 4,067,320 | 3,356,659 | -17.472% | `d01cb1f385ba3fa8` |
| mul16384 | 32 | 10,032,277 | 10,032,277 | 8,463,292 | -15.639% | `1532bc6092e4b361` |
| add256 | 4096 | 3,112,461 | 3,112,461 | 3,157,528 | +1.448% | `aae3dbce69e20a65` |
| add1024 | 4096 | 3,446,755 | 3,446,755 | 3,508,210 | +1.783% | `7db51a8ced713c30` |
| add4096 | 4096 | 4,176,574 | 4,176,574 | 4,557,595 | +9.123% | `042cb5f6e78bd24d` |
| add16384 | 4096 | 8,755,739 | 8,755,739 | 9,825,056 | +12.213% | `1deb080b10f36486` |
| pow256 | 2048 | 8,653,215 | 8,653,215 | 8,903,193 | +2.889% | `e1b38776c0f20442` |
| pow1024 | 512 | 12,038,181 | 12,038,181 | 9,654,783 | -19.799% | `cb8fdcd5a4a67839` |
| pow4096 | 128 | 33,623,665 | 33,623,665 | 27,993,202 | -16.746% | `9f93686034243d7d` |
| pow16384 | 32 | 80,293,806 | 80,293,806 | 73,360,671 | -8.635% | `a5ef8b85b9c9c750` |
| attributes | 1 | 89,680,569 | 89,680,569 | 89,684,573 | +0.004% | `50a94111e2de554a` |
| huge | 1 | 86,403,187 | 86,403,187 | 86,479,217 | +0.088% | `f9456f163d11c353` |
| hdr16 | 4096 | 1,758,647 | 1,758,647 | 1,762,744 | +0.233% | `0f9caa1ea30473b7` |
| hdr64 | 4096 | 2,353,546 | 2,353,546 | 2,353,546 | +0.000% | `1d5039e125e0a33e` |
| hdr96 | 4096 | 5,955,220 | 5,955,220 | 1,899,190 | -68.109% | `fb56291da3843ce7` |
| hdr256 | 4096 | 13,857,165 | 13,857,165 | 13,935,008 | +0.562% | `e986fc679db737a3` |
| hdr1024 | 4096 | 52,017,534 | 52,017,534 | 5,664,076 | -89.111% | `9eceff396c91e2b4` |

## Build cost and artifact identity

Each build started from a fresh Cargo target directory. The second LoopSynth build reused the proof and AnTT caches. These are single observations and include dependency compilation. Other jobs were active on the workstation during parts of compilation.

| Arm | Seconds | Executable SHA-256 |
|---|---:|---|
| native | 4.347 | `14c9a7f3cacc694fddb6fc78249d2ef287643c535cfd3a252cb293abae7f1266` |
| roundtrip | 6.019 | `14c9a7f3cacc694fddb6fc78249d2ef287643c535cfd3a252cb293abae7f1266` |
| cold LoopSynth | 77.251 | `19888d985255cfa9969aff1712087e67902dbba1dc1bea8539591939fb2821a9` |
| warm LoopSynth | 8.942 | `19888d985255cfa9969aff1712087e67902dbba1dc1bea8539591939fb2821a9` |

The warm build's per-module certificate stages took 84.6 ms for num-bigint, 42.6 ms for http and 33.5 ms for roxmltree. IR discovery and IR proofs still run on warm builds. The integration recorded 17 sites in these three dependency modules and five distinct leaves survived linking. Dead-code removal and identical-predicate sharing both affect the final count.

| Linked leaf or AVX2 key prefix | Bytes | Machine SHA-256 |
|---|---:|---|
| `__pare_ls_adx_add_carry` | 250 | `52b3cab28eb67754265630401589fdbd0ab61c3df25442e65a00b5c3faee807a` |
| `__pare_ls_adx_mul_acc` | 327 | `f18d4c5a77b722cdd6b34c05109b2552755d62ed3da625741b2c52b086c2c3bb` |
| `__pare_ls_avx2_9df006a9dc9563dc9` | 224 | `9ff53bc4d6bf23d0d933c4d11cfba301bdd77a65b812ac02770404c2fb49fc7d` |
| `__pare_ls_avx2_ac13711fe57621cbb` | 224 | `f6b1d4cbe34f7f4f291ebe4e5f172bd6b10a5fea55691209c12c1b2a34bb0a08` |
| `__pare_ls_avx2_d652eaca564e3f0f1` | 224 | `2b87f250d0721e7e55334398e503325562acfc178decd01b1be06afbc5cb7fd4` |

## What the compiler accepts

The driver runs the IR pass on the CFG left by SIMD and BCE, before native codegen and the optional machine optimizer. Explicit plans and roundtrip builds retain their existing behavior. CGUs without changes keep rustc's original object. The native helper verifies the translated buffer SHA-256, LLVM module and each caller's target features. LLVM spells BMI1 `bmi`. ADX requires both ADX and BMI2, and AVX2 requires both AVX2 and BMI1. Mixed ThinLTO and FatLTO modules use the same checks on final definitions. LLVM 23 prints invalid use-order directives for opaque inline asm pointers in some modules. The compile path discards just those module directives and preserves the inline asm itself.

- The limb recognizer requires a closed, single-block loop with zero-based counters, consecutive 64-bit loads, one exact store per lane and a unique carry cut. It handles explicit overflow comparisons, widening arithmetic, x86 addcarry and supported LLVM overflow intrinsics. An overflow bit alone cannot supply a full product high word. The pinned BigUint version chooses 64-bit digits by pointer width. There is no `u64_digits` feature in this revision. The 32-bit limb case is unsupported and remains scalar.
- The real MAC is four-way unrolled, with an i128 carry PHI, widened product, additions, truncation and logical shift by 64. The eight-way add loop uses `llvm.x86.addcarry.64`. The preheader guards the main counted portion. LLVM's scalar remainder and any outer slice checks stay in place. The entry minimum is eight limbs, raised to 32 for already eight-way unrolled x86 addcarry. Matching nonempty alias-scope lists must cover every source load and destination store. Otherwise the guard permits identical bases or disjoint byte intervals using both unsigned pointer differences. Shifted overlaps stay scalar.
- The scan recognizer accepts pure single-block boolean tests and two-block early exits with unit-stride index or pointer PHIs. It lifts integer comparisons, arithmetic, logic, shifts, casts, selects and supported constant 128/256-entry tables. It rejects nonuniform high-byte classes. For index and pointer scans the fast path resumes on the stopping byte or last matching byte so LLVM's original scalar exit produces every live-out. Short inputs below 32 and any span crossing a 4 KiB boundary stay scalar. This conservative rule limits long scans even on valid multi-page slices.
- In the XML profile the two normalization frames account for 44.12% and 12.82% of attributes instructions. They update output buffers. For huge XML, `consume_qname` accounts for 24.42% and `parse_start_tag` for 5.29%. These paths include Unicode handling, splitter state, bounds checks or writes. A pure delimiter loop in the same module qualifies structurally but is on a short-input path. The 256-byte HTTP run also stayed scalar under Callgrind. A linked symbol alone does not establish a runtime gain.

## Proof boundary

The IR lift sends the same negated QF_BV query to Bitwuzla and Z3. Acceptance requires UNSAT from both. The byte proof ranges over all 256 values. Limb queries compare each stored word and outgoing carry, abstracting only identical full products. Structural checks account for all instructions, memory addresses, exit edges and live-outs. Separate induction queries cover group increments, bounds, resume positions and alias distances. LLVM verifies SSA and types after rewriting. The parser, CFG edits and structural checks are trusted code.

The assembler digest, decoded encodings and embedded tables are checked against pinned templates and instruction certificates. Cold builds run both AnTT tools against the x86 model, compare statement hashes and require `axioms: none`. The checked-in ADX and AVX2 certificate file SHA-256 values are recorded in each module report. The cache assumes a trusted local user. It detects changed contents but does not authenticate who created an otherwise matching receipt. AnTT covers selected encodings and ISA lemmas. Dual-solver symbolic execution checks decoded limb lengths 0, 1, 7, 8, 9 and 16 with identical and disjoint bases, and scan lengths 0, 1, 31, 32, 33, 64 and 65. Universal carry, predicate and group-counter obligations supplement these finite checks. There is no single mechanized whole-program or arbitrary-length decoded-ELF theorem.

The proof cache is local, locked and keyed by kernel and verifier digests. Warm builds recheck the template, table and pinned certificate identity against the expected receipt. Machine code is embedded in hidden, aligned weak COMDAT sections. The driver checks section bytes, archive membership and linked ELF code. The final audit reconstructs the AVX2 predicate from linked bytes, including rlib dependencies. The `.pare-ir.json` records source and translated hashes, per-site obligations, feature requirements and kernel evidence. The `.pare-lock.json` binds the binary digest and live leaf hashes.

## Train-only audit

The library census scanned 56 harvested modules across all 50 projects. It includes the available monomorphized modules for projects lacking a library-only harvest. The pass found 103 sites across 15 projects. All 15 and two additional detector leads were tested with `cargo test --release`, strict LoopSynth and separate Cargo targets. Counts below aggregate successful suite runs. The live column counts plans across library and test builds, including post-LTO imports. The ELF column counts distinct linked leaf names across the test binaries of each project. The distinction explains why nom has live sites despite no accepted site in its standalone library harvest.

| Train project | Revision | Harvest | Live | ELF | Passed | Ignored |
|---|---|---:|---:|---:|---:|---:|
| calamine | 89850f232f | 7 | 66 | 8 | 466 | 1 |
| candle | e3e84bdddd | 6 | 8 | 3 | 252 | 2 |
| exrs | 9a7e27a88f | 1 | 2 | 2 | 126 | 5 |
| fdeflate | a13ea98691 | 1 | 2 | 1 | 18 | 0 |
| fxread | ab8ca904f2 | 0 | 0 | 0 | 83 | 0 |
| http | fcb93d90bb | 8 | 16 | 5 | 437 | 0 |
| image-png | 6f79aaacd1 | 5 | 15 | 3 | 118 | 1 |
| needletail | e91d6f1849 | 10 | 34 | 2 | 61 | 0 |
| nom | 51c3c4e44f | 0 | 40 | 4 | 594 | 0 |
| num-bigint | 41f0b035d1 | 8 | 23 | 2 | 204 | 1 |
| pulldown-cmark | a9dc6d9364 | 32 | 52 | 7 | 1458 | 0 |
| roaring-rs | 59b856672f | 1 | 1 | 1 | 716 | 3 |
| roxmltree | 0aa28fcc12 | 1 | 2 | 1 | 347 | 0 |
| rust-bio | 1493d647a9 | 11 | 48 | 7 | 691 | 3 |
| semver | 9e60e4c214 | 8 | 8 | 1 | 38 | 0 |
| tiny-skia | 3f723f61b2 | 1 | 1 | 1 | 219 | 1 |
| yaml-rust2 | 7085bdd1b2 | 3 | 6 | 2 | 577 | 0 |

The successful runs total 6,405 passed and 17 ignored. All 50 Train source checkouts had empty `git status --short`. The two local source directories held 41 of them. The other nine were checked out under the ignored build area at the exact revisions recorded in the Train-25 harvest.

Environment adjustments and initial failures are relevant to reproduction.

- The YAML test submodule was empty in the supplied checkout. An isolated clone used the pinned fixture commit `45db50aecf9b1520f8258938c88f396e96f30831`.
- EXR's damaged-file test hit Linux EINVAL on the default filesystem with both native and wrapped builds. The same native test and full wrapped suite passed from an unchanged tmpfs copy. Build output stayed outside that copy.
- The default needletail release profile triggered a rustc LLVM instruction-selection error in a compression dependency before the driver could rewrite it. The successful run used `CARGO_PROFILE_RELEASE_LTO=off`. Separate ThinLTO and FatLTO tests passed. Candle was tested as the harvested `candle-core` package. PNG tests used an isolated fixture directory.
- Pare's format, locked Clippy with warnings denied and locked Cargo tests passed. `pare-fast --verify-all` verified 85 existing certificates. Python results were 40 synthesizer tests, 33 LoopSynth E2E tests, 18 LLVM rewrite unit tests, 12 LTO tests including the two Train timing controls, and 15 BCE driver tests. The standalone LLVM rewrite integration run also passed with its two source paths redirected to the pinned Train copies of bstr and PNG. The Rust-to-ELF suite includes every requested length, same-base and shifted pointers, high-byte rejection, signed comparisons, feature exclusions, corrupt cache, certificate and assembly, composition, no-hit object identity, and all 4,096 offsets plus the empty slice against PROT_NONE.

## Reproduction

Use the pinned nightly and the solver-enabled Python environment. The cold AnTT path needs the local x86 model and binaries configured in `antt_cert.py`. The benchmark requires the three Train dependencies under the sibling `train50_extra` directory. Keep CPU 0 free and use an empty output directory.

```sh
cargo build --release --locked
python tools/test_pare_x86_loopsynth.py
python tools/test_pare_loopsynth_e2e.py
python benchmarks/loopsynth_e2e_bench.py --work "$PWD/target/ls-results" --rounds 22
```

For an individual Cargo build, set `RUSTC_WRAPPER` to the absolute release `pare-rustc` path, `PARE_PYTHON` to the solver-enabled interpreter, `PARE_ENABLE=1 PARE_MODE=ir PARE_STRICT=1 PARE_LOOPSYNTH=1` and an external `CARGO_TARGET_DIR`. Set `PARE_SIMD=0 PARE_BCE=0 PARE_X86OPT=0` for isolation. Use separate target directories across arms so Cargo cannot reuse a previous wrapper's output.

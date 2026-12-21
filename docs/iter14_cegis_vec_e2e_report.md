# Iter 14 Wave 2 Track A | CEGIS vectorization in the Rust wrapper

Implementation `ac73c15` and solver lifetime changes `e1ed794` on `feat/iter14-astra-cegis-live`, based on `cc54463`. Measured on 2026-12-21 in WSL `ml-workstation` with rustc 1.99.0-nightly `d453bdd8f`, LLVM 23.1, Python 3.12.16, Bitwuzla 0.11.1, Z3 4.16.0 and Valgrind 3.22.0.

**Outcome.** The live pass rewrote 247 sites in 17 Train packages in each mode. The 6,095 tests in these packages passed in each mode. The biggest paired median gains in the 11-workload comparison were 2.566× on GFF serialization and 1.975× on HTTP header parsing. Some workloads slowed down. Short inputs avoid the new call, but the guard and layout can still affect speed. I could not reproduce the original native crash or establish its cause.

## Running the pass

The owned launcher supplies the missing environment defaults before entering the existing compiled wrapper. Put it first on PATH. `src/bin/pare-rustc.rs` was outside this track's ownership list. Calling `target/release/pare-rustc` directly still requires `PARE_ENABLE=1 PARE_MODE=ir`. The normal target remains the caller's choice. A portable build without the required features can legitimately have zero sites.

```sh
export RUSTUP_TOOLCHAIN=nightly-2026-08-15
cargo build --release --locked --bins
export PATH="$PWD/tools/pare_x86_cegis_vec/bin:$PATH"
RUSTC_WRAPPER=pare-rustc PARE_AUTO=1 cargo build --release
```

Use `PARE_CEGIS_VEC=1` for the vector pass and `PARE_SIMD=0` to isolate it from the older SIMD planner. Auto enables LoopSynth and CEGIS by default, preserves explicit overrides and leaves BCE, InlineVec and X86Opt opt-in. Use a fresh Cargo target directory for each configuration because Cargo can reuse an existing artifact when only wrapper environment variables change. Tests enabling CPU-specific code used `-Ctarget-cpu=native` unless specified below.

## What a successful site means

* The broad census lifter supplies discovery statistics. The live validator in `ir_rewrite.py` independently consumes a single-entry forward unit-stride loop, every instruction on its continuation path and every branch or switch. It models the source byte, immutable 256-entry tables, byte parameters, pointer or integer IVs, the bound, the count recurrence and the order of a possible store. Unrecognized effects, volatile and atomic operations, conditional or extra loads, pre-exit writes, ambiguous bounds, state and unsupported live-outs fail closed. Arbitrary IR, unrolled recurrences and general CFGs remain outside the supported subset.
* The validator derives the truth table from the expression and asks both solvers for a counterexample to the complete table, including all high bytes. Parameterized comparisons remain symbolic. The query set also covers the final comparison, address progression, group and tail bounds, replay and both modular distances for writes. Every accepted query requires two UNSAT results. SSA shape checks, the lifter, the IR emitter and the instruction semantics are trusted components. This is translation validation of a restricted IR model.
* Every call has a **constant length of 32**. The enclosing IR iterates over complete groups. This avoids extrapolating the standalone machine verifier's bounded tests to arbitrary machine trip counts. The x86 verifier decodes the actual leaf with iced-x86 and executes that complete group on symbolic bytes in both solvers. It checks allowed memory accesses, writes and ABI preservation at concrete disjoint bases and, for stores, identical bases. The address and alias proof is separate. The AnTT checker runs against `x86-model/x86/antt` and requires the exact requested statement names, zero holes and `axioms: none`. Those statements cover supported instruction encodings, decodes and feature checks, plus the model's GFNI example when applicable. They do not constitute an AnTT proof of the entire linked program.
* Scans also implement boolean all-match by resuming the original loop at the first failure or the last byte. That iteration computes the original branch, stopping byte, index, pointer and exit PHIs. Copy reserves a scalar byte to avoid replaying a store. Map and count use the scalar remainder or a checked final merge. Success requires at least 32 bytes for scans and counts or 64 for copies and maps. Shifted overlap uses the original loop. Equal pointers and disjoint ranges are allowed. The ordinary-memory Linux scan guard keeps each speculative group within one 4 KiB page. A group straddling a page returns to scalar processing. Page safety alone does not establish allocation provenance or safety for volatile or device memory.
* The order is SIMD, BCE, InlineVec, CEGIS, LoopSynth and then optional machine optimization. Vector loop metadata and nearby vectorized predecessors exclude scalar cleanups. The third header input excludes the same loop from LoopSynth's two-input matcher. Rust checks the exact compile buffer, direct calls, constant group size and caller attributes for each feature in the leaf mask. No-hit units retain rustc's object. Rewritten units omit stale use-order permutations that can become invalid when new uses are added.
* The local trusted proof store uses `fcntl` locks, atomic publication, solver and verifier fingerprints, exact formula hashes, complete descriptions and byte hashes. Corrupt entries fail closed. Its hashes detect corruption and are not signatures against a malicious writer with control of the cache. Hidden weak COMDAT objects are byte-checked before insertion. `.pare-ir.json` records sites, solver evidence, certificates, the embedded object and CGU SHA-256s. The final audit re-synthesizes the description and checks actual aligned ELF bytes, including transitive archive leaves, before writing `.pare-lock.json`.
* The standalone XOR reduction proof originally stalled on Bitwuzla's 32-byte parity query. Proving regrouping and zero-extension first made the exact decoded check tractable. Live lane reduction remains disabled.

## Native solver investigation

The installed Python binding retained both the terminator and term manager in direct reference-count checks. The unmodified solver completed 20 direct analyses, 20 independent release library builds of roxmltree, four GDB workers with 40 BCE analyses each under aggressive GC, and three GDB workers with 2,000 short-budget disjunctions each. No native crash occurred. Neither suggested lifetime bug was confirmed.

The backend now roots the monotonic callback, destroys each native solver in a `finally` block before releasing its DAG and manager, and serializes solver calls sharing the default Z3 context. BCE analysis runs in a child. On SIGSEGV the driver discards all worker output and re-proves the entire module in a fresh child once. A second failure follows the existing strict failure path. This contains a worker crash and adds process-start cost to BCE. The native root cause remains open.

There were zero crashes in 20 fresh post-lifetime-change roxmltree builds and zero crashes or retry records in 20 further builds with worker isolation. Each build applied six BCE sites. The solver suite includes 500 uncached calls with timeouts, SAT models, forced collection and BCE-style checks, plus injected worker statuses to test partial-output rejection and double failure.

## Train-only coverage

The audit examined 1,353 LLVM files from the two Train harvests. The census returned 2,925 candidates. The independent validator produced 1,824 sites in 192 modules across 31 of 50 harvest directories, including 1,795 scans and 29 copies. All 192 translated modules compiled with LLVM verification. These counts include dependency modules, test harnesses and repeated monomorphizations. Discovery and live counts are independent and cannot be subtracted to give a matched rejection count. The optimized harvest yielded no accepted count or map. The positive E2E controls keep their unit recurrences available by disabling vectorization and runtime unrolling. Already-vectorized controls use normal optimization.

| Harvest directory | Census | Live validator |
|---|---:|---:|
| calamine | 1358 | 1148 |
| pulldown-cmark | 173 | 39 |
| nom | 135 | 89 |
| yaml-rust2 | 106 | 73 |
| http | 87 | 52 |
| roxmltree | 29 | 3 |
| exrs | 85 | 9 |
| needletail | 76 | 74 |
| rust-bio | 43 | 26 |
| bstr | 49 | 0 |
| rust-base64 | 33 | 6 |
| httparse | 18 | 0 |
| image-png | 23 | 13 |
| num-bigint | 28 | 0 |
| semver | 80 | 41 |

### Release tests

Both modes used strict compilation, offline release tests, fresh external target directories and scratch source copies. The first set selected the package crate name, including its unit-test harness. Claxon, GIF and CSV also selected integration and example crate names. The isolated arm disabled the SIMD planner. Both arms kept BCE off. The final validator reproduced the function, header and symbol of every site across the 34 hit builds. Linked counts sum occurrences in audit locks across test and example binaries, so one site can contribute to several links.

| Train package | Tests per mode | CEGIS sites per mode | Linked CEGIS leaves per mode | Additional LoopSynth sites in auto |
|---|---:|---:|---:|---:|
| bitpacking | 29 | 1 | 1 | 0 |
| calamine | 466 | 70 | 62 | 3 |
| claxon | 70 | 32 | 18 | 0 |
| fdeflate | 18 | 2 | 1 | 0 |
| fxread | 83 | 4 | 1 | 0 |
| http | 437 | 24 | 13 | 0 |
| image-gif | 46 | 1 | 1 | 0 |
| image-png | 118 | 8 | 8 | 7 |
| lz4_flex | 78 | 1 | 1 | 0 |
| nom | 594 | 15 | 7 | 0 |
| pulldown-cmark | 1458 | 45 | 17 | 17 |
| roaring-rs | 716 | 1 | 1 | 0 |
| roxmltree | 347 | 2 | 7 | 0 |
| rust-base64 | 329 | 6 | 1 | 0 |
| rust-bio | 691 | 21 | 7 | 28 |
| semver | 38 | 8 | 2 | 0 |
| yaml-rust2 | 577 | 6 | 14 | 0 |
| **Total** | **6,095** | **247** | **162** | **55** |

Eleven additional packages passed both modes without a CEGIS hit in the successful configurations. These were bstr, fastq-rs, highway-rs, httparse, image-webp, needletail, num-bigint, rmp, rust-csv, rust-lapper and uuid. Across all 28 successful packages there were 7,798 passing tests per mode. The counts exclude ignored tests.

The extra exrs run failed `damaged` with Linux EINVAL in both arms and the native control on the same malformed fixture. Needletail's native-CPU test compilation hit LLVM instruction selection errors. Both arms passed with `-Ctarget-cpu=x86-64-v3`. Its successful fallback builds had no CEGIS sites. Initial fixture problems were resolved in scratch with the pinned YAML test submodule, the FLAC reference tools and samples, a local output directory for PNG and GIF doctests, and an examples path compatible with CSV's hardcoded debug-directory lookup. Nom's initial use-order parse error was fixed in the rewriter and both strict reruns passed.

All 41 original checkouts and nine independent scratch Git checkouts pinned by `train25_harvest/*/monomorph/inputs.json` had zero dirty paths. The original 41 revisions matched their initial states. No build used a held-out split.

## Three-arm API benchmark

The harness uses the Train fixtures from `inline_vec_e2e_bench.py`. It targets 11 dependencies and the consumer, with `-Ctarget-cpu=native -Ctarget-feature=-gfni,-avxvnni -Ccodegen-units=1` in all arms for Callgrind compatibility. Each workload's output checksum matched in every arm. Callgrind collected only `workload` and repeated the exact count twice per arm. Native and roundtrip produced identical ELFs and Ir. The gains below describe the whole auto stack. A linked leaf alone does not show that it executed in a particular workload.

| Workload | Iterations | Native Ir | Roundtrip Ir | Auto Ir | Δ vs native | Δ vs roundtrip | Checksum |
|---|---:|---:|---:|---:|---:|---:|---|
| Markdown references | 128 | 1,592,329 | 1,592,329 | 1,488,009 | -6.551% | -6.551% | `82b29a8e04425b2b` |
| XML attributes | 1 | 39,085,067 | 39,085,067 | 39,094,083 | +0.023% | +0.023% | `2f818a473b56346d` |
| YAML documents | 2 | 3,665,631 | 3,665,631 | 3,680,487 | +0.405% | +0.405% | `bef751df4bb4a88b` |
| HTTP header | 1024 | 1,445,022 | 1,445,022 | 878,750 | -39.188% | -39.188% | `f615bcc5b105b871` |
| nom take-till | 128 | 1,709,581 | 1,709,581 | 1,709,581 | +0.000% | +0.000% | `750a98996a4b9cbc` |
| Spreadsheet formula | 128 | 615,974 | 615,974 | 626,342 | +1.683% | +1.683% | `bd82aa519cfef0e8` |
| BigUint radix | 512 | 445,598 | 445,598 | 445,598 | +0.000% | +0.000% | `f37e297b0b410145` |
| Base64 decode | 16 | 2,743,293 | 2,743,293 | 2,743,293 | +0.000% | +0.000% | `bb5dacde5c51ab25` |
| DEFLATE | 4 | 4,357,900 | 4,357,900 | 4,357,900 | +0.000% | +0.000% | `1e2f63e2da4cbb5b` |
| WebP encode | 2 | 1,527,446 | 1,527,446 | 1,527,446 | +0.000% | +0.000% | `4cf84ecc53a96704` |
| GFF 4096 | 16 | 2,271,849 | 2,271,849 | 827,625 | -63.570% | -63.570% | `b864c0f6bac6a23f` |

### CPU 0 paired wall time

Two warm-ups precede 22 interleaved rounds, reversing arm order each round. Times are ns per operation. Each cell shows the median and [Q1, Q3]. Speed is the median of within-round baseline / auto ratios, with its own quartiles. A value above one favors auto. The IQR is descriptive and does not supply a confidence interval.

| Workload | Native → Auto | Paired vs native | Roundtrip → Auto | Paired vs roundtrip |
|---|---|---|---|---|
| Markdown references | 626.73 [619.66, 639.62] → 581.16 [575.88, 589.60] | 1.081× [1.053, 1.102] | 628.70 [616.33, 639.41] → 581.16 [575.88, 589.60] | 1.075× [1.061, 1.092] |
| XML attributes | 1,950,458.22 [1,913,517.19, 1,974,229.89] → 1,944,502.06 [1,919,852.56, 1,983,760.03] | 1.005× [0.983, 1.018] | 1,936,936.72 [1,916,564.67, 1,975,609.56] → 1,944,502.06 [1,919,852.56, 1,983,760.03] | 1.000× [0.987, 1.015] |
| YAML documents | 91,495.45 [90,090.41, 93,343.55] → 93,036.32 [91,854.87, 94,079.49] | 0.984× [0.973, 1.001] | 91,819.05 [90,560.54, 93,561.63] → 93,036.32 [91,854.87, 94,079.49] | 0.992× [0.975, 1.001] |
| HTTP header | 60.90 [60.20, 62.14] → 30.65 [30.39, 31.59] | 1.975× [1.911, 2.046] | 60.70 [60.18, 61.78] → 30.65 [30.39, 31.59] | 1.977× [1.934, 2.022] |
| nom take-till | 396.42 [388.31, 403.88] → 391.20 [385.47, 401.75] | 1.004× [0.992, 1.025] | 392.75 [387.00, 397.94] → 391.20 [385.47, 401.75] | 1.003× [0.979, 1.017] |
| Spreadsheet formula | 210.93 [208.44, 215.10] → 205.04 [200.02, 211.23] | 1.020× [0.986, 1.052] | 210.60 [208.10, 214.73] → 205.04 [200.02, 211.23] | 1.019× [0.995, 1.061] |
| BigUint radix | 34.10 [33.53, 34.64] → 34.48 [33.63, 35.22] | 0.985× [0.964, 1.012] | 34.12 [33.77, 34.66] → 34.48 [33.63, 35.22] | 0.992× [0.978, 1.007] |
| Base64 decode | 4,879.17 [4,800.60, 4,979.27] → 4,808.91 [4,754.44, 4,878.99] | 1.007× [0.989, 1.032] | 4,829.05 [4,744.08, 4,889.66] → 4,808.91 [4,754.44, 4,878.99] | 1.005× [0.980, 1.016] |
| DEFLATE | 42,655.52 [41,691.14, 47,842.39] → 45,255.67 [41,227.20, 48,163.03] | 0.999× [0.935, 1.032] | 45,045.81 [41,481.64, 47,962.99] → 45,255.67 [41,227.20, 48,163.03] | 0.987× [0.948, 1.013] |
| WebP encode | 35,675.24 [35,452.90, 36,372.10] → 35,937.30 [35,547.74, 36,408.72] | 0.996× [0.976, 1.015] | 35,916.70 [35,745.46, 36,341.24] → 35,937.30 [35,547.74, 36,408.72] | 0.999× [0.986, 1.017] |
| GFF 4096 | 5,492.57 [5,406.44, 5,521.81] → 2,129.48 [2,101.59, 2,165.34] | 2.566× [2.544, 2.626] | 5,464.66 [5,395.17, 5,526.79] → 2,129.48 [2,101.59, 2,165.34] | 2.579× [2.525, 2.617] |

GFF serialization, HTTP header parsing and Markdown references have paired IQRs above 1× against both baselines. Every other workload's paired IQR includes 1×. The formula workload retired more instructions despite a faster median. The YAML and integer-conversion medians were slower. These results do not support a universal speedup or zero-regression claim.

An additional HTTP length control linked the same three measured libraries and checked the returned bytes, with 500,000 operations per sample, two warm-ups and 22 CPU-0 rounds. No call is generated on the short path. The caller still contains a guard and different code layout.

| Bytes | Native → Auto ns | Paired vs native | Roundtrip → Auto ns | Paired vs roundtrip |
|---:|---|---|---|---|
| 16 | 17.49 [17.29, 17.68] → 17.27 [17.03, 17.56] | 1.016× [0.985, 1.027] | 17.20 [17.05, 17.43] → 17.27 [17.03, 17.56] | 0.995× [0.974, 1.007] |
| 31 | 22.78 [22.55, 23.11] → 23.63 [23.44, 23.84] | 0.963× [0.953, 0.978] | 22.95 [22.65, 23.20] → 23.63 [23.44, 23.84] | 0.972× [0.960, 0.983] |
| 32 | 19.47 [19.27, 19.62] → 19.56 [19.37, 19.84] | 0.994× [0.983, 1.014] | 19.54 [19.30, 19.74] → 19.56 [19.37, 19.84] | 0.993× [0.986, 1.004] |
| 33 | 19.36 [19.26, 19.53] → 19.72 [19.43, 19.93] | 0.983× [0.975, 0.999] | 19.48 [19.22, 19.61] → 19.72 [19.43, 19.93] | 0.983× [0.977, 0.990] |
| 64 | 26.98 [26.47, 28.02] → 26.88 [26.51, 27.92] | 0.998× [0.986, 1.015] | 27.04 [26.54, 27.84] → 26.88 [26.51, 27.92] | 0.999× [0.991, 1.009] |
| 128 | 76.46 [76.24, 77.36] → 24.23 [24.14, 24.39] | 3.162× [3.130, 3.195] | 76.45 [76.09, 77.35] → 24.23 [24.14, 24.39] | 3.161× [3.139, 3.192] |

### Build and proof costs

Arms built concurrently with four Cargo jobs each. Cold and warm each used fresh target directories. Warm reused the proof store. These are individual elapsed times under shared load and include all dependencies.

| Arm | Cold s | Warm s | CEGIS certificate misses cold / warm |
|---|---:|---:|---:|
| Native | 42.197 | 35.085 | — |
| Roundtrip | 48.898 | 38.936 | — |
| Pare auto | 162.385 | 44.354 | 26 / 0 |

The auto build recorded 47 CEGIS scan sites, 21 LoopSynth sites and 11 SIMD sites. It used 26 distinct CEGIS certificates with `axioms: none` and linked 17 CEGIS, two LoopSynth and two other SIMD leaves. Warm machine certification totaled 6.52 ms across modules. Warm CEGIS discovery, lifting, IR validation and synthesis still totaled 3.53 s. The final validator reproduced the same translated IR hashes and symbols across all 12 modules of each measured auto build.

* Native and roundtrip SHA-256 was `16ece7054e641cf7607350a362026049855e9f41bb112adfb1222ccaf115463c` in both builds.
* Auto SHA-256 was `1d32a27fb1b67951b5d2d562f388d3161ad1aedd3ff9ac1aa0b0ea74b9964423` in both builds.

## Verification and reproduction

| Check | Result |
|---|---|
| `cargo fmt --check`, `cargo clippy --locked --all-targets -- -D warnings` | Passed |
| `cargo test --locked` | 10 passed |
| `./target/release/pare-fast --verify-all` | 85 axiom-free certificates |
| `test_pare_tv_solver.py` | 17 passed |
| `test_pare_x86_cegis_vec.py` | 54 passed after the XOR proof change |
| `test_pare_cegis_vec_e2e.py` | 53 passed |
| `test_pare_loopsynth_e2e.py` | 33 passed |
| `test_pare_inline_vec_e2e.py` | 50 passed |
| `test_pare_llvm_rewrite.py` | 18 unit tests and the upstream harness passed with BSTR and PNG paths redirected to Train-pinned scratch copies |
| `test_pare_lto_roundtrip.py` | 12 passed with `PARE_TRAIN_TARGETS` set. The initial loaded run missed the 1.5% timing tolerance at 1.64%. The rerun measured 0.9899× and 0.9944× for the two roundtrip controls |

The new suite exercises all 256 input byte values at 14 lengths, in-place and both shifted overlaps, the pre-exit-store trap, feature removal, cert and linked-byte corruption, short and long exits, guard pages for both source and destination at every offset, parallel cache publication, no-hit identity, both LTO modes and a combined BCE, InlineVec, LoopSynth and X86Opt build. The Cargo test invokes the PATH launcher with only the auto switch to enable passes.

```sh
python3 -B tools/test_pare_tv_solver.py
python3 -B tools/test_pare_cegis_vec_e2e.py
python3 -B benchmarks/cegis_vec_e2e_bench.py /tmp/pare-cegis-fresh build ir wall
```

The benchmark accepts an existing `sources` directory containing scratch copies of the pinned projects or prepares it from the Train inputs. Local raw results and the per-module, build, test and audit records are under `target/iter14-cegis-evidence/` in this worktree. The archive includes the length probe, sweep scripts and both initial and rerun logs. The evidence is local and excluded from Git.

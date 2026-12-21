# Iter 14 Wave 2b | MathSynth in the native Cargo wrapper

Measured December 21, 2026 on WSL `ml-workstation`, Intel Core i9-14900K, branch `feat/iter14-astra-math-auto` from `5da1274`. Rustc 1.99.0-nightly `d453bdd8f`, LLVM 23.1.0, Python 3.12.16, Bitwuzla 0.11.1 and Z3 4.16.0.

The compiled `pare-rustc` now accepts `PARE_AUTO=1` directly. The 10 Train packages passed 1,183 tests, including 82 in Snappy’s separate test package. All 17 benchmark checksums matched in all arms. The native-CPU auto binary linked 23 verified leaves. Its Ogg packet reader ran at 24.526× native speed, 4,096-bit multiplication at 1.669× and recursive division at 1.078×. The two standalone subtraction ratios were 1.341× and 1.670×. These are whole-API measurements with allocation, dispatch and guards.

## Running the wrapper

```sh
export RUSTUP_TOOLCHAIN=nightly-2026-08-15
cargo build --release --locked --bins
export RUSTC_WRAPPER="$PWD/target/release/pare-rustc"
# In the consumer project
PARE_AUTO=1 cargo build --release
```

The wrapper needs Pare’s Python dependencies, compiler tools and proof model. Use `PARE_PYTHON` to select a Python environment if needed. No PATH launcher is involved. A fresh Cargo project built and ran with only the absolute wrapper path and `PARE_AUTO=1`. The default portable build produced a matching lock and no injected leaves. Use fresh Cargo targets when comparing modes because wrapper flags alone may leave Cargo fingerprints unchanged. CPU selection remains the caller’s choice. A portable target may produce no eligible sites.

`PARE_AUTO=1` and standalone `PARE_MATHSYNTH=1` default to enabled IR mode. Explicit `PARE_ENABLE`, `PARE_MODE` and per-pass choices win. Auto keeps the existing SIMD planner and enables CEGIS vectorization, LoopSynth and MathSynth. BCE, InlineVec and X86Opt are opt-in under auto. For MathSynth alone use `PARE_MATHSYNTH=1 PARE_SIMD=0 PARE_BCE=0`. `PARE_STRICT=1` makes a pass failure fatal. Explicit plans and roundtrips skip discovery.

## What the driver verifies

1. The existing SIMD, BCE and InlineVec stages run first when selected. CEGIS, LoopSynth and MathSynth each consume the preceding buffer. The Rust CEGIS and LoopSynth validators receive the last translated digest even when MathSynth changes that module. The driver checks the final MathSynth digest and compiles with `pare-llvm compile-ll --verify`. X86Opt can then examine the resulting object.
2. MathSynth reads per-function LLVM target features and derives its description from the loop. No project or function allowlist, polynomial or input length was added to the optimizer. Disabling VPCLMUL selects the 64-byte path where supported. With PCLMUL disabled the tested CRC unit remained untouched. A no-hit CGU retains rustc’s original object. For implicitly embedded bitcode the wrapper also preserves native naming and use-list defaults. Tests compare a complete default-partition archive and an explicit one-CGU object against plain rustc.
3. The IR report records rejected shapes, input and output digests, site proofs, CPU requirements, unique kernel descriptions, solver statuses, timings and emitted object hashes. Only successfully compiled CGUs contribute leaves. `pare_mathsynth_embedded.o` contains hidden weak 32-byte-aligned COMDAT functions whose bytes are checked before insertion. Archive replacement verifies both member order and replacement bytes.
4. At the final link, `math_linked` recovers specs from `__pare_ms_*` names, re-synthesizes the code and checks the ELF bytes, including transitive archives. The common audit checks alignment, section, address, offset and digest. `.pare-lock.json` binds the evidence to the executable SHA-256. An audit failure removes both output and lock. Tests cover an unselected consumer, a three-crate Cargo dependency chain, ThinLTO, FatLTO, and a single module containing all three new passes.
5. The trusted local cache uses `fcntl` locks, exact payload comparison and atomic publication. On a miss the verifier checks pinned AnTT statements against `x86-model/x86/antt` with `axioms: none` and checks decoded instructions with both Bitwuzla and Z3. Statement checks cover encodings, feature gates and selected instruction or algebraic properties. Machine checks cover the lengths in the evidence, including CRC boundaries up to 129 bytes on the wide path, 65 on the fallback path and 17 limbs for subtraction. The IR proofs and machine checks have separate scopes. This does not establish arbitrary-length whole-program correctness. The cache assumes a trusted writer.

### Failures found during integration

One early standalone linked-math audit and one cold LoopSynth multiply build exited with SIGSEGV. The underlying native fault remains unidentified. Cold MathSynth machine checks and the LoopSynth integer certification path now run in subprocesses. A signal discards output and allows one fresh attempt. MathSynth publishes nothing until the child finishes successfully and returns the expected kernel digest. A development run exercised a real LoopSynth retry. The final sweep and timed builds recorded zero retries. Injected partial output, repeated crashes, a wrong worker digest, a corrupt cache and a forged hidden symbol are negative controls.

Default Z3 processing timed out on custom-polynomial CRC byte queries. Operand sorting helped one fixture and still timed out on another. The final isolated CRC worker uses Z3’s `(then bit-blast sat)` strategy on the original bit-vector formulas. All four reflected CRC controls passed, with the same lengths and solver timeout. A heavily loaded cold 32-bit multiply lemma also returned `unknown`. The driver rejected it. The same proof passed separately on CPU 0, and both suites passed with its checked cache entry. A cold proof can still exceed the solver budget under load.

## Train-50 release tests

The command was `cargo test --release --offline --no-fail-fast -j4` with `PARE_AUTO=1 PARE_MATHSYNTH=1 PARE_STRICT=1`, the absolute native wrapper, `-Ctarget-cpu=native -Ccodegen-units=1`, release debug info off and no crate filter. Snappy also selected `-p snap -p snap-test`. Copies used the original unmodified Rust sources, external targets, three test threads and three Rayon threads. The Claxon fixture script and FLAC reference tools supplied its integration-test inputs. GIF had a scratch output directory. The EXR `damaged` test passed.

The inventory covers 41 original Git checkouts plus nine independent scratch checkouts at the exact Train-25 harvest manifest revisions. All 50 had zero dirty paths and unchanged revisions at the end. Only Train inputs were used. The table counts all reported modules in each Cargo build, including dependencies, examples, tests and repeated monomorphizations. A linked count is the sum of MathSynth symbols across that build’s locks.

| Train directory | Revision | Passed | Ignored | CGUs | CEGIS sites | LoopSynth sites | MathSynth sites | Linked math | ELFs |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| crc32fast | `3daff451e5` | 20 | 0 | 51 | 27 | 3 | 13 | 2 | 2 |
| rust-snappy | `29fcab5364` | 84 | 1 | 17 | 0 | 0 | 2 | 4 | 5 |
| calamine | `89850f232f` | 466 | 1 | 112 | 1141 | 9 | 5 | 17 | 17 |
| claxon | `5fcd0c1cf6` | 70 | 0 | 20 | 32 | 0 | 2 | 1 | 9 |
| exrs | `9a7e27a88f` | 126 | 5 | 31 | 39 | 38 | 8 | 4 | 25 |
| fastq-rs | `4b510b2230` | 17 | 0 | 115 | 11 | 11 | 2 | 4 | 6 |
| fxread | `ab8ca904f2` | 83 | 0 | 32 | 6 | 0 | 2 | 1 | 1 |
| image-gif | `a5f89ddc2b` | 46 | 0 | 68 | 30 | 3 | 3 | 2 | 11 |
| image-webp | `9a82a7fd62` | 67 | 1 | 36 | 4 | 1 | 2 | 1 | 2 |
| num-bigint | `41f0b035d1` | 204 | 1 | 13 | 0 | 15 | 11 | 9 | 9 |
| **Total** | | 1183 | 9 | 495 | 1290 | 80 | 50 | 45 | 87 |

Of 495 CGUs, 383 retained their objects and 112 went through verified compilation. Zero fallback records appeared. All 87 ELFs matched the lock hashes and each audited leaf matched the corresponding bytes at its file offset. MathSynth occurrences comprised 31 reflected IEEE, four Castagnoli, one normal-order CRC and nine subtraction leaves. The live run found 50 math sites. The earlier harvest’s 54 was a separate input set with different build partitions and pass composition.

## Benchmark method

All arms used one application with the same Train path dependencies, locked resolution, Cargo release optimization and one codegen unit. `native` is stock rustc. `roundtrip` compiles the selected modules through Pare with discovery disabled. `pare-auto` uses the compiled wrapper with `PARE_AUTO=1 PARE_STRICT=1`. The benchmark limits discovery and roundtrip to the harness, the nine direct Train packages, Ogg and flate2. The Cargo patch selects the same local CRC32fast for transitive consumers in every arm. Ogg 0.5.1 is Claxon’s example dependency. Neither Ogg nor flate2 is counted as a separate Train checkout.

One process per sample constructs its inputs outside `workload` and times only the repeated API calls. The result is black-boxed and dropped each iteration. An additional untimed operation supplies the output digest. Each mode has two warm-up rounds followed by 22 CPU-0 rounds with alternating arm order and identical iteration counts. Times are median ns/op. Multipliers are medians of within-round baseline / auto ratios, followed by the interquartile range of those ratios. Values above one favor auto. Differences near one can reflect noise or layout. Quartiles are descriptive.

The input is 64 KiB of deterministic data with repeated spans for compression. Frame encoders run before timing. FLAC uses the first 65,536 decoded samples of Claxon’s `p0.flac`, EXR uses the upstream ZIP-compressed float fixture, and XLSX reads every sheet of `any_sheets.xlsx`. The harness checks all three arms against each other. Independent Python checks cover CRCs, the Snappy, gzip, Ogg and PNG payloads, both subtraction sizes, multiplication, quotient plus remainder, and the HTTP header. Division also checks the reconstruction identity and remainder bound. The GFF record has a 4,096-byte source and attribute value.

### Where the speed changes come from

GDB temporary breakpoints were armed after entering `workload` and observed through its return, separately from timing. Both builds had the same Pare leaf hits. Each debugger run stops at the caller’s return address before the untimed checksum pass.

* CRC32fast 1.5.6 selects a specialized implementation at runtime. Native and auto both executed 256-bit VPCLMUL in `calculate_avx2`. The explicit software constructor reached `update_fold` for 64 KiB. Its 512-byte control reached `update_fast_16`. The identified table loops are short remainders in these calls, and neither invoked the linked Pare IEEE leaf.
* Snappy used the hardware `crc32q` instruction in `crc32c_masked` in both arms. Raw Claxon FLAC uses CRC8 and CRC16. Its Ogg example dependency supplies a real table-driven, normal-order CRC32. Reading a 64 KiB Ogg packet reached the Pare CRC leaf in both widths. PNG reached the prefix-add SIMD leaf. Gzip and EXR reached no Pare leaves. The XLSX workload reached two CEGIS leaves. Formula expansion reached none.
* Both subtraction sizes reached `__pare_ms_adx_sub_borrow_u64`. The 4,096-bit multiply and the 16,384-by-8,192-bit recursive division also reached LoopSynth’s 64-bit multiply-accumulate and add-carry leaves. These results combine passes. The 32-bit ADX controls and dot products are measured for correctness in the driver suite.
* HTTP header parsing reached a CEGIS scan. Bio GFF serialization reached the existing SIMD nibble lookup. LoopSynth was active in the same executable on big integers. Attributing the GFF result to LoopSynth would overstate its coverage.

## Native CPU wall time

| Workload | Ops/round | Native → auto (×) | Roundtrip → auto (×) |
|---|---:|---:|---:|
| CRC32fast default, 64 KiB | 24,047 | 1,051.26 → 1,030.71 (1.000×) [0.992, 1.036] | 1,030.24 → 1,030.71 (0.988×) [0.967, 1.011] |
| CRC32fast software, 64 KiB | 1,976 | 5,039.98 → 5,065.70 (1.003×) [0.974, 1.040] | 5,052.75 → 5,065.70 (0.999×) [0.978, 1.018] |
| CRC32fast table, 512 B | 55,854 | 172.68 → 172.56 (0.991×) [0.983, 1.021] | 171.87 → 172.56 (0.997×) [0.990, 1.007] |
| Snappy frame decode | 394 | 15,854.48 → 16,029.02 (0.976×) [0.960, 1.003] | 15,870.99 → 16,029.02 (0.986×) [0.955, 1.003] |
| Claxon FLAC, 65,536 samples | 14 | 1,076,242.57 → 1,115,945.11 (0.986×) [0.935, 1.001] | 1,083,974.25 → 1,115,945.11 (0.983×) [0.942, 1.000] |
| Ogg packet read, 64 KiB | 129 | 134,577.77 → 5,461.24 (24.526×) [23.643, 27.132] | 134,212.50 → 5,461.24 (25.112×) [23.349, 26.805] |
| PNG decode, 256 × 256 | 99 | 145,266.64 → 149,780.84 (0.979×) [0.908, 1.030] | 146,846.49 → 149,780.84 (0.998×) [0.951, 1.042] |
| flate2 gzip decode | 141 | 91,635.78 → 97,724.24 (0.964×) [0.935, 0.997] | 94,455.82 → 97,724.24 (0.977×) [0.934, 1.022] |
| EXR ZIP decode | 57 | 304,601.10 → 293,701.13 (1.002×) [0.971, 1.115] | 311,649.02 → 293,701.13 (1.012×) [0.972, 1.108] |
| Calamine XLSX load | 61 | 110,173.88 → 96,633.02 (1.020×) [0.931, 1.383] | 101,992.80 → 96,633.02 (1.078×) [0.952, 1.203] |
| Calamine formula | 50,307 | 280.89 → 279.14 (1.020×) [0.989, 1.095] | 284.62 → 279.14 (1.046×) [0.952, 1.084] |
| BigUint sub, 4,096 bits | 431,231 | 37.79 → 28.49 (1.341×) [1.207, 1.433] | 36.66 → 28.49 (1.271×) [1.233, 1.406] |
| BigUint sub, 16,384 bits | 87,782 | 145.80 → 86.97 (1.670×) [1.523, 1.831] | 153.95 → 86.97 (1.746×) [1.647, 1.830] |
| BigUint mul, 4,096 bits | 5,875 | 2,312.12 → 1,380.80 (1.669×) [1.430, 1.839] | 2,278.30 → 1,380.80 (1.622×) [1.575, 1.718] |
| BigUint div_rem, 16,384 / 8,192 bits | 1,061 | 15,461.92 → 15,286.18 (1.078×) [0.975, 1.130] | 15,952.14 → 15,286.18 (1.074×) [1.004, 1.156] |
| HTTP header, 92 B | 226,248 | 78.29 → 42.00 (1.920×) [1.859, 2.050] | 79.32 → 42.00 (1.947×) [1.786, 2.082] |
| Bio GFF, 4,096 B fields | 2,104 | 7,172.28 → 3,140.33 (2.334×) [2.100, 2.489] | 7,561.16 → 3,140.33 (2.463×) [2.317, 2.738] |

## Callgrind-compatible target wall time

| Workload | Ops/round | Native → auto (×) | Roundtrip → auto (×) |
|---|---:|---:|---:|
| CRC32fast default, 64 KiB | 14,895 | 969.54 → 1,012.77 (0.994×) [0.939, 1.023] | 1,000.59 → 1,012.77 (1.002×) [0.959, 1.053] |
| CRC32fast software, 64 KiB | 2,456 | 4,585.14 → 4,660.77 (1.018×) [0.936, 1.047] | 4,497.62 → 4,660.77 (0.983×) [0.926, 1.001] |
| CRC32fast table, 512 B | 65,195 | 156.13 → 158.26 (0.996×) [0.961, 1.019] | 156.22 → 158.26 (0.983×) [0.939, 1.012] |
| Snappy frame decode | 455 | 14,362.59 → 13,667.65 (1.035×) [0.962, 1.082] | 14,526.31 → 13,667.65 (1.043×) [1.010, 1.084] |
| Claxon FLAC, 65,536 samples | 15 | 1,011,304.77 → 1,004,697.30 (0.993×) [0.919, 1.073] | 1,026,992.13 → 1,004,697.30 (1.020×) [0.997, 1.081] |
| Ogg packet read, 64 KiB | 161 | 124,699.23 → 6,635.78 (19.457×) [17.827, 22.707] | 127,555.98 → 6,635.78 (19.543×) [18.644, 22.606] |
| PNG decode, 256 × 256 | 119 | 142,423.39 → 137,203.08 (1.062×) [0.965, 1.141] | 143,715.18 → 137,203.08 (1.057×) [1.003, 1.131] |
| flate2 gzip decode | 132 | 87,787.02 → 92,197.14 (0.995×) [0.938, 1.061] | 87,934.84 → 92,197.14 (0.980×) [0.925, 1.023] |
| EXR ZIP decode | 79 | 160,213.95 → 163,611.13 (0.963×) [0.921, 1.007] | 163,475.80 → 163,611.13 (0.988×) [0.923, 1.032] |
| Calamine XLSX load | 97 | 86,161.43 → 84,669.86 (1.017×) [0.955, 1.157] | 85,519.77 → 84,669.86 (1.040×) [0.925, 1.129] |
| Calamine formula | 52,947 | 277.28 → 264.53 (1.022×) [0.993, 1.077] | 267.24 → 264.53 (1.006×) [0.927, 1.081] |
| BigUint sub, 4,096 bits | 489,671 | 38.46 → 29.03 (1.309×) [1.193, 1.393] | 36.66 → 29.03 (1.281×) [1.191, 1.344] |
| BigUint sub, 16,384 bits | 102,310 | 144.95 → 89.24 (1.642×) [1.586, 1.786] | 147.02 → 89.24 (1.688×) [1.568, 1.739] |
| BigUint mul, 4,096 bits | 7,690 | 2,167.27 → 1,358.66 (1.585×) [1.454, 1.688] | 2,239.69 → 1,358.66 (1.591×) [1.486, 1.674] |
| BigUint div_rem, 16,384 / 8,192 bits | 839 | 15,830.50 → 14,052.76 (1.100×) [1.065, 1.204] | 15,899.32 → 14,052.76 (1.137×) [1.071, 1.213] |
| HTTP header, 92 B | 325,975 | 86.52 → 41.68 (2.060×) [2.007, 2.125] | 87.62 → 41.68 (2.076×) [2.006, 2.223] |
| Bio GFF, 4,096 B fields | 1,955 | 7,988.72 → 3,232.62 (2.460×) [2.324, 2.567] | 8,038.70 → 3,232.62 (2.504×) [2.394, 2.714] |

The native CPU results include ties and losses. CRC32fast default measured 1.000×. The Snappy, FLAC, PNG and gzip cases measured 0.976×, 0.986×, 0.979× and 0.964× respectively. The division ratio’s interquartile range crosses one. HTTP and GFF retained gains of 1.920× and 2.334×. These comparisons include the entire auto pipeline. They cannot isolate individual pass speedups.

## Callgrind instructions and checksums

Valgrind 3.22 rejected a 256-bit VPCLMUL probe with SIGILL. All three profile builds therefore add `-Ctarget-feature=-gfni,-avxvnni,-vpclmulqdq`. This selects Pare’s 64-byte CRC leaves. The host can still runtime-dispatch to VPCLMUL in the upstream crate outside Valgrind. Callgrind uses its own exposed CPU features. Its instruction counts apply only to the profile configuration. Calls to `workload` alone are collected. Counts are totals for the indicated number of operations. Each of the 16 exact rows repeated twice per arm. Full XLSX parsing varied across five processes per arm. Its range is shown, with no deterministic multiplier claimed. The separate formula workload repeated exactly.

| Workload | Ops | Native Ir | Roundtrip Ir | Auto Ir | Native / auto | Checksum |
|---|---:|---:|---:|---:|---:|---|
| CRC32fast default, 64 KiB | 16 | 304,141 | 304,141 | 304,141 | 1.000× | `3581af0cf938b06f` |
| CRC32fast software, 64 KiB | 4 | 60,197 | 60,197 | 60,273 | 0.999× | `3581af0cf938b06f` |
| CRC32fast table, 512 B | 128 | 186,637 | 186,637 | 187,149 | 0.997× | `99914dcf496e24d9` |
| Snappy frame decode | 2 | 902,145 | 902,145 | 902,165 | 1.000× | `29dcba697645f838` |
| Claxon FLAC, 65,536 samples | 1 | 11,978,044 | 11,978,044 | 11,978,046 | 1.000× | `bd2b22df44f56e93` |
| Ogg packet read, 64 KiB | 2 | 1,247,074 | 1,247,074 | 476,516 | 2.617× | `29dcba697645f838` |
| PNG decode, 256 × 256 | 1 | 2,280,557 | 2,280,557 | 2,243,268 | 1.017× | `29dcba697645f838` |
| flate2 gzip decode | 1 | 1,402,212 | 1,402,212 | 1,402,212 | 1.000× | `29dcba697645f838` |
| EXR ZIP decode | 1 | 2,866,770 | 2,866,770 | 2,866,770 | 1.000× | `7e7b958e98a20051` |
| Calamine XLSX load | 1 | 1,512,574–1,513,179 | 1,512,586–1,513,255 | 1,517,280–1,517,699 | varies | `8375858983712fa0` |
| Calamine formula | 128 | 615,974 | 615,974 | 626,342 | 0.983× | `bd82aa519cfef0e8` |
| BigUint sub, 4,096 bits | 256 | 135,829 | 135,829 | 158,357 | 0.858× | `b0656baa27eee706` |
| BigUint sub, 16,384 bits | 128 | 175,629 | 175,629 | 208,397 | 0.843× | `daef5f12c79a3705` |
| BigUint mul, 4,096 bits | 16 | 506,221 | 506,221 | 421,245 | 1.202× | `86b932283232cc8a` |
| BigUint div_rem, 16,384 / 8,192 bits | 4 | 739,224 | 739,224 | 705,264 | 1.048× | `efec5153178e4c97` |
| HTTP header, 92 B | 1,024 | 1,445,022 | 1,445,022 | 878,750 | 1.644× | `f615bcc5b105b871` |
| Bio GFF, 4,096 B fields | 16 | 2,271,465 | 2,271,465 | 827,241 | 2.746× | `b864c0f6bac6a23f` |

Subtraction retired more guest instructions in Callgrind despite lower wall time. The CPU can execute a different number of instructions per cycle, and Valgrind does not model that throughput. The GFF and HTTP improvements also reduced instruction counts. Ogg shows a much larger time ratio than its instruction ratio.

## Build cost and ELF evidence

Every build used a fresh Cargo target and `-j4`. Cold means an empty Pare cache. Warm means the same cache with a fresh target, so neither timing is an incremental Cargo no-op. Both feature configurations ran concurrently, with the three arms interleaved by the build pool. Upstream tests and solver checks shared the host during compilation. These single wall-clock samples include queueing and load, so the difference between cold and warm cannot be assigned entirely to proof checking. The runtime measurements followed the builds.

| Target | Arm | Cold s → warm s | Cold / warm | Binary SHA-256, identical cold and warm |
|---|---|---:|---:|---|
| wide | native | 117.56 → 62.94 | 1.87× | `6192c0980fdf708b9d37721f77f2445e80efeb422e72f66d1a914e584f15eca9` |
| wide | roundtrip | 125.58 → 68.33 | 1.84× | `6192c0980fdf708b9d37721f77f2445e80efeb422e72f66d1a914e584f15eca9` |
| wide | pare-auto | 314.97 → 79.83 | 3.95× | `81e91faa15a097c4e0a2a03f56dd3c0baa1582b3d8f609df87f5f272ffd3775f` |
| profile | native | 114.26 → 62.99 | 1.81× | `eaa8b33aae214296922e694f78ca5a786c663508f1cb002b50f3128ea635d065` |
| profile | roundtrip | 125.13 → 68.07 | 1.84× | `eaa8b33aae214296922e694f78ca5a786c663508f1cb002b50f3128ea635d065` |
| profile | pare-auto | 313.40 → 80.56 | 3.89× | `298a9e1f5c63188c9cef33cba881b3c776046d32058e97a74a519a1e79b1b4ea` |

`wide` is the native-CPU configuration. `profile` uses the Callgrind-compatible flags. Within each configuration, native and roundtrip binaries are byte-identical. Auto rewrote 10 of 12 selected modules in each configuration, with 86 CEGIS sites, 20 LoopSynth sites and 12 MathSynth sites. Six math sites came from num-bigint and two each from Snappy, CRC32fast and Ogg. Each cold build certified 17 CEGIS kernels, five LoopSynth kernels and four MathSynth kernels on cache misses. Each warm build had zero misses.

Each auto ELF contains six earlier SIMD leaves, ten CEGIS leaves, three LoopSynth leaves and four MathSynth leaves. The AnTT modules are `MathCert.SbbBorrowCert` for subtraction and `MathCert.PclmulCert` for CRC. Each row below had `axioms: none`, both machine checks UNSAT, the indicated 32-byte-aligned ELF address, and a matching SHA-256 recomputed from the exact file slice. The lock includes byte hashes for all 23 leaves and the AnTT statement and machine evidence for the synthesized families.

| Target | Math symbol | Address | File offset | Bytes | SHA-256 |
|---|---|---:|---:|---:|---|
| wide | `__pare_ms_adx_sub_borrow_u64` | `0x1c2780` | `0x1c1780` | 173 | `1042ce6224fac3dc4a9904fa2b0c448c4225d515a98719cca01659f979fde005` |
| wide | `__pare_ms_crc32_norm_04c11db7_128` | `0x12b5c0` | `0x12a5c0` | 832 | `0ddb6425ecfb7f20e091b8f4709eb67955aad5391acbaad9992973db054078db` |
| wide | `__pare_ms_crc32_ref_82f63b78_128` | `0x12e0e0` | `0x12d0e0` | 704 | `a42360603478a85f1c6594f2d476599c924940f6144511478603ff52102efec0` |
| wide | `__pare_ms_crc32_ref_edb88320_128` | `0x15c600` | `0x15b600` | 704 | `a154bd88394f59ebe341ad38bbd8ae77bd7b028eeaa3cc774faff5e2f84d911b` |
| profile | `__pare_ms_adx_sub_borrow_u64` | `0x1c2620` | `0x1c1620` | 173 | `1042ce6224fac3dc4a9904fa2b0c448c4225d515a98719cca01659f979fde005` |
| profile | `__pare_ms_crc32_norm_04c11db7_64` | `0x12b580` | `0x12a580` | 704 | `329256e3d5134cda1c7ea8b7e168755a26f880ea3312195b0de2e62a9d6040b2` |
| profile | `__pare_ms_crc32_ref_82f63b78_64` | `0x12e020` | `0x12d020` | 608 | `3812a4a180311efb40b7af342f8a6de335a8db3c1edc1add53e6bdb4318aacc3` |
| profile | `__pare_ms_crc32_ref_edb88320_64` | `0x15c580` | `0x15b580` | 608 | `5a997156ed963909104ddce6246eb7614ba3cfaa6a1f9211dcb18c8a645dd561` |

## Reproduction and local checks

Run in the assigned worktree with the pinned nightly, the matching `llc` in `target/release/pare-tools`, Pare’s Python environment, the local AnTT model, FLAC tools, Valgrind and GDB. The scripts need the Train Cargo dependencies available offline. The benchmark stages disposable copies and fetches the nine missing Train pins and Claxon’s upstream samples if absent. The measured run used separate test and benchmark roots sharing the same staged sources and Git pins.

```sh
cargo build --locked --release --bins
python -B benchmarks/math_auto_e2e_bench.py "$PWD/target/math-repro" test build ir trace wall
```

| Local check | Result |
|---|---|
| `cargo fmt --check` | Passed |
| `cargo clippy --locked --all-targets -- -D warnings` | Passed |
| `cargo test --locked` | 11 passed |
| `./target/release/pare-fast --verify-all` | 85 verified |
| `tools/test_pare_math_ir_rewrite.py` | 36 passed |
| `tools/test_pare_mathsynth_driver_e2e.py` | 46 passed |
| `tools/test_pare_cegis_vec_e2e.py` | 53 passed |
| `tools/test_pare_loopsynth_e2e.py` | 33 passed |
| `tools/test_pare_llvm_rewrite.py` | 18 unit tests and the upstream harness passed |
| `tools/test_pare_lto_roundtrip.py` | 12 passed on the documented Train path |

The new suite runs the same 15 runtime controls per mode against two independently compiled library sets and their audited links. They cover IEEE, Castagnoli, MSB-first and arbitrary-polynomial CRCs, scalar tails, guard pages, shifted overlap, 32-bit carry and multiply-accumulate, and overflow and saturation traps in the dot products. The other tests check native Cargo, explicit overrides, mixed passes, LTO, byte identity and failure handling. The LLVM rewrite harness used scratch Git copies of the Train-pinned BSTR and PNG projects, with generated offline locks. Its two arms ran 244 BSTR and 118 PNG tests each. The LTO timing test passed with its documented `PARE_TRAIN_TARGETS` pointing at `../train_targets`. Its projects and build outputs stayed under this worktree’s target directory. The href and Skia roundtrip ratios were 0.9933× and 1.0059×. Two earlier runs against scratch copies missed the 1.5% Skia tolerance at 0.9827× and 0.9835×. Source paths and host load changed between runs, so these samples cannot identify the cause. The retained native and roundtrip binaries differ for both of these separate default-partition tests. The byte-identical three-arm controls above used a single CGU.

Local evidence is under `target/iter14-math-auto/` and excluded from Git. `revisions.json` records all 50 pins. `sweep/upstream.json` and `sweep/tests/` contain the final upstream counts, logs, IR reports and audit locks. `results/{wide,profile}/` contains cold and warm build summaries, the exact executables, GDB traces, `hits.json` and raw paired samples in `wall.json`. `results/profile/ir.json` contains every instruction count. `checks/` contains the local check logs, including the original failures and reruns. No hosted checks were run.

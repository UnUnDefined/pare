# Iter 15 Wave 2a · BitPack and PixelMath in the live LLVM driver

21 December 2026 · Base `d1a0ff29d086817d1f8af8c1241b575ac2521ebb` · `feat/iter15-w2-wire-bp-pm`

**The native-CPU Train run passed 2,372 tests with 11 ignored and zero failed.** All 91 audited links and their 204 leaf occurrences passed a second check of the binary digest, complete Pare symbol set, alignment and leaf bytes. The five default API timings were effectively flat. The strongest end-to-end PixelMath result came from a separate scalar PNG build, with 1.8994× paired speedup and 255 measured leaf calls per frame.

## Integration and proof boundary

- `PARE_AUTO=1` supplies defaults for CEGIS Vec, LoopSynth, MathSynth, BitPack and PixelMath in that order, following the existing SIMD, BCE and InlineVec stages when enabled. An explicit pass value of `0` wins. Either new switch alone defaults the Rust wrapper to enabled IR mode. Explicit global settings, roundtrip and explicit-plan behavior take precedence.
- Each stage scans the last accepted buffer. Earlier loop headers stay reserved, including the scalar fallback. Distinct loops in one function remain eligible. The last translation digest binds the compile step and both existing Rust validators. Only successfully compiled units contribute kernels. No changed IR means no object replacement in normal AUTO mode. Saved native bitcode avoids a changed metadata fingerprint in plain libraries, including with an explicit partition count.
- The driver certifies the exact lifted specs and emits `pare_bitpack_embedded.o` and `pare_pixel_math_embedded.o`. Each leaf is weak, hidden, 32-byte aligned and in a COMDAT group. The PixelMath spec section belongs to the same group as its code. A separate consumer recovered specs from the ELF without the sidecar registry. A link still checks transitive leaves with discovery disabled for the consumer.
- `.pare-ir.json` records input and translation hashes, sites, rejection counts, certification evidence, timings and object hashes. `.pare-lock.json` records the final ELF hash plus each surviving leaf’s symbol, address, file offset, size, digest and proof. The audit re-synthesizes code, checks the exact bytes and rejects unknown Pare symbols. New-pass certification errors are fatal even outside strict mode. Failed links and audits remove the binary and stale lock.
- BitPack’s verifier fingerprint includes the spec. Two different feature profiles can produce identical instructions with distinct symbols. Sharing one cache across `+bmi2`, `-bmi2`, `+bmi2` tests both separation and reuse. A payload checksum detects unintended cache edits. The local cache remains a trust boundary against a writer who can fabricate a complete record and recompute its checksum.
- Cargo exposed LLVM use-list directives mistaken for live-outs, implicit numeric entry blocks, and argument lists truncated by nested attributes. LTO also exposed an existing exit PHI that must keep its incoming value on the original edge. Both rewriters preserve the scalar edge and add the guarded result to supported PHIs. Unsupported live-outs decline the rewrite.
- The byte-overlap proof timed out under contention. Each new pass now proves that a legal offset in a non-wrapping span gives an address in that half-open interval, then proves that no address can lie in both guarded intervals. The equal-base exception remains limited to the permitted in-place case. Z3 normalizes reassociated bit-vector products for PixelMath. Both solvers must return UNSAT on the original counterexample query for each obligation. PixelMath sends IR queries to a separate process, checks returned query digests and discards partial output on a native crash. AnTT seals are unchanged. The decoded-machine checks cover the verifier’s bounded lengths. They do not establish a quantified whole-program theorem.

## Upstream release tests

WSL2 `ml-workstation`, Linux x86-64, Core i9-14900K, `nightly-2026-08-15` (rustc `d453bdd8f`, LLVM 23.1.0), Python 3.12.16. Each upstream project ran in a scratch source export with its own external target directory. Discovery included dependencies, with no crate allowlist. The counts include ordinary Cargo doctests. The ELF totals cover wrapper-produced locks, including linked examples. No extra rustdoc builder wrapper was installed.

```bash
RUSTC_WRAPPER="$R/target/release/pare-rustc" PARE_ROOT="$R" \
  PARE_AUTO=1 PARE_STRICT=1 PARE_CACHE="$W/cache" \
  RUSTFLAGS="-Ctarget-cpu=native" CARGO_TARGET_DIR="$W/verified/$name" \
  cargo test --release --offline -j4
```

`R` denotes the worktree and `W` the external scratch root. BP, PM, CV, MS and LS count occurrences of `__pare_bp_*`, `__pare_pm_*`, `__pare_cv_*`, `__pare_ms_*` and `__pare_ls_*` across locks. Other counts cover existing static leaves. A symbol can appear in several executables.

| Source | Revision | Passed | Ignored | Failed | ELFs | BP | PM | CV | MS | LS | Other |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fxread | ab8ca904f251 | 83 | 0 | 0 | 1 | 1 | 0 | 2 | 1 | 0 | 0 |
| image-png | 6f79aaacd121 | 118 | 1 | 0 | 8 | 0 | 0 | 26 | 8 | 8 | 28 |
| image-webp | 9a82a7fd62f7 | 67 | 1 | 0 | 2 | 0 | 0 | 2 | 1 | 1 | 7 |
| image-gif | a5f89ddc2b29 | 46 | 0 | 0 | 11 | 0 | 0 | 3 | 2 | 1 | 5 |
| tiny-skia | 3f723f61b255 | 219 | 1 | 0 | 11 | 0 | 0 | 11 | 10 | 10 | 14 |
| ndarray workspace | 53df84ade302 | 766 | 3 | 0 | 48 | 0 | 0 | 8 | 0 | 0 | 3 |
| rust-base64 | 0695a61d83f5 | 329 | 0 | 0 | 4 | 0 | 0 | 5 | 0 | 0 | 2 |
| hex dependency | 0.4.3 | 24 | 0 | 0 | 3 | 0 | 0 | 16 | 0 | 3 | 2 |
| bitpacking | bb6341a3e160 | 29 | 2 | 0 | 1 | 0 | 0 | 4 | 0 | 0 | 2 |
| rust-bio | 1493d647a97e | 691 | 3 | 0 | 2 | 0 | 0 | 15 | 0 | 2 | 1 |
| **Total** | | **2,372** | **11** | **0** | **91** | **1** | **0** | **92** | **22** | **25** | **64** |

Across 2,364 module records the driver reported 485 CV, 62 LS, 16 MS, four BP and zero PM sites, with zero module fallbacks. The four BP sites were two copies of `Record::rev_comp`, one `Mask::invert` and a boolean `Not::not` instantiation in the ndarray array test. Only one BP symbol survived in these test links, `__pare_bp_perm_fwd_gfni_0302040812204080_15`. The observed ndarray function differs from the requested XOR benchmark. The real XOR benchmark had no hit. No BP or PM sites appeared in base64, hex or bitpacking, so those conditional timing cases were omitted.

**Train-only provenance.** The two local Train roots held 41 checkouts. For the other nine Train members I made independent scratch Git checkouts using the revisions in [Train IR discovery](train25-ir-discovery.md). All 50 had zero dirty paths, including untracked files, and the original 41 retained their initial revisions. `hex` is a development dependency of Train’s BLAKE3 checkout. I used its registry source (VCS `b2b4370b5bf0`) as a separate dependency check. Missing development dependencies were fetched before its offline test. The nine roster projects account for 2,348 passing tests. All builds, generated locks and test outputs stayed outside upstream checkouts.

## Paired CPU-0 measurements

All arms compiled the same sources with Cargo release optimization, one CGU and `-Ctarget-cpu=native`. Native used stock rustc, roundtrip added `PARE_AUTO=1 PARE_ROUNDTRIP=1`, and AUTO used `PARE_AUTO=1`. Wrapped builds used strict mode. Each row used 22 paired rounds pinned with `taskset -c 0`. A seeded shuffle chose the arm order for each odd round and the next round reversed it. The same inner repetition count applied to every arm. Input setup, process startup, warm-up and output checks were outside the measured interval. Allocation inherent in an API, such as ndarray’s output array, stayed inside. Wall times are median microseconds per call. Multipliers are medians of the 22 within-round ratios, so dividing the printed medians may give a slightly different number.

| Workload | Calls/round | Native → roundtrip → AUTO (µs) | Native / roundtrip | Native / AUTO | AUTO faster |
|---|---:|---:|---:|---:|---:|
| fxread `Record::rev_comp`, 64 KiB | 5,702 | 1.7616 → 1.7574 → 1.7611 | 1.0050× | 1.0062× | 13/22 |
| tiny-skia `Mask::invert`, 256² | 14,737 | 0.7411 → 0.7371 → 0.7427 | 1.0000× | 0.9990× | 10/22 |
| ndarray `&Array2<bool> ^ true`, 256² | 7,075 | 1.1384 → 1.1224 → 1.1337 | 1.0114× | 1.0037× | 12/22 |
| PNG `next_frame`, 256² RGBA, Up filter | 189 | 49.8593 → 50.0462 → 50.1248 | 0.9965× | 1.0008× | 11/22 |
| WebP `read_image`, gallery1/1, 550 × 368 RGB | 5 | 2099.2004 → 2084.9895 → 2095.6468 | 0.9999× | 1.0038× | 13/22 |
| PNG Up, both LLVM vectorizers off | 106 | 94.2176 → 96.6864 → 49.2592 | 0.9785× | **1.8994×** | 22/22 |

Native and roundtrip produced identical executables in all five default API cases. The ndarray executable also matched AUTO exactly. Full output checks agreed in every arm. The reverse complement, mask and boolean array were checked against independent expected bytes. The PNG input was constructed from known RGBA bytes with Up filtering and zlib. WebP matched the upstream reference PNG decoded independently. Both image timings include decoder construction and reading one frame into a preallocated buffer.

**Why the native timings are flat.** LLVM already handled the large vector loops. The PNG, WebP and XOR benchmark links contained no BP or PM symbols. The PNG link did contain earlier-stage leaves. The fxread and mask links carried one BP leaf each, but the large inputs ran through LLVM’s existing vector path. For example, the fxread loop has 128-byte and 16-byte vector paths ahead of the matched scalar tail, while the BP call requires at least 32 bytes. The measured profiles confirm no BP calls on the corresponding vectorized workloads. A surviving symbol alone gives no evidence of a speedup.

### Scalar controls and pass interaction

The unvectorized PNG build above used `-Cno-vectorize-loops -Cno-vectorize-slp` in all arms. PixelMath found two wrapping subtract and two average-subtract sites in `filter_internal` and one wrapping add in `unfilter`. Only `__pare_pm_scan_add_wrap_86847baed469` survived in the decoder. This result applies to the scalar comparison. The optimized native decoder already took about 50 µs.

For the next two rows, all arms additionally used `-Cllvm-args=-unroll-runtime=false` to expose the scalar loop. The last two columns are pass-selection controls. BP allowed means AUTO with CEGIS Vec disabled. PM allowed means AUTO with CEGIS Vec and BitPack both disabled. Other passes remained enabled.

| Workload | Native → roundtrip → AUTO (µs) | AUTO | BP allowed (µs, ratio) | PM allowed (µs, ratio) |
|---|---:|---:|---:|---:|
| fxread, 364 calls | 28.1103 → 27.9238 → 27.0167 | 1.0415× | 12.8968 (2.1925×) | 28.8988 (0.9733×) |
| Mask, 970 calls | 10.6057 → 10.6101 → 2.0361 | 5.1845× | 0.7436 (14.2075×) | 5.9975 (1.7762×) |

CEGIS `lane_map` won both scalar headers in the requested AUTO ordering. Turning CEGIS off exposed both forward affine bit permutations to BP. Turning BP off too exposed the mask to PM. The remaining fxread arm missed PM and slowed down. In the actual upstream API, reversal and complementation are separate operations. The BP match is the forward complement. The independent reversed-byte Rust control `e2e_revcomp_2bit` reaches the BP reverse permutation directly, including when all five passes run in one module. These measurements leave room for future cost-based selection between matching passes.

### Callgrind Ir

Valgrind 3.22 stopped on native GFNI or VPCLMUL instructions in fxread, WebP and PNG. The table uses complete matched rebuilds for every arm with `-Ctarget-cpu=x86-64-v3 -Ctarget-feature=+avx2,+bmi1,+bmi2,+popcnt,+pclmulqdq`. Explicit features also expose the enabled ISA in function attributes. The v3 BP path uses AVX2. Native-CPU wall times above retain GFNI. All v3 program outputs matched the native-CPU results.

CPU 0 ran `valgrind --tool=callgrind --collect-atstart=no --toggle-collect=work` for one call. Counts include callees, exclude setup and use the untruncated Ir summary. Each scalar row follows the same vectorization and unrolling choices as its timing row.

| Workload | Native → roundtrip → AUTO Ir | BP allowed | PM allowed |
|---|---:|---:|---:|
| fxread | 22,112 → 22,112 → 22,112 | | |
| Mask | 5,661 → 5,661 → 5,663 | | |
| ndarray | 6,137 → 6,137 → 6,137 | | |
| PNG Up | 1,261,877 → 1,261,877 → 1,262,682 | | |
| WebP | 28,917,370 → 28,922,753 → 28,917,370 | | |
| Scalar PNG Up | 1,844,737 → 1,844,737 → 1,286,580 | | |
| Scalar fxread | 852,027 → 852,027 → 820,944 | 284,764 | 852,027 |
| Scalar mask | 262,161 → 262,161 → 67,626 | 22,574 | 98,345 |

Callgrind recorded 255 calls to the PM add leaf for the 256-row scalar PNG frame. For scalar fxread and mask it recorded CEGIS in AUTO and a BP call with CEGIS disabled. With both earlier candidates disabled the mask profile entered the PM affine leaf.

## Pixel fixtures and cost gate

The new gate checks vector types in the candidate block and follows `llvm.loop.isvectorized` metadata to scalar remainders. It does not blacklist functions containing unrelated vector code. The normal optimized build of the six Rust fixtures had zero PM sites. All three resulting executables had SHA-256 `e9fa4b8b6597f68f43a72bd3467c36a68e82b01320bfbeb3c92c4c35dc501c09`. The 0.9812× RGB gray timing below is run-to-run variation on the same file. This gate deliberately also leaves potentially profitable vectorized loops alone.

With both LLVM vectorizers disabled in every arm all six fixtures had audited PM leaves. They won 22/22 scalar pairs each. The IDCT uses the supported eight-point fixed-point row on both axes of 1,024 blocks with an intermediate transpose. The compiler lifted the row, so this measurement includes the Rust transpose and repeated calls. It makes no claim of automatic fusion into a single two-dimensional leaf. Other fixtures process 65,536 pixels or, for average subtraction, 65,536 output bytes. Full results matched the native scalar and native vectorized runs.

| Rust fixture | Scalar native → roundtrip → AUTO (µs) | Paired | Vectorized native → roundtrip → AUTO (µs) | Paired |
|---|---:|---:|---:|---:|
| `ycbcr_rgb` | 82.2448 → 81.0750 → 14.5762 | 5.6997× | 16.3840 → 16.2177 → 16.6007 | 0.9976× |
| `rgba_bgra` | 27.8664 → 28.0080 → 4.3262 | 6.4538× | 9.1437 → 9.4801 → 8.9780 | 1.0001× |
| `alpha_premul` | 71.4599 → 71.4246 → 11.0442 | 6.4681× | 16.8957 → 16.9125 → 16.9713 | 0.9934× |
| `png_avg_sub` | 15.5429 → 15.5527 → 1.9181 | 8.0477× | 1.9211 → 1.9082 → 1.9655 | 0.9956× |
| `idct_8x8` | 116.9956 → 118.3687 → 45.0185 | 2.6194× | 55.6275 → 56.0482 → 55.7840 | 1.0053× |
| `rgb_gray` | 39.1558 → 38.9186 → 7.7171 | 4.9387× | 6.3426 → 6.4055 → 6.4432 | 0.9812× |

## Local gates and reproducibility

| Gate | Result |
|---|---|
| `cargo fmt --check` | Passed |
| `cargo clippy --locked --all-targets -- -D warnings` | Passed |
| `cargo test --locked` | 10 tests and 1 doctest passed |
| `./target/release/pare-fast --verify-all` | 85/85 embedded certificates, zero axioms |
| `python tools/test_pare_iter15_driver_e2e.py -v` | 43/43, including 41 live cases and two solver failure controls |
| `python tools/test_pare_mathsynth_driver_e2e.py -v` | 48/48 |
| `python tools/test_pare_cegis_vec_e2e.py -v` | 56/56 |
| `python tools/test_pare_loopsynth_e2e.py -v` | 34/34 |
| Additional package suites | BitPack 28/28, PixelMath 30/30 |

The new runtime matrix uses separately compiled native libraries, compares whole buffers and validating return indices at 18 lengths, and checks real ELF symbols against the lock. It covers shifted aliasing, in-place operation, early rejection, CPU feature fallback, both standalone switches, individual opt-outs, three-crate Cargo, both LTO modes, unchanged archives and roundtrip digest stability. Tamper tests modify a finished ELF between the linker and audit. Cache tests corrupt individual entries and seed stale output files. Each failure test requires the executable and lock to be absent.

Native solver instability was observed during development. An early LoopSynth ThinLTO run lost a query worker. A standalone PixelMath check crashed inside the native solver before the isolation change. A supplemental PixelMath package run aborted inside its direct Bitwuzla/CaDiCaL check under load. An auxiliary PixelMath cache warm-up also failed closed after two solver crashes. The live wrapper subsequently certified that kernel. All five repeated standalone PixelMath links passed after isolation. The completed suite reruns are reported above. No failing solver result was accepted as a proof. The underlying solver library and the separate package-level direct checks were outside this change. Solver reliability under load remains a limitation.

Local evidence is in `/tmp/pare-w2a-wiring` on `ml-workstation`. `timings.json` contains the exact commands, repetitions, output hashes and all raw round times. `bench/src/bin/` and `pixbench/` hold the harnesses. `logs/` holds Cargo and suite logs, `verified/` holds Cargo outputs and locks, `revs.json` holds the 50 revisions and `callgrind/` holds profiles. `checktrain.py` independently compares `nm` names, binary and symbol byte hashes, and 32-byte alignment. After the final proof hardening, a separate replay checked 25 BP and PM leaf occurrences across these binaries against their saved locks. The local archive `evidence.tar.gz` includes the harnesses, logs, profiles, raw times and build records (SHA-256 `3e22004df50eb8317e18425e7ee4bbefd0af1d82f4af6014e10d239d331b1f59`). Scratch files are local and may expire. The results are from this workstation.

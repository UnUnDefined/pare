# Iter 15 Wave 2b · CodecOpt in the live LLVM driver

21 December 2026 · Base `8c941c5614fab561bfffc821043f3b58fec91529` · `feat/iter15-w2b-wire-codecopt`

**All six Train projects passed 297 tests, with 7 ignored and 0 failed.** An independent check matched 45 of 45 wrapper-produced ELF locks and all 171 linked leaf occurrences. No module fell back. All 50 Train checkouts stayed clean.

**Run-heavy bzip2 decode went from 3.94914 ms to 3.52956 ms (1.1261× paired).** AUTO won 22 of 22 rounds. Cargo used the locked fastq-rs dependency directly. No archive swapping or custom linker replay was involved. This reproduces the direction of Track 4’s 1.183× result at a smaller magnitude. The two runs used different build paths, so their difference cannot be attributed to wrapper overhead.

## Integration

`PARE_CODEC_OPT=1` supplies the wrapper's enabled and IR-mode defaults. Explicit global overrides still win. In `PARE_AUTO=1`, SIMD and the optional BCE and InlineVec stages precede CEGIS Vec → LoopSynth → MathSynth → CodecOpt → BitPack → PixelMath. The driver uses defaults for the six switches so `PARE_CODEC_OPT=0` disables only that pass. Explicit plans and roundtrip bypass synthesis.

- MathSynth must run first because it declines modules containing `__pare_ms_`. CodecOpt may emit CRC calls from a fused copy or fill. Both passes can use the same CRC. Already rewritten loop headers remain reserved, including their scalar fallback paths.
- Saved rustc bitcode can omit the entry label. A live rlib initially missed all ten fixture functions. The lifter now recovers the implicit slot just before the first numbered result or block. The same module produced nine verified sites. The original object stays in the archive when the CGU has no hit.
- The driver certifies the lifted specs before publishing translated IR. Only a successful verified compile contributes leaves. CodecOpt delegates CRC certification to MathSynth even when MathSynth discovery is off. The driver groups CRCs by symbol across passes and CGUs, rejects conflicting specs and embeds them once in `pare_mathsynth_embedded.o`. Copy leaves go into `pare_codec_opt_embedded.o`. Both emitters read back the hidden weak 32-byte-aligned COMDAT sections.
- The module report ties the site, obligations, transcript, proofs, IR hashes and object digests to that build. A CRC-only CodecOpt hit records the MathSynth object digest. The final consumer runs both ELF verifiers by symbol family, including on transitive hits with discovery disabled. Each surviving leaf has a byte range, digest and matching proof in `.pare-lock.json`. Invalid proofs abort even outside strict mode. Failed links and audits remove the executable and stale lock.
- The proof implementation and certificate seals are unchanged. The cold run recorded **13,364 AVX2 and 7,447 SSSE3 combined queries**, all UNSAT in both solvers. Subtracting the 50 bounded queries per variant leaves 13,314 and 7,397. The AVX2 inductive count is one below the [Track 4 report](iter15_t4_codec_opt_report.md). The run did not establish why. The checked 1,888 B and 1,600 B kernels have 110 and 68 axiom-free AnTT decode statements. Execution still relies on the decoded-machine model and its obligations. The copy contract includes a non-wrapping span with `dist + len <= UINT64_MAX` and an image disjoint from the destination.

## Upstream verification

WSL2 `ml-workstation`, Intel Core i9-14900K, x86-64 Linux, `nightly-2026-08-15` (rustc `d453bdd8f`, LLVM 23.1.0), Python 3.12.16, Bitwuzla 0.11.1 and Z3 4.16.0. The two supplied Train directories held 41 checkouts. I restored the missing nine at the [pinned Train revisions](train25-ir-discovery.md) in scratch, including image-png. Before and after, Git reported the same 50 revisions and zero dirty paths, counting untracked files.

All tests used scratch exports of the tracked sources, the supplied Cargo locks where present and fresh external targets. `R` is this worktree, `W` is the scratch root and `name` identifies the project. For a shared cache with an isolated key, export the matching `PARE_CODEC_OPT_KEY` before the build. There was no crate allowlist.

```bash
RUSTC_WRAPPER="$R/target/release/pare-rustc" PARE_ROOT="$R" \
  PARE_AUTO=1 PARE_STRICT=1 PARE_CACHE="$W/cache" \
  RUSTFLAGS="-Ctarget-cpu=native" CARGO_TARGET_DIR="$W/final/$name" \
  cargo test --release --offline -j4
```

| Project | Revision | Passed | Ignored | Failed | CGUs | CodecOpt sites | ELFs | Copy leaves | Math leaves | All leaves |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fastq-rs | `4b510b22304c` | 17 | 0 | 0 | 348 | 4 | 6 | 0 | 4 | 10 |
| exrs | `9a7e27a88ff4` | 126 | 5 | 0 | 53 | 19 | 25 | 16 | 4 | 82 |
| yazi | `e5af2b6218ad` | 16 | 0 | 0 | 6 | 0 | 1 | 0 | 0 | 0 |
| fdeflate | `a13ea986916c` | 18 | 0 | 0 | 28 | 0 | 1 | 0 | 0 | 2 |
| rust-snappy | `29fcab53647b` | 2 | 1 | 0 | 7 | 0 | 4 | 0 | 3 | 3 |
| image-png | `6f79aaacd121` | 118 | 1 | 0 | 273 | 17 | 8 | 4 | 8 | 74 |
| **Total** | | **297** | **7** | **0** | **715** | **40** | **45** | **20** | **19** | **171** |

Test counts include Cargo doctests. ELF counts cover wrapper locks, including examples. Rustdoc ran normally. Each occurrence is counted once per ELF. A separate `readelf` pass checked the complete symbol set, visibility, executable segment file offsets, alignment, lengths, leaf hashes and binary hashes. It re-synthesized each copy and math leaf for a byte comparison. The other 132 occurrences comprised 47 CEGIS Vec, 33 LoopSynth and 52 static leaves.

All 40 default-build CodecOpt sites were copy loops. The exrs fat-LTO links included 16 sites in zune-inflate 0.2.55. A site or linked symbol alone says nothing about how often that loop runs. Default fastq-rs split libbz2-rs-sys across four CGUs and the decoder saw an external CRC table, which the lifter correctly refused. A **separate** clean `CARGO_PROFILE_RELEASE_CODEGEN_UNITS=1` fastq-rs run passed 17 tests, 6 ELF audits and 14 leaf checks. It exposed the normal-order run CRC in the decoder and retained the resulting leaf in four examples. These counts are separate from the table.

Two scratch environment issues surfaced before the clean rerun. The PNG text doctest writes `target/text_chunk.png`, so its source export needs an empty `target/` even with an external build directory. The EXR damaged-file test returned `EINVAL` on ext4. The identical test executable passed on a byte-for-byte copy of the fixtures on tmpfs. The full rerun used that tmpfs source export with its build directory on disk. No fixtures, tests or upstream source files were edited or filtered.

## Paired CPU-0 timings

Three independent Cargo release targets used one CGU, default vectorization and `-Ctarget-cpu=native`. Native used stock rustc. Roundtrip set `PARE_AUTO=1 PARE_ROUNDTRIP=1`. AUTO set `PARE_AUTO=1`. Both wrapped arms used the live `RUSTC_WRAPPER` with strict mode. Cargo built the dependency and linked each executable directly. The native and roundtrip executable hashes matched exactly for both programs. All six wrapped benchmark links, including the separate control below, passed independent ELF checks.

Each workload ran 22 matched rounds under `taskset -c 0`. A seeded shuffle (152) chose the order for the first round of each pair and the second round reversed it. Rust `Instant` measured elapsed time inside the process. Setup, warm-up and full output comparisons were outside the timer. Decoder status and length checks ran inside each timed iteration. Each arm did the same work. Times are medians per call. Multipliers are medians of within-round ratios, so they can differ slightly from ratios of printed times. Wins count AUTO times below native.

| Operation | Calls/round | Native → roundtrip → AUTO | Native / roundtrip | Roundtrip / AUTO | Native / AUTO | Wins |
|---|---:|---:|---:|---:|---:|---:|
| Bzip2, 1 MiB | 12 | 3.94914 → 3.97742 → 3.52956 ms | 0.9991× | 1.1293× | **1.1261×** | 22/22 |
| Copy d=1, 256 B | 524,288 | 196.057 → 195.705 → 4.121 ns | 0.9984× | 47.5444× | **47.4274×** | 22/22 |
| Copy d=3, 256 B | 524,288 | 73.201 → 73.080 → 7.300 ns | 1.0008× | 10.0034× | **9.9877×** | 22/22 |
| Copy d=8, 256 B | 524,288 | 33.945 → 33.810 → 3.791 ns | 1.0025× | 8.9628× | **8.9860×** | 22/22 |
| Copy d=32, 256 B | 524,288 | 23.754 → 23.493 → 3.403 ns | 1.0033× | 6.8745× | **6.9002×** | 22/22 |
| Run + CRC, 256 B | 524,288 | 337.837 → 338.955 → 6.142 ns | 1.0008× | 54.7561× | **54.7234×** | 22/22 |
| Copy d=1, 4096 B | 65,536 | 3601.307 → 3594.507 → 39.054 ns | 1.0042× | 92.2117× | **91.8524×** | 22/22 |
| Copy d=3, 4096 B | 65,536 | 1260.304 → 1265.710 → 44.753 ns | 0.9980× | 28.2326× | **28.2287×** | 22/22 |
| Copy d=8, 4096 B | 65,536 | 544.361 → 545.419 → 39.097 ns | 0.9975× | 13.9963× | **13.9328×** | 22/22 |
| Copy d=32, 4096 B | 65,536 | 370.498 → 371.192 → 141.292 ns | 0.9989× | 2.6210× | **2.6224×** | 22/22 |
| Run + CRC, 4096 B | 65,536 | 5838.796 → 5837.415 → 68.951 ns | 1.0008× | 85.1368× | **85.1177×** | 22/22 |

The decoder used `libbz2-rs-sys 0.2.8` with the same registry checksum and `rust-allocator` feature as the fastq-rs lock and dependency graph. Input came from `pare_x86_codec_opt.real_bench.texts(1)["runs"]`, 1,048,576 bytes compressed by Python `bz2.compress` at level 9 to 32,562 bytes. Each process warmed up twice, checked return codes and lengths, decoded into a reusable buffer and compared the full output with the original. The match-copy oracle used the initial history modulo the distance. The fill oracle used byte `0xf4`, starting CRC `0x82ab59c1` and an independent bit-at-a-time MSB-first recurrence. Each loop process warmed up 1,024 times and checked the full buffer and CRC where applicable.

### Attribution

The live library report shows an eight-byte unroll and 11 site obligations for the fill followed by a normal-order CRC (`B2'`). The final decoder contains both `__pare_ms_crc32_norm_04c11db7_128` and `__pare_prefix_sum_u32`. A separate GDB run counted 5,589 CRC calls over 1,027,128 bytes and three prefix sums across three decodes. That averages 1,863 CRC calls and 342,376 bytes per decode, about 184 bytes per call. No debugger ran during timing.

A separate 22-round paired control kept AUTO enabled and disabled only CodecOpt. The prefix sum remained linked. Re-enabling CodecOpt took decode from 3.89310 ms to 3.50637 ms (1.1119×, 22/22 wins). This isolates the contribution of the codec change within AUTO. The loop benchmark with CodecOpt off matched the native binary byte for byte.

## Gates and evidence

All local gates passed. The 247 Python tests include 25 added live cases. The 19 rewriter and hygiene checks ran again after the implicit entry change and passed. The Rust tests include the new switch and override unit test.

| Command | Result |
|---|---:|
| `cargo fmt --check` | pass |
| `cargo clippy --locked --all-targets -- -D warnings` | pass |
| `cargo test --locked` | 12 passed |
| `./target/release/pare-fast --verify-all` | 85/85 |
| `python3 tools/test_pare_iter15_driver_e2e.py` | 68/68 |
| `python3 tools/test_pare_mathsynth_driver_e2e.py` | 48/48 |
| `python3 tools/test_pare_cegis_vec_e2e.py` | 56/56 |
| `python3 tools/test_pare_loopsynth_e2e.py` | 34/34 |
| `python3 tools/test_pare_x86_codec_opt.py` | 41/41 |

The live suite checks both protected boundaries for each of 10 distances and 258 lengths, yielding 5,160 cases per ISA and 10,320 total. The four fused cases check reflected IEEE and normal MSB-first copying and filling, including overlapping, in-place and disjoint buffers. The suite also checks SSSE3 selection and refusal, six-stage IR digest continuity in ordinary, thin and fat LTO builds, shared CRC definitions before COMDAT folding, a three-crate Cargo consumer, native object identity in both untouched and mixed archives, opt-outs, and rejection of missing proof infrastructure, corrupted caches and ELF mutations in both namespaces. The cold suite used a private key outside its cache. Live tests reused authenticated entries with that key. Corruption tests used isolated copies.

The local evidence bundle `target/w2b/codec-evidence.zip` contains the Cargo benchmark project, exact inputs, raw per-round nanoseconds, build and profiling logs, audit script, locks, test logs and Train revision checks. It is a local build artifact. From the extracted `bench` directory, build the four named targets as in `rebuild.sh`, then run `taskset -c 0 python3 timing.py`. The timing script checks each wrapped executable against its lock and requires the native and roundtrip binaries to match.

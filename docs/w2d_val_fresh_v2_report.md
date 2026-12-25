# Wave 2D-Astra | Val-Fresh v2 admission

**28 of 28 admitted on 2026-12-25. Zero EVIS looks.** The frozen split covers 17 Rust, 9 C and 2 C++ workloads in 11 domains. Each domain has one to three workloads. The C/C++ share is 39.3%. Plain times ranged from 0.492 to 5.890 ms. The lowest own-library instruction share was 51.71% and the highest allocator share was 13.92%.

The [manifest](../tools/evis_bench/val_fresh_v2_manifest.json) uses `evis.val_fresh.v1`. Its SHA-256 is `ca6296071a9deb96f815a4b4cbfd24e562eac843bf462474a7a02781ac5247b1`. All 20 harness files are pinned. The [runner](../tools/evis_bench/val_fresh_v2.py) loads a private instance of the unmodified v1 module. It reuses the build cache machinery, Callgrind attribution, clock, linker and freeze procedure. Its independent cache is `~/.cache/evis-val-fresh-v2`.

## Selection and overlap

- **One preselected substitution** occurred in row 15. Linfa K-means ran substantial work on a Rayon worker outside the measured thread. Single-threaded DBSCAN reached 32.49% own Ir with a ball tree and 21.33% with a linear neighborhood search, even crediting both Linfa crates. The 50% gate held. The backup `kurbo` fits cubic Bézier curves to eight noisy sensor traces by matching area and moments in the numerical statistics domain. It reached 58.20% with only `kurbo` credited.
- Plain calibration reduced the Poisson grid to 16 × 16 and the ray batch to 900, increased the Bliss torus to 48 × 48 and used full-size UDP traffic. ML-KEM-512 uses the library's decapsulation API on 60 valid deterministic fixtures, with key generation, encapsulation and result checks outside the timed region. Every admitted Rust row credits just its named crate.
- **Zero matches across 124 open workload labels.** The [tests](../tools/test_evis_val_fresh_v2.py) use the open `corpus_tiers.json` (25 train, 28 val, 31 val2), `train_cc_manifest.json` (12) and `val_fresh_manifest.json` (28). To cover renamed crates, the tests also pin the 64 source directory names and Cargo aliases from the three open Dev-84 cache exports and their dependency trees. They check normalized names, suffix variants, credited libraries and available source hashes. This measures overlap in selected libraries. Shared transitive dependencies are possible.
- All candidate downloads succeeded after resolving release locations and pinning compatible dependency versions. Cargo locks registry checksums. C and C++ use SHA-256-pinned upstream archives, including the QuickJS release tarball and the Bliss source mirror. The Vorbis input is a generated 48 kHz stereo sweep and noise fixture. The drivers use no external music.
- There are no standalone hash or CRC workloads. A source scan of the selected libraries found AVX2 markers only in the PCRE2 JIT SIMD header. PCRE2 uses the generic configuration with JIT off and the driver verifies that at startup. Mbed TLS uses a minimal software configuration without assembly. SpeexDSP uses the scalar resampler. Brotli uses its portable C sources with `-DBROTLI_BUILD_PORTABLE`. No measured source stack matched AVX2, the PCRE2 JIT SIMD header, or the Rust `wide` and `safe_arch` paths in the plain profile audit. This check allows compiler-generated vector instructions.

## Measurement and blindness

The host was an Intel Core i9-14900K under WSL2 `ml-workstation`. Rust used nightly-2026-08-15 (rustc 1.99.0-nightly, d453bdd8f), opt-level 3, one codegen unit and native CPU targeting. Clang 23.1.0 used `-O3 -march=native -ffunction-sections` for both timing and profiling. The linker was LLD 23.1.0.

Valgrind 3.22 could not decode a native GFNI instruction during Rust setup. Only the Rust Callgrind build uses v1's feature exclusions for GFNI, AVX-VNNI, VPCLMULQDQ and SHA. Both profiles add line tables and keep the v1 link settings for attribution. The clock uses fully native plain builds. Ir counts instructions inside each `work_NAME` boundary. The gates are ≥50% own Ir, ≤20% allocator Ir and 0.2–15 ms inclusive.

The runner linked one shared Rust image and eleven C/C++ images with `--shuffle-sections=.text*=SEED` for seeds 1–24. All **288 linked images** were distinct within their program. All **672 workload/layout checks** matched the unshuffled native outputs. Repeated native calls, including a three-repetition process, agreed with Callgrind. A second admission pass reproduced all 28 checksums and all instruction counts. The times below are v1's seven-sample plain admission measurements. No speedup was measured.

The runner accepts only a full plain freeze. It disables the scoring and plugin entry points, uses a plain Cargo wrapper and refuses an already scored cache. The v2 ledger contained zero bytes. No v2 build recorded changes or EVIS messages, and no EVIS lock files were present. No v2 input went through an EVIS wrapper, plugin, contract extractor, survey or planner. The unrelated regression suites ran on their own fixtures. The closed splits and the forbidden benchmark directory stayed outside the work.

| Row | Workload | Lang | Plain ms | Own % | Alloc % | Plain Ir | Checksum |
|---:|---|---|---:|---:|---:|---:|---|
| 1 | `sucds_index` | Rust | 0.952 | 93.84 | 0.00 | 16,245,820 | `91c56f13970b0d60` |
| 2 | `bitstream_fields` | Rust | 1.146 | 78.95 | 0.01 | 12,118,943 | `04ae1a27e0a86253` |
| 3 | `rax_routes` | C | 3.456 | 98.11 | 0.00 | 18,561,945 | `a5ec448c58d5adec` |
| 4 | `parry_queries` | Rust | 5.890 | 53.16 | 9.10 | 80,001,114 | `ccc6051c6cf8b56e` |
| 5 | `sprs_poisson` | Rust | 3.340 | 97.72 | 1.94 | 84,742,026 | `dcc3cfca6b75bdc9` |
| 6 | `chipmunk_stack` | C | 2.829 | 97.77 | 1.19 | 34,037,908 | `9bf29f1a494aba9c` |
| 7 | `microlp_capacity` | Rust | 3.702 | 93.26 | 2.36 | 50,810,981 | `06e5d257f918c981` |
| 8 | `varisat_queens` | Rust | 0.492 | 81.20 | 6.29 | 8,903,466 | `494e1224aed0a83d` |
| 9 | `bliss_torus` | C++ | 0.896 | 97.05 | 0.22 | 16,709,979 | `4b87f855b851b817` |
| 10 | `glidesort_events` | Rust | 0.930 | 99.53 | 0.00 | 17,889,867 | `2b388f99a6c95851` |
| 11 | `vergesort_runs` | C++ | 1.292 | 99.98 | 0.00 | 14,931,104 | `a04a212582618f64` |
| 12 | `fancy_repeats` | Rust | 1.250 | 52.67 | 13.92 | 31,544,368 | `9aeeb4e259ed6788` |
| 13 | `strsim_labels` | Rust | 0.668 | 96.16 | 1.17 | 16,155,095 | `7e2b4dd528516f4a` |
| 14 | `pcre2_paths` | C | 0.505 | 90.12 | 0.00 | 12,511,049 | `3395e01944ed7b17` |
| 15 | `kurbo_fit` | Rust | 4.527 | 58.20 | 0.05 | 60,620,341 | `6c122cc2b80a2d78` |
| 16 | `fann_train` | C | 0.644 | 99.09 | 0.07 | 18,871,017 | `23d3d27a48eee598` |
| 17 | `rhai_eval` | Rust | 1.111 | 84.03 | 0.07 | 20,783,903 | `6ca074dafbd7a63f` |
| 18 | `naga_shaders` | Rust | 0.838 | 69.40 | 11.27 | 17,243,023 | `de89cf64005f45fb` |
| 19 | `quickjs_vm` | C | 0.989 | 99.79 | 0.15 | 25,550,725 | `2e8242bd047464d1` |
| 20 | `mlkem_roundtrip` | Rust | 1.071 | 51.71 | 0.00 | 28,916,637 | `6a215e3e0de98fb8` |
| 21 | `bls_curve` | Rust | 1.847 | 98.90 | 0.00 | 34,929,254 | `c02c39ac0bdce22a` |
| 22 | `mbedtls_verify` | C | 1.023 | 95.31 | 2.53 | 20,970,870 | `c2a41b4a68179b0b` |
| 23 | `fundsp_filter` | Rust | 3.032 | 57.57 | 0.04 | 37,862,120 | `6b4d7177f45696fb` |
| 24 | `lewton_decode` | Rust | 1.650 | 85.51 | 10.34 | 36,140,713 | `7c20f496ef6d9d21` |
| 25 | `speexdsp_resample` | C | 2.245 | 100.00 | 0.00 | 42,936,979 | `434c8a9f793b321a` |
| 26 | `etherparse_frames` | Rust | 2.014 | 66.29 | 0.00 | 40,861,431 | `23c927b48566f692` |
| 27 | `mpack_rpc` | C | 0.503 | 88.66 | 0.00 | 10,301,916 | `03c2ce1529d26973` |
| 28 | `brotli_tiles` | C | 1.709 | 95.09 | 0.07 | 31,373,862 | `eaf2de384e6b7d75` |

## Regression and verification record

Worktree `feat/w2d-val-fresh-v2` started at `86db0d9f9a00f9cf6f0dc721f0723fcc951622e0`. Commands ran in WSL with the pinned toolchain and the slot gate. Tests used two slots. Downloads and the plain freeze used four.

| Check | Result |
|---|---|
| `test_pare_opt_hints.py` | 38/38 passed, including the unified refusal prefix, missing-file reason, no applied hints and byte equality |
| `test_pare_clang.py` | 19/19 passed. The module mismatch now uses a matching symbol, another module's fingerprint, a structured `EVIS_LOG` skip and unchanged IR |
| `test_evis_dev84.py` | 37/37 eligible tests passed. 18 tests requiring the restricted benchmark directory were excluded |
| `evis_test.py --list` and `--fast --list` | 93 suites in each, including all seven Wave 1 suites and v2. No stale entries. The full tier runs every class |
| `val_fresh_v2.py --plain-only --freeze --workers 4` | 28/28 passed. All layout hashes and outputs checked |
| `test_evis_val_fresh_v2.py` | 10/10 passed, including duplicate-layout and changed-output rejection |
| `test_imports.py` | Both checks passed. Syntax for 281 files and isolated imports for 228 modules |

The hints suite imports two benchmark helpers at module load. To keep the restricted directory closed, an in-memory launcher reserved those module names and provided only `TRIPLE=x86_64-unknown-linux-gnu` and `FLAGS=-Copt-level=3 -Ctarget-cpu=native -Ccodegen-units=1 --cap-lints=allow` to the Cargo helper. All 38 test bodies ran with their real compiler and verifier. The Dev-84 subset covered Runner, Shards, Numbers, Entries, seven standalone Seeding tests, the catalog source-name check and argument validation. Import verification pruned restricted paths before traversal, excluded the import runner itself and 52 modules with direct or transitive imports of the restricted helpers, and guarded filesystem access in child interpreters. The seven Wave 1 registrations were checked by discovery.

To verify the existing freeze without rebuilding, run the following from the worktree in the specified WSL distro.

```bash
export RUSTUP_TOOLCHAIN=nightly-2026-08-15
python=/home/micah/envs/simd-bridge/bin/python3
"$python" -B tools/evis_slot.py --slots 2 -- "$python" -B tools/test_evis_val_fresh_v2.py -v
```

The admission invocation below rewrites measurements. It is valid only while the ledger is empty.

```bash
"$python" -B tools/evis_slot.py --slots 4 -- "$python" -B tools/evis_bench/val_fresh_v2.py --plain-only --freeze --workers 4
```

# Wave 3 · Fresh Validation v3

**28 of 28 workloads passed plain admission on 2026-12-25.** All 672 shuffled runs matched the frozen checksums. The private ledger contained zero bytes and zero looks.

The roster covers 11 domains with two or three workloads each. It contains 17 Rust, 9 C and 2 C++ libraries, giving C/C++ a 39.3% share. There are no standalone hash or CRC benchmarks.

| Gate | Required | Observed |
|---|---:|---:|
| Overlap with 152 open workloads | 0 | 0 |
| Minimum own-library Ir | ≥ 50% | 64.50% · hickory-proto |
| Maximum allocator Ir | ≤ 20% | 8.70% · dlx-rs |
| Native milliseconds per call | 0.2–15.0 | 0.407–6.220 |
| Distinct layouts per program | 24 | 24 |
| Matching workload results | 672 | 672 |

## Frozen roster

The [manifest](../tools/evis_bench/val_fresh_v3_manifest.json) records the exact input descriptions, upstream pins, toolchain, instruction attribution and harness hashes. Ir counts instructions collected inside each `work_NAME` function. The two percentages give the share in the named library and the inclusive allocator share. Setup, state reset and output digests run outside that boundary.

| Domain | Workload | Library and pin | Lang | Ir (M) | Own % | Alloc % | ms | Checksum |
|---|---|---|---|---:|---:|---:|---:|---|
| Columnar / Bitmaps / Indexing | `yada_catalog` | yada `0.7.0` | Rust | 13.90 | 98.11 | 0.00 | 0.804 | `d6e172913e282109` |
| Columnar / Bitmaps / Indexing | `rsdict_positions` | rsdict `0.0.8` | Rust | 9.30 | 98.28 | 0.00 | 0.729 | `d178b0cb4d7906a0` |
| Columnar / Bitmaps / Indexing | `cbitset_pairs` | cbitset `5abfc03` | C | 7.95 | 99.87 | 0.00 | 0.981 | `7da0e8fa74eed9eb` |
| Stencils / PDE / Physics | `delaunator_mesh` | delaunator `1.1.0` | Rust | 12.30 | 81.43 | 1.11 | 0.930 | `e021e0ecf2f81d5e` |
| Stencils / PDE / Physics | `sweeping_field` | fast-sweeping `0.1.0` | Rust | 12.29 | 100.00 | 0.00 | 1.365 | `0b9a29dba393d1e5` |
| Stencils / PDE / Physics | `qhull_cloud` | qhull `v8.0.2` | C | 12.75 | 98.11 | 0.92 | 0.893 | `9606151541671bc8` |
| Graph / Combinatorial | `batsat_pigeons` | batsat `0.6.0` | Rust | 31.95 | 94.58 | 0.45 | 2.946 | `df8ad7fae065d48c` |
| Graph / Combinatorial | `dlx_boards` | dlx-rs `1.3.0` | Rust | 13.07 | 87.76 | 8.70 | 0.618 | `1a714916a5d4661b` |
| Graph / Combinatorial | `kissat_coloring` | kissat `rel-4.0.2` | C | 84.62 | 91.93 | 7.87 | 6.220 | `24a9292eb8633f96` |
| Sorting / Partitioning | `pdqsort_samples` | pdqsort `1.0.3` | Rust | 19.80 | 99.80 | 0.00 | 1.727 | `d1216a30c6e4fbdc` |
| Sorting / Partitioning | `fluxsort_keys` | fluxsort `93aac37` | C | 18.07 | 99.83 | 0.00 | 0.952 | `0cadf2c3f163e01f` |
| Regex / Fuzzy Match | `rapidfuzz_titles` | rapidfuzz `0.5.0` | Rust | 55.14 | 98.39 | 1.56 | 1.596 | `293da7a19122d367` |
| Regex / Fuzzy Match | `edlib_align` | edlib `v1.2.7` | C++ | 32.73 | 99.78 | 0.21 | 1.547 | `72f65a8a44205733` |
| ML / Numerical Stats | `kodama_clusters` | kodama `0.3.0` | Rust | 12.62 | 98.72 | 0.04 | 0.717 | `3705c310e320500c` |
| ML / Numerical Stats | `gbdt_inference` | gbdt `0.1.3` | Rust | 7.08 | 88.55 | 7.86 | 0.552 | `5e7de447a8697855` |
| ML / Numerical Stats | `liblinear_fit` | liblinear `v249` | C++ | 14.21 | 83.38 | 0.07 | 0.588 | `92e61e626d4e4448` |
| Bytecode VM / Parser | `wasmparser_ops` | wasmparser `0.240.0` | Rust | 12.59 | 78.54 | 0.00 | 1.080 | `f9128ca5ee00e289` |
| Bytecode VM / Parser | `piccolo_loops` | piccolo `0.3.3` | Rust | 11.18 | 96.86 | 0.00 | 0.407 | `6b01d8cb603b208a` |
| Bytecode VM / Parser | `duktape_series` | duktape `2.7.0` | C | 17.40 | 93.63 | 0.02 | 0.613 | `584462b4bb88f144` |
| ECC / Lattice / Bignum | `dalek_montgomery` | curve25519-dalek `4.1.3` | Rust | 23.48 | 94.50 | 0.00 | 1.050 | `8799cc0a7bfb83f8` |
| ECC / Lattice / Bignum | `secp256k1_sign` | libsecp256k1 `v0.6.0` | C | 17.96 | 99.80 | 0.00 | 0.747 | `b8d38eb386fbe4eb` |
| Audio / DSP | `alac_residuals` | alac `0.5.0` | Rust | 28.71 | 98.07 | 0.00 | 1.765 | `92aaa24405c0f256` |
| Audio / DSP | `biquad_cascade` | biquad `0.6.0` | Rust | 3.75 | 83.33 | 0.00 | 0.705 | `b5648be2161e17bf` |
| Audio / DSP | `gsm_speech` | libgsm `1.0.22` | C | 20.04 | 99.89 | 0.00 | 0.750 | `0ecab2fdd90d0d13` |
| Packet / Networking | `hickory_answers` | hickory-proto `0.26.4` | Rust | 12.80 | 64.50 | 4.25 | 0.689 | `e070946c4e982450` |
| Packet / Networking | `nghttp2_headers` | nghttp2 `v1.64.0` | C | 18.17 | 84.54 | 5.73 | 0.655 | `fe7773ee1dc1f207` |
| Image / Codec | `tiff_strips` | tiff `0.11.3` | Rust | 21.87 | 94.23 | 3.44 | 0.764 | `d55f473ede92c529` |
| Image / Codec | `xz_raster` | xz-embedded `52f2742` | C | 15.07 | 100.00 | 0.00 | 0.492 | `1f5765a35fefec67` |

## Selection and substitutions

The [runner](../tools/evis_bench/val_fresh_v3.py) reads only the four open manifests for comparison. It checks 84 Dev-84 labels in `corpus_tiers.json`, 12 train_cc rows and 28 rows apiece in Val-Fresh v1 and v2. Dev-84 labels omit some package names, so the check includes the public v2 audit's repository and Cargo aliases and the explicit `image-webp` exclusion. It normalizes case and punctuation, checks equality and underscore-delimited prefixes in both directions, and compares source SHA-256 values where available. The scope is workload names, upstream libraries, archive names and credited crates. Shared transitive dependencies receive no own-library credit. No other splits were consulted.

| Candidate or initial task | Decision and evidence |
|---|---|
| `image-webp`, `qoi`, `gif` | Excluded `image-webp` as directed. Dev-84 includes `qoi_decode`, `qoi_encode` and `image_gif`. Selected `tiff` with default features disabled and the built-in PackBits encoder. |
| `cadical`, `smoltcp` | Excluded the v1 libraries behind `cadical_cnf` and `smoltcp_frames`. Selected Kissat and hickory-proto. |
| `voracious_radix_sort` 2.1.13 | The source contains explicit AVX2 dispatch and vector kernels. Selected `pdqsort` 1.0.3. |
| `wavelet-matrix` 0.4.7 | Window quantiles reached only 7.80% own Ir. Switched to compressed bitmap selection in `rsdict` with optional SIMD off. |
| `sgp4` 2.4.0 | Orbit propagation reached only 21.18% own Ir. Switched to a four-direction distance-field stencil in `fast-sweeping`. |
| `jaq-core` 3.1.2 | Parsing filters yielded 48.56% own Ir and 39.39% allocator Ir. Switched to `wasmparser` decoding generated function bodies. |
| cbitset pairwise counts | Clang emitted GFNI for intersection counts. Valgrind 3.22 stopped with SIGILL. Kept cbitset and materialized inclusion and exclusion filters with union and difference. |
| libgsm encoder and packed decoder | The predictor contained AVX-VNNI instructions. The packed decoder hit SIGILL on GFNI. The final driver supplies unpacked RPE-LTP parameters to the upstream decoder and checksums all PCM output. |
| Kissat graph size | A regular 500-vertex planting took 0.031 ms. Randomized planted colors with lucky assignments disabled took 27.641 ms at 1,100 vertices and 14.412 ms at 224. The final 96-vertex graph leaves timing headroom. Every solution is checked for one color per vertex and distinct colors at both ends of every edge. |
| Input sizes near the lower limit | Expanded HPACK from 2,500 to 8,000 requests, TIFF from 512 to 1,024 rows, and the XZ raster from 512 KiB to 1 MiB. The initial times were 0.210, 0.325 and 0.238 ms respectively. |

Cbitset and biquad were selected directly from the indexing and DSP alternatives. No candidate was dropped for a compilation failure. The admission thresholds stayed fixed throughout.

## Build and verification

- The private v1 runner instance follows v2's plain-only design. Scoring, plugin lookup and plugin configuration raise immediately. The Cargo wrapper ignores inherited `VF_EVIS`. A nonempty ledger blocks a freeze. The final cache audit found only plain build metadata, with no plugin lock files, changes or messages.
- [Cargo.lock](../tools/evis_bench/val_fresh_v3_src/rust/Cargo.lock) pins Rust packages. [cc/sources.lock](../tools/evis_bench/val_fresh_v3_src/cc/sources.lock) pins each upstream C/C++ archive by SHA-256 and release or full commit URL. The runner verifies those pins against the manifest and keeps downloaded tarballs and extracted sources in the private cache.
- Both Rust builds selected `curve25519_dalek_backend="serial"`, confirmed in build-script output. The libsecp256k1 build uses its C field implementation with `USE_FORCE_WIDEMUL_INT128` and no `USE_ASM_X86_64`. Clang's native optimization flags are unchanged. The Rust line-table build uses the v2 Valgrind compatibility exclusions for GFNI, AVX-VNNI, VPCLMULQDQ and SHA.
- The freeze ran on an Intel Core i9-14900K under WSL2 with Rust nightly 2026-08-15, Clang and lld 23.1.0, and Valgrind 3.22.0. Native timings are the v2 low estimate over seven settled measurements. These timings describe this host.
- The 17 Rust workloads share one executable. Each C or C++ workload has its own. For lld seeds 1 through 24, the runner checks whole-file hashes and invokes each workload. An independent SHA-256 check of the ELF `.text` sections found 24 distinct code layouts for each of the 12 executables. The 288 images produced 672 matching results. Repeated native runs and Callgrind also agreed.
- The [11 hygiene tests](../tools/test_evis_val_fresh_v3.py) passed, including negative checks for overlap, archive drift, scoring requests, duplicate layouts and mismatched results. On the freeze host they also compare all cached observations against the manifest.

## Reproduction

Run from the worktree root. The freeze rewrites host-specific measurements after all gates pass. The tests can run offline without building workloads.

```bash
export RUSTUP_TOOLCHAIN=nightly-2026-08-15
py=/home/micah/envs/simd-bridge/bin/python3
"$py" -B tools/evis_slot.py --slots 2 -- "$py" -B tools/evis_bench/val_fresh_v3.py --plain-only --freeze --workers 2
"$py" -B tools/evis_slot.py --slots 2 -- "$py" -B tools/test_evis_val_fresh_v3.py -v
```

The freeze host retains the following files under `~/.cache/evis-val-fresh-v3/`.

- `ledger.jsonl` is empty.
- `layouts-9a97c4f6a2825d8526c60f29062ab343e877df3fd11fbe67218e6e775deb45c2.json` contains the ordered results for all 28 workloads.

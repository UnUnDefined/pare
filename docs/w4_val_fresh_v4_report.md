# Wave 4 · Fresh Validation v4

**All 28 workloads passed the plain freeze on 2026-12-25.** The roster has 17 Rust, 9 C and 2 C++ workloads. C and C++ together account for 39.3%. Six domains have three entries and five have two. There are no standalone hashes or CRCs.

**Sealed disjointness remains unverified.** No public blind guard was installed or supplied. The runner accepts an `EVIS_SEALED_GUARD` path to a custodian-provided `.sha256` file. The open audit found zero overlaps against 180 workloads on base `eacdb59`. The tests exercise the guard with synthetic digest sets and check that the open audit reads only public inputs. No sealed rosters were read or enumerated.

| Admission measure | Result |
|---|---:|
| Minimum own-library Ir | 53.35% |
| Maximum allocator Ir | 15.27% |
| Native time per timed call | 0.347–4.131 ms |
| Distinct shuffled images per program | 24/24 |
| Exact digest matches | 672/672 |
| Callgrind exits on illegal instructions | 0 |
| Handwritten x86 fast paths in measured library code | 0 |
| Plugin invocations and ledger entries | 0 |

The [manifest](../tools/evis_bench/val_fresh_v4_manifest.json) records exact source checksums, tool versions, the input harness snapshot and each output digest. The [plain runner](../tools/evis_bench/val_fresh_v4.py) used seeds 1 through 24 for each of 12 images, one shared Rust program and 11 C/C++ programs. It verified 24 distinct SHA-256 values per image. A separate ELF check also found 24 distinct `.text` sections per program. The local evidence file is `layouts-6df22be28919b8785315defa42df56a5560860c58a86f06eb5d94c517f979754.json`. All 15 [tests](../tools/test_evis_val_fresh_v4.py) passed, including ledger, layout, overlap and source-drift checks.

A separate native check under the two-slot gate ran nine warmed samples per workload on guest CPU 0. All 28 medians were within the gate, from 0.345 to 3.996 ms. The 252 samples ranged from 0.336 to 4.154 ms. A few individual samples varied under shared load. The sanity column gives the median in milliseconds. These medians do not replace the freeze estimator.

## Plain admission results

| Workload | Library | Language | Domain | Own Ir % | Alloc Ir % | Native ms | Sanity ms | Layouts |
|---|---|---|---|---:|---:|---:|---:|---:|
| `sux_rank` | sux | Rust | Columnar / Bitmaps / Indexing | 81.63 | 0.00 | 0.510 | 0.511 | 24/24 |
| `qfilter_lookup` | qfilter | Rust | Columnar / Bitmaps / Indexing | 94.32 | 0.00 | 0.958 | 0.916 | 24/24 |
| `art_routes` | libart | C | Columnar / Bitmaps / Indexing | 94.78 | 0.00 | 0.827 | 0.784 | 24/24 |
| `earcutr_coast` | earcutr | Rust | Stencils / PDE / Physics | 97.41 | 0.03 | 0.491 | 0.454 | 24/24 |
| `yee_fields` | differential-equations | Rust | Stencils / PDE / Physics | 66.20 | 0.00 | 1.402 | 1.439 | 24/24 |
| `tess_plate` | libtess2 | C | Stencils / PDE / Physics | 99.75 | 0.25 | 1.580 | 1.533 | 24/24 |
| `splr_queens` | splr | Rust | Graph / Combinatorial | 93.00 | 5.38 | 4.131 | 3.996 | 24/24 |
| `matching_pairs` | mwmatching | Rust | Graph / Combinatorial | 74.87 | 15.27 | 0.718 | 0.690 | 24/24 |
| `lemon_paths` | lemon | C++ | Graph / Combinatorial | 89.32 | 0.19 | 0.755 | 0.715 | 24/24 |
| `sorting_heap` | sorting_rs | Rust | Sorting / Partitioning | 100.00 | 0.00 | 1.431 | 1.347 | 24/24 |
| `wikisort_runs` | wikisort | C | Sorting / Partitioning | 94.41 | 0.00 | 0.561 | 0.542 | 24/24 |
| `fuzzy_paths` | fuzzy-matcher | Rust | Regex / Fuzzy Match | 87.89 | 7.19 | 0.946 | 0.916 | 24/24 |
| `ksw2_events` | ksw2 | C | Regex / Fuzzy Match | 99.83 | 0.16 | 0.347 | 0.345 | 24/24 |
| `statrs_quantiles` | statrs | Rust | ML / Numerical Stats | 71.17 | 0.00 | 0.987 | 0.967 | 24/24 |
| `kiddo_neighbors` | kiddo | Rust | ML / Numerical Stats | 95.20 | 0.00 | 0.696 | 0.674 | 24/24 |
| `gsl_covariance` | gsl | C | ML / Numerical Stats | 99.72 | 0.00 | 0.482 | 0.471 | 24/24 |
| `koto_recurrence` | koto_runtime | Rust | Bytecode VM / Parser | 53.35 | 0.00 | 1.030 | 1.006 | 24/24 |
| `pest_records` | pest | Rust | Bytecode VM / Parser | 84.47 | 0.90 | 0.539 | 0.533 | 24/24 |
| `tinyexpr_curves` | tinyexpr | C | Bytecode VM / Parser | 99.19 | 0.00 | 1.576 | 1.533 | 24/24 |
| `bnum_division` | bnum | Rust | ECC / Lattice / Bignum | 96.14 | 0.00 | 0.586 | 0.569 | 24/24 |
| `bearssl_public` | bearssl | C | ECC / Lattice / Bignum | 99.34 | 0.00 | 1.530 | 1.536 | 24/24 |
| `chfft_audio` | chfft | Rust | Audio / DSP | 65.17 | 0.01 | 0.913 | 0.885 | 24/24 |
| `adpcm_encode` | adpcm | Rust | Audio / DSP | 100.00 | 0.00 | 0.523 | 0.497 | 24/24 |
| `minimp3_frames` | minimp3 | C | Audio / DSP | 90.35 | 0.00 | 0.854 | 0.837 | 24/24 |
| `prost_telemetry` | prost | Rust | Packet / Networking | 86.05 | 0.70 | 0.564 | 0.573 | 24/24 |
| `cares_names` | c-ares | C | Packet / Networking | 94.11 | 5.53 | 0.544 | 0.539 | 24/24 |
| `exr_tiles` | exr | Rust | Image / Codec | 80.59 | 5.84 | 0.901 | 0.897 | 24/24 |
| `snappy_raster` | snappy | C++ | Image / Codec | 94.90 | 0.01 | 1.644 | 1.739 | 24/24 |

## Workload selection

The first comparison uses the 84 Dev labels, 12 C/C++ training entries and 28 entries from each of the first three fresh validation manifests. The check compares normalized workload IDs, libraries, package aliases, credited owners and source pins. It also reads the three public Dev binary manifests and locks when cached, the three checked-in Rust manifests and locks, and C/C++ translation units, repository names and reachable include names from the public vendor caches. The Dev package union and known embedded or forked library exclusions remain available offline.

The audit checks each new measured library against the open identities and dependencies. Common supporting packages can still occur in two Cargo dependency trees. No supporting crate is credited to a Rust row. The harness does not inspect any private roster. The optional guard takes one lowercase hex digest per line. It compares raw source pins and SHA-256 hashes of lowercased identities with each run of nonalphanumeric characters replaced by an underscore. A hit returns a generic failure.

| Initial choice | Final choice | Reason |
|---|---|---|
| libjudy, Cedar | libart | Used the header-only backup to avoid Judy's generated tables. Cedar stalled in the initial setup and exited on signal 11 on a smaller sorted input. The replacement selects the scalar node16 branch and checks every hit and miss. |
| spade, ode_solvers | differential-equations | Spade is in the v1 and v2 locks. The orbit solve reached only 27.54% own Ir. The replacement computes a staggered-grid field derivative. |
| Poly2Tri | libtess2 | The initial plate mesh reached 48.01% own Ir and 25.11% allocator Ir. Clipper2 and Box2D were already open. The replacement triangulates a perforated sheet. |
| minilp | mwmatching | V2 uses its fork microlp. The suggested rustworkx-core alternative depends on open petgraph and ndarray. The matching solver has no dependencies. |
| GLPK | LEMON | A template-only shortest-path implementation keeps the graph build independent of the GLPK configuration and solver backends. |
| driftsort, ipnsort | sorting_rs | Neither exact package name resolved in the crate index. The alternative Voracious sorter has explicit vector paths. |
| Quadsort | WikiSort | V3's Fluxsort includes Quadsort. |
| kiddo 5.2.2 | kiddo 5.3.2 | The older release required yanked cmov versions. The floating-point tree uses no optional SIMD features. |
| boa_engine | koto_runtime | Used the smaller listed VM backup to keep two plain builds feasible. Compilation happens before timing. |
| JerryScript | TinyExpr | The listed single-translation-unit alternative avoids generated VM tables. The timed loop evaluates an already parsed expression. |
| crypto-bigint | bnum | V1 already depends on crypto-bigint. The num-bigint-dig backup shares the Dev num-bigint name prefix. |
| realfft | chfft | V1 already includes realfft and rustfft. |
| dasp_interpolate | adpcm | DASP's inlined linear interpolator received 0.00% own Ir. The replacement encodes a correlated test signal. |
| Snappy 1.2.2 | Snappy 1.1.7 | The newer file has x86 assembly. The older compression path builds with SSE2 disabled. Its decoder has a code-alignment directive outside the measured compression path. |

The first complete gate check accepted 24 rows. The three measured replacements above and the pattern batch account for the four refusals. Fuzzy matching took 0.068 ms for 900 paths, so the revised workload uses 4,000 paths and a query with both hits and misses. The protobuf batch grew from 160,000 to 320,000 deltas to give the observed 0.260 ms more margin. The first c-ares build needed Linux IPv6 and scatter/gather definitions. KSW2 originally produced only 23 distinct images. Preventing inlining of the untimed setup and digest functions produced 24 distinct layouts using the original 24 seeds.

An additional raw Callgrind audit found 1,231,775,181 instructions in CHFFT's lazy permutation-table initialization. The warmed native repetitions already reused the table. The final driver now creates the table in setup with a forward transform, leaving the same forward and inverse transforms inside both measurement boundaries. The final timed region measured 12.98 million instructions and 65.17% own Ir with an unchanged output digest. Other unmeasured alternatives above were screened for overlap or build fit, without claiming they failed the gates.

## Measurement boundaries

Each driver generates inputs locally, prepares mutable state before timing, and digests the result after returning from its named work function. The MP3 input is a synthetic mono bitstream assembled from signed coefficient pairs. The network workloads use memory buffers. The public-key driver uses BearSSL's portable i31 implementation on deterministic test data.

The runner privately imports the v1 plain implementation, following v3. Rust release builds use one code generation unit and native targeting with BMI2 disabled. QFilter's legacy feature plus this target setting exclude both inline assembly branches. The line-table Rust build additionally uses v1's Valgrind-compatible feature exclusions. Clang uses native targeting and function sections for both builds. Libart uses its portable node lookup after the driver undefines the architecture selector. KSW2 links only its scalar implementation. Minimp3 disables SIMD. Compiler-generated vectorization remains enabled.

Callgrind collection toggles only at the named work function. Attribution follows inlined source lines, skipping standard-library frames until the first other frame. Allocator calls are counted inclusively. The admission clock takes the second-lowest of seven warmed samples using the v1 timer pinned to WSL logical CPU 0. Hyper-V does not expose verifiable physical P-core residency to this guest.

## Reproduction

Use the pinned compiler toolchains from the manifest. The first run requires access to the pinned sources. Further runs reuse the private cache under `~/.cache/evis-val-fresh-v4`. The [Cargo lock](../tools/evis_bench/val_fresh_v4_src/rust/Cargo.lock) and `cc/sources.lock` specify the inputs.

```bash
py=/home/micah/envs/simd-bridge/bin/python3
"$py" tools/evis_slot.py --slots 2 -- "$py" -B tools/evis_bench/val_fresh_v4.py --plain-only --freeze --workers 2
"$py" tools/evis_slot.py --slots 2 -- "$py" -B tools/test_evis_val_fresh_v4.py -v
```

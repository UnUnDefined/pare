# Iter 15 · Track 1 · Short byte loops on x86-64

**The 16–31 byte scan reached 3.030–4.476× on CPU 0.** The weighted scalar path matched the empty input’s instruction count and saved 1–9 instructions on the tested nonempty sub-word lengths. The 8-byte scan reached 1.831×, below 2×. At 32 and 256 bytes the measured 4.785× and 4.610× fell short of 5×. Only the 64-byte sample cleared 5×. These results do not establish zero regression across parsers.

All 199 Pare tests and six strict upstream commands passed. The largest full-API gain was the 92-byte HTTP header, 76.063 → 53.966 ns (1.406×). The 31-byte header, huge XML and 20-byte line had slower paired wall times.

## Changes and cost model

The original CEGIS preheader combined length, sign, overlap and page tests with Boolean ANDs. LoopSynth also computed page availability before dispatch. On a scan returning an index, the original call path kept input, length and progress live across a SysV call. My first attempt with only a cold edge still produced five pushes before the threshold check. A common resume PHI then kept two scalar induction variables alive.

* Both validators now use the same group emitter in `tools/pare_x86_cegis_vec/shortstr.py`. A single unsigned length branch precedes pointer conversions, alias checks and page work. An IV starting at a nonzero index first needs a subtraction. A possibly poison bound is frozen. Proven short constant or range bounds suppress the rewrite.
* Simple equality, inequality, a pair of characters and ASCII tests can use 8-byte integer groups. Equality scans use the subtract-and-mask idiom. Borrow can mark a later byte, so counting and complement use a carry-free mask. A zero mask yields offset 8 via defined-on-zero trailing-zero count. Scalar unrolling up to one word minus one byte applies only to nonempty, directly returning single-comparison scans. Every load follows the previous byte and length tests.
* At 16 bytes the emitter uses unaligned 128-bit groups. Circular ranges and unions of up to four ranges use byte operations. A nibble lookup uses SSSE3, with a second bank for nonuniform high bytes. Maps cover simple arithmetic and bitwise operations, conditional deltas and XOR-separable nibble tables. Unsupported maps keep the prior leaf or scalar path. The mask reduction uses a sentinel bit at position 16 for first hit, or population count for counts.
* Read-only scans can overlap the last full group. Counts and maps advance by the group width. Copies perform an inline store only after proving the whole group continues. A partial group resumes in scalar code. A final complete inline identity copy can replay the last ordinary byte store with the same value. Shifted overlaps go scalar. Exact in-place operation and disjoint ranges are supported.
* An inline 16-byte path moves the AVX2 cutoff to 64 bytes. A small eligible C ABI leaf with a pure entry tail-transfers to an internal long version. In the probe this is a jump. Other functions can keep a call and a frame. The existing leaf attributes already included `nounwind`, `willreturn` and argument-only memory effects. CEGIS still calls its leaf for exactly 32 bytes. The LoopSynth ASCII leaf receives a whole span that fits within the current page.
* The x86-64 baseline needs no AVX or BMI for the short paths. Explicit target disables take precedence over implied features. SSSE3 gates byte shuffles, AVX2 gates wide leaves, and the existing kernel feature checks still gate BMI1, POPCNT and GFNI. LLVM may choose VEX.128 on AVX-capable hosts.

## Evidence and limits

Both solvers must refute the counterexample query. The inline checks cover arbitrary 64-bit words, symbolic runtime needles, one arbitrary byte for lane-local operations and an arbitrary 128-bit vector for mask extraction, inversion, first hit and count. Separate bit-vector lemmas check progress, page and span limits, scalar resumption and overlap. The tiny path checks each reachable load and the first returned index. The negative borrow-count query is SAT in both solvers. Wrong mask, byte and table variants are rejected.

AnTT and antt-core checked 63 statements with `axioms: none` for 21 representative SSE2/SSSE3 forms. Each has encode, decode and missing-feature checks. The pinned statement-set SHA-256 is `39e330a7bd98a267bd90302408a9c7de19e660ece58f477a2fe3787ea2b4d5a9`. The statements include unaligned memory forms. LLVM chooses registers, encodings and addressing modes in the final caller. There is no end-to-end proof of that instruction selection or of the printed CFG. Solver checks use the emitter’s symbolic interpretation and scheduling lemmas. The existing proof cache remains trusted local state.

Model and checker checkout `3237c1496`. The machine models use symbolic scratch state and decoded widths. CEGIS checks unaligned source and destination bases at `0x100001` and `0x200003`. LoopSynth uses relative regions with no alignment premise and rejects aligned moves. CEGIS machine proofs cover its fixed group ABI. LoopSynth uses pinned templates, counter lemmas and finite decoded lengths. Native solver work runs in child processes. The initial 180-second outer timeout interrupted a cold ADX proof. The machine limit is now 900 seconds, with 30 seconds for IR queries. Invalid or incomplete results fail closed.

The new native matrix combines lengths 0 through 130 with all 64 distances from a protected page, giving 8,384 cases per sweep and every start alignment modulo 64. Distance zero places the end exactly on the guard. Existing full-page offset sweeps remain. Checks include source and destination canaries, a destination protected at the first stop, an overstated bound, in-place and shifted overlap, and baseline x86-64 builds. The page premise permits reading ahead of the first scalar stop within the current page and declared span. It gives fault safety under the existing memory assumptions, without establishing object provenance or safety for concurrent mutation.

## Tests

| Suite | Passed | Elapsed, s |
|---|---:|---:|
| `tools/test_pare_x86_cegis_vec.py` | 63 | 77.433 |
| `tools/test_pare_cegis_vec_e2e.py` | 56 | 141.789 |
| `tools/test_pare_x86_loopsynth.py` | 46 | 165.959 |
| `tools/test_pare_loopsynth_e2e.py` | 34 | 161.587 |

All C1–C5 and S1L–S3L controls passed, including the intentional crash, bad addressing, uninitialized registers, conditional load and lost-tail cases. The LTO test caught stale module use-list permutations, now discarded after rewriting. The wrapper compiled inline-only baseline modules successfully even though a direct standalone invocation of the leaf-specific compiler check requires a leaf.

### Train-50 release tests

Each package ran with `cargo test --offline --release -p <package> -j3` in an independent pinned checkout, a fresh target directory, the owned wrapper, `PARE_AUTO=1 PARE_STRICT=1`, a package-specific `PARE_CRATES` filter and `RUSTFLAGS=-Ctarget-cpu=native`. The proof cache was shared. Counts include doctests. Inline-site counts overlap between widths and can include repeated monomorphizations and LTO code.

| Package | Revision | Passed | Ignored | CEGIS | LoopSynth | 8 B | 16 B |
|---|---|---:|---:|---:|---:|---:|---:|
| http | `fcb93d90bb82` | 437 | 0 | 18 | 1 | 13 | 19 |
| bstr | `cb7e1d40741c` | 244 | 6 | 0 | 0 | 0 | 0 |
| roxmltree | `0aa28fcc127d` | 347 | 0 | 2 | 0 | 2 | 2 |
| calamine | `89850f232f01` | 466 | 1 | 70 | 3 | 64 | 73 |
| pulldown-cmark | `a9dc6d936412` | 1458 | 0 | 283 | 3 | 269 | 286 |
| num-bigint | `41f0b035d129` | 204 | 1 | 0 | 23 | 0 | 0 |

All six commands succeeded with 3,156 passed, 8 upstream ignores, 0 failed and 0 wrapper fallbacks across 101 reported modules. The original five source checkouts and all six scratch checkouts were clean at their initial revisions. The bstr revision came from the Train-25 harvest manifest. Its release build had no matched site. The num-bigint hits were limb kernels.

## Measurements

WSL `ml-workstation` on an Intel Core i9-14900K, Linux x86-64, Rust nightly-2026-08-15 (`d453bdd8f`), LLVM 23.1.0, Valgrind 3.22.0, Bitwuzla 0.11.1, Z3 4.16.0.0 and iced-x86 1.22.0. Pare base `49ba9b6383b47381da126df1f48232341e30c649`.

All three fresh release builds used `-Ctarget-cpu=native -Ctarget-feature=-gfni,-avxvnni -Ccodegen-units=1` for Callgrind compatibility. These timings do not measure GFNI. The roundtrip arm used `PARE_ROUNDTRIP=1`. Auto includes other enabled passes. Native and roundtrip had identical ELF hashes. In auto the six reported modules had 33 CEGIS sites, one LoopSynth site and four other SIMD sites. The full auto timing cannot isolate any single rewrite.

CPU 0 wall time uses two warmups and 22 alternating forward/reverse rounds, with the same iteration count in each arm. The displayed times are medians rounded to 0.001 ns per invocation. The precision reflects division over a batch of operations. Each multiplier is the median of paired baseline/auto ratios, so a value above 1 favors auto. Ir is dynamic instructions per invocation, with one common control column because both controls had identical counts. The timing loop starts after input construction. It alternates native/roundtrip/auto with the reverse order, using a target of 16 ms of native work per sample. The controls are clean native and roundtrip builds. There is no fourth, pre-change Pare arm.

### Single-byte scan

Optimized Rust slice position on a no-hit buffer, fixed byte predicate, runtime length, no disabled vectorizers. Callgrind collects only `scan_short` over 10,000 calls. Wall time includes the repeated-call loop. This workload gives the scan the entire span to search. Early hits and mixed lengths can behave differently.

| Input | Native → auto, ns (paired ×) | Roundtrip → auto, ns (paired ×) | Native = roundtrip → auto, Ir (×) |
|---|---:|---:|---:|
| scan 0 B | 0.539 → 0.543 (0.995×) | 0.537 → 0.543 (0.992×) | 4 → 4 (1.000×) |
| scan 1 B | 0.723 → 0.624 (1.156×) | 0.722 → 0.624 (1.163×) | 11 → 10 (1.100×) |
| scan 3 B | 1.075 → 0.901 (1.187×) | 1.083 → 0.901 (1.195×) | 21 → 18 (1.167×) |
| scan 5 B | 1.429 → 1.257 (1.137×) | 1.44 → 1.257 (1.146×) | 31 → 26 (1.192×) |
| scan 7 B | 1.796 → 1.524 (1.179×) | 1.797 → 1.524 (1.178×) | 41 → 32 (1.281×) |
| scan 8 B | 1.961 → 1.071 (1.831×) | 1.977 → 1.071 (1.843×) | 46 → 28 (1.643×) |
| scan 12 B | 2.752 → 1.282 (2.140×) | 2.791 → 1.282 (2.155×) | 66 → 37 (1.784×) |
| scan 16 B | 3.486 → 1.154 (3.030×) | 3.513 → 1.154 (3.062×) | 86 → 28 (3.071×) |
| scan 24 B | 4.961 → 1.454 (3.385×) | 4.923 → 1.454 (3.382×) | 126 → 37 (3.405×) |
| scan 31 B | 6.714 → 1.494 (4.476×) | 6.692 → 1.494 (4.486×) | 161 → 37 (4.351×) |
| scan 32 B | 6.954 → 1.446 (4.785×) | 6.967 → 1.446 (4.785×) | 166 → 37 (4.486×) |
| scan 64 B | 18.834 → 3.496 (5.335×) | 18.997 → 3.496 (5.379×) | 326 → 111 (2.937×) |
| scan 256 B | 54.292 → 11.761 (4.610×) | 54.353 → 11.761 (4.587×) | 1,286 → 327 (3.933×) |

An intermediate version with a shared scalar resume had 77 versus 66 Ir at seven bytes including the benchmark loop. Preserving the scalar IVs reduced that to 68. In a further trial unrolling with default block layout slowed the three-byte case to 0.563×. Explicit weights made each continue edge the fallthrough and recovered the small-input wins. The final table consistently excludes the benchmark loop from scan Ir.

The compiled probe’s short body contains no call, push, pop, YMM use or `vzeroupper`. The SWAR block uses GPRs. The cost is code size. The native function occupies 34 bytes, versus 414 bytes plus a 170-byte long helper and the separately linked leaf. The complete executable grew from 1,075,656 to 1,092,336 bytes.

### Real APIs

HTTP parses a mixed-case valid name using `HeaderName::from_bytes`. The bstr fixture is one newline-terminated line of the stated total length. XML parses the complete upstream documents with DTDs allowed, summing attributes or counting descendants. Markdown renders the 800-link fixture and twelve concatenated README copies to HTML. Callgrind collects the workload function over 1,000 header/line iterations or two full-document iterations. Wall runs use a calibrated repeat count.

| Input | Native → auto, ns (paired ×) | Roundtrip → auto, ns (paired ×) | Native = roundtrip → auto, Ir (×) |
|---|---:|---:|---:|
| HeaderName 6 B | 17.651 → 17.967 (0.985×) | 17.639 → 17.967 (0.994×) | 401.038 → 405.038 (0.990×) |
| HeaderName 12 B | 19.193 → 18.936 (1.019×) | 19.159 → 18.936 (1.021×) | 461.038 → 444.038 (1.038×) |
| HeaderName 16 B | 18.056 → 18.28 (0.990×) | 17.928 → 18.28 (0.986×) | 449.038 → 450.038 (0.998×) |
| HeaderName 24 B | 20.331 → 20.08 (1.011×) | 20.304 → 20.08 (0.998×) | 516.038 → 517.038 (0.998×) |
| HeaderName 31 B | 22.931 → 23.549 (0.977×) | 23.109 → 23.549 (0.979×) | 593.038 → 594.038 (0.998×) |
| HeaderName 92 B | 76.063 → 53.966 (1.406×) | 75.631 → 53.966 (1.407×) | 2,060.333 → 1,602.333 (1.286×) |
| lines 4 B | 5.231 → 5.146 (1.019×) | 5.252 → 5.146 (1.018×) | 117.043 → 117.043 (1.000×) |
| lines 12 B | 6.884 → 6.707 (1.027×) | 6.823 → 6.707 (1.030×) | 165.043 → 165.043 (1.000×) |
| lines 20 B | 4.526 → 4.909 (0.929×) | 4.592 → 4.909 (0.931×) | 112.043 → 112.043 (1.000×) |
| lines 48 B | 4.647 → 4.501 (1.036×) | 4.527 → 4.501 (1.009×) | 119.043 → 119.043 (1.000×) |
| attributes_xml | 1,906,662 → 1,902,452.286 (1.003×) | 1,910,111.143 → 1,902,452.286 (1.004×) | 39,247,632 → 39,248,633 (1.000×) |
| huge_xml | 2,163,051.167 → 2,232,438.833 (0.970×) | 2,185,123.75 → 2,232,438.833 (0.985×) | 37,813,071 → 37,670,872 (1.004×) |
| href_escape_urls | 213,886.944 → 211,479.492 (0.998×) | 212,687.651 → 211,479.492 (1.003×) | 4,049,858.5 → 4,049,174.5 (1.000×) |
| readme_x12 | 287,174.531 → 284,545.469 (1.019×) | 289,487.865 → 284,545.469 (1.020×) | 4,325,859 → 4,366,578 (0.991×) |

The 6-byte header used four extra instructions, one above the short-input budget. The 12-byte header saved 17 instructions. The 16, 24 and 31-byte headers each used one extra instruction. XML results split by metric. The large document used 0.38% fewer instructions and took longer. The README workload used 0.94% more instructions despite a faster median. No bstr site matched and its four instruction counts were unchanged. Its 20-byte timing loss remains visible in the table. The experiment does not establish a cause for the wall-time variation at equal Ir.

The benchmark module reports show 11 CEGIS sites plus one other SIMD site in HTTP, one CEGIS site in roxmltree, and 20 CEGIS, one LoopSynth and three other SIMD sites in Markdown. Only the synthetic probe used the tail-transferred version. The tested APIs exercise substantial unmodified code. A site in a linked module alone is insufficient evidence that its fast path ran.

Every timed output checksum agreed. A separate comparison using the three built sets of rlibs checked lowercase header bytes, split lines, XML node types, parents, names, text, tails, PIs, namespaces and attributes, and full Markdown HTML. Each output was 7,955,063 bytes with SHA-256 `e424b47b4966a2aa4d005a7db80537b9d83a9212e12110b9b700ba796e813a6a`.

## Reproduction and local evidence

The local `target/shortstr/iter15-t1-evidence.zip` includes the benchmark source, scripts, logs, samples, disassembly and module reports. The owned launcher is `tools/pare_x86_cegis_vec/bin/pare-rustc`. Use Python from the simd-bridge environment. Run the four suites above with `python -B`. The local evidence under `target/shortstr/` is excluded from Git. The harness and pinned Cargo lock are in `harness/`. Source copies live in `sources/`. Run `bash build_validated.sh native roundtrip pare-auto` from that directory with fresh build directories, then `python measure.py pare-auto ir wall`, `bash check.sh` and `python audit.py`. The upstream runner `bash target/shortstr/validate.sh http roxmltree pulldown-cmark bstr calamine num-bigint` runs from the worktree root. Raw paired samples, counts and Callgrind files are in `validated/results/`, test and build logs in `validated/logs/`, and the module summary in `validated/audit.json`.

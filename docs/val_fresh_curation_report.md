# Val-Fresh: how the blind split was put together

Track VF-1, 2026-12-24, branch `feat/val-fresh-curation` from `c5c03d2`. 28 workloads are frozen in `tools/evis_bench/val_fresh_manifest.json`: 17 in Rust, 11 in C and C++
(8 C, 3 C++), 39.3% C/C++, 11 domains with at most three each, no plain hashes. All of them pass the gate.

**No compiler of ours has seen any of them.** There was no run of `libevis.so`, `bin/evis`, `bin/evis-cc`, `bin/evis-c++`, a contract dump, a survey or a planner on a Val-Fresh
workload, and the ledger of scored runs does not exist yet. `libevis.so` was built once and ran on one synthetic loop that stands in `tools/test_evis_val_fresh.py`.

## Roster

M is millions of instructions in one run, `own` and `alloc` are percent of them, ms is the time of one run with `-O3` for this processor.

| spec row | workload | language | library | domain | M | own | alloc | ms | checksum |
|---:|---|---|---|---|---:|---:|---:|---:|---|
| 1 | `roaring_setops` | Rust | roaring 0.12.0 | Columnar / Bitmaps / Indexing | 50.33 | 80.73 | 5.38 | 2.953 | `75403f3e27bb9389` |
| 2 | `pco_telemetry` | Rust | pco 1.1.0 | Columnar / Bitmaps / Indexing | 55.88 | 93.15 | 1.93 | 3.250 | `ffee0cb4959f98dc` |
| 3 | `klib_btree` | C | klib 97a0fcb | Columnar / Bitmaps / Indexing | 42.14 | 91.56 | 2.26 | 6.307 | `d6b21c2df09d97ac` |
| 4 | `ndarray_stencil` | Rust | ndarray 0.17.2 | Stencils / PDE / Physics | 9.53 | 87.74 | 0.00 | 0.659 | `dcea24a6a5600429` |
| 5 | `geo_polygons` | Rust | geo 0.34.0 | Stencils / PDE / Physics | 36.50 | 78.42 | 7.07 | 2.051 | `5051f644564f0967` |
| 6 | `box2d_pile` | C | box2d 3.2.0 | Stencils / PDE / Physics | 76.03 | 98.08 | 0.25 | 5.284 | `a226d436cc178335` |
| 7 | `petgraph_routes` | Rust | petgraph 0.8.3 | Graph / Combinatorial | 13.89 | 86.17 | 0.17 | 2.060 | `d4549417c7c7a981` |
| 8 | `pathfinding_mix` | Rust | pathfinding 4.18.0 | Graph / Combinatorial | 7.26 | 69.84 | 3.01 | 0.601 | `346ffcf9322b75b3` |
| 9 | `cadical_cnf` | C++ | cadical 3.1.1 | Graph / Combinatorial | 100.63 | 89.06 | 14.97 | 9.482 | `98aef3f63847c5a6` |
| 10 | `radsort_records` | Rust | radsort 0.1.1 | Sorting / Partitioning | 36.55 | 99.07 | 0.00 | 2.531 | `31c9c97f31f5715f` |
| 11 | `ska_records` | C++ | ska_sort 2c14d4b | Sorting / Partitioning | 14.50 | 90.47 | 0.00 | 1.686 | `404c5e58267c2eb4` |
| 12 | `regex_logs` | Rust | regex-automata 0.4.19 | Regex / Fuzzy Match | 25.67 | 78.08 | 0.21 | 0.987 | `ee87123ff47397f6` |
| 13 | `nucleo_paths` | Rust | nucleo-matcher 0.3.1 | Regex / Fuzzy Match | 22.64 | 88.28 | 0.00 | 1.785 | `72a2ba6f171f4831` |
| 14 | `oniguruma_logs` | C | oniguruma 6.9.10 | Regex / Fuzzy Match | 83.72 | 92.87 | 1.93 | 4.097 | `fa365baba58bf4f5` |
| 15 | `smartcore_cluster` | Rust | smartcore 0.9.1 | ML / Numerical Stats | 164.69 | 80.25 | 17.90 | 8.327 | `245bc726579e3353` |
| 16 | `libsvm_rbf` | C++ | libsvm 337 | ML / Numerical Stats | 29.48 | 82.78 | 0.64 | 2.675 | `1a7a7038c83ab918` |
| 17 | `wasmi_kernels` | Rust | wasmi 2.0.6 | Bytecode VM / Parser | 11.94 | 98.62 | 0.10 | 0.748 | `1005a18693b47a5c` |
| 18 | `oxc_modules` | Rust | oxc_parser 0.164.0 | Bytecode VM / Parser | 8.16 | 98.39 | 0.03 | 0.439 | `c085bbeef4f2f0a5` |
| 19 | `lua_scripts` | C | lua 5.4.9 | Bytecode VM / Parser | 66.27 | 97.88 | 0.39 | 2.657 | `c97770c5231a824b` |
| 20 | `p256_ecdsa` | Rust | p256 0.14.0 | ECC / Lattice / Bignum | 33.86 | 92.83 | 0.00 | 1.539 | `4b6e3b930c55cacc` |
| 21 | `ark_msm_ntt` | Rust | ark-ff 0.6.0 | ECC / Lattice / Bignum | 58.45 | 98.19 | 0.19 | 3.365 | `87dec92b3ee3cda9` |
| 22 | `monocypher_box` | C | monocypher 4.0.3 | ECC / Lattice / Bignum | 11.12 | 99.88 | 0.00 | 0.501 | `3551b38f53191536` |
| 23 | `rubato_resample` | Rust | rubato 5.1.1 | Audio / DSP | 60.45 | 95.84 | 0.00 | 2.806 | `7b2d5d960b92b7b4` |
| 24 | `symphonia_mp3` | Rust | symphonia 0.6.1 | Audio / DSP | 11.35 | 83.43 | 1.43 | 0.432 | `88162bbefa707039` |
| 25 | `kissfft_filter` | C | kissfft 131.2.0 | Audio / DSP | 17.27 | 98.22 | 0.00 | 0.584 | `cf51f5633adb6989` |
| 26 | `smoltcp_frames` | Rust | smoltcp 0.14.0 | Packet / Networking | 15.85 | 85.09 | 0.00 | 1.016 | `29211395340e1411` |
| 27 | `llhttp_pipeline` | C | llhttp 9.5.0 | Packet / Networking | 15.05 | 94.20 | 0.00 | 0.853 | `c5025c07133a1a62` |
| 28 | `lodepng_image` | C | lodepng e0ef5da | Image / Codec (C) | 34.45 | 89.87 | 2.18 | 2.172 | `c28fee2c726d29d0` |

Own code is 69.84% at least and 91.0% in the median. The allocator is 17.9% at most (`smartcore_cluster`, the only one near the limit, then `cadical_cnf`). Runs take 0.432 to
9.482 ms.

What each one does:

- `roaring_setops`: AND, OR, XOR and difference of ten posting lists with 200 000 ids (ranges, bursts, scattered), cardinalities, and 3000 rank and membership questions
- `pco_telemetry`: eight columns with 100 000 numbers (times, counter, sizes, states, four sensors) compressed at the default level and read back
- `klib_btree`: 50 000 rows of (u64, u64) into a kbtree in the order of arrival, 200 ranges read and summed up, and an introsort by value (ksort)
- `ndarray_stencil`: six rounds of a five-point and a nine-point heat stencil and a separable 7 x 7 convolution on a 256 x 256 grid of f64
- `geo_polygons`: convex hull, Douglas-Peucker, ear cutting and 150 point-in-polygon questions for each of 36 outlines, a third of them with a hole
- `box2d_pile`: 200 circles, capsules and boxes fall into a box with ramps: 120 steps of the solver
- `petgraph_routes`: Dijkstra and Tarjan's components on a road graph with 10 000 nodes and 60 000 edges, PageRank on one with 144 nodes
- `pathfinding_mix`: ten A* trips over a 96 x 96 grid with terrain, a 90 x 96 assignment (Kuhn-Munkres), and a maximum flow between 40 stations (Edmonds-Karp)
- `cadical_cnf`: CDCL search with inprocessing on two random 3-SAT formulas, a graph colouring and a pigeonhole problem
- `radsort_records`: 100 000 trades of (u64, f64, u32) sorted by account, then price, then time
- `ska_records`: 100 000 records of 16 bytes in five orders: random, nearly sorted, sorted with a new tail, organ pipe, few different keys
- `regex_logs`: 100 KB of mixed logs: six patterns at once in a dense DFA, a line pattern with groups in the bounded backtracker, three patterns in the PikeVM
- `nucleo_paths`: scores of 20 typed searches over 10 000 paths of a repository, each path asked for two of them
- `oniguruma_logs`: seven patterns (addresses, mails, IPs, times, levels, quoted text, a word said twice) over 100 KB of UTF-8 logs
- `smartcore_cluster`: k-means (8 groups, 3 rounds) and a forest of 12 trees asked about 2800 rows with 32 features
- `libsvm_rbf`: a C-SVC with an RBF kernel trained on 420 rows with 24 features, and asked about 260 others
- `wasmi_kernels`: a WebAssembly module with a Mandelbrot picture (f64), a quicksort of 4000 numbers and a CRC-32 of 24 000 bytes, interpreted
- `oxc_modules`: 36 modules of a web application (JavaScript, TypeScript, TSX) into syntax trees
- `lua_scripts`: a compiled script with a sieve, a simulation of four bodies, string patterns and gsub over 12 KB, a sort with a closure and a heap
- `p256_ecdsa`: six ECDSA signatures, their checks, and eight shared secrets on P-256
- `ark_msm_ntt`: a multi-scalar multiplication over 512 points of BN254 and a product of two polynomials with NTTs of size 2048
- `monocypher_box`: four X25519 shared secrets, XChaCha20-Poly1305 over 1.5 to 64 KB in both directions, BLAKE2b for keys and digests
- `rubato_resample`: one second of stereo f32 from 44.1 to 48 kHz, with a sinc filter of 128 taps and with septic polynomials
- `symphonia_mp3`: 160 frames of an MPEG-1 Layer III conformance stream decoded to f32
- `kissfft_filter`: a filter and a gate over the spectrum of 65 536 samples of f32: windows of 1920 that overlap, a real FFT each way (radix 2, 3, 4 and 5)
- `smoltcp_frames`: 30 000 Ethernet frames (IPv4, IPv6, TCP with options, UDP, a few damaged) parsed with all checksums and sorted into flows
- `llhttp_pipeline`: 2500 pipelined requests and 2500 answers in pieces of 4096 bytes, some with bodies and chunks
- `lodepng_image`: a picture of 512 x 512 RGBA read from its PNG, and one of 72 x 72 written

## Domains

| domain | Rust | C/C++ | libraries |
|---|---:|---:|---|
| Columnar / Bitmaps / Indexing | 2 | 1 | roaring, pco, klib |
| Stencils / PDE / Physics | 2 | 1 | ndarray, geo, box2d |
| Graph / Combinatorial | 2 | 1 | petgraph, pathfinding, cadical |
| Sorting / Partitioning | 1 | 1 | radsort, ska_sort |
| Regex / Fuzzy Match | 2 | 1 | regex-automata, nucleo-matcher, oniguruma |
| ML / Numerical Stats | 1 | 1 | smartcore, libsvm |
| Bytecode VM / Parser | 2 | 1 | wasmi, oxc_parser, lua |
| ECC / Lattice / Bignum | 2 | 1 | p256, ark-ff, monocypher |
| Audio / DSP | 2 | 1 | rubato, symphonia, kissfft |
| Packet / Networking | 1 | 1 | smoltcp, llhttp |
| Image / Codec (C) | 0 | 1 | lodepng |

## Replaced candidates

`minisat` by `cadical` (does not compile), `pdqsort` by `ska_sort` (own code 44.62%), `sqlparser` by `oxc_parser` (own code 41.37%, allocator 28.28%). The reasons with numbers are in
`docs/val_fresh_rejections.md`.

## How it was measured

- rustc 1.99.0-nightly (d453bdd8f 2026-08-14), clang version 23.1.0 (https://github.com/llvm/llvm-project ea7d852a70e8bdfaf601d6626a760f9771b2c4b4), valgrind-3.22.0, Intel(R) Core(TM) i9-14900K 3c2bf6a742914ebf
- Rust: `-Copt-level=3 -Ctarget-cpu=native`, `lto = false`, `codegen-units = 1`. C and C++: `-O3 -march=native -ffunction-sections`, every file by itself, linked with lld. No SIMD
  was turned off for what is timed.
- Every program ran three times by itself and once under Callgrind, with one result. A second pass over 26 of these 28 had the same checksums, and the same instruction counts except for
  `pco_telemetry` (156 of 55.9 M). `petgraph_routes` and `ska_records` came in after that pass. All 28 were built in three flavours for the tests, with the same checksums again.
- Sizes of inputs were set before admission so that runs fall into the window. They are smaller than in the spec for `smartcore` (2800 rows, not 4000), `libsvm` (420, not 1500), `smoltcp`
  (30 000 frames, not 50 000) and PageRank in `petgraph` (144 nodes, since that function is quadratic).

**The meter.** `own` says for each instruction who wrote its source line. Inlined functions are followed from the inside out, past the standard library, to the first function that is not in it. A heap of
std inside `petgraph`'s Dijkstra counts for `petgraph`, a closure of the harness inside a library loop counts for the harness. It took three versions to get there, so Callgrind ran more than once per candidate:

1. The first looked at the innermost line and at the function that has the code. It refused `petgraph` with 37.69%, because Dijkstra was inlined into the harness. It also gave `pdqsort` 100%.
2. The second followed the inlining. `petgraph` got 86.17% and is back in, `pdqsort` fell below 50%.
3. A test then showed that GNU addr2line 2.42 mixes up file names in clang's DWARF 5. C and C++ are built with DWARF 4 for this step now. `pdqsort` was measured again and still fails.

**For Callgrind** the programs are built a little differently in both arms, since Valgrind 3.22 cannot decode GFNI, AVX-VNNI, VPCLMULQDQ and SHA instructions. rustc leaves these four out. `evis-cc` hands a file
to clang when it sees an option it does not know, and it has no word for "no AVX-VNNI", so C and C++ are compiled with `-march=skylake -mtune=native`. Times always come from native builds.

**Flags that differ from upstream.** `kissfft` is built without the `-ffast-math` of its CMake file, which `evis-cc` does not take. Lua has a fixed seed for its hash tables, else its runs differ. `rubato` uses only its sinc and
polynomial resamplers and no FFT, because Dev-84 has FFT workloads.

## The one run that counts (VF-2)

In the checkout that is to be scored, with its plugin built:

```
bash llvm-plugin/build_evis.sh
~/work/pare-ood/pare_slot.py --slots 2 -- python3 -B tools/evis_bench/val_fresh.py --run-evis --mode final --json FILE
```

It prints the geometric means Overall, Rust and C/C++ and the breakdown per domain. Every such run is written into `~/.cache/evis-val-fresh/ledger.jsonl`, and the report says how many there were
before. `--mode dev` uses the split up just as much. A wrong result gives exit code 1, and a run in which evis changed nothing gives 3. The runner refuses to start if a harness file differs from the frozen one.

## Tests

- `tools/test_evis_val_fresh.py`: 19 of 19 pass, 13 s with a warm cache. All 28 plain programs match the manifest in the three flavours that VF-2 builds, and again with their functions in two random
  orders. `evis_cli.cc.job()` accepts every command line for C and C++. The runner went through a whole `--run-evis` on the synthetic loop with the real plugin.
- `tools/test_imports.py`: passes for 250 modules. It was started through a small wrapper that leaves out `tools/pare_bench` and every module that names a blind split, because the rules of this track
  forbid to read them. The full version still has to run once by somebody who may.

## Open

1. **The collision guard was not run.** The spec wants a check of salted digests against the other blind splits by whoever keeps them. This track had no digests and did not look. Before VF-2, the owner should check
   the 28 library names above. If one collides, its backup in the spec takes its place, and the manifest has to be frozen again.
2. **Overlap with Dev-84 was checked by name only.** `corpus_tiers.json` has the names of the 84 workloads, and none of the 28 libraries is among them. The crates behind those names are listed in `pare_bench`,
   which was off limits. The spec says that it compared them.
3. The table in the spec has 17 Rust and 11 C/C++ rows, and its text says 18 and 10. All 28 rows are filled, so there is one C/C++ workload more than the brief asked for.
4. How evis copes with these programs is unknown, on purpose. The path for Rust was tested with a stand-in for `bin/evis` only.

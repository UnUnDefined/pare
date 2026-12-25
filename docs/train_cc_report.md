# train_cc: twelve open C and C++ programs to train evis-cc on

2026-12-24, branch `feat/train-cc-harness`, based on `7ca5a89`.

All 12 primary candidates of the spec got in: 9 in C, 3 in C++, 12 domains. No backup was needed and nothing was swapped. `evis-cc` and `evis-c++` with the real `libevis.so` compile all of them, and all 12 programs compute the same as plain `-O3`, bit for bit.

The first baseline says that there is work to do. evis makes two programs faster and four slower, and it changes nothing that counts in the three C++ programs.

## First baseline, `run --mode final`

Every number is plain / evis: above 1 evis is better, below 1 it is worse. 24 random orders of the functions, 7 rounds each.

| Layer-2 Summary | instructions | time |
|---|---:|---:|
| **Overall Geomean** | x0.9768 | x1.0068 +-0.0034 |
| C Geomean (9) | x0.9692 | x1.0104 +-0.0038 |
| C++ Geomean (3) | x1.0000 | x0.9958 +-0.0075 |
| **Faster / Flat / Slower** | 1 / 6 / 5 | 2 / 6 / 4 |
| **Worst Workload** | libtommath_arith x0.7470 | tre_regex x0.9207 +-0.0238 |
| Best Workload | cjson_doc x1.0964 | cjson_doc x1.2448 +-0.0102 |

What evis changed: 86 guard, 18 seq_scan, 13 vec_lanes, 12 anti_slp, 4 hint, 2 seq_parser_run, 1 seq_crc_fold, 1 seq_subset_scan.

| workload | instructions | time | changes by evis |
|---|---:|---:|---|
| cjson_doc | x1.0964 | x1.245 +-0.010 faster | seq_scan 5, guard 2, vec_lanes 2, anti_slp 1, hint 1 |
| libtommath_arith | x0.7470 | x1.030 +-0.014 faster | guard 25, anti_slp 1 |
| csparse_la | x0.9931 | x1.003 +-0.011 flat | guard 4, anti_slp 1 |
| stb_dxt_blocks | x1.0000 | x1.000 +-0.004 flat | anti_slp 1 |
| wren_vm | x1.0000 | x0.999 +-0.004 flat | anti_slp 2, vec_lanes 2, guard 2, seq_parser_run 2, seq_scan 1 |
| timsort_records (C++) | x1.0000 | x0.998 +-0.007 flat | hint 1, anti_slp 1 |
| nanoflann_kdtree (C++) | x1.0000 | x0.996 +-0.016 flat | anti_slp 1 |
| clipper2_bool (C++) | x1.0000 | x0.994 +-0.015 flat | guard 4, hint 2, anti_slp 1 |
| stb_vorbis_audio | x1.0005 | x0.993 +-0.003 slower | guard 17, seq_scan 9, vec_lanes 2, seq_subset_scan 1 |
| nanopb_wire | x0.9948 | x0.989 +-0.008 slower | seq_scan 2, anti_slp 1 |
| miniz_deflate | x0.9365 | x0.945 +-0.004 slower | guard 11, vec_lanes 5, anti_slp 1, seq_crc_fold 1 |
| tre_regex | x0.9951 | x0.921 +-0.024 slower | guard 21, vec_lanes 2, anti_slp 1, seq_scan 1 |

A row counts as faster or slower by time only if its whole 95% interval is on that side of 1, and by instructions from 0.1% on. Other jobs were running on the machine (load 3.6), so differences below 1% in one row should be measured again before anybody works on them.

## Where to look first

These are observations from Callgrind, not explanations. Nobody has looked into the contracts yet.

1. **The overlap guards cost instructions in hot loops.** In `libtommath_arith`, `s_mp_montgomery_reduce_fast` goes from 15.6 M to 28.7 M instructions, and 24.0 M of these are in the guarded copy `.pare.fast.1`. That is 99% of what this workload loses. The clock still says 3% faster.
2. **The same in `miniz_deflate`, but there the clock agrees.** `tdefl_compress_normal`, 88% of the work, goes from 63.5 M to 67.1 M, and its guarded copy adds 1.2 M. Time is 5.5% worse.
3. **`tre_regex` loses 8% of time with only 0.5% more instructions.** `tre_tnfa_run_parallel` gets 2.6 M of them. The rest has to be something that Callgrind does not count.
4. **No change reaches hot C++ code.** All three C++ programs have exactly the instruction count of plain `-O3`.
5. **`cjson_doc` shows what works:** scans in `print_string_ptr` and `parse_string`, together 56% of the plain program, for x1.24 in time.

## The roster

Measured with plain `-O3`. "Library" is the share of instructions in the library's own source files, "malloc" is all that runs in the allocator. Needed: at least 50%, at most 20%, 0.2 to 15 ms.

| workload | library | instructions | library share | malloc | ms |
|---|---|---:|---:|---:|---:|
| miniz_deflate | miniz 3.1.2 | 72.2 M | 99.86% | 0.00% | 6.85 |
| stb_dxt_blocks | stb_dxt 1.13 | 22.0 M | 99.59% | 0.00% | 1.35 |
| stb_vorbis_audio | stb_vorbis 1.25 | 26.5 M | 94.94% | 0.92% | 1.43 |
| cjson_doc | cJSON 1.7.19 | 10.5 M | 66.26% | 18.03% | 0.60 |
| libtommath_arith | LibTomMath 1.3.0 | 39.1 M | 97.79% | 1.57% | 2.77 |
| nanopb_wire | nanopb 0.4.9.1 | 127.1 M | 91.69% | 0.00% | 6.49 |
| tre_regex | TRE 0.9.0 | 247.6 M | 91.74% | 0.07% | 10.15 |
| wren_vm | Wren 0.4.0 | 39.7 M | 89.82% | 9.30% | 2.03 |
| csparse_la | CSparse 4.4.2 (SuiteSparse 7.14.1) | 16.0 M | 98.12% | 1.08% | 2.42 |
| clipper2_bool | Clipper2 2.0.1 | 150.9 M | 90.23% | 7.34% | 9.60 |
| nanoflann_kdtree | nanoflann 1.10.0 | 36.7 M | 86.42% | 0.08% | 5.88 |
| timsort_records | cpp-TimSort 2.1.0 | 17.3 M | 69.46% | 0.12% | 2.06 |

The median library share is 91.7%. Every source is pinned to one commit and a SHA-256 in `train_cc_manifest.json`. All of them were downloaded a second time into an empty cache, with the same hashes and the same results.

Two processes, three runs in one process, and Callgrind all give the same checksum. No library and no archive is shared with Val-Fresh (28 workloads) or Dev-84 (84 names); `test_evis_train_cc.py` checks that.

## Differences from the spec

- **`tre_regex`** searches 126 KB for the six exact patterns, but only the first eighth of the lines for the two approximate ones. With a quarter of them a run took 12 to 13 ms, too close to the limit.
- **`clipper2_bool`** has 400 polygons with 8 to 20 corners. With 12 to 40 a run took 30 ms.
- **`timsort_records`** uses version 2.1.0. Versions 3.x need C++20, and the spec says C++17. The 120,000 records are four lists of 30,000, one per distribution.
- **`stb_vorbis_audio`** decodes two seconds of stereo from `target.ogg` of raylib (13 KB, CC0), which is downloaded with a hash of its own. stb has no encoder that could make a stream in the harness.
- **`nanopb_wire`** has a hand-written `nanopb_made.h` in the form that nanopb's generator writes, so nobody needs protoc.
- **`miniz_deflate`** computes the CRC of the round trip outside of the clock, because plain hash functions are not wanted here.
- **LibTomMath and CSparse** are compiled without the files that the workload never calls: 72 and 27 files are left.
- No `*_NO_SIMD` option was needed. The only intrinsics in what is compiled are three macros in Clipper2 for Microsoft's compiler.

## Two things found on the way

- **`val_fresh.py` counts the allocator of C++ programs two or three times.** libstdc++ calls `malloc` and `free` through jumps without a name, and `shares` takes each one for a new call from outside. For Clipper2 that gave 17% instead of 7%. The number only gets too high, so nothing got into Val-Fresh that should not have. That file was not mine to change. `train_cc.py` names the jumps before it counts (`stubs_named`), and the same few lines would fix `val_fresh.py`.
- **Valgrind 3.22 gives some zeros the other sign** when it computes a fused multiply-add. That made the Vorbis checksum differ under Callgrind, with all 88,200 samples otherwise equal. The digest of this one workload treats -0 and 0 as the same, so a wrong sign on a zero would not be noticed there.

## How to use it

```
python3 -B tools/evis_bench/train_cc.py admit                          # plain builds: gate and checksums
python3 -B tools/evis_bench/train_cc.py run --mode dev                 # plain against evis
python3 -B tools/evis_bench/train_cc.py run --mode final --out r.json  # 24 orders of the functions
python3 -B tools/evis_bench/train_cc.py run --only cjson,miniz         # some of them
EVIS_KEEP=DIR EVIS_TRAIN_CC_CACHE=EMPTY ... run --only cjson           # keep contracts, surveys and plans
```

- With 2 slots a `dev` run takes 20 s if nothing has changed. After a change in the plugin or the planners all evis programs are built again. The first time that took about 7 minutes in two jobs at once, and 5 minutes for the builds of `final` with most proofs known already. LibTomMath with its 72 files is the longest.
- `run` returns 1 for a wrong result and 3 if evis could not work. After a change in `train_cc_src`, `admit --freeze` comes first.
- Building, counting and timing is the code of `val_fresh.py`, loaded as a second copy with its own cache, `~/.cache/evis-train-cc`. Nothing goes into the cache or the ledger of Val-Fresh, which has still never been scored.
- This split is open: single rows may be read, and the compiler may be changed because of them.

## Tests

- `tools/test_evis_train_cc.py`: 18 of 18 pass, 9 s warm, about 1 minute with an empty cache. It has the manifest, the overlap check, `evis_cli.cc.job()` for every file in three flavours, all 12 plain programs, and a real run of evis on `cjson_doc` and `timsort_records`. Six deliberate mistakes (a library of Val-Fresh, a name of Dev-84, an unknown option, a broken checksum, too much malloc, intrinsics) were all noticed.
- `tools/test_imports.py`: passes for 300 files. Nine were left out, `pare_bench` and `test_val4_bench.py`, because this track may not read them. Somebody who may should run the test once in full.

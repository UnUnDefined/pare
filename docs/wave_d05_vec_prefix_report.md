# Wave D, Track 5: safe prefixes for loops around `Vec::push`

Branch `feat/wd-vec-prefix`, based on `be2e14e`. Finished 2026-12-24.

## The short version

* **The engine works.** Plain push loops, which rustc never turns into vector code, now become vector code. On clean loops with room in the buffer: 1x at 8 elements, 2x to 3.5x at 32, 5x to 8x at 128, 7x to 44x at 1024.
* **The arithmetic is proved** in Bitwuzla and in Z3, for every `cap`, `len` and number of turns, `len > cap` included. Nothing is assumed about the allocator.
* **It does nothing for the Train benchmark. 0.00% of the executed instructions of all 25 Train workloads are in a loop that qualifies.** Loops that fill a growing buffer are 10.54% of what Train executes, but the hot ones decide something about every byte, call something in every turn, can stop with an error, or have another loop inside.
* **It does help real code that the benchmark does not run.** Decoding a gray PNG with tiny-skia: 1.52 ms -> 1.05 ms (**1.45x**), the whole public function, not only the loop. Decoding a DWA image with exrs: 4.07 ms -> 3.98 ms (1.02x).
* **`preserve_most` wins nothing.** The ordinary C calling convention is as fast or a few percent faster. With either one the caller stays undisturbed. I did not measure a version without outlining.
* **It costs a little on short loops.** A `Vec` that starts empty and gets 8 to 32 elements is 4% to 8% slower.

My advice: merge it as an option that is off by default, and do not spend more time on it for the sake of the benchmark. D3 said to stop if qualifying loops are below about 1% of Train. They are at zero.

## What it does

A push loop contains a call of `grow_one`, so LLVM gives up on it. The call happens only if `len == cap`. In front of the loop the plugin computes how many turns `k` certainly need no growth and do not leave the loop:

    room = usub_sat(cap, len)
    k    = min(turns_left - 1, room / m)          m = pushes per turn

If `k` is at least 15, those turns run in a copy of the loop without the call. The copy is a small function `@f.pare.fast`, and LLVM vectorizes only that one. Then the old loop goes on, does the last turn, and calls `grow_one` when it has to. After every growth the question is asked again, so a `Vec` that starts empty gets there too.

* It never looks at the names of functions. Any call in a loop behind a test that can be counted qualifies: `Vec`, `BytesMut`, hand-made buffers.
* If the data could overlap the header of the `Vec`, a test in front of the chunk decides, and the old loop runs if they do.
* Every edit is tried on a copy of the function. Only if LLVM's verifier accepts it and vector code really came out, the real function is changed.
* The outlined function is `noinline`, it and its loop are aligned to 64 bytes, and it uses `preserve_most`. If vector or float values live across the call, it uses the C convention, because `preserve_most` does not save those registers.
* It works in normal builds, with ThinLTO, with fat LTO, and with 16 codegen units. At `-O0` and `-Os` it changes nothing.

Files: `llvm-plugin/pare_vec_prefix.cpp`, `llvm-plugin/build_vec_prefix.sh`, `tools/pare_opt_vec/`, `tools/test_pare_opt_vec.py`. No existing file was changed.

## Survey: how many real loops qualify

### By what is executed (25 Train workloads, Callgrind)

| | share of executed instructions, mean |
|---|---|
| loops that fill a growing buffer | 10.54% |
| **of these qualify** | **0.00%** |
| other loops with a call behind a test that qualify | 0.00% |
| inside `grow_one`, `finish_grow` and the like | 0.06% |

17 of the 25 workloads spend nothing in such loops. The others: hound 65.87%, roxmltree 64.30%, pulldown_cmark 51.30%, json_rust 39.58%, postcard 36.92%, yazi_compress 4.06%, num_bigint 0.98%, image_gif 0.57%.

29 growing loops have at least 0.1% of a workload. None qualifies. Why, by first reason:

| loops | share, mean | reason |
|---|---|---|
| 5 | 4.35% | a way out that is not a plain branch (a `match` with many arms) |
| 17 | 3.94% | a call in every turn, or behind a test of the data |
| 2 | 1.21% | a way out that depends on the data |
| 4 | 1.02% | another loop inside |
| 1 | 0.00% | could be split, but LLVM does not vectorize the rest |

The three largest: roxmltree `_normalize_attribute` (64.10%) looks at every byte to decide what to push. hound (41.51%) can stop with an error at any sample. postcard (30.24%) decodes numbers of varying length. The growth check is not what stops LLVM there. Each step depends on the data before it.

### By what is in the source (49 Train crates, compiled as libraries)

368 loops grow a buffer, **11 qualify and become vector code**:

| crate | loops | what they do |
|---|---|---|
| tiny-skia | 1 | gray to RGBA in `Pixmap::decode_png` |
| exrs | 3, and 2 more without a growing `Vec` | rows and 16-bit values to bytes (DWA compression) |
| nom | 3 | address, digits and text of each line in `HexDisplay`, usually 16 bytes a line |
| clap | 2 | copy the names of required arguments into a list |
| pulldown-cmark | 2 | long runs of dashes in `parse_line` |

Of the rest, 155 have a call in every turn or behind a test of the data, 113 have a loop inside, 48 could be split but LLVM does not vectorize them, 38 have a way out that depends on the data or is a `match`, 3 have other reasons.

Honest limits of this count:

* Generic code is not compiled in a library, so the count is too low. In the Train program, where it is compiled, 6 loops were changed: 2 in pulldown_cmark, 2 in color_quant, 1 in gif, 1 in `http` (`BytesMut`, not `Vec`). The workloads execute practically nothing in them.
* 56 crates are in Train. 7 have no checkout here (image-png, rust-bio, bstr, needletail, arrow-rs, roaring-rs, candle). `prost` does not resolve offline.
* The brief names `urlencoding` as a crate to check. The manifest has it in Val, so I did not look at it.
* `base32` has no such loop at all. For `hound` and `claxon` the library alone shows none, because the code is generic.

## Proofs

`tools/pare_opt_vec/proofs.py`: 95 claims in 400 steps, and 43 spoiled questions. Each is asked of Bitwuzla and of Z3, and both have to give the same answer. All together it takes at most 80 seconds. By induction over the turns, for all numbers of 8, 16, 32 and 64 bits:

* In the `k` turns every push finds `len < cap`: no growth, no wraparound, also if `len > cap` at the start.
* `ptr` and `cap` stay what they were. The old loop gets the same `len`, the same position in the input, the same sum and the same memory as if it had done the `k` turns itself.
* The last turn is never among the `k`.
* The overlap test is right: ranges that pass it have no byte in common, wherever they are.

Spoiled on purpose, and refused by both solvers with a counterexample: no saturation when `len > cap`, too small an `m`, `k == turns_left`, one turn too few, no overlap test, the size of the last write forgotten, signed numbers compared as unsigned.

While I wrote the proofs, the solvers found two mistakes in my own claims. Neither was a mistake of the plugin. A review found two real ones in the plugin: steps that do not fit into 8-bit counters, and a header read too early after a store. Both are refused now, and tests cover them.

**Not proved:** that the plugin reads LLVM's code correctly, and LLVM's own `CodeExtractor` and vectorizer. That part rests on tests. The log names the form of every test the plugin wrote, and a test checks that each form is one that was proved.

## Speed

Pinned to CPU 0, 24 random orders of the functions (`--shuffle-sections`), 5 runs each, best run per order, mean of the ratios. The machine was busy with other tracks (load 5 to 8). Brackets are 95% intervals over the orders.

### Train workloads

22 of the 25 execute exactly the same number of instructions as before. The other three:

| workload | native -> vec | | instructions |
|---|---|---|---|
| pulldown_cmark | 1.156 -> 1.153 ms | 1.00x [0.97, 1.03] | +0.25% |
| yazi_compress | 0.814 -> 0.809 ms | 1.01x [0.99, 1.02] | +12 instructions |
| yazi_decompress | 0.330 -> 0.334 ms | 0.99x [0.97, 1.00] | -96 instructions |

No speedup, and no measurable loss. Timing the other 22 would only measure where the linker put things, so I did not.

### Real functions with a loop that qualifies

Public functions of Train crates, not part of the benchmark. The inputs are my own (512 x 512 PNG, 256 x 256 EXR).

| | native -> vec | | instructions |
|---|---|---|---|
| tiny-skia, decode a gray PNG | 1.52 -> 1.05 ms | **1.45x** [1.41, 1.49] | 0.68x |
| tiny-skia, decode gray with alpha | 2.13 -> 2.16 ms | 0.98x [0.97, 1.00] | 1.00x, no loop changed |
| tiny-skia, decode RGB | 2.96 -> 2.96 ms | 1.00x [0.99, 1.01] | 1.00x, no loop changed |
| exrs, decode DWA | 4.07 -> 3.98 ms | 1.02x [1.00, 1.04] | 0.95x |
| exrs, encode DWA | 9.68 -> 9.66 ms | 1.00x [0.98, 1.02] | 1.00x |

My gray PNG compresses well, so unpacking it is cheap and the pushes weigh more. With a photo the gain is smaller. The loops for RGB and for gray with alpha check the length of each piece and can panic, so they do not qualify.

### Clean push loops

Nanoseconds per call, native -> vec, for 8 to 16384 elements:

| loop | 8 | 32 | 128 | 1024 | 16384 |
|---|---|---|---|---|---|
| `Vec<u8>`, `v.push(x ^ 0x5a)`, room is there | 5.4 -> 5.4 (0.99x) | 16.8 -> 8.2 (2.03x) | 52.6 -> 8.8 (5.96x) | 432 -> 14.7 (29.24x) | 6881 -> 101 (68.03x) |
| `Vec<u8>`, `v.push(x)` | 5.2 -> 4.9 (1.06x) | 15.2 -> 6.8 (2.22x) | 52.6 -> 7.8 (6.72x) | 405 -> 11.0 (36.76x) | 6492 -> 67.6 (96.15x) |
| `Vec<i32>`, multiply and push | 5.2 -> 5.2 (1.00x) | 15.2 -> 6.8 (2.22x) | 52.8 -> 9.5 (5.55x) | 406 -> 32.5 (12.47x) | 7870 -> 955 (8.24x) |
| `Vec<f32>`, multiply and push | 5.1 -> 5.4 (0.95x) | 14.9 -> 8.3 (1.79x) | 55.1 -> 10.8 (5.10x) | 417 -> 30.0 (13.87x) | 7842 -> 965 (8.12x) |
| push and add up | 5.6 -> 5.3 (1.05x) | 15.6 -> 7.2 (2.15x) | 53.5 -> 9.9 (5.40x) | 411 -> 28.9 (14.20x) | 7952 -> 961 (8.27x) |
| two pushes per turn | 8.1 -> 7.9 (1.03x) | 27.6 -> 7.8 (3.54x) | 106 -> 14.6 (7.28x) | 827 -> 122 (6.80x) | 15309 -> 1988 (7.69x) |
| two buffers | 19.7 -> 19.4 (1.01x) | 35.5 -> 10.2 (3.44x) | 110 -> 12.9 (8.50x) | 887 -> 26.9 (32.89x) | 15659 -> 909 (17.21x) |
| `&mut Vec` inside a struct | 7.3 -> 7.1 (1.03x) | 21.7 -> 8.2 (2.63x) | 79.1 -> 9.3 (8.45x) | 622 -> 14.2 (43.86x) | 9776 -> 95.1 (103.09x) |
| push loop inside a loop, 37 a time | 6.1 -> 6.1 (1.00x) | 16.8 -> 8.1 (2.06x) | 56.7 -> 20.6 (2.74x) | 686 -> 223 (2.93x) | 10924 -> 3666 (2.96x) |
| `Vec<u8>` that starts empty and grows | 15.7 -> 16.8 (**0.93x**) | 43.1 -> 46.5 (**0.92x**) | 164 -> 137 (1.19x) | 545 -> 156 (3.47x) | 7074 -> 438 (16.16x) |
| `Vec<i32>` that starts empty and grows | 28.7 -> 29.7 (**0.96x**) | 115 -> 121 (**0.95x**) | 150 -> 123 (1.22x) | 521 -> 162 (3.21x) | 8111 -> 1310 (6.18x) |

Do not quote the 103x. These loops do nothing but push, and the data sits in the L1 cache. The small losses for a `Vec` that starts empty are the price of asking again after each growth.

### Outlining and `preserve_most`

One big function with 11 live values and a push loop in one of its arms (`machine` in `micro.rs`):

| | accesses to the stack | frame | 128 opcodes | 4096 opcodes |
|---|---|---|---|---|
| native | 66 | 120 bytes | 1.00x | 1.00x |
| vec, `preserve_most` | 65 | 120 bytes | 2.04x | 1.25x |
| vec, C convention | 67 | 120 bytes | 2.01x | 1.26x |

So the caller does not spill more, which was the goal. But the C convention does as well, and in the smaller loops it is 2% to 8% faster, because `preserve_most` has to save registers that nobody needed. I kept it as the default because the brief asks for it. `PARE_VEC_CC=c` switches it off.

## Tests

`tools/test_pare_opt_vec.py` ran twice under `pare_slot.py`, both times after deleting the plugin and all test programs: **33 of 33 pass, twice** (42 s and 41 s). The plugin builds with `-Wall -Wextra` and no warning.

What they check:

* **Same results.** 47 loops, 1700 inputs each, several seeds: contents, `len`, `capacity`, number of allocator calls and panics are equal in the native and the changed program. This covers `Vec::new()`, `with_capacity`, one place too few, input that overlaps the buffer or the header, `len > cap`, 8-bit counters that wrap, panics in the middle, big callers.
* **The code.** For the 25 loops that must qualify: vector stores and `ymm` registers in every fast function, no call in it, alignment 64. For all: the same convention at the call and in the function, every register saved that the convention promises.
* **Refusals.** Elements of size zero, ways out that depend on the data, a write to an unknown place before the header is read, broken IR.
* **Pipelines.** Fat LTO, ThinLTO, 16 units with debug info, `-O0`, `-Os`, and the changed code under AddressSanitizer.

More checks, run once:

* **Broken plugins are noticed.** I removed one safety from a copy of the plugin at a time. Without the overlap test, 1 loop gives other results. Without the saturation, 1 loop. With one turn too many, 36 of the loops crash or hang. At first the missing saturation went unnoticed, because with a `==` test plain subtraction happens to be right. A loop with `len >= cap` was added for it.
* **The plugin under AddressSanitizer and UndefinedBehaviorSanitizer:** 189 runs of `opt` over `micro.rs`, nom, tiny-skia, roxmltree, json-rust, num-bigint and what they depend on. 1932 loops tried, 0 errors.
* **All 25 Train workloads** compute the right result, native and vec.
* **`cargo test` of 13 crates, native and vec: the same outcome for every test.** 5002 tests pass in both. http 437, roxmltree 347, json-rust 220, num-bigint 204, yazi 16, yaml-rust2 175, rust-base64 329, rust-snappy 2, nom 594, tiny-skia 219, exrs 126, clap 871, pulldown-cmark 1462. In clap 23 tests fail, the same ones with and without the plugin. I looked at 20 of them: they expect a panic from a debug assertion, and I ran everything in release mode.
* **Not run:** the tests of hound (needs the ALSA library) and postcard (a dependency is not in the offline cache). In the Train program the plugin changes no loop of either crate.

## What would be next, if anything

* The hot Train loops need something else. The largest group pushes only for some bytes, or pushes a piece of varying length. AVX2 has no single instruction for that, and the escape and unescape loops would need the scan kernels of Wave C in front of them.
* 48 loops can be split but LLVM does not vectorize them. In the hot part of Train they are 0.00%, so I did not look into them.
* A Rust author should get much the same by writing `v.extend(s.iter().map(f))` instead of a push loop, if the length is known. I did not measure that.

## Housekeeping

* Nothing was pushed. No checkout in `train_targets/` or `val_targets/` was changed, all builds use exported copies under `target/`.
* No `val2`, `val3`, `val4` or sealed file was opened. One early `wc -l` over `tools/pare_bench/*` and one `ls docs` did print names of such files, and `wc` their line counts.

To repeat it (each under `pare_slot.py`):

    python3 -B tools/test_pare_opt_vec.py
    python3 -B tools/pare_opt_vec/proofs.py
    python3 -B tools/pare_opt_vec/bench_vec.py arm survey
    python3 -B tools/pare_opt_vec/survey.py run
    python3 -B tools/pare_opt_vec/survey.py static
    python3 -B tools/pare_opt_vec/survey.py report
    python3 -B tools/pare_opt_vec/bench_vec.py micro native vec --only xor_u8 new_u8 --sizes 8 32 128 1024 16384
    python3 -B tools/pare_opt_vec/bench_vec.py real tiny-skia exrs
    python3 -B tools/pare_opt_vec/sanitize.py

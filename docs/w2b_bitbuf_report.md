# W2B: refilling a bit buffer with one load

- Branch `feat/w2b-bitbuf`, based on `86db0d9`. Not pushed.
- New: `llvm-plugin/evis/evis_seq_bitbuf.cpp`, `tools/pare_opt_x86/bitbuf_planner.py`, `tools/pare_opt_x86/bitbuf_proofs.py`, `tools/test_evis_seq_bitbuf.py`.
- Changed: `evis_seq.cpp`, `evis_plan.cpp` (`isKind`, `badParams`), `plan_schema.py` (`UNNAMED`, `_bad_params`), `seq.py`. No other file.

## What you need to know first

1. **It works and it is proved, but it brings no speed in the real programs tried.** Reads of random width in `tsz` get 1.48x faster. Decoding with `tsz` the way the crate is used does not: 11% slower on smooth data, no change on noisy data. `miniz_oxide` does not change on large inputs and gets about 8% slower on many small ones.
2. **The reason is the number of turns.** The kernel costs the same for one byte and for eight. It pays from the third byte on. Real decoders mostly lack zero, one or two bytes at a time, and nothing in the loop says so.
3. **With the arbiter as it is, none of the five real loops is changed.** All four in `miniz_oxide` fail the gate `short_runs`, three of them also `breakeven`, and the one in `tsz` fails `breakeven`. The timings above are from plans written without the arbiter.
4. **Two edits in files that were off limits are needed at the merge**, see below. Without the first, `tools/test_evis_seq_plugin.py` is red.

My advice: merge it, leave the arbiter alone, and only let these loops through when a profile says that they make three turns or more on average.

## What it does

The loop stays as it is. In front of it goes a test: fewer bits than wanted, at least eight bytes left by the loop's own test, all eight in one page, and no byte of the reader struct among them. Then one load, shifts and masks do the work of all turns, and the way goes straight to the exit. Everybody else takes the old loop.

| Form | A turn | Needs |
|---|---|---|
| `msb` | `buf << 8 \| byte` | |
| `msb_top` | `buf \| byte << (56 - n)` | goal of at most 57 bits |
| `lsb` | `buf \| byte << n` | |
| `msb_skew` | `buf << 8 \| (b0 << s \| b1 >> (8 - s))` | a reader struct, at most 7 turns |

State may be in SSA values or in a reader struct. Tests on the count are not matched by their spelling: the plugin runs the test for every count and every goal, and keeps a formula only if it is right for all of them.

Refused: a test on the byte (the `0xFF` of JPEG), calls, loads of anything but the bytes, stores outside the reader, a second way through the turn, and loops that never make more than one turn.

### Where this differs from the brief

- **The page check is new.** `end - ptr >= 8` is a counter and proves nothing about memory. A loop that stops after two bytes never shows that there are eight. So the eight bytes must also be in the page of the first one, which the loop reads anyway. Close to the end of a page the old loop runs.
- **`msb_skew` is new.** The hot loop of `tsz` reads two neighbouring bytes per turn at a bit offset. None of the forms in the brief fits it.
- **`min` in a plan means bytes left** (8), as for the other kinds, and not turns.
- `types.py` was off limits, so `seq.py` registers the kind in `PLACES` when it is imported. The survey goes to its own file, `bitbuf.jsonl`.

## Proofs

31 of 31, in 14 s without any cache. Bitwuzla and Z3 have to agree on each. `noundef_gate.judge` comes first.

- **Kernels, 28 proofs:** seven variants for x86-64, v2, v3 and raptorlake, read back from the machine code. For every buffer, count, goal, eight bytes and address: it acts exactly when it may, takes `k = ceil((goal - n) / 8)` bytes, gives the buffer, count and place that `k` turns give, reads only `[ptr, ptr + 8)`, and writes only the reader. For `k = 0` nothing changes.
- **Bound:** no test on the input ends the loop before the computed number of turns.
- **Instructions:** all 164 give the same results on this processor.
- **Mutants:** all seven are `("sat", "sat")`, among them no `bswap`, a shift by 64 at `k = 0` and at `k = 8`, and seven bytes left where eight are read.
- **Per loop:** the contract of the loop is proved to be one turn of its form. The step from one turn to `k` turns rests on both proofs using the same definition of a turn.

Not proved, and written into every plan's evidence:

- that the plugin emits the right number of turns for the loop at hand,
- LLVM's alias analysis, and the test that is made when the program runs where it has no answer,
- which values after the loop are used only behind other exits (LLVM's reachability),
- that LLVM compiles the same IR correctly next to other code. In a program the bytes are not the proved ones. Compiled loops are tested instead.

There is no comparison with `x86-model` for these kernels.

## Tests

| Suite | Result |
|---|---|
| Release build, ASan+UBSan build | no warnings |
| Exported symbols | only `llvmGetPassPluginInfo` |
| `test_evis_seq_bitbuf.py`, Release and `SANITIZE=1` | 25 of 25 each |
| `test_evis_cpp_fuzz_hardening.py`, Release and ASan | 54 of 54, see below |
| `test_evis_plugin_core.py` | 64 of 64 |
| `test_pare_opt_x86.py --full` | 27 of 28 green, one skipped because `bench_x86.py` has not been run |
| `test_evis_seq_varint.py` | 24 of 24 |
| `test_evis_engine_b_planners_hardening.py` | 55 of 55 |
| `test_evis_p11a_planner.py` | 27 of 28, **one red, also on the base commit** |

- The new suite compares 26,364,000 pairs of runs in Rust and 11,534,250 in C, for v2 and for v3 each: lengths 0 to 64 next to closed pages, all counts and all goals. The kernel with the wrong guard dies at the closed page, as it should.
- The red test is `test_one_way_that_broke`: `'NoneType' object is not callable` in `pare_opt_x86_ext/proofs.py`.
- **The fuzz suite sits at its time limit.** `calls_again` with ASan takes 4.55 s of the 5 s allowed, and 4.53 s with the plugin of the base commit. It ran over in three of my seven full runs. In runs taken in turns, base and new both passed twice.
- Other suites: `arbiter_cli`, `e2_adapters`, `infra5`, `infra6` and `blackboard_router` are green on the final source. `planners_hardening`, `refusal_diagnostics`, `summary_engine_wiring` and `seq_fixes_and_cc` were green before the last rename and were not run again. `wg_g1_integration` has two red tests, the same two as on base.
- `infra5` found a mistake of mine: a field called `target` made the plan cache think that the planner reads the processor, and that stopped the sharing of plans between builds. The field is now called `goal`.

## Speed

Nanoseconds per call on an i9-14900K, with the call around it. The ranges are over 23 loops in Rust and C, `msb_skew` included in the ratios only.

| Bytes missing | Loop | Kernel | Ratio |
|---|---|---|---|
| 1 | 1.8 to 2.4 | 2.2 to 3.0 | 0.72x to 0.97x |
| 2 | 2.0 to 3.1 | 2.1 to 3.0 | 0.79x to 1.17x |
| 3 | 2.6 to 3.6 | 2.2 to 3.0 | 0.97x to 1.35x |
| 4 | 3.1 to 4.4 | 2.1 to 3.0 | 1.12x to 2.02x |
| 8 | 3.7 to 4.9 | 2.2 to 3.0 | 1.32x to 1.87x |
| 1 to 8, random | 4.3 to 6.2 | 2.2 to 3.0 | 1.77x to 2.28x |

Real crates, x86-64-v3, median of three pinned runs, same results in both builds:

| Program | Before | After | |
|---|---|---|---|
| `tsz`, reads of random width | 15.5 ns | 10.5 ns | 1.48x |
| `tsz`, smooth data, per point | 17.3 ns | 19.2 ns | **0.90x** |
| `tsz`, noisy data, per point | 16.0 ns | 16.0 ns | 1.00x |
| `miniz_oxide`, large input | 647 MB/s | 652 MB/s | 1.01x |
| `miniz_oxide`, 3000 small inputs | 5.91 ms | 6.39 ms | **0.92x** |
| `miniz_oxide`, input in pieces | 3.54 ms | 3.54 ms | 1.00x |

I also tried a cheap test that sends single bytes straight to the old loop. It made one byte neutral, two bytes slower, and `tsz` slower in all three measurements, so it is not in.

## The programs in the brief

| Program | What was found |
|---|---|
| `tsz` | one loop, lowered |
| `miniz_oxide` | four loops, lowered |
| `libbz2-rs-sys` | nine loops, refused: never more than one turn |
| `ruzstd` | one loop, refused: the place of the byte is not understood. Its fast way already uses one load |
| `jpeg_decoder` | no candidate: reads through a call and tests for `0xFF` |
| `libflate`, `claxon`, `bzip2-rs` | no candidate: `libflate` has 32 bits and reads through `io::Read`, `claxon` has 8 bits |
| `stb_vorbis`, `miniz` in C | not surveyed. From the source: 32 bits and a call per byte, and a state machine |

## For the merge

1. `tools/test_evis_seq_plugin.py`, line 44: add `"evis_seq_bitbuf"` to `UNITS`. The list is kept by hand, and without the name the harness does not load. Tried in a copy: 44 tests, as on base.
2. `tools/evis_opt/types.py`: add `"bitbuf_refill"` to the kinds of `evis_seq`. Then the `PLACES.setdefault` line in `seq.py` can go.
3. Optional: a family for the router, and `from_bitbuf` in `adapters.py`.
4. Only together with a profile: a rule in the arbiter. `breakeven` and `short_runs` ask for 16 turns or a cheap entry, and a refill never makes more than 8. A rule that fits is to ask for a measured average of three turns. I would not just lift the two gates: `tsz` and `miniz_oxide` would get slower.

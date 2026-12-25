# Wave 3 Track 3: partitions without branches

Date: 2026-12-25. Branch `feat/w3-t3-partition`, based on `3354f5f`. Engine A of `libevis.so`, its prover and its planner.

## Verdict

**GO for glidesort's shape, and it is built, proved and lowered. NO-GO for vergesort's byte offsets, which are measured and left alone.**

| | Result |
|---|---|
| `glidesort_events`, plan proved by the planner | **1.20x to 1.21x** in wall clock (6 runs), checksum right |
| The same, instructions under Callgrind | 17.41 M to 13.57 M, **-22.1%** |
| The same, if the plan goes through the arbiter | **1.12x to 1.13x**, because it starts no loop with a dear entry before 32 turns |
| The partition alone, n = 64 to 65536 | u64 **1.53x to 2.08x**, pairs of u32 **1.68x to 2.19x**, i32 **1.77x to 2.26x** |
| `vergesort_runs` | not lowered, no change. By hand 1.08x to 1.10x, but only by writing bytes that the program does not write |

Read this before quoting the numbers:

- **The production planner does not offer these loops yet.** `moving()` in `tools/evis_opt/vec.py` lists the kinds of cursor loops that are
  planned, and that file is not mine. The line for the merge is at the end.
- **One workload.** I have not run Dev-84 or any blind split. How many other real loops have this shape is not known.
- **The two workloads were open to me.** The runner of Val-Fresh v2 still calls the split blind, but its ledger holds two final scorings
  of 2026-12-25 at this commit. So these numbers are no blind result.

## Stage 3A: is it worth it?

All times on an i9-14900K, one P-core, nobody else on the machine (`evis_slot.py --exclusive --pin-cpu 4`), about 6.0 GHz (6.3 GHz for the exact u8 writer).
Speedups are the median over rounds in which the versions take turns. Every kernel was first compared with the scalar loop, on 400,000
random blocks or on all outputs, and agreed.

The bar was 1.25x for n of 256 and more, and 0.98x for n = 64, on at least one of the two shapes.

| Shape | n = 64, worst cell | n >= 256, worst cell | |
|---|---:|---:|---|
| Glidesort, u64, exact stores | 1.70x | 1.74x | **GO** |
| Glidesort, (u32, u32), exact stores | 1.85x | 1.57x | **GO** |
| Vergesort's block fill alone, bytes behind the end restored | 2.13x | 1.85x | passes, but see below |
| Vergesort's block fill alone, no extra byte touched | 1.19x | 0.96x | **NO-GO** |
| Vergesort's whole partition, bytes restored | 0.88x | 0.59x | fails on sorted keys |

### Glidesort: `partition_bidir_n`, 4 steps from the front and 4 from the back in a turn

"Wide" stores whole vectors and writes behind the end of an output. "Exact" uses masked stores, and leaves both buffers as the scalar loop does.

u64 keys:

| Keys | n | scalar ns/key | wide stores | exact stores |
|---|---:|---:|---:|---:|
| random 50% | 64 | 0.463 | 1.75x | 1.70x |
| random 50% | 256 | 0.446 | 1.91x | 1.99x |
| random 50% | 4096 | 0.447 | 1.95x | 1.98x |
| random 50% | 65536 | 0.444 | 1.66x | 1.78x |
| skewed 10% | 64 | 0.477 | 1.93x | 1.92x |
| skewed 10% | 256 | 0.454 | 1.90x | 1.95x |
| skewed 10% | 4096 | 0.446 | 1.92x | 1.95x |
| skewed 10% | 65536 | 0.440 | 1.76x | 1.79x |
| skewed 90% | 64 | 0.463 | 1.93x | 1.93x |
| skewed 90% | 256 | 0.445 | 1.87x | 1.93x |
| skewed 90% | 4096 | 0.456 | 1.86x | 1.91x |
| skewed 90% | 65536 | 0.440 | 1.67x | 1.74x |
| sorted | 64 | 0.424 | 2.25x | 2.07x |
| sorted | 256 | 0.378 | 2.41x | 2.04x |
| sorted | 4096 | 0.356 | 2.46x | 1.98x |
| sorted | 65536 | 0.354 | 2.42x | 2.00x |
| reverse | 64 | 0.498 | 1.75x | 1.83x |
| reverse | 256 | 0.508 | 1.80x | 1.84x |
| reverse | 4096 | 0.505 | 1.86x | 2.03x |
| reverse | 65536 | 0.494 | 1.86x | 2.02x |

(u32, u32), the first one is the key:

| Keys | n | scalar ns/key | wide stores | exact stores |
|---|---:|---:|---:|---:|
| random 50% | 64 | 0.518 | 2.06x | 2.12x |
| random 50% | 256 | 0.464 | 1.96x | 2.04x |
| random 50% | 4096 | 0.513 | 1.58x | 1.57x |
| random 50% | 65536 | 0.450 | 1.67x | 1.83x |
| skewed 10% | 64 | 0.488 | 1.92x | 1.98x |
| skewed 10% | 256 | 0.491 | 2.07x | 2.13x |
| skewed 10% | 4096 | 0.438 | 1.86x | 1.90x |
| skewed 10% | 65536 | 0.440 | 1.77x | 1.82x |
| skewed 90% | 64 | 0.473 | 1.94x | 1.99x |
| skewed 90% | 256 | 0.477 | 2.01x | 2.07x |
| skewed 90% | 4096 | 0.437 | 1.81x | 1.86x |
| skewed 90% | 65536 | 0.447 | 1.69x | 1.78x |
| sorted | 64 | 0.427 | 2.29x | 1.99x |
| sorted | 256 | 0.379 | 2.34x | 1.93x |
| sorted | 4096 | 0.357 | 2.43x | 1.93x |
| sorted | 65536 | 0.355 | 2.37x | 1.94x |
| reverse | 64 | 0.508 | 1.78x | 1.85x |
| reverse | 256 | 0.515 | 1.82x | 1.94x |
| reverse | 4096 | 0.501 | 1.85x | 2.02x |
| reverse | 65536 | 0.498 | 1.88x | 2.03x |

### Vergesort: the block fill of `partition_right_branchless<unsigned long*>`, 64 keys to u8 offsets

"Bytes restored" writes eight bytes and puts back what was behind the end. That is only right in memory that nobody else can see.

| Keys | n | scalar ns/key | 4 at once | 8 at once | 8, bytes restored |
|---|---:|---:|---:|---:|---:|
| random 50% | 64 | 0.253 | 2.14x | 2.78x | 2.20x |
| random 50% | 256 | 0.223 | 1.93x | 2.28x | 1.97x |
| random 50% | 4096 | 0.220 | 2.15x | 2.61x | 1.85x |
| random 50% | 65536 | 0.218 | 2.14x | 2.65x | 1.94x |
| skewed 10% | 64 | 0.250 | 2.08x | 2.72x | 2.17x |
| skewed 10% | 256 | 0.222 | 1.94x | 2.29x | 2.01x |
| skewed 10% | 4096 | 0.218 | 2.14x | 2.57x | 2.02x |
| skewed 10% | 65536 | 0.216 | 2.11x | 2.62x | 2.01x |
| skewed 90% | 64 | 0.246 | 2.13x | 2.77x | 2.34x |
| skewed 90% | 256 | 0.220 | 1.89x | 2.25x | 1.95x |
| skewed 90% | 4096 | 0.221 | 2.12x | 2.59x | 1.96x |
| skewed 90% | 65536 | 0.219 | 2.12x | 2.64x | 2.04x |
| sorted | 64 | 0.245 | 2.08x | 2.71x | 2.13x |
| sorted | 256 | 0.220 | 1.92x | 2.26x | 2.05x |
| sorted | 4096 | 0.216 | 2.13x | 2.60x | 2.24x |
| sorted | 65536 | 0.214 | 2.10x | 2.61x | 2.19x |
| reverse | 64 | 0.247 | 2.11x | 2.75x | 2.17x |
| reverse | 256 | 0.220 | 1.90x | 2.26x | 2.01x |
| reverse | 4096 | 0.219 | 2.09x | 2.57x | 2.08x |
| reverse | 65536 | 0.217 | 2.09x | 2.61x | 2.28x |

The same with a writer that touches no other byte:

| Keys | n | scalar ns/key | exact u8 writer |
|---|---:|---:|---:|
| random 50% | 64 | 0.234 | 1.25x |
| random 50% | 256 | 0.210 | 0.96x |
| random 50% | 4096 | 0.206 | 1.14x |
| random 50% | 65536 | 0.204 | 1.14x |
| skewed 10% | 64 | 0.232 | 1.19x |
| skewed 10% | 256 | 0.210 | 0.96x |
| skewed 10% | 4096 | 0.205 | 1.10x |
| skewed 10% | 65536 | 0.204 | 1.11x |
| skewed 90% | 64 | 0.234 | 1.27x |
| skewed 90% | 256 | 0.210 | 0.98x |
| skewed 90% | 4096 | 0.209 | 1.17x |
| skewed 90% | 65536 | 0.206 | 1.16x |
| sorted | 64 | 0.232 | 1.26x |
| sorted | 256 | 0.210 | 0.96x |
| sorted | 4096 | 0.207 | 1.14x |
| sorted | 65536 | 0.205 | 1.15x |
| reverse | 64 | 0.234 | 1.27x |
| reverse | 256 | 0.210 | 0.97x |
| reverse | 4096 | 0.207 | 1.16x |
| reverse | 65536 | 0.208 | 1.18x |

The whole partition around it. n = 64 and sorted keys never get to the block loop, so the numbers there are about everything around it. That
they move at all I put down to the layout of the code. I did not test that.

| Keys | n | scalar ns/key | 8 at once | 8, bytes restored |
|---|---:|---:|---:|---:|
| random 50% | 64 | 0.697 | 0.99x | 0.92x |
| random 50% | 256 | 0.461 | 1.22x | 1.19x |
| random 50% | 4096 | 0.353 | 1.38x | 1.45x |
| random 50% | 65536 | 0.344 | 1.70x | 1.57x |
| skewed 10% | 64 | 0.723 | 0.64x | 0.94x |
| skewed 10% | 256 | 0.531 | 1.10x | 1.32x |
| skewed 10% | 4096 | 0.304 | 1.58x | 1.56x |
| skewed 10% | 65536 | 0.290 | 1.45x | 1.48x |
| skewed 90% | 64 | 0.694 | 1.06x | 0.93x |
| skewed 90% | 256 | 0.464 | 1.37x | 1.25x |
| skewed 90% | 4096 | 0.369 | 2.00x | 1.76x |
| skewed 90% | 65536 | 0.365 | 1.90x | 1.81x |
| sorted | 64 | 0.326 | 0.98x | 0.88x |
| sorted | 256 | 0.182 | 1.00x | 0.61x |
| sorted | 4096 | 0.100 | 1.00x | 0.60x |
| sorted | 65536 | 0.094 | 0.99x | 0.59x |
| reverse | 64 | 0.590 | 1.01x | 0.90x |
| reverse | 256 | 0.440 | 1.25x | 1.12x |
| reverse | 4096 | 0.410 | 1.63x | 1.60x |
| reverse | 65536 | 0.407 | 1.72x | 1.71x |

### Both workloads with the kernels put in by hand

| Workload | scalar | wide / 8 at once | exact / bytes restored |
|---|---:|---:|---:|
| `glidesort_events` (3 runs) | 0.950 to 0.956 ms | 1.312x to 1.320x | 1.261x to 1.270x |
| `vergesort_runs` (12 link orders) | 1.255 ms | 1.095x, worst order 1.083x | 1.083x, worst order 1.069x |
| `glidesort_events`, instructions | 17,889,867 | 12,442,925 | 12,844,571 (-28.2%) |
| `vergesort_runs`, instructions | 14,934,990 | 10,819,819 | 11,210,716 (-24.9%) |

**Why vergesort's offsets are not lowered.** AVX2 has no masked store for bytes. The fast versions write up to seven bytes that the program does
not write. That breaks the rule of this track, unless the buffer is proved private, and vergesort's buffers go through `inttoptr`, so LLVM no
longer knows where they come from. The version that writes nothing else runs at 0.96x to 1.18x for n >= 256. The plugin now recognises both
fill loops, 8x unrolling included, and refuses them with "elements of another size than 4 or 8 bytes".

## Stage 3B: what is in the plugin

A loop is a partition if one turn is 4, 8, 12 or 16 copies of one step:

- each step writes its element, or a number, at up to four cursors, and moves some of them on by one element if a comparison says so,
- outputs take the elements that are kept or the others, and grow upwards or downwards,
- the input is read from the front, from the back, or from both ends in one turn (two groups of steps),
- elements have 4 or 8 bytes. Cursors have 64 or 32 bits,
- comparisons are about integers. Floating point is refused, as before.

One turn stays one turn. Four steps at a time become a compare, `vmovmskpd` or `vmovmskps`, one row of a table (order of the lanes, and
which places are written), a permutation, a masked store for each output, and `popcnt`. The rows are one table of 4 KB (elements of 4 bytes) or 8 KB (8 bytes), once for each module.

In front of the loop the code asks whether all areas are apart, or an output runs behind its own input, as in the first pass of an in-place
sort. If not, an untouched copy of the loop runs. A loop that is nearly a partition but not quite goes to the older kinds, as before.

## The proofs

Every question that a solver gets goes to Bitwuzla and to Z3, and both have to say `unsat`. Some steps of the proof about one turn are plain rewriting and need no solver. The kernels are read from the bytes of the ELF file, not from the IR.

| Proof | What it says |
|---|---|
| One turn | One turn of the contract from layer 1 does what the plugin says: which element goes where, in which order, how far each cursor moves. The poison gate runs first |
| `whole` | Machine code: the comparison bits, the values that are written and the new cursors are those of the program |
| `four`, for each of the 16 masks | Machine code: each place that the program writes holds the right element, in the right order. The cursor moves by `popcnt(mask)`, or by the number of zeros, up or down. Nothing else changes, and no other instruction than a masked store touches the output |
| `cut entrance` | The IR in front of the loop: if it says yes, no turn mixes up two areas and no size wraps around, for all turns and all addresses |

- **The masks are all of them.** The lanes are 4, so W = 4 and 0 to 15 is every one, and a turn of 8 or 16 steps is two or four such pieces. For each
  output that makes 104 questions.
- **No byte too many.** A blend that puts the old bytes back would pass a proof about values, so it is refused by the kind of the instruction. A test
  also runs all loops with the last output byte in front of a page that nobody may touch.
- **Keys that may be undef or poison.** Each load of the fast loop has one use, a `freeze`. A key made with `nsw` loses the flag. `or disjoint` is refused, and
  so is a `freeze` of a key that may be undef if the raw element is written as well.
- The 19 loops of the test file need 49 different proofs with 1,927 questions. Glidesort's five loops
  need 18 with 1,237 questions, and 53 to 74 goals for each turn.

**What these proofs do not cover**, as for the other kernels of Engine A:

- The machine code that is proved is that of the pieces, each compiled by itself. That LLVM makes the same of them inside the loop is not proved.
- The branches around them, the untouched copy and the values behind the loop are not proved either. They are tested: with other lengths, other shares
  of kept elements, overlapping areas and guard pages, always against the scalar loop.
- Undef and poison are plain numbers for the solvers. The gate and the `freeze` behind each load take care of them.
- Areas that LLVM's alias analysis already calls apart are not asked about again.

| Wrong on purpose | Both solvers |
|---|---|
| A wrong byte in the table: another lane, or another place | sat |
| Another count instead of `popcnt` | sat |
| Two kept elements in the other order | sat |
| A store of all four places | sat, or refused as no masked store |
| A load, a blend and a plain store | refused |
| `<=` for `<`, a wrong carried value, a wrong bit | sat |
| One question about two areas left out (aliasing), for each of them | sat, for that pair alone |
| Half elements, or too many turns, let through | sat |
| Input read after a later place was written | refused |
| Key with a range but without `noundef` | refused |

## Live

`glidesort_events` (75,000 pairs of u32, sorted by the first one) from `val_fresh_v2_src`, rustc with the plugin, the plan proved by
`dynout_planner.py`. All five loops are lowered: 41 to 55 instructions for a turn, where the source has 91 to 108.

| | plain | with the plan | |
|---|---:|---:|---:|
| Checksum | `2b388f99a6c95851` | `2b388f99a6c95851` | same |
| Wall clock, medians of 3 runs | 0.946, 0.885, 0.890 ms | 0.780, 0.732, 0.735 ms | 1.212x, 1.207x, 1.208x |
| 3 runs before, same binary | 0.874, 0.869, 0.883 ms | 0.723, 0.724, 0.735 ms | 1.204x, 1.206x, 1.204x |
| Instructions (Callgrind) | 17,412,643 | 13,568,862 | -22.1% |

The partition alone, each cell the median of 7 process starts, lowest and highest cell:

| Elements | n = 64 | n >= 256 | single runs, all cells |
|---|---:|---:|---:|
| u64 | 1.63x to 2.08x | 1.53x to 2.06x | 1.46x to 2.20x |
| (u32, u32), first one is the key | 1.69x to 2.05x | 1.68x to 2.19x | 1.49x to 2.28x |
| i32 | 1.77x to 1.96x | 1.92x to 2.26x | 1.62x to 2.30x |

**The same binary has two speeds.** For u64 at n = 4096 some process starts give 1.64x to 1.68x and the others 2.06x to 2.09x. Where the buffers lie in
memory is my guess. I have not tested it.

`vergesort_runs`: no loop of it is lowered, so its code stays what it was.

The gain on the workload is smaller than on the partition alone. Half of its 7,681 partition calls have fewer than four turns. How the start
of the fast loop matters (plans by hand, two runs each):

| Fast loop from | 2 turns | 8 | 16 | 32 |
|---|---:|---:|---:|---:|
| `glidesort_events` | 1.200x, 1.205x | 1.172x, 1.173x | 1.147x, 1.146x | 1.132x, 1.124x |

So a plan without the arbiter says 2, and the cost record says 32 for an entry of more than 24 uops. Otherwise the arbiter would refuse
glidesort's loops ("an entry is too much for 16 turns").

## Tests

- `tools/test_evis_w3_simd_partition.py`: 32 tests, all pass, about a minute.
- `tools/test_evis_vec_dynout.py`: all 52 tests pass.
- Release and `SANITIZE=1` builds: no warning under `-Werror`. The sanitizer build surveys and lowers all test loops with the same result.
- 19 other suites that use these files: 11 pass, 8 are red. On a copy of `3354f5f` the same 8 are red with the same failing tests
  (`prover_hardening`, `h1_ir_parity`, `p11a_planner`, `wg_g1_integration`, `walker_proofs`, `wg_g2_regressions`, `c5b_fixes`, `loop_profile`).

Two bugs came out of these tests, and both are fixed:

- Loops that write a number before they look at the element (Rust sorts do that) were allowed to run in place. The proof refused them, so nothing wrong could
  have been lowered. The plugin now asks whether the areas are apart.
- My matcher took a loop away from the older expansion kernel and then refused it.

## Limits

- Loops with one step in a turn are not covered, only source that is unrolled, or that LLVM has unrolled before the plugin sees it.
- A store whose address is chosen by a `select`, as in the stable partition of Rust's `std`, does not match.
- If one scan fills one array from both ends (what is kept to the front, the rest to the back), the untouched copy always runs: the check does not use that the two
  numbers add up to n. Glidesort is not concerned, for its two scans fill half of the array each.

## For the merge

In `moving()` of `tools/evis_opt/vec.py` one more kind, off or on by default as the owner likes:

```python
("PARTITION", ("partition",))    # EVIS_DYNOUT_PARTITION
```

The planner already listens to `EVIS_DYNOUT_PARTITION=0`.

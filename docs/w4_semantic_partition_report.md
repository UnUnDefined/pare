# Wave 4 Track 2: partitions by what they do, not by how they are written

Date: 2026-12-25. Branch `feat/w4-t2-partition`, based on `eacdb59`. Engine A of `libevis.so`, its prover, its planner and `tools/evis_opt/vec.py`.

## Verdict

**GO. Both sorts that Wave 3 missed are now lowered, proved and faster. Glidesort keeps its gain. Vergesort is not touched.**

| Workload | Instructions | | Wall clock, median | | Rounds in turns | Checksum |
|---|---:|---:|---:|---:|---:|---|
| `fluxsort_keys` (C) | 18,120,720 to 12,008,721 | **x1.509** | 0.9730 to 0.6141 ms | **x1.584** | x1.573, 21 rounds | right |
| `pdqsort_samples` (Rust) | 19,801,210 to 17,030,758 | **x1.163** | 1.6666 to 1.6033 ms | **x1.040** | x1.045, 21 rounds | right |
| `glidesort_events` (Rust) | 17,889,867 to 15,260,428 | **x1.172** | 0.9538 to 0.8609 ms | **x1.108** | x1.123, 21 rounds | right |
| `vergesort_runs` (C++) | 14,934,990, no change | x1.000 | same binary as plain clang | x0.999 | x1.002, 31 rounds | right |

Production path: `evis-rustc`, `evis-cc` and `evis-c++` with the normal planner and arbiter, all switches at their defaults. Clock: i9-14900K, one P-core,
nobody else on the machine (`evis_slot.py --exclusive`). "Rounds in turns" is the median of the ratios of neighbouring runs. The four programs were built again with
the final plugin and are byte for byte those that were timed.

Read this before quoting the numbers:

- **These four are open workloads.** The work was done with them in view, so they say nothing about unseen code.
- **Dev-84 has no loop of this kind.** Its plans hold 315 loops to lower and none is from this engine, so the change neither wins nor loses
  anything there. All 84 results are right. I did not run the base commit next to it.
- **The bounds of the task hold**: glidesort at least 1.15x and 1.06x, vergesort at least 0.995x.

## What is new

**Fluxsort**: `*(cmp ? pta : ptx) = v`, one store whose address is chosen.

- A store to a chosen address becomes two outputs with the same mask, one with its opposite. Each writes only the places that the program writes ("tight").
- The pivot that is read again in each step is a steady area. It is loaded once for each turn of the new loop, frozen, and the code in front of the loop asks whether it
  is apart from every output. If it is not, the old loop runs.
- The value of `run` and other sums over the elements are worked out behind the loop from what is known of the cursors.
- Loops with one or two steps in a turn: 4 or 8 turns become one, if the loop can make at least 16. Loops with three steps stay as they are.

**Pdqsort**: offsets of one byte that go to a buffer on the stack.

- AVX2 has no masked store for bytes, so eight bytes are written each time. That is allowed only in a buffer that nobody else can see: a static `alloca` of 16 to 256 bytes
  whose address is not stored, not turned into another pointer by way of a number and not given to a function that may keep it.
- **What lies behind the cursor is put back.** The task asked for these bytes to be dead. I do not rely on that: the buffer is copied before the loop, and eight bytes
  behind the last cursor are restored from the copy. So the buffer ends up exactly as the program leaves it.
- In front of the loop the code asks whether everything would fit even if each element were kept. The last one to eight steps are always done by the old loop.

**All of them**: elements of 1, 4 and 8 bytes and pairs of 32 bits, 4 or 8 lanes at once. Integers only.

**`vec.py`**: filters without a branch (`*out = x; out += keep`) are planned by default from 64 turns on. Those with an `if` are refused by `blind()` as before.

| Filter without a branch, any share kept | 16 turns | 64 | 1024 |
|---|---:|---:|---:|
| 8 bits | 0.86x to 0.90x | 1.02x | 1.16x to 1.18x |
| 32 bits | 0.78x to 0.81x | 1.23x | 1.57x |

The partition alone, 4096 elements, half of them kept, against LLVM -O3: 32-bit keys with a chosen address **4.00x**, 64-bit keys 2.28x, one step in a turn 4.56x, offsets to a buffer
1.58x. A later run on a busier machine gave 3.79x, 2.31x, 4.38x and 1.59x.

### The decision about offsets of one byte

They stay on. Three timings of `pdqsort_samples` gave x1.039, x1.054 and x1.040, and no other sort lost anything. The gain in time is much smaller than the gain in instructions.

### Why vergesort is not lowered

It rounds its buffers up to a cache line, and the pointer goes through a number and back. Then nothing says any more that the address is private. The plugin sees both loops and
refuses them ("elements of another size than 4 or 8 bytes").

## The proofs

Every question goes to Bitwuzla and to Z3, and both have to say `unsat`. The kernels are read from the bytes of the ELF file. The test file has 28 loops:

| | Questions |
|---|---:|
| Turns, code in front of the loops, machine code of the turns | 3,678 |
| 16 pieces that write 4 or 8 steps, each of the 16 or 256 masks by itself | 13,760 |
| Copying a buffer and putting back eight bytes, for 100 and 128 bytes | 864 |
| **All** | **18,302** |

The first line also counts goals that plain rewriting settles without a solver. For fluxsort's loop: 78 goals for a turn, 69 of them solver questions, 29 for the code in front, 23 for the machine code, and 2,048 for each output.

What was asked for, and where it is proved:

1. **Exact bytes, for every mask**: `four`. Each place holds the right element in the right order, and nothing else changes. For a buffer, up to eight bytes from the cursor may change.
2. **Cursors**: `four` gives `popcnt(mask)` or the number of zeros, and the turn's goals tie that to the program's cursors.
3. **Buffer**: every store lies inside it, and afterwards every byte is the one that the program would leave (`buffer_queries`, `saved`).
4. **In place**: no place is written before the element there has been read, for all numbers of turns (`cut entrance`).
5. **Freeze**: each load and each mask has one frozen value. That is a check of the IR and a mutant, not a solver proof.

### Wrong on purpose

242 mutants, all refuted. Where solvers were asked, both said `sat`.

| | Mutants |
|---|---:|
| A wrong byte in a table | 26 |
| A wrong bit of the mask | 16 |
| A wrong count | 16 |
| A store that is too wide (12 refused by the kind of the instruction, 4 `sat`) | 16 |
| A mask that is not frozen and is used twice | 16 |
| Machine code of the turn's front | 9 |
| The buffer not saved or not put back right | 3 |
| A question about two areas left out, the pivot against each output included | 16 |
| Half elements | 2 |
| Too many turns, or a number that wraps around | 5 |
| No room behind the cursor | 12 |
| Descriptions and contracts that do not fit the loop | 105 |

Also refused, by the plugin: six ways for a buffer's address to get out, buffers that are too large or of unknown size, and a volatile pivot. A filter with an `if` still meets `blind()`.

### What is not proved

- `privateRoom` (nobody else knows the buffer) and LLVM's alias analysis are code, not solver proofs.
- That LLVM compiles the pieces in the loop as it compiled them alone.
- What carries values from turn to turn around the pieces. One case is worth a name: a piece that writes offsets is right if all eight lanes start with the first step's offset.
  `test_the_offsets` checks that in the IR, and the compiled loops agree with the scalar ones.

## Tests

- `tools/test_evis_w4_semantic_partition.py`: 42 tests, all pass.
- **ASan and UBSan**: no finding. All loops surveyed and lowered through `opt`, and the output is the same as from the release build.
- Release and sanitizer builds: no warning under `-Werror`. The only exported symbol is `llvmGetPassPluginInfo`.
- 24 other suites. 17 pass, among them all of `test_evis_w3_simd_partition` and `test_evis_vec_dynout`. 7 are red, with the same failing tests as on `eacdb59`: `h1_ir_parity` (10), `prover_hardening` (3),
  `c5b_fixes` (2), `wg_g1_integration` (2), `wg_g2_regressions` (2), `walker_proofs` (1), `loop_profile` (1).

One of my own tests was wrong until the last run: it gave the offset piece eight different start values where the loop gives eight equal ones. The code and the proof were right, the test is corrected.

In the Dev-84 run one planner (`coldexit`, not part of this track) ran out of time on one loop of a DNS crate while other suites were running.

## For whoever merges this

- **`has_runtime_backoff` is a stopgap.** The arbiter has no word for "this loop takes the same time whatever the data is". `vec.py` therefore sets `has_runtime_backoff` for filters without a branch,
  though they have no backoff. A field of its own in the arbiter would be cleaner. That file is not mine.
- **Switches**: `EVIS_DYNOUT_COMPACT=0` turns off filters and buffer offsets. Not set means only loops without a branch. `1` also offers those with an `if`, which `blind()` still refuses. `EVIS_DYNOUT_PARTITION=0` turns
  off the rest.
- Stored proofs and plans for this engine are made again once.

## Limits

- One, two, 4, 8, 12 or 16 steps in a turn. Three are refused.
- No floating point keys.
- The arbiter lets the new loops of the three sorts start at 32 turns, because the entry is dear. Shorter partitions run as before.

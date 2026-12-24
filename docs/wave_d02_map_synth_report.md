# Wave D, Track 2: vector bodies for one-byte maps

Branch `feat/wd-map-synth`, based on `be2e14e`. 2026-12-23. Code in `tools/pare_opt_synth/`, tests in `tools/test_pare_opt_synth.py`.

## The short version

- **It works.** Give it a table of 256 bytes and the set of legal bytes, and it returns an AVX2/GFNI loop with a proof. The search takes 1 to 441 microseconds. All 80 kernels (40 functions, with and without GFNI) are proved by Bitwuzla and Z3 and are exact on this CPU.
- **Train has almost nothing for it.** All 49 Train crates together contain 12 different functions that fit. All 12 get a body of at most 9 instructions (11 without GFNI), so D1's stop sign (fewer than 10 short bodies) is passed on paper. But only one of these loops is hot: `HeaderName::from_bytes`, 5.0% of the `http` workload.
- **That one hot loop would get slower, not faster.** Its header names are 12 to 33 bytes long. The vector part starts at 40 bytes and pays from about 96. At such lengths the kernel runs at 0.6x to 0.8x of the speed of the same loop in Rust. I measured that on the loop alone, not inside the workload.
- **So expect no speedup on Train from this track today.** The limit is what programs contain and what Pare captures. Finding bodies is no longer the problem.
- hex, base32 and base64 are hot, and none of them is a one-byte map. They move bits between bytes, and most of their tables are only known at run time. That is the work worth doing next.

## 1. Census of Train

Scanned: all code of the 49 Train crates (`prost` does not build offline, so it counts as empty) and the linked program that the Train workloads run. `urlencoding` and `toml` from the task are Val-1 crates, not Train, so I did not look at them. No Val-2, Val-3 or Val-4 file was opened.

14,728 loops, 11,645 with a complete contract, 1,662 of those load single bytes and write something. Each of the 1,662 is in exactly one class:

| Class | Loops | Different | Functions f | Run by a workload | At least 1% of one |
|---|---|---|---|---|---|
| `Map`: one byte in, one out | 43 | 26 | 10 | 2 | 1 |
| `CheckedMap`: the same, an illegal byte ends the loop | 47 | 40 | 2 | 0 | 0 |
| Map, but the table is only known at run time | 10 | 10 | | 0 | 0 |
| Mixes several bytes, known function | 58 | 57 | | 0 | 0 |
| Mixes several bytes, table only known at run time | 24 | 24 | | 5 | 5 |
| Everything else (state machines, pushes, copies, calls, reversals) | 1,480 | | | | |

- **Map:** http `HEADER_CHARS` and `HEADER_CHARS_H2`, digit to ASCII and upper case (num-bigint), zip path and upper case (calamine), space to dash (clap), invert (tiny-skia), and fix, upper and complement (fxread).
- **CheckedMap:** both are copies that stop at a bad byte. http `METHOD_CHARS` (method names, a few bytes long) and the ASCII copy of `encoding_rs`, which calamine and yaml-rust2 contain many times. No Train crate has a checked decoder of the kind "one character in, one value out, stop at a bad one" as a loop of its own.
- **Bit regroup plus map:** `hex` decode is 2 bytes in, 1 out. `hex` encode is 1 in, 2 out. `rust-base64` has 6 such loops, all with a table that comes in through a pointer. `base32` copies blocks through a buffer inside its loop, so it ends up under "everything else".
- **Mixing bytes is mostly not text.** PNG filters, colour transforms and sorting networks are the larger part of that class.
- All 90 Map and CheckedMap loops (66 different contracts) are also proved against their contracts by both solvers, so the class is not a guess.

A control file with 14 loops of known class (`native/controls.rs`) checks that the census finds maps that are there and refuses look-alikes.

## 2. What was built

| Part | File | What it does |
|---|---|---|
| Capture | `capture.py`, `census.py` | Reads f and the legal bytes out of a contract, and proves them |
| Tier 0 | `answer_book.py` | Remembers answers and failures. Key: width, legal bytes, table, CPU features. Every hit is recomputed on all 256 bytes, 23 microseconds on average |
| Tier 1 | `closed_form.py`, `native/synth.rs` | Closed forms A to G, plus H, all with don't-cares |
| Tier 2 | `tier2_search.py` | Offline search, up to 5 instructions. Stops after 3,000,000 candidates, so the answer is the same on every machine. That took at most 1.71 s on a quiet machine and 2.22 s on a busy one, slightly over the 2.0 s of the task |
| Kernels | `codegen.py` | `Map` and `CheckedMap` machine code |
| Proofs | `proofs.py`, `x86model.py` | Section 3 |
| Front door | `synthesize.py` | Contract in, proved kernel or a reason out |

The Rust engine is not trusted. Python checks each of its answers on all 256 bytes, with its own definition of every instruction.

**Search time** for D1's 30 functions, measured on the busy machine: median 64 microseconds with GFNI and 101 without, slowest 441 (rot13). The goal of 0.1 ms holds for 17 of 30 with GFNI and 15 of 30 without. All are below 0.5 ms.

**Step H is my addition.** Many decoders say "255 if bad". A to G have no short form for that. H takes a short body that is only right on the interesting bytes, builds a mask from the legality test, and merges the two.

| Function | D1 -> now, instructions |
|---|---|
| hex value, 255 if bad | 14 -> 8 (1.8x) |
| base32 value, 255 if bad | 18 -> 8 (2.3x) |
| base64 value, 255 if bad | 26 -> 9 (2.9x) |
| base64 value, checked | 6 -> 3 (2.0x) |
| rot13 | 14 -> 10 (1.4x) |

No function needs more instructions than in D1. Checking first and then using the legal-only body gives 2, 2 and 3 instructions for hex, base32 and base64, plus 5 for the test.

**Cost gate:** up to 18 instructions are accepted, 19 to 26 must win a measurement, more stay scalar. The gamma curve (57) and the random permutation (65) are refused. The clock agrees: they would gain 1.1x.

## 3. What is proved, and by what

1. **The loop, once for `Map` and once for `CheckedMap`.** 163 and 173 queries, each refuted by Bitwuzla and by Z3. For every length, content and address, the kernel writes the same bytes as the scalar loop, returns the same count, reads only `src[0..n)`, and ends.
2. **Each kernel's machine code.** Outside the body it must be the proved loop, instruction by instruction. Inside, both solvers show that every lane is f of its own byte for all legal bytes, and that the legality test is true for 32 legal bytes and nothing else.
3. **The instructions in x86-model.** AnTT proves one theorem per vector instruction, for all register contents: all 15 from the task, no axioms, rechecked by `antt-core`. `vpmovmskb` and `vptest` have no such theorem. They are compared on 8 states each.
4. **This CPU.** 46 kinds of instructions agree with the solver formulas in 3,026 runs.

**Spoiled versions are refused.** Wrong constants, matrix bits, operations and table entries, a hex body used without its check, a constant that differs in one lane, and 9 broken loops: both solvers find a counterexample to each of them, or the kernel is refused before the solvers are asked. Each of the 15 theorems and 17 state checks has a wrong twin that AnTT refuses.

**Overlap rule.** The task asked for `dst == src || apart(dst, src, n)`. The kernels do better: from 40 bytes on, the vector loop is only skipped if `dst` starts 1 to 31 bytes after `src`. Every other overlap gives exactly what the scalar loop gives, and that is part of the proof.

**Still taken for granted**

- `src[0..n)` is readable, `dst[0..n)` is writable, and nobody else changes them meanwhile.
- For a plain `Map` whose table has gaps: no illegal byte comes in.
- The link between the AnTT theorems and the solver formulas is a comparison on every byte value of the first operand and samples of the second. It is not a proof.
- The scalar instructions around the body are checked against the CPU, not in x86-model.

## 4. Speed on the i9-14900K

Nanoseconds for 32 bytes, buffer of 4,096 legal bytes, pinned to CPU 0, fastest of many rounds, `prev -> newest (multiplier)`. Other agents were running, so differences below about 10% mean nothing.

- **Table loop:** `dst[i] = table[src[i]]`.
- **As shipped:** the natural Rust loop, `rustc -O` for any x86-64. I wrote these loops after the crates' source, they are not the crates themselves.
- **Native:** the same loop with `-C target-cpu=native`, so LLVM may use AVX2 and GFNI.

| Function | Body | Table loop | As shipped | Native |
|---|---|---|---|---|
| hex digit of 0..15 | 1 | 4.34 -> 0.34 (12.7x) | 5.55 -> 0.34 (16.2x) | 8.40 -> 0.34 (24.6x) |
| base32 char of 0..31 | 3 | 4.16 -> 0.44 (9.5x) | 5.49 -> 0.44 (12.5x) | 8.09 -> 0.44 (18.5x) |
| base64 char of 0..63 | 5 | 4.24 -> 0.48 (8.8x) | 5.56 -> 0.48 (11.5x) | 8.25 -> 0.48 (17.1x) |
| hex value, 255 if bad | 8 | 4.23 -> 0.62 (6.9x) | 2.33 -> 0.62 (3.8x) | 1.16 -> 0.62 (1.9x) |
| base32 value, 255 if bad | 8 | 4.25 -> 0.66 (6.4x) | 5.46 -> 0.66 (8.2x) | 7.99 -> 0.66 (12.0x) |
| base64 value, 255 if bad | 9 | 5.63 -> 0.65 (8.6x) | 5.21 -> 0.65 (8.0x) | 7.52 -> 0.65 (11.5x) |
| hex value, checked | 2 | 9.40 -> 0.62 (15.2x) | 6.08 -> 0.62 (9.8x) | 6.09 -> 0.62 (9.8x) |
| base32 value, checked | 2 | 9.40 -> 0.76 (12.4x) | 6.20 -> 0.76 (8.2x) | 6.21 -> 0.76 (8.2x) |
| base64 value, checked | 3 | 9.40 -> 0.67 (14.1x) | 6.09 -> 0.67 (9.1x) | 6.08 -> 0.67 (9.1x) |
| ASCII lower case | 4 | 4.23 -> 0.43 (9.8x) | 0.66 -> 0.43 (1.5x) | 0.34 -> 0.43 (0.8x) |
| ASCII upper case | 4 | 4.15 -> 0.42 (9.9x) | 0.65 -> 0.42 (1.5x) | 0.36 -> 0.42 (0.9x) |
| rot13 | 10 | 4.15 -> 0.68 (6.1x) | 3.40 -> 0.68 (5.0x) | 1.67 -> 0.68 (2.5x) |
| bit reverse | 1 | 4.23 -> 0.34 (12.6x) | 1.93 -> 0.34 (5.7x) | 0.16 -> 0.34 (0.5x) |
| rotate by 3 | 1 | 4.23 -> 0.34 (12.6x) | 0.68 -> 0.34 (2.0x) | 0.17 -> 0.34 (0.5x) |
| Gray code | 1 | 4.15 -> 0.33 (12.6x) | 0.51 -> 0.33 (1.6x) | 0.16 -> 0.33 (0.5x) |
| zigzag decode | 1 | 4.16 -> 0.33 (12.7x) | 0.65 -> 0.33 (2.0x) | 0.30 -> 0.33 (0.9x) |
| DNA complement | 1 | 4.23 -> 0.33 (12.7x) | 0.82 -> 0.33 (2.4x) | 0.35 -> 0.33 (1.0x) |
| CRC-8 step | 1 | 5.66 -> 0.35 (16.3x) | 6.06 -> 0.35 (17.4x) | 6.99 -> 0.35 (20.1x) |
| AES S-box | 1 | 4.24 -> 0.35 (12.1x) | 4.23 -> 0.35 (12.1x) | 6.72 -> 0.35 (19.3x) |
| AES inverse S-box | 2 | 4.31 -> 0.36 (11.8x) | 4.31 -> 0.36 (11.8x) | 6.73 -> 0.36 (18.5x) |
| popcount | 5 | 4.23 -> 0.48 (8.9x) | 1.35 -> 0.48 (2.8x) | 0.35 -> 0.48 (0.7x) |
| leading zeros | 4 | 4.23 -> 0.42 (10.0x) | 2.85 -> 0.42 (6.7x) | 0.31 -> 0.42 (0.7x) |
| trailing zeros | 5 | 4.28 -> 0.56 (7.6x) | 1.61 -> 0.56 (2.9x) | 0.31 -> 0.56 (0.5x) |
| parity | 1 | 4.31 -> 0.34 (12.6x) | 1.38 -> 0.34 (4.0x) | 0.40 -> 0.34 (1.2x) |
| UTF-8 length | 2 | 4.23 -> 0.37 (11.4x) | 2.25 -> 0.37 (6.0x) | 1.04 -> 0.37 (2.8x) |
| times 3 | 2 | 4.15 -> 0.36 (11.4x) | 0.40 -> 0.36 (1.1x) | 0.22 -> 0.36 (0.6x) |
| clamp to 16..235 | 2 | 4.23 -> 0.38 (11.2x) | 0.40 -> 0.38 (1.1x) | 0.20 -> 0.38 (0.5x) |
| add 40, saturate | 1 | 4.23 -> 0.34 (12.6x) | 0.35 -> 0.34 (1.0x) | 0.17 -> 0.34 (0.5x) |
| gamma 1/2.2 | 57 | 4.31 -> 3.94 (1.1x) | table only | table only |
| random permutation | 65 | 5.92 -> 5.20 (1.1x) | table only | table only |
| http HEADER_CHARS | 9 | 4.40 -> 0.69 (6.3x) | 4.39 -> 0.69 (6.3x) | 6.98 -> 0.69 (10.1x) |
| http HEADER_CHARS_H2 | 6 | 5.75 -> 0.74 (7.8x) | 5.69 -> 0.74 (7.7x) | 8.83 -> 0.74 (11.9x) |
| num-bigint digit to ASCII | 3 | 4.40 -> 0.44 (10.0x) | 0.94 -> 0.44 (2.1x) | 0.48 -> 0.44 (1.1x) |
| calamine zip path | 8 | 4.23 -> 0.62 (6.8x) | 1.18 -> 0.62 (1.9x) | 0.59 -> 0.62 (1.0x) |
| fxread fix | 8 | 4.23 -> 0.61 (6.9x) | 1.73 -> 0.61 (2.8x) | 0.86 -> 0.61 (1.4x) |
| fxread upper | 1 | 5.00 -> 0.40 (12.7x) | 0.38 -> 0.40 (1.0x) | 0.20 -> 0.40 (0.5x) |
| tiny-skia invert | 1 | 5.52 -> 0.45 (12.2x) | 0.39 -> 0.45 (0.9x) | 0.19 -> 0.45 (0.4x) |
| clap space to dash | 4 | 4.23 -> 0.43 (9.8x) | 0.60 -> 0.43 (1.4x) | 0.31 -> 0.43 (0.7x) |
| http METHOD_CHARS | 0 | 9.58 -> 0.58 (16.5x) | 6.20 -> 0.58 (10.6x) | 6.20 -> 0.58 (10.7x) |
| encoding_rs ASCII copy | 0 | 9.58 -> 0.39 (24.6x) | 6.23 -> 0.39 (16.0x) | 6.23 -> 0.39 (16.0x) |

`Body` counts instructions without loads of constants and without the legality test.

- **Against "as shipped":** 27 of 38 functions gain at least 2x, 6 gain 1.25x to 2x, 5 gain nothing. The large wins are loops that LLVM leaves scalar: table lookups, and every loop that can stop early.
- **Against "native", 15 of 38 get slower**, down to 0.4x. When LLVM vectorizes a simple loop it handles four blocks per turn, and this skeleton handles one. Use these kernels only where LLVM left the loop scalar.

**Short inputs** (http `HEADER_CHARS`, against the table loop):

| Bytes | 8 | 16 | 32 | 40 | 64 | 96 | 128 | 256 | 1,024 |
|---|---|---|---|---|---|---|---|---|---|
| Speed | 0.8x | 0.6x | 0.6x | 1.6x | 1.0x | 1.5x | 1.9x | 3.1x | 5.5x |

Below 40 bytes only the plain scalar loop runs, and LLVM's unrolled one is faster. A caller should keep its own loop below about 96 bytes.

**Correctness on the CPU:** every kernel ran at every length from 0 to 4,096 with forbidden pages on both sides of both buffers, with every byte value in every lane, with every illegal byte, and with overlaps from -70 to +70 bytes. No difference.

## 5. Tests

`tools/test_pare_opt_synth.py` has 47 tests. Two complete runs through the CPU gate, split by class: 47 of 47 passed, both times. After the second run I only changed two sentences in a docstring of `tier2_search.py`.

They cover the answer book and its recheck, steps A to H on 40 functions and hundreds of random ones, the legality tests for 12 byte sets, the capture of 14 control loops and of the Train crates, whole runs from contract to kernel, both solvers with their spoiled versions, x86-model, and the kernels on this CPU with guard pages.

## 6. What I would do next

1. **Regrouping loops (hex, then base64).** hex spends 67% of its workload in decode and 33% in encode. The bodies are here already. What is missing is a skeleton that packs 2 bytes into 1 (or 4 into 3), and a way to learn a table that arrives through a pointer.
2. **Four blocks per turn, and a better path below 40 bytes.** The first fixes the losses against native LLVM, the second makes header names worth it.
3. **Do not wire this into the plugin for Train numbers alone.** It would change nothing measurable there.

## Run it

```
S="/home/micah/work/pare-ood/pare_slot.py --"
$S python3 -B tools/test_pare_opt_synth.py            # all tests, about 4 minutes; or name classes
$S python3 -B tools/pare_opt_synth/proofs.py          # every kernel, both solvers, about 1 minute
$S python3 -B tools/pare_opt_synth/x86model.py        # the theorems in AnTT, about 1 minute
$S python3 -B tools/pare_opt_synth/bench.py           # section 4, seconds
$S python3 -B tools/pare_opt_synth/synthesize.py CONTRACTS.jsonl
```

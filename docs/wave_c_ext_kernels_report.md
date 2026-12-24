# Wave C, Track 2: more proved x86-64 kernels

Date: 2026-12-23. Branch `feat/wc-float-mixer-codec-kernels`, based on `be2e14e`. New files only: `llvm-plugin/pare_x86_ext.cpp`,
`llvm-plugin/build_x86_ext.sh`, `tools/pare_opt_x86_ext/`, `tools/test_pare_opt_x86_ext.py`, this report.

## Verdict

**Tables, codecs and pixels (E3) are a clear win. Float (E2) works but finds almost nothing to do in real crates. The overlapping copy (E1) made a real decompressor
slower, so it is off by default. The multi-lane mixers (E4) are rejected.**

| | Train (25) | Val-1 (28) |
|---|---|---|
| Loops the plugin understands | 124 | 99 |
| Lowered by default, all proved | 30 | 27 |
| Instructions, geometric mean, native -> Pare | **x1.166** | **x1.060** |
| Time, geometric mean of median ratios | x1.102 | x1.030 |
| Instructions together with Layer 2B's `pare_x86_lower` | x1.308 | x1.060 |
| Wrong results | 0 | 0 |

Read this before quoting the numbers:

- **Four workloads carry everything.** Without `base32` and `hex`, Train is x1.000. Without `bmp` and `jpeg_decoder`, Val-1 is x1.001.
- **`hex` is not new.** Layer 2B already has a hex kernel, and it is better (x9.34 against x3.76 here). With both plugins loaded, the older one gets `hex`. New are `base32`, `jpeg_decoder` and `bmp`.
- **Val-1 is not blind here.** No profile and no crate name is used, but I looked at Val-1 while choosing what to build and how wide the blocks are.
- **Sibling tracks were running** (load about 6). Instruction counts are exact. The times need the quiet pass after the merge.

## Results by workload

Both sides are `rustc -O -C target-cpu=native`. Instructions are Callgrind counts. Times are medians of 41 pairs on CPU 0, with the median of the 41 ratios and
its 95% interval. More than x1 is better. Every workload whose count changed by more than 700 is in this table.

| Workload | Instructions, prev -> newest | Time in ms | Median ratio |
|---|---|---|---|
| Train `base32` | 15,966,949 -> 1,290,889 (**x12.369**) | 0.723 -> 0.115 | **x6.269** (5.684 to 6.537) |
| Train `hex` | 5,546,248 -> 1,476,517 (**x3.756**) | 0.282 -> 0.121 | **x2.327** (2.237 to 2.556) |
| Train `num_bigint` | 58,906,542 -> 57,930,617 (x1.017) | 5.060 -> 4.143 | x1.086 (0.994 to 1.297) |
| Train `pulldown_cmark` | 13,880,704 -> 13,882,042 (x1.000) | 1.614 -> 1.695 | x0.962 (0.934 to 1.005) |
| Train `qoi_decode` | 96,076,775 -> 97,399,155 (**x0.986**) | 13.478 -> 13.849 | x0.957 (0.923 to 1.007) |
| Val-1 `bmp` | 5,956,874 -> 2,135,520 (**x2.789**) | 0.338 -> 0.214 | **x1.612** (1.541 to 1.703) |
| Val-1 `jpeg_decoder` | 117,643,568 -> 64,804,568 (**x1.815**) | 6.259 -> 4.403 | **x1.423** (1.385 to 1.461) |
| Val-1 `bzip2_compress` | 43,914,190 -> 43,143,382 (x1.018) | 5.006 -> 4.952 | x0.993 (0.962 to 1.030) |
| Val-1 `fst_build` | 34,028,417 -> 34,096,686 (x0.998) | 4.356 -> 4.162 | x1.000 (0.979 to 1.083) |

- **`qoi_decode` gets 1.4% more instructions** and may be slightly slower. It fills runs of pixels, most runs are short, and each pays for the test in front.
- The other 44 workloads run the same instructions, to within 700. Their times range from x0.900 to x1.053, so **a time difference below about 10% proves nothing here**.
- `ahash` returns another value than the recorded one in both builds, because it uses AES when the processor has it.

The single functions behind the wins:

| Function | Instructions, prev -> newest | What it is |
|---|---|---|
| `jpeg_decoder` `color_convert_line_ycbcr` | 50,139,000 -> 4,536,000 (**x11.05**) | clamped colour conversion, 8 pixels at a time |
| `jpeg_decoder` `UpsamplerH2V1::upsample_row` | 16,135,200 -> 8,899,200 (x1.81) | weighted sum of bytes |
| `base32` `encode_buf` | 4,928,904 -> 274,996 (**x17.92**) | 5-bit fields and a 32-entry table |
| `base32` `decode_buf` | 7,917,960 -> 827,296 (**x9.57**) | table and 5-bit fields |
| `hex` `encode_to_slice_inner` | 1,613,952 -> 123,828 (**x13.03**) | 16-entry table |
| `bmp` `read_pixels` | 2,263,361 -> 191,685 (**x11.81**) | 3-byte pixels, reordered |
| `bmp` `encode_image` | 1,036,606 -> 157,825 (x6.57) | the same backwards |
| `libbz2_rs_sys` `handle_compress` | 5,382,863 -> 4,612,433 (x1.17) | copy between two buffers |

## Family by family

Single loops from `test_loops.rs`: instructions for 256 turns, and the median time ratio for 16, 64, 256 and 4096 turns (15 pairs).

### E3, tables, codecs and pixels: accepted

| Loop | Instructions, prev -> newest | 16 | 64 | 256 | 4096 |
|---|---|---|---|---|---|
| table of 32 bytes | 815 -> 241 (x3.38) | x0.88 | x1.84 | x5.65 | x17.19 |
| table of 64 bytes | 799 -> 271 (x2.95) | x0.88 | x1.76 | x4.89 | x10.75 |
| table of 256 bytes | 718 -> 528 (x1.36) | x0.87 | x1.18 | x1.82 | x2.15 |
| hex digits | 1,601 -> 365 (x4.39) | x0.94 | x1.86 | x5.99 | x22.66 |
| hex values, checked | 3,591 -> 1,529 (x2.35) | x0.88 | x1.17 | x1.41 | x1.56 |
| 5-bit fields and table | 13,072 -> 2,790 (x4.69) | x0.99 | x1.62 | x2.94 | x3.93 |
| copy until a zero byte | 2,054 -> 416 (x4.94) | x0.98 | x1.71 | x8.47 | x9.00 |

**Very short inputs lose up to 13%.** That is the price of the test in front.

For plain pixel loops LLVM's own vectors are as good or better: my block would be x0.82 on `ycbcr`, x0.80 on grey, x0.68 on blending and x0.41 on swapping channels. The planner
leaves those alone. The win in `jpeg_decoder` comes from the shape of the real loop, with iterators and bounds checks, where LLVM gives up. One case goes the other way: a three-point
smoothing filter would be x1.36 with my block, and the planner still leaves it to LLVM.

**What did not move, and why.** `uuid`: its hot functions are unrolled and have no loop at all, except one hex decoder that carries a value from turn to turn.
`percent_encoding` and `bio_seq`: data decides between two ways through the loop, or a turn can panic with unwinding. "Data decides between two ways" is the most common refusal overall:
528 of the 2,306 loops in both splits. Of these 2,306 the pass understands 223.

### E2, floating point: accepted, but nearly idle

I surveyed about 170 float loops from `nalgebra`, `ndarray`, `rustfft`, `statrs` and `tiny-skia`. **LLVM already vectorizes 161 of them.** On the ten I compared, my block never needs fewer instructions (`axpy` x0.58, `fma` x0.60, division
x0.95), so the planner does not touch them. What LLVM leaves scalar and this pass can do:

| Loop | Instructions, prev -> newest | 16 | 64 | 256 | 4096 |
|---|---|---|---|---|---|
| row of `Vec<Vec<f32>>`, `a[i][k] += x * b[j][k]` | 4,120 -> 434 (**x9.49**) | x1.39 | x3.53 | x9.77 | x13.59 |
| the same with `f64` | 4,121 -> 594 (**x6.94**) | x1.74 | x3.52 | x5.03 | x4.63 |

This is how people write matrix code by hand, so it can matter. **No workload in Train or Val-1 contains it**, so its measured effect on the benchmark is zero. `f32::max`/`min` and
float-to-integer casts are refused. `faer` was not surveyed.

### E1, overlapping copy: proved, then rejected as a default

As a kernel it is excellent on long copies. For a bounds-checked loop at distance 1 it takes 2,346 -> 161 instructions (x14.57) for 256 bytes, and x7.35, x28.65 and x112 in time for 64, 256 and 4096 bytes.

In a real decompressor it hurts. 101 pairs each:

| Build | `yazi_decompress` | `lz4_decompress` |
|---|---|---|
| with the copy kernel | 6,136,297 -> 6,108,817 (x1.004), time **x0.889** (0.864 to 0.907) | time x0.974 (0.961 to 0.983) |
| without it, all else equal | time x0.988 (0.973 to 1.017) | time x0.995 (0.984 to 1.007) |
| kernel only from 64 bytes on | time x0.881 (0.860 to 0.896) | time x0.995 (0.979 to 1.007) |
| kernel path marked as unlikely | time x0.875 (0.858 to 0.899) | time x0.981 (0.961 to 0.991) |

Copies are mostly short there. A higher threshold does not help, so I think the test and the call inside a hot function cost the time, not the copying. I did not look at the machine
code to confirm that. `--copies` in the planner turns the kernel on. It sees only copies where the loop itself computes both addresses from one buffer. It found none in `libflate`, `ruzstd`, `image_gif` and `bmp`.

### E4, mixers and varint: rejected

16 KB, three ways: one lane at a time, what rustc makes of the plain loop, and AVX2 or BMI2 by hand. Instructions, then microseconds (101 pairs, two runs, the second is shown).

| | Scalar | rustc | By hand | Scalar -> by hand |
|---|---|---|---|---|
| `xxh64`, 4 x 64 bits | 11,038, 0.78 us | 10,516, 1.33 us | 11,278, 1.29 us | **x0.59**, scalar wins |
| `seahash`, 4 x 64 bits | 19,234, 1.04 us | 10,002, 2.10 us | 10,764, 2.08 us | **x0.50**, scalar wins |
| `xxh32`, 4 x 32 bits | 17,944, 1.52 us | 6,548, 2.46 us | 6,548, 2.45 us | **x0.62**, scalar wins |
| varint, all 1 byte | 311,308, 9.4 us | the same code | 409,602, 40.0 us | x0.23 |
| varint, 1 or 2 bytes | 262,573, 28.3 us | the same code | 274,240, 26.5 us | x1.06 |
| varint, 1 to 5 bytes | 221,479, 14.1 us | the same code | 142,195, 13.9 us | x1.02 |
| varint, all 5 bytes | 203,186, 5.6 us | the same code | 81,988, 8.0 us | x0.70 |

- **Mixers.** AVX2 has no 64-bit multiply, and putting one together costs more than four `imul`. Even with 32 bits, where `vpmulld` exists, scalar wins, though it runs almost three times as many instructions: `vpmulld` is
  slow and every step waits for the one before.
- **Varint.** `pext` halves the instructions for long numbers and still does not win. The scalar loop has two speeds, probably from branch prediction: for "all 5 bytes" some runs took 10.6 us, and only against
  those does `pext` look good. For the most common length, one byte, it is four times slower.

Nothing is emitted for either.

**A lead for the compiler-hints track.** LLVM makes this mistake on its own, in its SLP pass. With `-C no-vectorize-slp` and nothing else changed, the real `seahash` crate is **x1.483 faster** (1.424 to 1.758, 41 pairs) and the `xxh64`
workload x1.152 (1.036 to 1.270). `ruzstd` and `ahash` do not change. A hint that switches this off for functions full of 64-bit multiplications would do more than any mixer kernel. I did not build it, and I did not check what the flag costs other crates.

## How it works

**No loop is replaced.** In front of the loop goes a test and a fast loop that does the first K turns, W at a time. Then rustc's own loop carries on
from turn K. Every exit, panic, odd turn and short or unusual input stays with the original code.

One mechanism covers E2, E3 and copies between separate buffers. The plugin executes one turn of the loop on symbols: what it reads, what it writes, what
it carries on, and which conditions keep it going. The conditions become tests in front of the fast loop. This also covers loops that LLVM's vectorizer gives up
on: iterators that keep their state in memory, bounds checks that can panic, and rows of a `Vec<Vec<f64>>`. Overlapping copies (E1) get an assembly kernel instead.

No crate, function name or constant is looked for, and no profile is used. A loop is lowered if it is proved, if LLVM does not already make vectors of it
(loops with table lookups excepted, where LLVM only has slow gathers), and if the block needs at most two thirds of the instructions of the turn. **That last number,
and the rule that prefers narrow blocks, were chosen with Train and Val-1 in view.** Val-1 is therefore not a blind test of them.

## Why it may be believed

**Proved for all inputs, by Bitwuzla and Z3 together, for every loop that is lowered**

1. *Turn.* What the plugin says about one turn is what the Layer 1 contract says. Nothing the plugin claims is taken on trust.
2. *Block.* The machine code of the block does W of these turns and touches no other memory. The bytes are disassembled and executed on symbols.
3. *Entrance.* The tests in front are enough: every condition holds for every turn that the fast loop does, and no two areas overlap unless both are only read.
4. *Order.* No turn reads what an earlier one wrote, so doing them together changes nothing.
5. *Page.* If data can end the loop, a block stays inside a page of which the loop itself reads a byte.
6. *Copy.* The E1 kernel is `dst[i] = dst[i - dist]`, byte after byte, for every distance and every length (34 parts, including one for each distance 1 to 31).

**Floating point is never approximated and never reordered.** In the proofs `+`, `*`, `/`, `sqrt` and `fma` are unknown functions, with nothing assumed except that `a+b = b+a` and
`a*b = b*a`. If the results agree for every possible function they agree for IEEE-754, including both zeros, infinities, subnormals and every rounding. Two limits:
which NaN comes out when several could is left open, as LLVM and Rust leave it open. And sums, dot products and anything else where order matters are refused.

**Compared with the processor and with x86-model.** All 1,241 distinct instructions in the blocks of the test library and both benchmark splits ran on this processor with random and special values: 44,676
runs, 0 differences. x86-model, checked by AnTT, agrees on one form of each of the 118 instructions it was asked about and refuses 118 false claims. Loads, stores and jumps are only compared with the processor. These are tests on chosen values, not proofs.

**Tested**

- 38 loops next to `PROT_NONE` pages, with every alignment 0 to 31, 0 to 256 turns, overlapping buffers, and copies at every distance 1 to 70: 2,566,659 calls, 0 differences. The same loops forced to 4, 8, 16 and 32
  turns at once: 3,568,734 calls, 0 differences.
- Random loops: 12,073,860 calls in the test file, and 367,683,000 more in two campaigns with 17,664 lowered loops. Two loops differed, both only in which NaN came out; I looked at each. The generator no longer makes the second kind.
- Blocks with one register changed, claims with one field changed, tampered plans, loops that are nearly right and a processor without AVX2 are all refused.
- With no plan, or an empty one, the output file is the same bit for bit.
- The plugin compiles without a warning under `-Wall -Wextra`. Under ASan and UBSan it gives the same output and no report.

**Trusted, not proved**

- That LLVM compiles a block inside a program to something equal to what it compiled alone, where it was proved.
- The C++ that puts the pieces together: the branches, and the values handed to the original loop.
- LLVM's own analyses, where the plugin uses them: that a fixed address can be read before the loop, and that two areas have nothing in common.
- Layer 1's contract extraction.

These four are what the random loops are for.

## Bugs that the tests found in my own work

All are fixed. The first and the third have a test of their own. The third is the important one.

1. **Undefined bytes spread.** Bytes that nobody needs were merged into wider lanes, and LLVM may then treat the whole lane as undefined. The results were wrong although the proof of the block
   held, because the block was proved compiled alone. Fixed with `freeze`. A check of the block IR finds 0 cases now and 118 without the fix.
2. **A table index read the wrong input.** The block proof refused it, so no plan could have used it.
3. **All proofs accepted a wrong loop.** The loop changes a buffer in place and stops at a certain byte. Near the end of a page a block moves back and repeats some turns, which then read what they had
   already changed. The proofs assumed that repeating is harmless. The plugin now refuses such loops, and the page proof demands it on its own. No benchmark loop had this shape.
4. **My comparison with the processor claimed to leave NaNs out and did not.** It agreed by luck until a square root of a negative number came along. It now accepts another NaN only where both sides give one, and counts them.

One mistake outside the code: two of my debugging scripts ran `pkill -x rustc`, which stops every `rustc` of this user, not only mine. **It may have broken a build in a sibling track.** If one of them saw a compiler
die for no reason this afternoon, that was probably me. The line is gone from both scripts.

**Blindness.** No blind manifest, target or sealed file was opened. Two things reached me by accident: a folder listing showed names of sealed files, and a process listing showed a sibling track compiling a crate of a
blind set, with its name. I used neither. No checkout was changed. The float survey downloaded a few public crates (`tiny-skia`, `statrs` and what they need) into the shared cargo cache.

## The crates' own tests

Copies of the pinned commits, optimized like a release build, plain and with the new loops in the crate, its dependencies and the tests. The copy kernel is on here. Both builds must pass and fail the
same tests. **28 suites, 5,077 tests that pass, 334 loops lowered, no difference.** Each cell: tests that pass / loops lowered.

| | | | |
|---|---|---|---|
| `hex` 27 / 41 | `num-bigint` 204 / 16 | `http` 208 / 6 | `json` 220 / 13 |
| `pulldown-cmark` 1,452 / 24 | `roxmltree` 315 / 0 | `toml` 1,437 / 22 | `serde_json` 148 / 7 |
| `url` 76 / 5 | `idna` 16 / 2 | `ruzstd` 75 / 11 | `seq_io` 46 / 24 |
| `fst` 97 / 1 | `base32` 26 / 10 | `qoi` 23 / 16 | `yazi` 16 / 19 |
| `gif` 40 / 18 | `lz4_flex` 74 / 27 | `csv-core` 102 / 0 | `xml` 133 / 0 |
| `jpeg-decoder` 21 / 24 | `libbz2-rs-sys` 6 / 2 | `bio-seq` 136 / 12 | `libflate` 57 / 7 |
| `bmp` 18 / 2 | `claxon` 33 / 1 | `tinyjson` 48 / 0 | `nalgebra` 23 / 24 |

With every loop lowered that can be proved, whether it pays or not: `qoi` 41, `bmp` 2, `yazi` 20, `json` 16, `base32` 67 loops, 303 tests, no difference.

- `roxmltree`, `csv-core`, `xml` and `tinyjson` had no loop lowered, so their suites say nothing about the plugin.
- `sha1_smol` and `hound` do not build here (they want OpenSSL and ALSA). No loop of theirs is lowered in the benchmark.
- `qoi` runs without the two test files that need its C reference library. One test of `ruzstd` and 16 of `xml` fail in both builds.

## Together with `pare_x86_lower`

I loaded both plugins, the older one first and without its scans, and counted again. They stack, and all results are right:

| | `pare_x86_lower` alone | this plugin alone | both |
|---|---|---|---|
| Train, geometric mean | x1.183 | x1.166 | **x1.308** |
| Val-1, geometric mean | x1.000 | x1.060 | **x1.060** |

Six loops in `hex` are wanted by both. The older plugin changes the function first, its hash no longer fits, and this plugin leaves it alone. So the order matters: `pare_x86_lower` has to come first. This was
one instruction count with a throwaway script. The crate suites and the clock have only seen this plugin alone.

## Limits and next steps

- **Nothing happens under fat LTO.** rustc then skips the point where the plugin runs.
- A plan belongs to one version of the plugin source, one compiler, one set of flags and one version of the crate. Any change means planning again.
- Blocks need AVX2 and FMA. The plugin does nothing for a processor without them.
- Valgrind 3.22 cannot read GFNI and AVX-VNNI. Instructions are therefore counted in builds without the two, on both sides. Times use everything.
- **Next, by payoff:** (1) the inverse DCT in `jpeg_decoder`, `append_row_immediate`, now 39% of that workload. It is refused because a shortcut for all-zero rows makes two ways through the loop, so it needs
  if-conversion. I estimate 7 of the 64.8 million instructions. The same step would open many of the 528 loops above. (2) The SLP lead from E4. (3) Test the length once per call rather than once per loop where runs are short, as in `qoi`.

## Again

```
bash llvm-plugin/build_x86_ext.sh
python3 -B tools/test_pare_opt_x86_ext.py                                  # 4 to 8 minutes; the very first run about an hour, for the copy kernel
python3 -B tools/pare_opt_x86_ext/bench_ext.py --blind                     # everything, both splits, about 40 minutes
python3 -B tools/pare_opt_x86_ext/bench_ext.py --blind --flavours wall --steps time,table --rounds 41    # the quiet pass: only the clock
python3 -B tools/pare_opt_x86_ext/micro.py                                 # each family by itself, and E4
python3 -B tools/pare_opt_x86_ext/crate_tests.py                           # about 80 minutes the first time
```

All of it uses at most two processes.

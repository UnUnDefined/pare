# Wave D, Track 3: clamped fixed-point pixel and sound loops

Branch `feat/wd-pixel-color`, based on `be2e14e`. 2026-12-24.

## Short version

- **jpeg-decoder, Val-1 workload: 4.95 ms -> 3.34 ms (1.48x)**, same pixels, median over 24 link orders. This is the build without the authors' SIMD, because the benchmark asks for that. Their SSSE3 path is faster still (2.75 ms, 1.80x) but gives other pixels.
- The recognizer, the refitter, the code generator and the proofs know no codec. The same tools made proved kernels for BT.601, BT.709, BT.2020, VP8, sepia, grayscale, chroma upsampling and 16-bit sound loops.
- Each output is proved by Bitwuzla and by Z3 in at most 0.19 s. Every wrong version in the tests is refused by both.
- Against LLVM's own AVX2 code the kernels win where colours are mixed (1.2x to 3.3x on long rows) and lose on simple loops. The planner measures this and leaves the losers out.
- In the other nine media crates of Train and Val-1 only image-webp has such loops, and there the gain is 2% to 3%, which is within the noise.
- With cargo's default of 16 codegen units the colour loop of jpeg-decoder is not recognized. It needs `codegen-units = 1`, which is what the benchmark uses.

## 1. Why jpeg-decoder runs the slow loop

The benchmark asks for it. `tools/pare_bench/manifest.json` builds the crate with `default-features = false, features = ["platform_independent"]`. That feature removes `crate::arch`, where the authors keep SSSE3 versions of the colour conversion and the inverse DCT that are chosen at run time. The manifest says so in a note, and says that the photo is relabelled as a narrow one because the crate decodes wide images with threads.

So the 46.7% of the runtime in `color_convert_line_ycbcr` is real for this benchmark, for people who set that feature (it also forbids `unsafe`), and for processors without a hand-written version. Somebody who adds jpeg-decoder to a project and changes nothing gets the SSSE3 code, and the plain loop only does the last few pixels of each row. **The speedup below is a speedup of the `platform_independent` build. It is not a speedup for the default x86 build of this crate.**

LLVM leaves the plain loop alone for a reason that has nothing to do with colour. The source is `.zip().zip().zip().skip()`. `skip` calls a function that is not inlined, and that function gets a pointer to the iterator. The whole iterator therefore stays in 144 bytes on the stack, and every pixel reads ten fields of it, writes the counter back and copies four values through another 40 bytes. The vectorizer sees pointers that are loaded from memory in every turn and gives up.

One thing we did not expect: the authors' SSSE3 path is not bit-exact with their own plain path. On the 272 JPEG files that the crate ships for its tests, 45 decode to different pixels. The kernel here gives the pixels of the plain path on all 272.

## 2. What was built

| File | What it does |
|---|---|
| `llvm-plugin/pare_x86_pixel.cpp` | A plugin of its own for LLVM 23.1. Reads the formula out of a loop, looks it up in a plan, puts the kernel in front of the untouched loop |
| `tools/pare_opt_pixel/refit.py` | Formula to 16-bit lanes: `vpmulhrsw`, `vpmulhw`, one or two `vpmaddwd`, or plain 16-bit sums, whichever is cheapest |
| `tools/pare_opt_pixel/codegen.py` | Lanes to AVX2 assembly, 16 turns per round |
| `tools/pare_opt_pixel/proofs.py` | The proofs, in Bitwuzla and in Z3, the wrong versions, and the comparison with this processor and with x86-model |
| `tools/pare_opt_pixel/planner.py` | Survey to plan. Nothing gets into a plan without a proof |
| `tools/pare_opt_pixel/profit.py` | Times each kernel against LLVM's code for the same formula. The planner leaves out what does not win |
| `tools/pare_opt_pixel/{bench,census}.py`, `*.rs` | Same results, crate tests, timing, search through other crates |
| `tools/test_pare_opt_pixel.py` | All of it as tests |

No constant of any image format is written down in the plugin, the refitter or the code generator. They read a formula like `y + ((a*cb + b*cr + r) >> s)`, clamped or not, nested or not, over up to six pointers in total, bytes or 16-bit samples, planar or interleaved, and solve for the constants. A random matrix works as well as JPEG's: of 60 random ones in the tests, at least 50 have to work, and the others have to say why not.

Where a multiplier or a rounding constant is not exact, the interval of all values that give the right answer on every input is computed, and the middle of it is taken. The tests check that both ends of each interval are right and that one step beyond either end is wrong.

**In front of the loop** the plugin puts a test: enough turns left, targets apart from everything else (or exactly on top of a source, for work in place), and every value that it took for constant really has that value. If any of it fails, the original loop runs as if nothing had happened. If all of it holds, the kernel does 16 turns at a time. When turns are left over and no target is also a source, the last 16 turns are done once more as a whole. What is still left goes to the original loop.

## 3. Proofs

Each output of a kernel is proved through five kinds of lemma, for all inputs, and both solvers have to say `unsat` to each:

1. **sum**: the sum with 16-bit factors, with its shifts, is the wide sum.
2. **offset**: taking off an offset and shifting left means the same in 16 and in 32 bits.
3. **base**: whole multiples come out of the shift to the right, so `(y << 20) + c*x >> 20` is `y + (c*x >> 20)`.
4. **pack**: `vpackssdw` and `vpackuswb` are the clamp for every value in the proven interval.
5. **range**: every sum stays in its interval, and nothing wraps around in 16 or 32 bits.

After that the machine code itself is run symbolically: every byte a round writes is the lane it should be, every access is inside the memory of these 16 turns, all reads come before all writes, and pointers and counter move on correctly.

The goal was under 0.4 s per output in both solvers. Times are CPU time for the slowest output of each kernel:

| Formula | How the product is done | Lemmas | Bitwuzla | Z3 | Machine code, Bitwuzla / Z3 |
|---|---|---|---|---|---|
| JPEG | `vpmulhrsw`; green exact with `vpmaddwd` twice | 33 | 0.085 s | 0.088 s | 0.03 / 0.15 s |
| BT.601 | `vpmulhrsw`, `vpmaddwd` | 35 | 0.031 s | 0.075 s | 0.03 / 0.16 s |
| BT.709 | `vpmulhrsw`, `vpmaddwd` | 33 | 0.033 s | 0.063 s | 0.03 / 0.16 s |
| BT.2020 | `vpmulhrsw`, `vpmaddwd` | 36 | 0.034 s | 0.072 s | 0.03 / 0.15 s |
| BT.601, limited range | `vpmaddwd` | 33 | 0.044 s | 0.083 s | 0.03 / 0.20 s |
| VP8 (image-webp) | `vpmulhuw`, sums in 16 bits | 101 | 0.043 s | 0.075 s | 0.02 / 0.05 s |
| two rows of chroma, two pixels per turn | `vpmulhrsw`, `vpmaddwd` | 146 | 0.189 s | 0.111 s | 0.05 / 0.53 s |
| sepia | `vpmaddwd` | 27 | 0.013 s | 0.037 s | 0.03 / 0.06 s |
| grayscale, 16-bit factors | `vpmaddwd` | 11 | 0.035 s | 0.078 s | 0.02 / 0.05 s |
| weighted mix of two sounds | `vpmaddwd`, `vpackssdw` | 7 | 0.016 s | 0.037 s | 0.01 / 0.03 s |

All 20 formulas of the tests are below 0.2 s per output. Together they take 1,348 queries, each put to both solvers. Before any of that, the lanes are compared with the formula in plain arithmetic, on all inputs if there are at most 65,536 combinations and on 65,536 random ones and the extreme values otherwise.

**Wrong versions.** For every kernel the tests change constants by the smallest amount that matters and swap parts. Both solvers must answer `sat` to each. The machine code is damaged as well: a wrong constant byte, two swapped channels, a store in the wrong place, a missing `vzeroupper`. All are refused.

**The instructions.** The meaning of each AVX2 instruction that the proofs use is compared with this processor on random inputs, and with x86-model in AnTT: 30 of 30 instruction forms agree, and 30 of 30 claims with one flipped bit are refused. That is two cases per form. It is a check of our semantics against the formal ones and not a proof that they are equal.

What is **not** proved by a solver: that the plugin reads the right formula out of LLVM IR. It is checked instead. The reader exists twice, in C++ for LLVM IR and in Python for the layer 1 contract, and for jpeg-decoder both must give the same text, and both solvers prove that the contract computes that formula. Besides, the plugin runs one turn of every loop through LLVM's own constant folder, on edge cases and random numbers, before it changes anything. That is testing and not a proof.

## 4. Same results

Every row was run with `target-cpu=native`. The workload, the image files and the general loops were also run with `x86-64-v3`, with the same outcome. For all of this every proved kernel is in the plan, also those that the profit step would leave out.

| Test | Result |
|---|---|
| Val-1 workload of jpeg-decoder | hash `13728117121105721164`, the one on record |
| JPEG files of the crate, 272 | 272 of 272 with identical pixels |
| Files of image-webp, 25 | 25 of 25 identical |
| Tests of jpeg-decoder, built as in Val-1 with one codegen unit | 17 of 17, with both colour loops and one upsampler replaced |
| Tests of jpeg-decoder with cargo's usual codegen units | 17 of 17, and 21 of 21 with default features. Only the upsampler is replaced, see section 7 |
| Decoding tests of image-webp | 33 of 33, with all three colour loops replaced. Its other tests need the sources of libwebp, which are not on this machine |
| General loops (`synthetic.rs`), 21 loops | 36 checks pass: all 2^24 colours for each byte loop, every length from 0 to 200 with data right up against `PROT_NONE` pages, random and extreme sound samples, targets on top of sources and at every distance from them |
| Loops that are nearly right | refused: carried remainders, early exits, calls, tables, volatile writes, products of inputs, a target one element away from its source |
| Changed plan | refused as a whole if one character of formula, code, proof key or minimum differs |
| `tools/test_pare_opt_pixel.py` | 19 of 19 tests, twice in a row, after a clean build without warnings (about 2.5 minutes per run) |

## 5. Speed

All times are from CPU 0 of the i9-14900K, with one thread, and are the best of three passes. The order in which the linker places functions moves times by itself, so each program was linked in 24 random orders (`--shuffle-sections`) and what is compared are the medians. Other jobs were running on the machine, so small differences mean nothing. "Before" is rustc nightly with the same flags and no plugin.

**The Val-1 workload of jpeg-decoder**, one photo:

| Build | before -> with kernels | order by order: median (all 24) |
|---|---|---|
| `target-cpu=native` | 4.95 ms -> **3.34 ms (1.48x)** | 1.49 (1.35 to 1.56) |
| `target-cpu=x86-64-v3` | 5.04 ms -> **3.35 ms (1.51x)** | 1.50 (1.44 to 1.62) |

For comparison: the authors' own SSSE3 path takes 2.75 ms (1.80x), so the crate as people normally use it is still faster than the plain path with our kernels. It also does the inverse DCT with SIMD, which this track does not touch, and gives slightly different pixels.

**image-webp**, five photos of its own test set:

| Build | before -> with kernels | order by order: median (all 24) |
|---|---|---|
| `target-cpu=native` | 46.98 ms -> **45.80 ms (1.03x)** | 1.02 (0.94 to 1.08) |
| `target-cpu=x86-64-v3` | 45.41 ms -> **44.73 ms (1.02x)** | 1.01 (0.96 to 1.07) |

That is about the size of the noise. Three kernels run there, but the colour conversion is a small part of decoding a WebP file.

**General loops** (`synthetic.rs`, plain Rust over slices, `target-cpu=native`). LLVM already vectorizes most of them for AVX2, so this is a comparison with vector code and not with scalar code:

| Loop | 1920 pixels, ns each | 64 pixels, ns each | kernel used from |
|---|---|---|---|
| BT.601, planes to RGB | 0.483 -> 0.204 (2.37x) | 0.489 -> 0.265 (1.84x) | 48 pixels |
| BT.709, planes to RGB | 0.487 -> 0.211 (2.31x) | 0.512 -> 0.264 (1.94x) | 48 pixels |
| BT.2020, planes to RGB | 0.444 -> 0.188 (2.36x) | 0.464 -> 0.249 (1.86x) | 48 pixels |
| BT.601, interleaved | 0.545 -> 0.167 (3.26x) | 0.552 -> 0.215 (2.56x) | 24 pixels |
| BT.601, planes to RGBA | 0.260 -> 0.210 (1.24x) | 0.271 -> 0.270 (1.00x) | 48 pixels |
| sepia, RGB to RGB | 0.486 -> 0.229 (2.12x) | 0.511 -> 0.282 (1.81x) | 24 pixels |
| grayscale, 8-bit factors | 0.101 -> 0.082 (1.23x) | 0.103 -> 0.108 (0.95x) | 128 pixels |
| grayscale, 16-bit factors | 0.177 -> 0.130 (1.37x) | 0.180 -> 0.154 (1.17x) | 48 pixels |
| grayscale from RGBA | 0.106 -> 0.107 (0.99x) | 0.139 -> 0.141 (0.99x) | left out, LLVM is as fast |
| contrast, bytes | 0.064 -> 0.037 (1.74x) | 0.071 -> 0.076 (0.93x) | 128 pixels |
| chroma upsampling 3:1 | 0.036 -> 0.035 (1.02x) | 0.043 -> 0.045 (0.94x) | left out, LLVM is as fast |
| sound: gain with clamp | 0.046 -> 0.032 (1.45x) | 0.063 -> 0.062 (1.01x) | 256 pixels |
| sound: weighted mix | 0.072 -> 0.041 (1.78x) | 0.077 -> 0.085 (0.90x) | 200 pixels |
| sound: saturating sum | 0.023 -> 0.022 (1.04x) | 0.031 -> 0.035 (0.89x) | left out, LLVM is as fast |
| sound: stereo to mono | 0.051 -> 0.051 (0.98x) | 0.060 -> 0.056 (1.07x) | left out, LLVM is as fast |

**LLVM is often good enough.** The first version put a kernel in front of every loop with a proof. At 1,920 pixels three of these fifteen were slower than LLVM's own code (chroma upsampling 0.78x, grayscale from RGBA 0.84x, stereo to mono 0.86x), and at 64 pixels eight were. So the planner now measures each kernel against LLVM's code for the same formula (`profit.py`), and either sets the number of pixels from which it wins or leaves it out. Colour matrices are where the kernels help: LLVM does them in 32 bits, the kernels in 16.

**What a kernel costs when it is not used:** the test in front of the loop. That is up to one nanosecond per call, which shows at 64 elements for contrast and the weighted mix. The rows without a kernel show how large the noise is: 0.89x to 1.07x for what is nearly the same machine code.

## 6. Other crates

Built from copies of the pinned commits, with the survey of the plugin, which changes nothing. Train and Val-1 only.

| Crate | Loops that write integers | Formula understood | of these with something to round or clamp | Kernels |
|---|---|---|---|---|
| image-webp | 68 | 15 | 6 | 3 |
| jpeg-decoder (as cargo builds it) | 24 | 3 | 1 | 1 |
| exrs | 104 | 9 | 0 | 0 |
| fdeflate | 57 | 4 | 0 | 0 |
| tiny-skia | 52 | 5 | 0 | 0 |
| image-gif | 31 | 1 | 0 | 0 |
| bmp | 6 | 0 | 0 | 0 |
| claxon | 5 | 0 | 0 | 0 |
| qoi, hound | 0 | 0 | 0 | 0 |

- **image-png** has no checkout in the corpus, so it was not looked at. fdeflate, which it is built on, was.
- **qoi and hound** show nothing because their loops are generic and a library build does not compile them.
- **image-webp** has three more colour loops, for RGBA. They are refused because they leave the alpha byte alone, and a kernel would have to write it.
- **claxon** works on 32-bit samples, and its predictor needs the samples just decoded. This package only does bytes and 16-bit numbers.
- **tiny-skia** does its fixed-point work on arrays of 16 numbers (`u16x16`), one operation at a time, so there is no loop over pixels to replace.

So this pattern is rare in the corpus. It matters a lot where it occurs, and it occurs in two crates out of ten.

## 7. What it does not do

- **Default cargo builds.** With 16 codegen units, `Zip::nth` is not inlined into the colour loop of jpeg-decoder. The iterator then lives in memory and there is no counted loop to recognize. With `codegen-units = 1` it works.
- **Fat LTO.** The pass runs at the end of the module pipeline, which rustc skips for fat LTO.
- **Neighbours carried in a register.** When LLVM keeps the last element for the next turn, the loop is refused. The other upsamplers of jpeg-decoder fail for a similar reason: their source carries a sum over.
- **Outputs with gaps** (RGBA without alpha), products of two inputs, tables, and more than six pointers are refused.
- **No AVX-512**, and no choice at run time: the function has to be compiled for AVX2.
- **The profit step is a measurement.** It holds for the processor it ran on, and two runs can set a slightly different minimum. It decides speed only. A wrong decision cannot change results.
- **How the lemmas fit together** is an argument in `proofs.py` and not a solver query. The checks in front of the loop have their own proof, but the rewriting of the LLVM IR around them is tested and not proved.
- **Not connected** to the existing plugins or to the benchmark scores. Nothing in Layer 1 or Layer 2 was changed, and no blind set was opened.

## 8. How to run it

```
S=/home/micah/work/pare-ood/pare_slot.py; P=/home/micah/envs/simd-bridge/bin/python3
export RUSTUP_TOOLCHAIN=nightly-2026-08-15 PATH="$HOME/.cargo/bin:$PATH"
$S -- llvm-plugin/build_x86_pixel.sh
$S -- $P -B tools/test_pare_opt_pixel.py
$S -- $P -B tools/pare_opt_pixel/bench.py check
$S -- $P -B tools/pare_opt_pixel/bench.py tests
$S -- $P -B tools/pare_opt_pixel/bench.py time --orders 24
$S -- $P -B tools/pare_opt_pixel/census.py

# on any crate
PARE_PIXEL_SURVEY=s.jsonl rustc -Zllvm-plugins=target/pare-x86-pixel/libpare_x86_pixel.so ...
$S -- $P -B tools/pare_opt_pixel/planner.py s.jsonl plan.json --cpu native   # the -Ctarget-cpu of the build
PARE_PIXEL_PLAN=plan.json rustc -Zllvm-plugins=target/pare-x86-pixel/libpare_x86_pixel.so ...
```

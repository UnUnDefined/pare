# Wave D, Track 7: Pare on C and C++

Date: 2026-12-23. Branch `feat/wd-clang-c-port`, based on `be2e14e`. New files only: `llvm-plugin/pare_clang_guard.cpp`,
`llvm-plugin/build_clang.sh`, `tools/pare_clang/`, `tools/test_pare_clang.py`, this report.

## Verdict

**The pipeline works on C and C++ with the existing plugins unchanged. It makes loops that fit it much faster. It does not make the five
real C/C++ libraries I tried any faster.**

| | Workloads | clang -O3, same flags -> Pare | Against the best of six gcc and clang builds |
|---|---|---|---|
| **Real libraries** (jsmn, cJSON, miniz, lodepng, tiny-AES) | 7 | **1.00x** | 0.99x |
| Functions I wrote, large inputs | 22 | 2.77x | 2.44x |
| The same, small inputs | 18 | 1.31x | 1.22x |

All means here are geometric. Read this before quoting the numbers:

- **1.00x is the number for code that nobody wrote for Pare.** 15 guards were proved in these libraries, but they sit in the wrong
  places: on the benchmark inputs only 2 of the 15 fast copies run at all, both in lodepng, and they take at most 0.05% of the instructions
  (Callgrind, with what they call). No kernel other than scans found a loop there.
- **2.77x is what I got on functions I chose.** I knew which kernels exist when I wrote them. Six of the 22 are there because I expected
  nothing from them, and got nothing (1.00x).
- **The overlap guard is worth as much as copying the length and the pointers into local variables by hand.** It gives 10.83x on its
  seven loops, and changing the source gives 11.04x. The guard helps where nobody did that, and it keeps the exact meaning when buffers
  do overlap, which the change by hand does not.
- **gcc still beats Pare on two loops:** `bn_add_n` (0.66x) and `fir_filter` (0.63x).
- **Small bignums get slower:** `bn_addmul_1` 0.77x and `bn_mul` 0.81x on 256-bit numbers.

## What was built

| | |
|---|---|
| `fetch_clang.sh`, `fetch_sources.sh` | clang 23.1.0 from llvm.org without sudo, and the five libraries. Each download is checked against a SHA-256 |
| `driver.py` | one file through everything: `python3 -B tools/pare_clang/driver.py file.c -o file.o` |
| `pare_clang_guard.cpp`, `apart_guard.py` | the overlap guard, and its proof |
| `bench_c.py`, `workloads/` | 22 functions of my own (3 of them on `std::vector` or `std::string`), 7 library workloads, no intrinsics anywhere |

clang from llvm.org is linked statically and cannot load the plugins. So clang stops before its first pass, and the `opt` and `llc` of the
same LLVM version do the rest. That detour alone, without Pare, gives 0.99x to 1.00x per group on large inputs, so it changes nothing by itself.

## Layer 1 on C

| | Loops | Complete contract | Explained | Without `one case` laws | One law for everything |
|---|---|---|---|---|---|
| My own files | 38 | 38 (100%) | 38 (100%) | 34 (89%) | 25 (66%) |
| Libraries | 528 | 442 (84%) | 413 (78%) | 377 (71%) | 291 (55%) |

| Library | Loops | Complete | Explained |
|---|---|---|---|
| jsmn | 7 | 7 | 5 |
| cJSON | 61 | 32 | 31 |
| miniz | 164 | 140 | 136 |
| lodepng | 289 | 256 | 239 |
| tiny-AES | 7 | 7 | 2 |

This part carries over well. What is missing is mostly calls: to functions without a contract of their own, to functions outside the file,
through pointers (cJSON's allocator hooks), and recursion. These are loops after inlining, each counted once, so **this is no share of the
run time** and cannot be compared with the runtime-weighted scores for Rust. For another 23 loops only the path without a call is
explained. They are not counted above.

## How the overlap guard works

In C a store through `uint8_t *` may change anything. That includes the length and the pointers that the loop itself reads from a struct
or a `std::vector`. So clang loads them again in every turn, has no turn count in front of the loop, and leaves the loop scalar. Plain
`dst, src, n` loops do not have this problem: LLVM tests those for overlap by itself. Stores of `int16_t` or `float` do not have it
either, because C's own aliasing rules cover them. It is a problem of bytes.

`pare_clang_guard.cpp` puts this in front of such a loop:

    held = the length and the pointers, read once
    if (guard(...))     at least 32 turns, fewer than 2^40, and every range that is written is apart from every other range and from the
                        length and pointers themselves
      a copy of the loop that uses `held`, in a function of its own with `noalias` parameters
    else
      the old loop, untouched

**Polarity.** `apart` is true when it is safe. LLVM's own checks are true on conflict. The plugin never calls LLVM's checks. One lemma
proves that the two are opposites, and another run shows that LLVM's polarity used as a guard is refuted.

**What is proved, for all inputs, by Bitwuzla and Z3.** The plugin first writes a draft without any `noalias`. The contract plugin reads
the old loop, the copy and the guard out of that draft, and `apart_guard.py` proves about these three:

1. If the guard says yes, every written range is apart from every other range the copy touches, and from the held values.
2. Turn K of the copy stays inside those ranges, for every K up to a turn count that is itself proved by induction.
3. One turn of the copy does what one turn of the old loop does: same reads, writes, exits and next values, as long as the held values
   still are what they were. By 1 and 2 they are.
4. The old loop reads each held value in its first turn in any case, so reading it early cannot fail.

Only then does the plugin run again. It must arrive at the same draft (SHA-256), and it adds `noalias` to exactly the parameters named by
the proof. A plan for another module, or one with a changed byte, is refused and the output is what LLVM makes without us.

**What is trusted.** That the contract plugin describes the IR correctly, that the value read in front of the loop is what the cell holds
there, that LLVM's utilities for copying a loop and moving it into a function do their job, and LLVM itself after that. The tests below are
what I have for these.

All 22 guards (7 in my files, 15 in the libraries) were proved, in 14 seconds of CPU time together, 6.6 for the slowest. Both solvers
checked 140 goals and 5,270 rewriting steps, and left none open. **No drafted guard was refused in the end**, which is because the plugin
does not draft what it cannot handle.

**A defect that the library test found.** The first version held each read of a pointer on its own. A loop that writes `p[4*i]`,
`p[4*i+1]`, ... reads `p` several times, so the guard compared a range with itself and always said no. That was safe and useless, and
three guards in lodepng were like that. Reads of the same place now share one value, the prover checks that it is the same place, and the
tests fail if LLVM can remove a guard.

## Speed, large inputs

Median over 7 links with shuffled functions, the best of 5 rounds each, pinned to CPU 0. The multiplier is the median of the 7 ratios, with
the smallest and the largest behind it. "Same flags" is `clang -O3 -mavx2 -mbmi -mbmi2 -madx -mcrc32`, what the kernels need. Nothing uses
`-march=native`. The best of six is out of gcc and clang, each with `-O3`, with `-O3 -mavx2` and with the same flags. Scans are off.

| Workload | gcc -O3 -mavx2 | clang -O3 | clang -O3 -mavx2 | clang, same flags -> Pare | Best of six |
|---|---|---|---|---|---|
| **A kernel exists** | | | | **3.15x** | **2.74x** |
| `hex_encode` | 5.80 us | 4.45 us | 4.56 us | 4.56 us -> 4.55 us (1.01x) [0.99, 1.01] | 0.98x |
| `hex_decode` | 3.14 us | 2.96 us | 2.90 us | 2.90 us -> 457.7 ns (**6.34x**) [6.06, 6.58] | 6.34x |
| `bn_addmul_1` | 747.6 ns | 1.23 us | 1.23 us | 1.23 us -> 699.8 ns (**1.76x**) [1.70, 1.80] | 1.07x |
| `bn_mul` | 397.2 ns | 454.8 ns | 453.8 ns | 463.0 ns -> 372.3 ns (**1.24x**) [1.21, 1.26] | 1.07x |
| `crc32c` | 23.66 us | 23.65 us | 23.24 us | 23.59 us -> 1.07 us (**22.16x**) [21.35, 22.64] | 21.81x |
| **A missing `noalias`** | | | | **10.83x** | **9.48x** |
| `image_adjust` | 92.98 us | 190.82 us | 190.46 us | 132.14 us -> 3.99 us (**32.84x**) [29.69, 35.18] | 23.58x |
| `image_blend` | 24.07 us | 24.24 us | 23.81 us | 24.30 us -> 5.65 us (**4.28x**) [4.13, 4.48] | 4.26x |
| `image_gray` | 74.95 us | 53.94 us | 55.61 us | 54.57 us -> 6.42 us (**8.56x**) [8.28, 8.80] | 8.54x |
| `xor_stream` | 4.84 us | 4.93 us | 4.85 us | 4.93 us -> 2.96 us (**1.67x**) [1.64, 1.70] | 1.67x |
| `vec_invert` (`std::vector`) | 3.94 us | 3.94 us | 3.87 us | 3.94 us -> 71.1 ns (**55.45x**) [53.36, 57.53] | 54.62x |
| `vec_blend` (`std::vector`) | 3.25 us | 3.26 us | 3.19 us | 3.21 us -> 681.3 ns (**4.71x**) [4.53, 4.88] | 4.69x |
| `str_lower` (`std::string`) | 2.99 us | 5.22 us | 5.23 us | 5.22 us -> 156.3 ns (**33.39x**) [32.09, 34.61] | 18.89x |
| **A scan kernel exists, but is off** | | | | **0.99x** | **0.94x** |
| `json_strings` | 6.92 us | 6.89 us | 7.33 us | 6.78 us -> 6.69 us (0.99x) [0.88, 1.15] | 0.99x |
| `csv_fields` | 5.98 us | 7.05 us | 6.48 us | 6.74 us -> 7.81 us (0.95x) [0.80, 1.06] | 0.81x |
| `http_headers` | 157.5 ns | 162.9 ns | 157.7 ns | 159.1 ns -> 160.2 ns (1.02x) [0.95, 1.06] | 0.98x |
| `utf8_valid` | 4.26 us | 4.32 us | 4.27 us | 4.30 us -> 4.27 us (1.01x) [0.98, 1.03] | 1.00x |
| **Nothing expected** | | | | **1.00x** | **0.86x** |
| `bn_add_n` | 365.7 ns | 547.9 ns | 539.6 ns | 547.8 ns -> 549.3 ns (1.00x) [0.98, 1.02] | 0.66x |
| `crc32` | 23.23 us | 23.58 us | 23.22 us | 23.64 us -> 23.59 us (1.00x) [0.96, 1.02] | 1.00x |
| `adler32` | 3.30 us | 3.02 us | 2.98 us | 3.02 us -> 2.97 us (1.00x) [0.96, 1.04] | 1.00x |
| `base64_encode` | 5.25 us | 4.10 us | 4.03 us | 4.11 us -> 4.11 us (1.00x) [1.00, 1.04] | 1.00x |
| `fir_filter` | 10.16 us | 13.03 us | 16.20 us | 15.91 us -> 15.90 us (1.00x) [0.96, 1.02] | 0.63x |
| `ring_write` | 5.91 us | 5.91 us | 5.85 us | 5.92 us -> 5.91 us (1.00x) [0.96, 1.02] | 0.99x |
| **Libraries** | | | | **1.00x** | **0.99x** |
| `jsmn` | 261.98 us | 262.75 us | 264.50 us | 262.62 us -> 261.65 us (1.00x) [0.98, 1.05] | 1.01x |
| `cJSON` | 357.81 us | 360.64 us | 370.27 us | 363.83 us -> 364.74 us (1.01x) [0.95, 1.06] | 0.97x |
| `miniz_deflate` | 1.82 ms | 1.83 ms | 1.83 ms | 1.79 ms -> 1.83 ms (0.98x) [0.88, 1.01] | 0.98x |
| `miniz_inflate` | 102.69 us | 105.84 us | 101.51 us | 104.77 us -> 102.02 us (1.00x) [0.99, 1.07] | 0.98x |
| `lodepng_encode` | 2.91 ms | 2.68 ms | 2.65 ms | 2.71 ms -> 2.68 ms (1.00x) [0.93, 1.04] | 0.98x |
| `lodepng_decode` | 188.59 us | 174.01 us | 170.96 us | 171.90 us -> 171.82 us (1.01x) [0.97, 1.08] | 1.00x |
| `aes_ctr` | 181.53 us | 123.66 us | 109.10 us | 110.13 us -> 109.83 us (1.01x) [0.99, 1.02] | 1.00x |

- The groups were fixed before anything was measured.
- Other tracks were running (load average between 5 and 7). An earlier run with the same settings, before the last fix, gave the same group
  means to within 1%. For single workloads, treat anything between 0.9x and 1.1x as nothing.
- The big factors compare scalar byte loops with 32 bytes at a time, on inputs that fit in the L2 cache. Large images that come from
  memory will gain less. I did not measure that.

## Speed, small inputs

| Workload | clang, same flags -> Pare | Source changed by hand |
|---|---|---|
| `hex_decode`, 64 digits | 12.2 ns -> 8.4 ns (1.45x) | |
| `crc32c`, 32 bytes | 21.8 ns -> 2.3 ns (9.33x) | |
| `bn_addmul_1`, 256 bits | 2.2 ns -> 2.9 ns (**0.77x**) | |
| `bn_mul`, 256 bits | 9.4 ns -> 11.7 ns (**0.81x**) | |
| `xor_stream`, 32 bytes | 12.1 ns -> 7.7 ns (1.56x) | 1.72x |
| `vec_invert`, 32 bytes | 9.5 ns -> 3.1 ns (3.27x) | 3.72x |
| `vec_blend`, 32 bytes | 13.8 ns -> 4.9 ns (2.87x) | 3.83x |
| `str_lower`, 30 bytes | 11.3 ns -> 11.5 ns (0.98x) | 1.79x |

Below 32 turns the guard always takes the old loop. The other small inputs do not move.

**Scans stay off.** Turned on, `utf8_valid` gets 5.59x, but `json_strings` 0.77x and `csv_fields` 0.79x, and small inputs 0.83x on average.
cJSON showed 1.16x with scans in both runs, so a profile that switches on single scans could pay. I did not build that.

## Tests

`tools/test_pare_clang.py`: **19 of 19 passed, twice in a row, on the same code** (54 and 57 seconds, one core, under the slot gate).

| What | Where |
|---|---|
| Empty and short buffers, all lengths up to 69 and more, unaligned, directly at a `PROT_NONE` page on either side | all 22 functions of my own |
| `dst = src + 1`, `src - 1`, `src`, and every other distance up to 40 and around the length | every function that writes to memory |
| The guard says no for `src + 1`, `src - 1`, `src` and up to the last common byte, and yes one byte further | `xor_stream`, exactly |
| A store that hits the loop's own length or pointers | all guarded functions but `image_blend` and `image_gray` |
| Random and damaged documents and images, 600 calls | the 5 libraries |
| Guards with a flipped comparison or a missing test, copies that compute something else, changed plans | all have to be refused, and are |

Each call runs once as clang made it and once as Pare made it, from the same memory, and all of that memory is compared. For the
libraries it is the output and the return value, and they were not tested on unaligned or overlapping buffers. All 10 builds also gave the same results on all 47 benchmark inputs.

## What does not work

- **In-place use gets nothing from a guard between two buffers.** `xor_stream` with `dst == src` is correct, but takes the old loop.
- **`hex_encode` gets no kernel.** With a `static const` digit table LLVM folds the table away before the kernel sees it. That needs a
  small change in `pare_x86_lower.cpp`, which was not mine to edit.
- **`crc32`, `adler32` and `bn_add_n` get no kernel** either: the CRC kernel only knows the CRC-32C polynomial, and the other two do not match
  the shapes that the kernels expect.
- **`ring_write` gets no guard.** It stores its own index in every turn. By hand it becomes 2.24x faster.
- **A pointer behind a pointer** (`layer->top->p`) that is read again after a store gets no guard.
- **`libpare_hints.so` is not in the driver.** It finds no facts in my 14 files and 7 in the libraries. It was made for the panics of Rust,
  which C does not have. I did not measure what those 7 would do.

## What I would do next

1. Go after the loops where the libraries spend their instructions, and not after more guards. These are match finders (`encodeLZ77` has 80% of
   `lodepng_encode`, `tdefl_compress_normal` 89% of `miniz_deflate`), a parser (`jsmn_parse`, 99%), the AES rounds (`Cipher`, 87%) and
   inflate. None of them is a loop that a guard or a kernel of today could take.
2. Lower the threshold of 32 turns, and add a scalar path for short bignums.
3. Let the kernels accept a folded digit table, and the CRC-32 polynomial of zlib.

## Running it

    bash tools/pare_clang/fetch_clang.sh && bash tools/pare_clang/fetch_sources.sh
    /home/micah/work/pare-ood/pare_slot.py -- python3 -B tools/test_pare_clang.py -v
    /home/micah/work/pare-ood/pare_slot.py -- python3 -B tools/pare_clang/bench_c.py build     # then: laws, hints, time 7 5, table

# Wave C, Track 1: peeled scans, folded CRCs, fat LTO

Date: 2026-12-23. Branch `feat/wc-peeled-scans-vpclmul`, based on `be2e14e`. Changed: `llvm-plugin/pare_x86_lower.cpp`, `tools/pare_opt_x86/`, `tools/test_pare_opt_x86.py`, this report.

## Verdict

1. **Scans are now on by default without a profile, and the bad case is gone.** No Train workload runs more than 1.001x the instructions of plain rustc. `urlencoding` went from 1.244x (scans without peeling) to 0.980x. In time it is at 0.92x of plain. Your brief had it at 1.74x.
2. **Peeling costs about half of what the parsers could win.** That is the price of not knowing the input. `http` keeps 0.917x of a possible 0.774x, `toml` 0.994x of 0.935x.
3. **The CRC kernel works and is proved, but the two targets you gave me cannot be met.** `yazi_compress` and `libflate_decompress` do not compute a CRC. Both stay at 1.000x. No CRC kernel could change that.
4. **Fat LTO works.** With `lto = true` the old plugin lowered 0 of 4 test loops. The new one lowers 4 of 4, in the last crate and in a dependency.

| Blind `safe`, geometric mean | be2e14e / plain | now / plain | be2e14e -> now | Time, be2e14e -> now |
|---|---|---|---|---|
| Train (25), instructions | 0.8450x | 0.8362x | **0.9898x** | 1.0009x |
| Val-1 (28), instructions | 1.0000x | 0.9968x | **0.9967x** | 0.9975x |

All 53 checksums are the same as in the plain build. In plain words: five text programs need 2% to 9% fewer instructions and run 2% to 8% faster, and everything else stays where it was. **On the clock the mean over all programs did not move.**

**Do not trust any single time in the tables at the end.** Four sibling tracks were running (load 5 to 6). Programs with the same instruction count as plain rustc still moved between 0.93x and 1.17x. The quiet pass after the merge has to decide.

**A quiet machine alone will not be enough.** Where the linker puts the functions moves the same program by 4% to 21%. A repeat with 301 rounds had `url_parse` at 1.055x of plain, but also `tinyjson` at 1.066x and `wildmatch` at 1.081x, and those two run exactly as many instructions as before. So I linked plain and `safe` again with their functions in random order, and compared the means:

| Workload | Instructions, now / plain | Time over random orders, now / plain | 95% interval | Orders per side |
|---|---|---|---|---|
| `urlencoding` | 0.980x | **0.920x** | 0.902 to 0.938 | 24 |
| `json_rust` | 0.907x | **0.937x** | 0.924 to 0.950 | 24 |
| `http` | 0.917x | **0.960x** | 0.952 to 0.969 | 24 |
| `wildmatch` | 1.000x | **0.980x** | 0.952 to 1.008 | 8 |
| `pulldown_cmark` | 0.926x | **0.980x** | 0.973 to 0.987 | 24 |
| `serde_json_write` | 0.938x | **0.982x** | 0.966 to 0.998 | 24 |
| `xml_rs` | 1.000x | **0.989x** | 0.969 to 1.010 | 24 |
| `toml` | 0.994x | **0.996x** | 0.990 to 1.002 | 24 |
| `fst_build` | 0.997x | **0.998x** | 0.991 to 1.004 | 80 |
| `bzip2_decompress` | 1.009x | **1.000x** | 0.985 to 1.015 | 24 |
| `tinyjson` | 1.000x | **1.000x** | 0.991 to 1.010 | 24 |
| `url_parse` | 0.989x | **1.004x** | 0.995 to 1.014 | 80 |
| `rkyv` | 1.005x | **1.005x** | 0.999 to 1.011 | 24 |
| `roxmltree` | 1.001x | **1.008x** | 0.995 to 1.021 | 24 |

`url_parse` said 1.011x with 8 orders and 1.028x with 24, so I took 80 for it. The same method for the quiet pass: `-C link-arg=-Wl,--shuffle-sections=.text*=SEED`.

## The CRC claim in the brief is wrong

The Wave B scorecard says that CRC-32 is 30% of `libflate_decompress` and 27% of `yazi_compress`. I found nothing that supports this:

- `yazi` has only Adler-32. `yazi_compress` spends 48.8% of its instructions in `find_match` and 42.8% in `deflate`.
- The `libflate_decompress` workload calls the raw deflate decoder, which has no checksum. 80.9% is `read_compressed_block`.
- Callgrind shows no function with a checksum in either run, and the stored Wave B records of these two workloads do not contain the word CRC.

What CRC code there is:

- **Train has no CRC loop that can be folded.** `claxon` spends 54% in functions around a CRC-16, but it updates that one byte at a time between bit reads. There is no loop over a buffer.
- **Val-1 has 6 loops that were lowered:** 5 by folding, 1 with the `crc32` instruction. Only the ones in `fst` run, mostly on fewer than 64 bytes. `fst_build` gets 0.997x.

So today the fold is worth nothing on this corpus. It pays in programs that checksum buffers (gzip, zip, PNG, storage). This is what it does on the loops of the test library, best of 40, CPU 0:

| Loop | 63 bytes | 128 bytes | 256 bytes | 4 KB | 64 KB |
|---|---|---|---|---|---|
| CRC-32, one table | 89.7 -> 89.6 ns (0.999x) | 182 -> 96 ns (0.530x) | 364 -> 99 ns (0.271x) | 6,042 -> 169 ns (0.028x) | 97.5 -> 1.27 us (0.013x) |
| CRC-32, eight tables | not a whole turn | 48 -> 30 ns (0.619x) | 91 -> 30 ns (0.332x) | 1,457 -> 95 ns (0.065x) | 23.4 -> 1.14 us (0.049x) |
| CRC-64, one table | 88.2 -> 89.6 ns (1.015x) | 182 -> 97 ns (0.532x) | 359 -> 99 ns (0.275x) | 5,819 -> 164 ns (0.028x) | 93.1 -> 1.24 us (0.013x) |

This is a microbenchmark of my own loops, not a workload.

## 1. Peeled scans

The first 8 turns are plain copies of the original turn. A search that ends there runs no AVX2, no `vzeroupper` and no setup. After that the kernel is asked only if at least 32 more turns are certain. Otherwise the original loop goes on.

**P was chosen on Train only** (`bench_x86.py --sweep 4,8,16`, instructions against plain, over the 6 workloads that run such a loop):

| P | Mean of the 6 | `http` | `json_rust` | `pulldown_cmark` | `roxmltree` |
|---|---|---|---|---|---|
| 0 | 0.926x | 0.774x | 0.871x | 0.934x | 0.999x |
| 4 | 0.951x | 0.885x | 0.906x | 0.922x | 0.999x |
| **8** | **0.957x** | **0.915x** | **0.907x** | **0.926x** | **1.001x** |
| 16 | 0.978x | 0.970x | 0.920x | 0.980x | 1.003x |

(The other two are at 1.000x. The sweep was counted before I changed the flags of the counting build, see "Bugs", so `http` differs by 0.2% from the table at the end.)

Train alone would have picked no peeling at all, because nothing there loses in instructions. I took 8 because the brief asks for 8 or 16 and the known loss comes from short searches. Val-1 was counted with this setting only, and no number from it changed anything.

Two rules came out of the Train sweep:

- **A loop that never leaves early is not peeled.** LLVM already has vectors for it, and peeling made `http`'s header check slower (1.03M to 1.31M instructions). The kernel is asked once, from 32 bytes on, and LLVM's loop does the rest. If fewer than half of all bytes are idle, the loop is left alone.
- **A loop that goes on after a hit** asks the kernel again only if the last call skipped at least 16 bytes.

What still loses on Val-1: `bzip2_decompress` 1.009x and `rkyv` 1.005x in instructions. In both, LLVM arranges the function around the copies differently. Neither is measurably slower on the clock (table above).

## 2. The CRC kernel

- One kernel for every polynomial of 8, 16, 32 or 64 bits and both bit orders. All constants are computed from P(x) in the plugin.
- It takes loops by one table, by 4 or 8 tables and bit by bit. The planner reads the polynomial off the loop, both solvers prove that a turn is that CRC, and then the kernel for this very polynomial is proved.
- It needs `pclmulqdq`, and uses 256-bit registers if the function may use `vpclmulqdq`. Without the feature the loop stays as it is.
- **The check is made when compiling, from the target features of the function, not by `cpuid` at run time.** A generic x86-64 build gets no kernel.
- The original loop does the tail. The last turn of a loop leaves it, and no kernel ever leaves a loop, so a length that is a multiple of 64 leaves its last 64 bytes to the scalar loop. That is why 128 bytes take 96 ns, and why nothing happens at exactly 64.

## 3. Fat LTO

The link-time pipeline never reaches the place where the plugin used to work. Functions are now rewritten where the vectorizer starts, which is also where the Layer 1 plugin describes them. Every plan entry says for which of the two places it was proved, so a proof cannot be used for the other. Tests build two small crates with cargo (`lto = true`) and with `rustc -C lto=fat`, check that all four loops have their kernel in the machine code, and compare results.

## Proofs

- **29 of 29 kernel proofs pass in Bitwuzla and in Z3:** 8 scan classes, limbs, codecs, sums, CRC-32C, and 12 folds (6 polynomials, two register widths each). Every other polynomial that a program uses gets its own proof when the plan is made. The proof tests do this for all polynomials of the test library, among them random ones.
- A fold is proved in three parts: the first 64 bytes, one more block, the end with the Barrett step. Induction covers any length.
- **x86-model agrees with this processor on 62 of 62 instruction cases and refuses 62 of 62 wrong ones.** All four `pclmulqdq` forms are in it, and the two 256-bit ones that are used. Loads and stores were compared with the processor only.
- Page safety is the old proof. It holds for every address and every length from 1, so also behind peeled turns.

What is not proved by a solver:

- **Peeling.** The copies are LLVM's own clones of the turn. That is tested, not proved.
- **The fold inside a program.** It is LLVM IR and gets compiled again next to other code. What was proved is the code that `llc` makes of it alone. The scan is assembly, and its proved bytes are found in the programs.
- **The induction step for the CRC** is argued on paper from the three parts.

## Tests

- **`tools/test_pare_opt_x86.py`: 28 of 28 pass, twice in a row** (673 s and 1,020 s). In the run before that one test failed. It was a bug in the test: it changed a bit that `pshufb` ignores, and the solver was right to call the kernel correct. The test now changes both halves of every constant, and every such change is refused.
- **Page safety:** memory between two pages without access, every distance from 0 to 31 bytes to either page, every length from 0 to 128 for the scans, plus lengths that lie. CRC loops run the same way with both register widths, over lengths up to 8 KB. More than 300,000 comparisons, no difference and no fault.
- **Refusals:** changed plans, CRC plans for loops that are no CRC, wrong bit order, too many bytes in a set, features switched off. Nothing is lowered.
- **The plugin builds with `-Wall -Wextra` without a warning** and is clean under ASan and UBSan, in both pipelines.
- **Crate test suites: the same results as plain rustc in all 9** (`libflate`, `yazi`, `urlencoding`, `serde_json`, `toml`, `http`, `json`, `hex`, `adler2`), 2,136 tests. In `yazi` nothing is lowered, so its suite says nothing about the plugin. `libflate` has 4 folded CRC loops.
- **With fat LTO:** `toml` (1,437 tests, 1,390 lowered loops) and `pulldown-cmark` (1,452 tests, 614 lowered loops) also give the same results.

## Bugs I found on the way

- **The plugin believed features that were switched off.** `target-cpu=native` with `-C target-feature=-avx2` writes both `+avx2` and `-avx2`, and the old check only looked for the plus. It could have put AVX2 into a function that must not have it. Fixed and tested.
- **Callgrind counted 0 for one program.** Valgrind 3.22 reads no symbols when a segment happens to end exactly on a page border. The counting builds now go without relro, and a count of 0 is an error. For this reason I counted be2e14e again with the same flags. Its numbers here differ slightly from Wave B.

## Limits

- **CRC-64 with the highest bit first is not lowered.** The kernel is proved and tested, but Layer 1 cannot prove the table step of such a loop (the solvers give up). No such loop is in Train or Val-1. The fix belongs in `pare_contract`, which I may not edit.
- Three scans on Val-1 are proved by the planner and refused by the plugin, as before ("byte 255 changes a value that is not a counter").
- Searches with more than 64 LLVM instructions per turn, or in functions marked for small size, are left alone. The longest here has 24.
- Planning a program with a new polynomial takes 0.2 to 4 minutes once, for its proof. After that it is cached.
- Val-2 was not opened.

## Again

```
bash llvm-plugin/build_x86_lower.sh
python3 -B tools/pare_opt_x86/proofs.py                                   # 6 minutes with 2 workers
python3 -B tools/test_pare_opt_x86.py                                     # 28 tests, 11 to 17 minutes with 2 workers
python3 -B tools/pare_opt_x86/bench_x86.py --blind --split both --steps build
python3 -B tools/pare_opt_x86/bench_x86.py --blind --split both --steps time --rounds 41     # the quiet pass
python3 -B tools/pare_opt_x86/crate_tests.py [--lto fat] urlencoding yazi libflate hex adler2 http json serde_json toml
```

## All 53 workloads

"Before" is be2e14e with its own plugin and its own `safe` plan. Times are medians of 41 rounds on CPU 0, the ratio is the median of the ratios within a round.

### Train

| Workload | Instructions, be2e14e `safe` -> now `safe` | Now / plain | Milliseconds, be2e14e -> now | 95% interval | Now / plain, time |
|---|---|---|---|---|---|
| `json_rust` | 3,052,617 -> 2,769,228 (0.907x) | 0.907x | 0.145 -> 0.138 (0.943x) | 0.928 to 0.969 | 0.917x |
| `http` | 8,088,019 -> 7,412,765 (0.917x) | 0.917x | 0.346 -> 0.332 (0.959x) | 0.945 to 0.968 | 0.955x |
| `pulldown_cmark` | 13,890,879 -> 12,859,374 (0.926x) | 0.926x | 1.149 -> 1.108 (0.956x) | 0.915 to 0.988 | 0.977x |
| `yazi_decompress` | 6,136,657 -> 6,136,561 (1.000x) | 1.000x | 0.334 -> 0.326 (0.987x) | 0.937 to 1.003 | 0.981x |
| `hound` | 13,179,974 -> 13,179,958 (1.000x) | 1.000x | 0.741 -> 0.741 (0.999x) | 0.989 to 1.008 | 0.991x |
| `qoi_decode` | 96,076,745 -> 96,076,665 (1.000x) | 1.000x | 9.835 -> 10.105 (1.019x) | 1.008 to 1.039 | 0.991x |
| `qoi_encode` | 127,957,800 -> 127,957,720 (1.000x) | 1.000x | 11.628 -> 11.635 (1.000x) | 0.973 to 1.025 | 1.002x |
| `adler2` | 851,057 -> 851,057 (1.000x) | 0.182x | 0.088 -> 0.089 (0.984x) | 0.951 to 1.019 | 0.463x |
| `siphasher` | 4,948,226 -> 4,948,226 (1.000x) | 1.000x | 0.286 -> 0.281 (0.987x) | 0.975 to 0.998 | 0.959x |
| `uuid` | 1,808,036 -> 1,808,036 (1.000x) | 1.000x | 0.205 -> 0.208 (1.018x) | 1.008 to 1.030 | 1.008x |
| `semver` | 5,812,026 -> 5,812,026 (1.000x) | 1.000x | 0.214 -> 0.220 (1.011x) | 1.005 to 1.024 | 0.962x |
| `image_gif` | 1,712,025,501 -> 1,712,025,501 (1.000x) | 1.000x | 109.908 -> 110.568 (1.011x) | 1.004 to 1.023 | 1.006x |
| `lz4_compress` | 1,558,673 -> 1,558,673 (1.000x) | 1.000x | 0.174 -> 0.175 (1.011x) | 0.990 to 1.025 | 0.987x |
| `lz4_decompress` | 2,728,223 -> 2,728,223 (1.000x) | 1.000x | 0.087 -> 0.091 (1.053x) | 1.040 to 1.061 | 1.005x |
| `csv_core` | 6,235,219 -> 6,235,219 (1.000x) | 1.000x | 0.316 -> 0.317 (1.003x) | 0.994 to 1.023 | 0.996x |
| `hex` | 593,792 -> 593,792 (1.000x) | 0.107x | 0.054 -> 0.054 (1.033x) | 0.982 to 1.086 | 0.217x |
| `base32` | 16,071,817 -> 16,071,817 (1.000x) | 1.000x | 0.615 -> 0.613 (0.999x) | 0.982 to 1.027 | 1.010x |
| `sha1` | 5,315,468 -> 5,315,468 (1.000x) | 1.000x | 0.204 -> 0.204 (0.998x) | 0.986 to 1.004 | 1.001x |
| `murmur3` | 2,090,231 -> 2,090,231 (1.000x) | 1.000x | 0.131 -> 0.133 (1.015x) | 0.999 to 1.021 | 1.009x |
| `postcard` | 5,477,186 -> 5,477,186 (1.000x) | 1.000x | 0.466 -> 0.461 (0.994x) | 0.974 to 1.008 | 0.990x |
| `claxon` | 7,107,308 -> 7,107,308 (1.000x) | 1.000x | 0.455 -> 0.456 (1.003x) | 0.955 to 1.040 | 1.012x |
| `yazi_compress` | 9,408,115 -> 9,408,139 (1.000x) | 1.000x | 0.754 -> 0.760 (1.005x) | 0.998 to 1.022 | 1.008x |
| `num_bigint` | 44,859,266 -> 44,859,857 (1.000x) | 0.762x | 2.871 -> 2.859 (0.992x) | 0.989 to 1.003 | 0.857x |
| `xml_rs` | 125,952,934 -> 125,958,580 (1.000x) | 1.000x | 6.236 -> 6.534 (1.037x) | 1.029 to 1.054 | 1.015x |
| `roxmltree` | 236,045,810 -> 237,155,068 (1.005x) | 1.001x | 12.383 -> 12.393 (1.010x) | 0.990 to 1.023 | 0.994x |
| **Geometric mean** | **0.9898x** | 0.8362x | **1.0009x** | | 0.8982x |

`roxmltree` differs by 0.4% between the two source trees in the plain build already. Against its own plain build it is at 1.001x.

### Val-1

| Workload | Instructions, be2e14e `safe` -> now `safe` | Now / plain | Milliseconds, be2e14e -> now | 95% interval | Now / plain, time |
|---|---|---|---|---|---|
| `serde_json_write` | 10,374,420 -> 9,733,852 (0.938x) | 0.938x | 0.645 -> 0.625 (0.990x) | 0.957 to 1.015 | 0.909x |
| `urlencoding` | 4,370,514 -> 4,281,873 (0.980x) | 0.980x | 0.244 -> 0.192 (0.805x) | 0.754 to 0.828 | 0.922x |
| `url_parse` | 11,381,340 -> 11,258,340 (0.989x) | 0.989x | 0.501 -> 0.539 (1.070x) | 1.058 to 1.089 | 1.045x |
| `toml` | 21,202,982 -> 21,065,411 (0.994x) | 0.994x | 1.713 -> 1.654 (0.965x) | 0.943 to 0.977 | 0.983x |
| `humantime` | 20,026,587 -> 19,980,368 (0.998x) | 1.000x | 1.022 -> 1.026 (1.010x) | 0.980 to 1.022 | 1.003x |
| `fst_build` | 34,044,365 -> 33,988,183 (0.998x) | 0.997x | 3.451 -> 3.415 (1.003x) | 0.978 to 1.023 | 1.025x |
| `ruzstd` | 9,652,228 -> 9,650,976 (1.000x) | 1.000x | 0.654 -> 0.635 (0.982x) | 0.944 to 1.001 | 0.991x |
| `serde_json_parse` | 13,724,245 -> 13,723,970 (1.000x) | 1.000x | 1.121 -> 1.144 (1.006x) | 0.983 to 1.034 | 1.012x |
| `jpeg_decoder` | 117,689,062 -> 117,688,078 (1.000x) | 1.000x | 5.698 -> 5.706 (0.998x) | 0.993 to 1.014 | 0.999x |
| `fst_query` | 26,227,226 -> 26,227,226 (1.000x) | 1.000x | 1.523 -> 1.545 (1.014x) | 0.997 to 1.023 | 1.006x |
| `percent_encoding` | 9,633,355 -> 9,633,355 (1.000x) | 1.000x | 0.930 -> 0.931 (0.990x) | 0.977 to 1.009 | 1.037x |
| `xxh64` | 370,983 -> 370,983 (1.000x) | 1.000x | 0.055 -> 0.055 (0.998x) | 0.988 to 1.014 | 1.003x |
| `xxh3_keys` | 958,623 -> 958,623 (1.000x) | 1.000x | 0.069 -> 0.069 (1.009x) | 0.987 to 1.059 | 1.002x |
| `ahash` | 526,869 -> 526,869 (1.000x) | 1.000x | 0.038 -> 0.038 (1.014x) | 0.992 to 1.030 | 0.989x |
| `bio_seq` | 14,415,085 -> 14,415,085 (1.000x) | 1.000x | 1.115 -> 1.103 (0.979x) | 0.961 to 1.004 | 1.001x |
| `itoa` | 7,426,520 -> 7,426,520 (1.000x) | 1.000x | 0.610 -> 0.627 (1.044x) | 0.977 to 1.125 | 0.992x |
| `nalgebra` | 718,835 -> 718,835 (1.000x) | 1.000x | 0.056 -> 0.055 (0.976x) | 0.883 to 1.010 | 0.978x |
| `glam` | 2,188,030 -> 2,188,030 (1.000x) | 1.000x | 0.185 -> 0.185 (1.008x) | 0.944 to 1.044 | 1.040x |
| `seahash` | 202,841 -> 202,841 (1.000x) | 1.000x | 0.040 -> 0.041 (1.026x) | 0.980 to 1.060 | 0.994x |
| `unsigned_varint` | 6,011,269 -> 6,011,269 (1.000x) | 1.000x | 0.353 -> 0.353 (1.002x) | 0.989 to 1.016 | 0.988x |
| `wildmatch` | 13,640,683 -> 13,640,683 (1.000x) | 1.000x | 0.805 -> 0.865 (1.062x) | 1.044 to 1.101 | 1.080x |
| `bzip2_compress` | 43,818,022 -> 43,818,038 (1.000x) | 1.000x | 4.723 -> 4.656 (0.985x) | 0.968 to 1.038 | 1.002x |
| `bmp` | 6,006,191 -> 6,006,207 (1.000x) | 1.000x | 0.310 -> 0.327 (1.021x) | 0.999 to 1.061 | 0.984x |
| `tinyjson` | 28,040,308 -> 28,040,413 (1.000x) | 1.000x | 1.804 -> 1.949 (1.084x) | 1.058 to 1.111 | 1.092x |
| `seq_io` | 3,698,431 -> 3,698,475 (1.000x) | 1.000x | 0.171 -> 0.166 (0.969x) | 0.902 to 1.026 | 0.985x |
| `libflate_decompress` | 5,762,105 -> 5,762,875 (1.000x) | 1.000x | 0.398 -> 0.395 (0.995x) | 0.984 to 1.015 | 1.005x |
| `rkyv` | 2,505,631 -> 2,517,648 (1.005x) | 1.005x | 0.180 -> 0.184 (1.009x) | 0.993 to 1.052 | 1.019x |
| `bzip2_decompress` | 17,576,763 -> 17,731,365 (1.009x) | 1.009x | 1.830 -> 1.766 (0.951x) | 0.929 to 0.991 | 0.947x |
| **Geometric mean** | **0.9967x** | 0.9968x | **0.9975x** | | 1.0005x |

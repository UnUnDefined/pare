# Layer 2B: proved x86-64 code in place of what rustc emits

Date: 2026-12-23. Branch `feat/p2-opt-x86-lower`, based on `020c878`. New files only: `llvm-plugin/pare_x86_lower.cpp`,
`llvm-plugin/build_x86_lower.sh`, `tools/pare_opt_x86/`, `tools/test_pare_opt_x86.py`, this report.

## Verdict

**It works, it is safe as far as I can test and prove, and it helps a few programs a lot and most programs not at all.**
12 of 53 workloads get cheaper. The other 41 run the same number of instructions as before, to within 100.

| | Train (25) | Val-1 (28) |
|---|---|---|
| Loops with a proved rewrite | 172 | 125 |
| Rewrites kept because they pay | 21 | 19 |
| Instructions, geometric mean of plain / Pare | **x1.207** | **x1.007** |
| The same without `hex` and `adler2` | x1.034 | x1.007 |
| Wrong results | 0 | 0 |

Read this before quoting the numbers:

- **Two crates carry Train.** `hex` and `adler2` are loops that vectors were made for. Without them the gain is 3.4%.
- **Val-1 is 0.7%.** That is the better guess for code nobody has looked at.
- **What to keep was chosen on the same workloads that are reported.** This is profile-guided optimisation with the test input as
  the profile. Lowering everything that is proved also gives x1.206 on Train but **x0.998 on Val-1**.
- **Six sibling tracks were running** (load about 9). The times below need a quiet run after the merge.

## Results

Both sides are compiled with `-O -C target-cpu=native`, so AVX2 is never compared with SSE2. Instructions are Callgrind counts. Times are
the best of 41 paired runs pinned to CPU 0, with the median of the 41 ratios behind them. More than x1 is better.

| Workload | Instructions | Time, ms | Median ratio | What was lowered |
|---|---|---|---|---|
| Train `hex` | 5,546,248 -> 593,792 (**x9.340**) | 0.250 -> 0.050 (x4.961) | x4.376 | hex decode and encode |
| Train `adler2` | 4,675,217 -> 851,057 (**x5.493**) | 0.180 -> 0.082 (x2.196) | x2.119 | Adler-32 |
| Train `num_bigint` | 58,907,055 -> 44,860,521 (**x1.313**) | 3.325 -> 2.857 (x1.164) | x1.160 | limbs |
| Train `http` | 8,079,686 -> 6,240,010 (**x1.295**) | 0.338 -> 0.316 (x1.068) | x1.068 | scans |
| Train `json_rust` | 3,053,347 -> 2,659,119 (**x1.148**) | 0.141 -> 0.131 (x1.078) | x1.080 | scans |
| Train `pulldown_cmark` | 13,874,447 -> 12,538,049 (**x1.107**) | 1.083 -> 1.039 (x1.043) | x1.061 | scans |
| Train `roxmltree` | 237,025,000 -> 236,340,400 (**x1.003**) | 11.907 -> 11.874 (x1.003) | x1.015 | scans |
| Val-1 `serde_json_write` | 10,322,252 -> 9,561,820 (**x1.080**) | 0.585 -> 0.531 (x1.102) | x1.101 | scans |
| Val-1 `toml` | 21,073,799 -> 19,697,391 (**x1.070**) | 1.657 -> 1.567 (x1.057) | x1.064 | scans |
| Val-1 `url_parse` | 11,387,350 -> 10,875,902 (**x1.047**) | 0.515 -> 0.500 (x1.031) | x1.025 | scans |
| Val-1 `fst_build` | 34,028,592 -> 33,660,112 (**x1.011**) | 3.136 -> 3.163 (x0.991) | x1.011 | one `crc32` per byte |
| Val-1 `ruzstd` | 9,684,431 -> 9,676,149 (**x1.001**) | 0.592 -> 0.607 (x0.974) | x1.015 | scans |

The unchanged workloads show how far to trust the times. Their geometric mean is x0.996 on Train and x1.000 on Val-1, but single ones
range from x0.907 to x1.089 with exactly the same instruction count. So `fst_build`, `ruzstd` and `roxmltree` are flat in time. `url_parse` is close to
the noise: an earlier run with 15 pairs had it at x0.976, and 301 pairs at x1.021.

**Two workloads got slower without being touched.** `urlencoding` (x0.907) and `semver` (x0.935) run the same number of instructions, and every function of the two crates has the
same code in both programs. Only the addresses differ, because all crates of a split are linked into one program and a rewrite in one moves the others. It is not noise: 301
more pairs gave x0.891 and x0.942. Placement is the only cause I can see. I did not test it any further, for instance with one program per crate.

**Where a rewrite hurts.** Of the 61 functions that were lowered and ran, 23 got cheaper, 7 stayed equal and **31 got more expensive**. The scan costs
more than it saves when the loop stops after a few bytes: `roxmltree` `consume_eq` x0.48, `url` `parse_ipv4number` x0.42, `urlencoding` x0.78 and x0.80.
Nothing at compile time says how long a scan will be. Without a profile, scans should stay off by default.

## Single instructions (X1): almost nothing left to win

Layer 1 proved 166 one-instruction covers in functions of the corpus. I looked each up in the native binary.

| | Covers |
|---|---|
| The function already uses the instruction | 116 |
| Missed by LLVM | 48 |
| Inlined away, or not on this processor (`vpternlog`) | 2 |

Of the 48, 37 are `pshufb` pairs that classify one byte at a time. They only pay for whole blocks, which is what the scan kernel does. Eight are
`bt`, where LLVM's shift and mask cost the same. One `pdep` and one `pshufb` would replace a few cheap operations.

**One was worth a rewrite:** the byte step of CRC-32C in `fst`, a table lookup that is now one `crc32`. The function goes
1,632,052 -> 1,263,572 instructions (x1.292). I wrote no rewrite for `pext`, `bzhi`, `bextr`, `rorx`, `popcnt`, `tzcnt`, `lzcnt` or `adcx`/`adox` alone, because LLVM missed none.

## Loops (X2)

| Kernel | Loops proved | What it does |
|---|---|---|
| Byte search, 8 kinds of set | 287 | skips 32 bytes at a time while no byte matters |
| Hex decode / encode | 4 / 1 | 16 decoded bytes per block |
| Limbs `y += x * m + carry` | 2 | eight limbs per round with `mulx`, `adcx`, `adox` |
| Adler-32, four lanes | 2 | 32 bytes per block |
| CRC-32C | 1 | eight bytes per `crc32`, or one |

The plugin still refused 18 of these 297 loops, because it saw a byte change something that is not a counter. That is what it should do when it is not sure.

**No loop is replaced.** In front of the scalar loop goes a test and code that performs the next K turns at once. Then the original loop takes over, so every exit,
panic and odd turn stays with rustc's code.

**Not built:** a VPCLMULQDQ fold for CRC-32 (three loops in Val-1 are CRC-32 and stay scalar) and a kernel for LZ77 copies. There is also nothing for
`base32`, `uuid`, the state machine in `csv_core`, `sha1`, the predictor in `claxon` or the colour loops of `jpeg_decoder` and `image_gif`.

## Why it may be believed

**Proved for all inputs, by Bitwuzla and Z3 together**
- Each loop: that a skipped turn does nothing but count, or that a turn is one step of the kernel. The planner proves this again from the contract and does not
  take Layer 1's word for it.
- Each kernel, on its machine code: 17 of 17 proofs. For the scan that includes page safety. Every load stays inside a page that holds a byte the loop
  reads itself. That is how it avoids the precondition that made the audit reject the AVX2 search for 142 of 145 loops.
- Planning stops if any kernel proof is missing.

**Compared**
- All 141 instructions in the kernels against this processor, 42,178 runs, 0 differences.
- The register forms against x86-model in AnTT: 43 of 43 agree and 43 wrong claims are refused. Loads, stores and jumps are only compared with the processor.

**Tested**
- More than 150,000 calls next to `PROT_NONE` pages, at every alignment 0 to 31 and every length 0 to 128, with overlapping buffers and changed tables.
- 11 kernels broken on purpose are not proved. Loops that are nearly right, tampered plans, plans for another function and processors without AVX2 are all refused.
- The plugin under ASan and UBSan is clean. Without a plan the output is the same bit for bit.
- The assembly kernels are found byte for byte in the finished programs.

**Trusted**
- The C++ of the plugin. It derives turns, bounds and byte sets again from the IR, but for limbs, codecs and sums it only compares samples. The proof is tied to the
  function by a hash of its IR.
- That LLVM compiles the kernels written in IR (hex, Adler, CRC) as well inside a program as it did alone, where they were proved. In native builds it merges two Adler
  instructions into `vpdpwssd`. That form is tested, not proved.
- That LLVM keeps the register promises of inline assembly.

## The crates' own tests

Built with every proved loop lowered, in the crate, its dependencies and the tests. Both builds must pass and fail the same tests.

| Crate | Tests that pass | Same with Pare | Loops lowered |
|---|---|---|---|
| `hex` | 27 | yes | 169 scan, 1 hex decode, 1 hex encode |
| `adler2` | 10 | yes | 7 adler4 |
| `num-bigint` | 204 | yes | 2 scan, 2 limbs |
| `http` | 208 | yes | 55 scan |
| `json` | 220 | yes | 28 scan |
| `pulldown-cmark` | 1,452 | yes | 280 scan |
| `pulldown-cmark-escape` | 4 | yes | none |
| `roxmltree` | 315 | yes | 8 scan |
| `toml_parser` | 199 | yes | 70 scan |
| `toml` | 1,437 | yes | 80 scan |
| `serde_json` | 148 | yes | 70 scan |
| `url` | 76 | yes | 55 scan |
| `idna` | 16 | yes | 41 scan |
| `percent-encoding` | 26 | yes | 2 scan |
| `ruzstd` | 75 | yes | 31 scan |
| `seq_io` | 46 | yes | 124 scan |
| `fst` | 97 | yes | 2 scan, 1 crc32c |
| `semver` | 38 | yes | 40 scan |
| `base32` | 26 | yes | 23 scan |
| **All 19** | **4,624** | **yes** | **1,092** |

One test of `ruzstd` (`catches_dirty_upper_bits`) fails in both builds. It expects a panic from a debug assertion, and these are release builds. The suite of
`pulldown-cmark-escape` says nothing about the plugin, since no loop in it was lowered.

Changes to the copies: `hex` without its benchmarks, `idna` without its Unicode conformance suite, because those need crates that are not on this machine.

## Limits

- **Nothing happens under fat LTO** (`lto = true`). rustc does not run the plugin's extension point then. I noticed because `toml` and `pulldown-cmark` set it and got no
  rewrite at all. The suites above run with LTO off.
- Valgrind 3.22 cannot decode GFNI and AVX-VNNI, so instructions are counted in builds without those two, on both sides. Times use everything.
- `ahash` returns another value than the one recorded for Val-1, with and without Pare, because it uses AES when the processor has it.
- The hash of the IR ties a plan to one compiler, one set of flags and one version of the source. Any change means planning again.

## Again

```
bash llvm-plugin/build_x86_lower.sh
python3 -B tools/pare_opt_x86/proofs.py                      # the kernels, 1 minute
python3 -B tools/pare_opt_x86/bench_x86.py --rounds 41       # 10 minutes
python3 -B tools/pare_opt_x86/covers.py                      # single instructions, after the benchmark
python3 -B tools/pare_opt_x86/crate_tests.py                 # 20 minutes
python3 -B tools/test_pare_opt_x86.py                        # 3 minutes
```

For the quiet pass after the merge: `bench_x86.py --steps time --rounds 41` only times the programs that are already built.

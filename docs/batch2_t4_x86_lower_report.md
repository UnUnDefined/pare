# Batch 2, Track 4: `-C target-cpu=x86-64-v3`, sliced CRCs, 64-byte alignment

Date: 2026-12-24. Branch `feat/b2-x86-lower-v3-crc`, based on `9abe5ac`. Not pushed. Changed: `llvm-plugin/pare_x86_lower.cpp`, `tools/pare_opt_x86/{planner,proofs,bench_x86}.py`, `tools/test_pare_opt_x86.py`. New: `tools/test_pare_opt_x86_v3_crc.py`, this report.

## Result

| | prev -> newest |
|---|---|
| Loops lowered with nothing but `-C target-cpu=x86-64-v3` | **0 of 5 -> 3 of 5** (v3 does not have the instructions for the other two) |
| CRC loops that `crc_sliced` and `crc_frames` of Val-2 run | **0 of 6 -> 6 of 6** |
| `crc_sliced`, same calls into `crcxx`, 2 MiB | **3,163 us -> 81.5 us (38.8x)** |
| `crc_frames`, same calls into `crcxx`, 512 KiB | **1,560 us -> 28.0 us (55.6x)** |
| Sliced CRC-32 and CRC-64 forms lowered | **32 of 38 -> 38 of 38** |
| CRC tables with padding beside them | 0 of 3 -> 3 of 3 |
| Processor cases that get exactly what they have | 19 of 19 |
| `--align64` in `bench_x86.py` | missing -> on by default |

- **The silent skip is fixed at the root.** The plugin now asks LLVM's own processor table, the one the code generator uses.
- **WD-06 did reach the lowering, but real CRC crates did not.** Three separate gaps stopped them. All three are closed in general, not for `crcxx`.
- **x86-64-v3 and v4 have no carry-less multiplication.** A CRC cannot be folded there, and with this fix it still is not. Use `-C target-cpu=native`, or add `-C target-feature=+vpclmulqdq` to v3.
- **The times come from a busy machine** (load 6 to 8, five sibling tracks). Trust the large factors, and leave anything near 1.0x to the shared scorecard.

## 1. The processor fix

rustc writes only `"target-cpu"="x86-64-v3"` into a function, with no list of features. `has()` read only the list, found nothing, and skipped every loop. It now builds LLVM's `MCSubtargetInfo` from both attributes: first what the name stands for, then each `+x` and `-x` in order. What builds on a removed feature goes with it, so `-avx` also takes AVX2 and VPCLMULQDQ. The signature is unchanged and `pare_x86_parsers.cpp` gets the fix through its include.

The test compiles five loops for each processor. The expected column is checked against `rustc --print cfg`, and every instruction in the result is checked against the features it needs (iced-x86). "Fold" is the register width of the CRC kernel.

| `target-cpu` | `target-feature` | scan | hex | limbs | crc32c | CRC fold |
|---|---|---|---|---|---|---|
| `x86-64` | | - | - | - | - | - |
| `x86-64-v2` | | - | - | - | yes | - |
| **`x86-64-v3`** | | **yes** | **yes** | - | **yes** | - |
| `x86-64-v4` | | yes | yes | - | yes | - |
| `haswell` | | yes | yes | - | yes | 128 |
| `skylake` | | yes | yes | yes | yes | 128 |
| `znver3`, `alderlake`, `raptorlake`, `native` | | yes | yes | yes | yes | 256 |
| `x86-64-v3` | `-avx2` | - | - | - | yes | - |
| `x86-64-v3` | `-avx` | - | - | - | yes | - |
| `x86-64-v3` | `-bmi2` | - | yes | - | yes | - |
| `x86-64-v3` | `+pclmulqdq` | yes | yes | - | yes | 128 |
| `x86-64-v3` | `+vpclmulqdq` | yes | yes | - | yes | 256 |
| `x86-64-v2` | `+avx2,+bmi1,+bmi2` | yes | yes | - | yes | - |
| `raptorlake` | `-avx` | - | - | yes | yes | 128 |
| `raptorlake` | `-pclmulqdq` | yes | yes | yes | yes | - |
| `native` | `-avx2` | - | - | yes | yes | 128 |

- Neither v2 nor v3 with `-avx2` gets any AVX2 instruction.
- v4 code was compiled and disassembled but not run, because the i9-14900K has no AVX-512. At least 17 of the 19 cases also ran here, and gave the same results as plain rustc.
- A 32-bit-pointer target (x32) gets nothing.

**`pare_x86_ext.cpp` still has the same bug** (its own `has()`, around line 2306, reads only `target-features`). It was not my file. The same few lines fix it.

## 2. Sliced CRCs

### What stopped real crates

1. **Tables with padding.** `crcxx` keeps its table in a struct beside the parameters. If any byte of a constant has no value, the contract writes `bytes: null` for all of it, so nobody could see a CRC table. The survey now lists the bytes there are and the ones without a value. The planner uses them only after it has proved that no lookup can touch a byte without a value.
2. **A table index written as `zext(zext(a) ^ zext(b))`.** The solver code only spelled out tables for a plain widened byte. An index that is proved to be below 256 is now written as its low 8 bits. The gate itself is unchanged.
3. **Words from `read_unaligned`.** One loaded `u32` or `u64` feeds several lookups. If that memory was never written, LLVM may use a different value at each look, so the gate proved the loop but attached the condition "is initialized". The kernel now freezes what it loads: it picks one value, and the original loop is allowed to pick the same one. Only this exact condition on loads is accepted, any other still refuses the loop. The freeze adds no instruction (284, 190 and 223 instructions before and after in three functions).

### What is lowered now

| | tables 1 | 4 | 8 | 16 |
|---|---|---|---|---|
| CRC-32, lowest bit first | bytes | bytes, `u32` | bytes, **`u32`, `u64`** | bytes, **`u32`, `u64`** |
| CRC-32, highest bit first | bytes | bytes, `u32` | bytes, `u32`, `u64` | bytes, `u32`, `u64` |
| CRC-64, lowest bit first | bytes | bytes, `u32` | bytes, `u64` | bytes, **`u64`** |
| CRC-64, highest bit first | bytes | bytes, `u32` | bytes, `u64` | bytes, `u64` |

Bold is new. Also new: CRC-32C by 8 tables with `u64` reads. Polynomials in the tests: IEEE, CRC-32C and BZIP2 for 32 bits, XZ, ECMA-182 (WE), ISO and NVMe for 64. The kernel starts at 64 bytes in every form. A turn has to be 1, 2, 4, 8, 16, 32 or 64 bytes, other strides are refused.

### Times

Same source and compiler flags, `-C target-cpu=native`, 151 rounds with the three builds taking turns. 20% quantile of the rounds. "Before" is the base commit.

| Val-2 calls into `crcxx` | plain rustc | before -> now | before / now | plain / now |
|---|---|---|---|---|
| `crc_sliced`, 2 MiB (CRC-32C by 16 tables, CRC-64/XZ by 8) | 3,159 us | 3,163 us -> 81.5 us | **38.8x** | 38.7x |
| `crc_frames`, 512 KiB in 260-byte frames (CRC-16, CRC-32/BZIP2) | 1,561 us | 1,560 us -> 28.0 us | **55.6x** | 55.7x |

| Compiled with `-C target-cpu=x86-64-v3` only | plain rustc | before -> now | before / now | plain / now |
|---|---|---|---|---|
| search for a byte, 64 KiB | 12.0 us | 12.0 us -> 0.84 us | **14.2x** | 14.3x |
| hex decoding, 32 KiB of digits | 6.36 us | 6.32 us -> 1.28 us | **5.0x** | 5.0x |
| CRC-32C byte by byte, 64 KiB | 94.5 us | 95.0 us -> 4.69 us | **20.3x** | 20.2x |

| Sliced forms that are new, 512 KiB | plain rustc | before -> now | before / now | plain / now |
|---|---|---|---|---|
| `lsb32_by_8_u32` | 189 us | 189 us -> 9.24 us | **20.4x** | 20.4x |
| `lsb32_by_8_u64` | 189 us | 188 us -> 9.26 us | **20.4x** | 20.4x |
| `lsb32_by_16_u64` | 230 us | 230 us -> 9.22 us | **25.0x** | 25.0x |
| `lsb64_by_16_u64` | 99.6 us | 99.9 us -> 9.57 us | **10.4x** | 10.4x |

The other 22 forms that I timed were lowered before and did not move (0.99x to 1.01x). They run 20x to 114x faster than plain rustc. All three builds returned the same checksums.

These are loops that do nothing but a CRC over data that is already in the cache. A whole program gains only for the share of its time that it spends there.

## 3. Proofs

- **Kernels:** 29 of 29 proved by Bitwuzla and Z3 (92,200 queries). They were done again from scratch.
- **Polynomials:** 25 of 25 folding kernels proved, each with its own constants, 30 queries each.
- **x86-model:** every kernel instruction form agrees with the model, and every wrong claim used as a control was refused.
- **Loops:** the planner proves each loop with both solvers. The plugin then runs 8,192 random turns against the CRC definition before it changes anything.
- **Not proved by a solver:** the step from "the kernel freezes its input" to "the condition is met". That is the short argument above. The test checks that every 32-byte load of a kernel goes into a freeze and nowhere else.
- `proofs.key()` now covers the kernel code, its machine code and the proving programs, and no longer the whole plugin source. Before this, any edit to the plugin threw all proofs away.

## 4. `--align64`

`bench_x86.py` puts `-C llvm-args=-align-all-functions=6` into every build, plain included. `--no-align64` turns it off, and scripts can call `bench_x86.align64()`. Each build folder remembers its setting, and the tool refuses to time a build with the flag against one without it.

One caution for the scorecard: alignment makes runs more alike, and it also fixes each function at one position. If that position is a slow one for a hot loop, all runs agree on the slow time.

## 5. SHA-NI: what it would take

Not started. Worth doing only for programs that hash in plain software. In the allowed splits I found one, `sha2` of Val-2 (`sha2_const`), and part of it is SHA-512, which these instructions do not cover.

Already there: LLVM's table answers `+sha` through the new `has()`. The i9 has it, `native` includes it, v3 and v4 do not. x86-model already describes `sha256rnds2`, `sha256msg1` and `sha256msg2`.

Missing, in this order:

1. **Recognition.** A new family for the 64 rounds: eight 32-bit state values, the 64 known constants, and the message schedule in memory. Crates that unroll the rounds have no loop, and need a matcher for straight code.
2. **Proofs.** Two rounds equal one `sha256rnds2`, four schedule words equal `msg1` + add + `msg2`. Both are small bit-vector questions, chained over 16 groups.
3. **Rewrite.** A CRC kernel runs in front of the loop and leaves the rest to it. Here all 64 rounds have to be replaced at once, including the schedule array. That is a new kind of site for the plugin.
4. **Checks.** Cases for the three instructions in the x86-model list, and the published SHA-256 test values.

## 6. Tests

| | Result |
|---|---|
| `build_x86_lower.sh`, `build_x86_parsers.sh` | both build, 0 warnings |
| `test_pare_opt_x86_v3_crc.py`, 9 classes, 24 tests | OK, twice |
| `test_pare_opt_x86.py`: `Exact`, `FatLto`, `Refusals`, `Binary` | OK, 1 test skipped |
| `test_pare_opt_x86.py`: `Kernels`, `Sanitized` (ASan and UBSan) | OK |

- The skipped test looks at programs from a corpus run. There was none in this track, as the brief asked.
- For the same reason `crc_sliced` and `crc_frames` were not run through `bench_x86.py`. I compiled the same calls into the real `crcxx` crate instead.
- Classes can now run side by side, each in a folder of its own (`PARE_X86_TEST_WORK`).
- Val-3, Val-4 and the sealed test were not opened. No crate checkout was changed.

## 7. For the merge

- `Indexed` in `planner.py` belongs into `recognize.View.narrowed`, and the bytes of constants with padding belong into the contract plugin. Both files were outside my list. Moving them would help the other layers too.
- The plan and survey files have one new field each (`frozen` in the evidence, `holes` in the survey). Old surveys still load.
- The first run after the merge proves the kernels again if anyone else touched `pare_x86_core`, `kernels.py` or `proofs.py`. That took about 35 minutes here, mostly spent waiting for a free slot.

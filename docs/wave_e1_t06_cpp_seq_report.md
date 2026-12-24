# Wave E.1, Track 6: Engine B of libevis.so

Branch `feat/e1-cpp-seq`, based on `b74585f` (`wave-e0-headers-frozen`). Six new files, no existing file changed, nothing pushed.

Engine B is complete: every symbol of `evis_seq.h` exists, and all four files compile with 0 warnings under `-Wall -Wextra -Werror`. The test suite (39 tests) passed twice in a row. It also passed linked with the draft of the real core from Track 4.

**One goal is open: whether `urlencoding` is still slower is not known.** Its kernel now stands out of line, as asked. On a made-up loop of the same shape this made the function 20% smaller but saved no instructions on short inputs. The time has to be measured on the crate, and that needs the whole `libevis.so`.

## The files

| File | What it is |
|---|---|
| `evis_seq.cpp` | Which entry goes to which rewrite, `SeqSurvey`, `EvisSeqKernelsPass`, the digests of old plans |
| `evis_seq_lower.cpp` | `seq_scan`, `seq_limbs`, `seq_hex_decode`, `seq_hex_encode`, `seq_adler4`, `seq_crc32c`, `seq_crc32c_step`, `seq_crc_fold` |
| `evis_seq_parsers.cpp` | `seq_parser_run` (1 to 4 ways through one loop share one gate), `seq_parser_bits` (1 to 3 layers) |
| `evis_seq_vec_prefix.cpp` | `seq_vec_prefix` by plan, `tryOptInVecPrefix` for loops that no entry names |
| `tools/test_evis_seq_plugin.py` | The tests below, with a small plugin of its own around the engine |

No file includes a `.cpp`. They include `evis_seq.h` and `evis_seq_kernels.inc` and no other header of the project.

## What is different from the old plugins

- **Limbs link.** `pare_x86_mul_acc` was a plain global symbol, so two codegen units with limbs did not link. It is now `evis_seq_mul_acc_<hash>` in a COMDAT. Two units are linked in the test.
- **Kernels out of line.** If a function has more than one loop, the scan and the copy of `seq_parser_run` are functions of their own (`evis_seq_run_*`, `evis_seq_copy_*`), called with `preserve_most`. With one loop they stay in line.
- **`"gate": "preheader"`** asks once in front of the loop, with no copies and at least 48 turns left. `"turn"` is the default.
- **Lowered loops are marked** (no vectorizing, no unrolling, 64-byte alignment). A second entry for such a loop is refused with "another entry was there first".
- **`seq_vec_prefix`** tries everything on a `CloneRehearsal` first. It uses `preserve_most` only if no vector or float value lives across the call.

## What was checked

All builds and test runs went through `pare_slot.py`, against LLVM 23.1's `opt` and `llc`.

| Check | Result |
|---|---|
| `build_evis.sh --compile-only` on the four files | 0 warnings |
| `nm` on the four objects | nothing undefined but `evis::` core, LLVM and the C++ library |
| The 35 kernels in LLVM IR | the same, line for line, as those of the old plugins, so the old proofs apply |
| Digests of old plans | equal to those of `tools/pare_opt_x86` and `tools/pare_opt_parsers` |
| All kernels in assembly | `.weak`, `.hidden`, in COMDATs, right on random input beside pages without access |
| Every kind of `seq_*` in a loop of its own | lowered, same results as LLVM's own code (10,044 calls) |
| Loops that compute something slightly different | all refused |
| CRC: 1, 4, 8 and 16 tables, a struct with padding, reads of 4 and 8 bytes, both bit orders | equal to a CRC computed bit by bit, with 128-bit and 256-bit registers |
| Parser gate | 8 copies in front, 8 on the way back, no counter in the loop or the copies |
| Surveys | change nothing in the program, also under fat LTO |
| ASan and UBSan on the engine | no report. LLVM itself is not instrumented, and the leak check was off |
| Three bugs planted on purpose | all three noticed |

**All in one function.** One function with `crc32c`, a scan, a parser with two states and a growing buffer:

| Pipeline | Result |
|---|---|
| `default<O3>`, `-mcpu=x86-64-v3`, three orders of the plan | all lowered |
| `lto<O3>`, `-mcpu=x86-64-v3` | all lowered |
| `lto-pre-link<O3>`, then `lto<O3>`, `x86-64-v3` | all but `crc32c`, which is refused |
| The same on `raptorlake`, with `seq_crc_fold` for the checksum | all lowered |

The third row is a real limit. The first LTO step unrolls the checksum loop to 4 bytes per turn, and `seq_crc32c` accepts one byte per turn, as the old plugin did. `seq_crc_fold` accepts such a turn but needs PCLMULQDQ, which `x86-64-v3` does not have.

## Kernels out of line: the numbers

Extra instructions per call against LLVM's own code. The parser is a made-up loop with two states, behind another loop. Counted with Valgrind, not timed.

| Length of the input | 0 | 1 to 7 | 9 to 24 | 48 | 200 |
|---|---|---|---|---|---|
| Kernel in line | 0 | +9 | +24 | -346 | -1963 |
| Kernel out of line (chosen) | +15 | +10 | +21 | -344 | -1961 |
| Whole visit to the gate out of line (tried, dropped) | 0 | +10 | +18 | -296 | -1913 |

- The function has 185 bytes without the rewrite, 2292 with the kernel in line and 1834 with it out of line. The two kernels then stand elsewhere, 224 bytes each.
- The extra 10 instructions are mostly registers that the function now saves. All three variants pay for them, so the cause is probably the copies of the loop and not the kernel.
- With only one loop in the function, inputs of up to 7 bytes cost nothing extra.

## What is not proved or not measured

- The text around the kernels out of line (saving registers, loading tables, `vzeroupper`) is tested by running it, not proved. `evisSeqKernelDigest()` does not cover it either.
- No running times and no real crates. That needs the merged plugin.
- Limbs and kernels out of line are for ELF targets only.

## For Track 7 (`evis_plugin.cpp`)

1. Find the headers and loads of all entries of a function before the first rewrite. A rewrite moves the numbers of blocks.
2. Make a new `DominatorTree` and `LoopInfo` for each entry, and invalidate the function's analyses after each `true`.
3. Give `seq_parser_run` entries with the same header and load to `lowerParserRunGroup` together.
4. Do not lower in the first step of fat LTO. Two modules that both carry a kernel as module assembly would probably clash when they are merged. I did not test that.
5. `GLUE` in the test file does all of this in about 200 lines and can serve as a model.

## For whoever merges

- The test takes the core from `llvm-plugin/evis/` as soon as `evis_common.cpp` and `evis_loop_utils.cpp` are there. Until then it needs `EVIS_SEQ_TEST_CORE=<folder>` or the stub in `target/e1-seq-test/`, which is in no commit. Without either, only the class `Sources` runs.
- A full run takes about 30 s: `pare_slot.py --slots 1 -- python3 -B tools/test_evis_seq_plugin.py`.
- `EVIS_SEQ_TEST_ASAN=1` runs it with ASan and UBSan.

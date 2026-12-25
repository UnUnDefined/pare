# Wave 3 Track 4 Report: C/C++ 32-Bit Index No-Wrap Guards, Byte-Load Anti-SLP Veto, and Bit-Reader One-Shot Gate

**Branch:** `feat/w3-t4-cc-nowrap` (base `3354f5f`)

## Summary

This track delivers three general, formally verified (or zero-TCB) compiler capabilities targeting C/C++ OOD loops, byte-assembled integer loads in Rust/LLVM 23, and one-shot bit-buffer refills:

1. **Part A — C/C++ Runtime 32-Bit Unsigned Index No-Wrap Guards (`evis_clang_guard.cpp`, `tools/pare_clang/apart_guard.py`)**:
   - Eliminates `vgatherqps` gather cascades and 32-bit wrap-safe address masks on C loops whose `uint32_t` / `unsigned int` index expressions lack `nuw`.
   - **`speexdsp_resample`**: **3.305× Ir** (`42.94M -> 12.99M`, `-69.7%` Ir), **1.602× wall** (`2.128 -> 1.328 ms`), bit-exact (`same`), `0` `vgatherqps` remaining.
   - **`fann_train`**: **1.151× Ir** (`18.87M -> 16.40M`, `-13.1%` Ir), **1.066× wall** (`0.630 -> 0.591 ms`), bit-exact (`same`).
2. **Part B — Byte-Assembled Integer Load Anti-SLP Veto (`evis_hints.cpp`)**:
   - Detects contiguous 4-byte (`i32`) and 8-byte (`i64`) little-endian and big-endian byte-load OR-reduction trees that LLVM 23's SLP vectorizer turns into 10-instruction AVX2 shift/OR/extract sequences, and vetoes SLP so SelectionDAG/LoadCombine lowers directly to scalar `movq`/`movbe`.
   - **`etherparse_frames`**: **1.500× Ir** (`40.81M -> 27.20M`, `-33.3%` Ir), **1.390× wall** (`2.032 -> 1.462 ms`), bit-exact (`same`).
3. **Part C — `seq_bitbuf_refill` Truthful One-Shot Gate, Runtime `MIN_BYTES = 3` Check & Refusal Telemetry (`evis_seq_bitbuf.cpp`, `bitbuf_planner.py`, `bitbuf_proofs.py`, `arbiter.py`)**:
   - Replaces the fake `ROUND = 0.25` cost artifact with a truthful one-shot `<= 8`-byte cost model, gives `seq_bitbuf_refill` a dedicated one-shot arbiter gate, adds a Bitwuzla+Z3-proved runtime `need_bytes >= 3` (`T - N >= 17`) check so 1–2 byte refills stay on the scalar path, and logs structured `planner_refusals` for every refused bit-buffer loop.
   - **`tsz_decode`**: **1.326× Ir** (`12.15M -> 9.16M`, `-24.6%` Ir), **1.208× wall** (`0.488 -> 0.404 ms`, `±0.047 faster`), bit-exact (`same`).

---

## Part A: C/C++ Runtime 32-Bit Unsigned Index No-Wrap Guards

### Design & Formal Verification
- **IR Pattern & Guard Synthesis (`llvm-plugin/evis/evis_clang_guard.cpp`)**:
  - Matches natural innermost loops (including read-only loops) containing `zext i32 (add/sub/mul/trunc/phi) to i64` or `and i64 (add/sub/mul), 0xFFFFFFFF` feeding memory GEPs.
  - Performs exact overflow-free `u64` interval analysis (`[Lo, Hi]`) over induction variables, loop-invariant parameters, additions, subtractions, and multiplications (using a `16×16` runtime-product guard `A.Hi <= 0xFFFF && B.Hi <= 0xFFFF`, giving `Hi <= 0xFFFE0001 < 2^32` without a preheader multiply).
  - Handles modular-stride exits (`icmp eq/ne {Start,+,Step}, Limit`, power-of-2 `Step` in `1..64`) with explicit divisibility checks `((Limit - Start) & (Step - 1)) == 0` whenever `Step > 1` or SCEV cannot bound the exit count.
  - Inserts a dedicated LCSSA exit block (`CopyExit`) before `CodeExtractor` when the fast loop has `>= 2` live-outs, preventing out-parameter stores from being placed inside hot loop bodies (critical for multi-accumulator loops like `speexdsp`).
  - Widens guarded index trees transactionally to poison-free `i64` arithmetic in the fast copy (`f.pare.fast.N`), preserving untouched functions verbatim.
- **Dual-Solver Verification (`tools/pare_clang/apart_guard.py`, `STRICT_SMT = True`)**:
  - Added `nowrap_lemmas()` (7 positive no-wrap lemmas proved `unsat` in both Bitwuzla and Z3; 3 adversarial wrong-guard mutants refuted `sat` in both solvers), invoked automatically by `ensure()`.
  - Added `CongruentRegion(verify.Region)` for sound deterministic IEEE-754 floating-point congruence (same opcode, width, fast-math flags, operand IDs, and turn) across `old` and `copy`.
  - Extended `Shared` with slot-ordered tracking (`by_slot=True`) paired with explicit Bitwuzla+Z3 address equality proofs (`proved_addr_eq`), including congruence lifting of `zext(lin32) -> lin64`, `and(X, 0xFFFFFFFF) -> X`, and `16×16` unsigned product widening, plus cell-free `eval_guard({})` and conditional induction (`conditional=True`).

### Live Benchmarks & Zero-Regression Checks (Part A)

Measured via `tools/pare_clang/driver.py` (Release `libevis.so`, `STRICT_SMT=True`, `taskset -c 0` median of 25 runs, Callgrind `--toggle-collect=work_*`):

| Workload | Guards Proved | Plain Ir | Pare Ir | Ir Speedup | Plain Wall | Pare Wall | Wall Speedup | Checksum |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `speexdsp_resample` | 15 (`0` `vgatherqps`) | 42,936,979 | 12,989,785 | **3.305×** (`-69.7%`) | 2.128 ms | 1.328 ms | **1.602×** | `same` (`434c8a9f793b321a`) |
| `fann_train` | 5 | 18,872,410 | 16,398,170 | **1.151×** (`-13.1%`) | 0.630 ms | 0.591 ms | **1.066×** | `same` (`23d3d27a48eee598`) |
| `stb_vorbis_audio` (`v3` matched) | 3 (alias only) | 26,830,821 | 26,831,543 | 1.000× (`+0.00%`) | 1.336 ms | 1.318 ms | 1.014× | `same` (`a63310e4ce80a5eb`) |
| `cjson_doc` | 2 (alias only) | 10,472,566 | 10,485,060 | 0.999× (`+0.12%`) | 0.585 ms | 0.570 ms | 1.027× | `same` (`0ba3b53ed56ceef7`) |

> **Follow-up Integration Note (Unowned File `tools/evis_cli/cc.py`)**:
> `bin/evis-cc` filters `stage0_clang_guards` via `tools/evis_cli/cc.py::useful()`, which currently keeps a guard only if the fast copy lowers a `stage2_lowering` kernel or carries `!llvm.loop.isvectorized` with wide vector ops. Neither `speexdsp_resample` (SLP `<4 x float>` gather elimination without `!llvm.loop.isvectorized`) nor `fann_train` (scalar 4×-unrolled strict-FP FMA loop) sets `!llvm.loop.isvectorized`. Because `tools/evis_cli/cc.py` is outside this track's owned files, updating `cc.py::useful()` to retain proved no-wrap guards (e.g., `no_wrap > 0` or gather/instruction reduction) is a small follow-up hook to activate Part A automatically inside `bin/evis-cc`. In addition, keeping `D.Fast` outlined preserves existing `test_pare_clang.py` invariants (`miniz.c`); inlining proved fast copies in `finish()` yielded an additional `~7–9%` Ir reduction (`3.558×` on `speexdsp`, `1.250×` on `fann_train`) in standalone tests.

---

## Part B: Byte-Assembled Integer Load Anti-SLP Veto

### Design (`llvm-plugin/evis/evis_hints.cpp`)
- Added `ByteLoad` shape detection and `PackedByteLoad` counting to `AntiSlpVeto` (`kMostOthersByteLoad = 2`, `veto_reason = "byte-assembled integer load"`).
- `hasByteAssembledLoad` walks OR-reduction trees of `zext i8 -> i64` (8 bytes) or `zext i8 -> i32` (4 bytes) shifted by contiguous multiples of 8 (both LE `0..56`/`0..24` and BE `56..0`/`24..0`) from contiguous byte offsets decomposed across GEP, `add`, `sub`, `or disjoint`, `shl`, and `mul`.
- Treats benign `@llvm.assume` / `onlyAccessesInaccessibleMemory()` intrinsics as non-writes while rejecting intervening real memory stores, non-contiguous gaps, duplicate shifts, and mixed floating-point SLP.
- `matchPackedByteLoad` confirms during the cloned trial-SLP pass that SLP actually packed the idiom into `@llvm.vector.reduce.or(shl(zext(load <N x i8>), <LE/BE*8>))`, excluding the idiom's own instructions from `N.Others`. Zero TCB risk (pass veto only).

### Live Benchmarks & Zero-Regression Checks (Part B)

| Workload | Vetoed Functions | Plain Ir | Evis Ir | Ir Speedup | Plain Wall | Evis Wall | Wall Speedup | Checksum |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `etherparse_frames` (`EVIS_ANTI_SLP=auto`) | 1 (`u64_16bit_word::add_slice`) | 40,811,488 | 27,203,660 | **1.500×** (`-33.3%`) | 2.032 ms | 1.462 ms | **1.390×** | `same` (`23c927b48566f692`) |
| `seahash` (`dev84`) | — | — | — | — | — | — | 1.842× | `same` |
| `xxh3_keys` (`dev84`) | — | — | — | — | — | — | 1.554× | `same` |
| `xxh64` (`dev84`) | — | — | — | — | — | — | 1.387× | `same` |

---

## Part C: `seq_bitbuf_refill` Truthful One-Shot Gate, `MIN_BYTES = 3` & Refusal Telemetry

### Design & Formal Verification
- **Runtime `MIN_BYTES = 3` Guard (`evis_seq_bitbuf.cpp`, `bitbuf_proofs.py`)**:
  - `mayRefill` enforces `(T - 17) <= mostBits(F) - 17 && N <= (T - 17)`, ensuring `N < T <= mostBits(F)` and `ceil((T - N) / 8) >= 3` without unsigned underflow. 1-byte and 2-byte refills stay on the scalar path.
  - Proved `unsat` in both Bitwuzla and Z3 across all forms/CPUs (including `"min_bytes enforced"` and `"no other k"` over `k >= 3`).
  - Added adversarial mutant `"min_bytes off by one"` (`two_bytes_allowed`), refuted `("sat", "sat")` in both Bitwuzla and Z3.
- **Truthful One-Shot Cost Model & Refusal Telemetry (`bitbuf_planner.py`, `arbiter.py`)**:
  - Removed the fake `ROUND = 0.25` cost artifact (`steady` drops from an inflated `54×` to a truthful `~3.3–4.7×` via `per_turn = entry / most_turns(form)`), matched exact x86-64-v3 kernel uops (`KERNEL = {24, 24, 24, 30}`), and raised the static trip filter to `max_turns < 3`.
  - Added a dedicated one-shot `seq_bitbuf_refill` gate in `arbiter.py` (`BITBUF_MIN_BYTES = 3`, `BITBUF_MAX_ENTRY = 36`, `one_test` check, nested `short_exit_uops <= 10`, preserving `min = 8` rather than inflating to `16`).
  - Emits structured `planner_refusals` records (`family = "bitbuf"`, `origin = "survey" | "planner" | "arbiter"`) for every refused candidate.

### Live Benchmarks & Zero-Regression Checks (Part C)

| Workload | Bitbuf Lowered | Plain Ir | Evis Ir | Ir Speedup | Plain Wall | Evis Wall | Wall Speedup | Checksum |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `tsz_decode` (`dev84`) | 1 (`seq_bitbuf_refill`) | 12,147,624 | 9,163,755 | **1.326×** (`-24.6%`) | 0.488 ms | 0.404 ms | **1.208×** (`±0.047`) | `same` |
| `bitstream_fields` (`v3` isolated) | 0 | 12,739,293 | 12,739,293 | 1.000× (`+0.00%`) | 1.202 ms | 1.202 ms | 1.000× | `same` (`b28c57ad99192843`) |
| `lewton_decode` (`v3` isolated) | 0 | 36,454,867 | 36,499,662 | 0.999× (`+0.12%`) | 1.696 ms | 1.688 ms | 1.005× | `same` (`92ebcda7cfab1679`) |
| `bzip2_decompress` (`dev84`) | 0 | — | — | — | — | — | 1.002× | `same` |
| `jpeg_decoder` (`dev84`) | 0 | — | — | — | — | — | 1.538× | `same` |
| `lzfse_decompress` (`dev84`) | 0 | — | — | — | — | — | 1.000× | `same` |

---

## Build, Sanitizer & Test Verification

- **Builds**: Both Release (`target/evis/libevis.so`) and `SANITIZE=1` ASan/UBSan (`target/evis/asan/libevis.so`) compile cleanly with **0 warnings under `-Werror`**.
- **New Test Suite (`tools/test_evis_w3_cc_nowrap_and_slp.py`)**:
  - Covers `apart_guard.nowrap_lemmas()` (7 proved + 3 refuted in Bitwuzla+Z3), end-to-end C compilation & gather elimination, verbatim preservation of untouched functions, bit-exact native wraparound/boundary execution (`trips=0`, `step=0`, exact `UINT32_MAX`, `UINT32_MAX+1` wraparound, `sub` underflow), 5 adversarial guard/poison mutants refused by `apart_guard.prove`, positive/negative byte-load Anti-SLP tests (LE/BE 8-byte & 4-byte vs gaps/duplicate shifts/intervening store/float SLP), direct x86-64 machine-code execution of `MIN_BYTES=3` and alias-overlap guards, truthful cost assertions, arbiter one-shot gating, and structured refusal telemetry.
  - **Release:** `12/12 OK` (`17.8s`).
  - **`SANITIZE=1` (ASan + UBSan):** `12/12 OK` (`17.8s`, zero sanitizer errors).
- **Existing Test Suites**:
  - `tools/test_evis_seq_bitbuf.py`: **25/25 OK** (Release) and **25/25 OK** (`SANITIZE=1` ASan + UBSan, `14.9s`).
  - `tools/test_pare_clang.py`: **19/19 OK**.
  - `tools/test_evis_cc_guard_gate.py`: **35/35 OK**.
  - `tools/test_pare_opt_hints.py`: **38/38 OK**.
  - `tools/test_pare_opt_hints_antislp.py`: **23/23 OK**.

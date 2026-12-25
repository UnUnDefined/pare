# Wave 2G Report — General Multi-Page Re-Entry for Speculative Early-Exit Vector Loops (`evis_vec_symbolic.cpp`)

**Branch:** `feat/w2g-multipage-reentry` (base `47ab3e4`)  
**Strictly Owned Files:**
- `llvm-plugin/evis/evis_vec_symbolic.cpp`
- `tools/test_evis_vec_multipage.py` (NEW)
- `docs/w2g_multipage_reentry_report.md`

---

## 1. Root Cause of the Single-Page Cap

In `llvm-plugin/evis/evis_vec_symbolic.cpp::lower()`, speculative early-exit vector loops (`!S.Stop.empty()`, where data may terminate the loop at any turn) guard speculative reads beyond `Reads.Sure` against crossing a 4 KB page boundary into an unmapped/`PROT_NONE` guard page:
- At block entry `evis.fast`, the lowered loop checks `Same = (Sure ^ FarByte) < 4096`.
- When a `W`-lane vector block would cross into the next 4 KB page, `evis.back` rewinds by `By = ((FarByte & 4095) / Stride) + 1` turns (`0 < By < W`, `K >= By`, and `Near`).
- Previously, when the rewind itself could not stay on the current page (once `K` reached the end of page 1 — or even at `K = 0` when starting near a page edge), `evis.back` branched permanently to `evis.leave -> evis.end -> evis.rest`, dropping out of the AVX2 vector loop into the scalar loop `L` for **all remaining pages**.
- On `cgmath_scene` (`N = 2,500` turns, 40-byte AoS stride spanning 25 4 KB pages, `W = 16`), this capped vector execution to `floor(4096 / 40) = 102 -> 96` turns (**3.84%** of the array), capping the full-crate gain at `1.027×` Ir / `1.025×` wall-clock despite the vector kernel running `>3×` faster per executed turn.

---

## 2. General Multi-Page Re-Entry Design (`evis_vec_symbolic.cpp:2891-3228`)

### Architecture
Enabled automatically whenever `MultiPage = Width && !S.Stop.empty() && copyable(L)` (`evis_vec_symbolic.cpp:2937`; falls back seamlessly to the original single-page path if `copyable(L)` is false):

1. **Invariant Entry Guards Run Once (`evis.ask` / `evis.first` / `evis.enter`):**
   - `Turns >= Least` (`Test -> Ask`, else `Rest` directly — zero vector/page overhead on short loops `< W`), `Once`, `Apart` across `[0, Turns)`, and `Late` are proved and executed **once** before entering `evis.page`.
   - The original loop `L` (entered via `evis.rest`) remains **100% untouched** for short loops, `!Ok` fallbacks, data-stop exits, and final `< W` tails.
2. **Outer Page Loop (`evis.page` -> `evis.page.enter` -> `evis.fast` .. `evis.end`):**
   - `evis.page` (`PageLoop`) carries `(KIn, CurPhis)` starting from `(0, Initial)`.
   - `evis.page.enter` (`Page`) hosts `Lanes::Setup` vector splats/table rows so no YMM registers are live across the scalar bridge. When `Far == true` (multi-loop functions), `OutlineBegin = Page` outlines the exact SESE region `[evis.page.enter .. evis.end]` into `@*.evis.vec_lanes` (preserving `preserve_mostcc` for integer-only loops and returning only two `i64` scalars `(Done, Steps)`).
   - Inside `evis.fast` / `evis.back`, the page-safety check `(Sure ^ FarByte) < 4096` and rewind `By = ((FarByte & 4095) / Stride) + 1`, `Fine && Near` are **identical** to the existing proved `page` obligation — **zero new SMT obligations** and **unchanged turn hashes**.
3. **Exact Minimal Page-Boundary Bridge (`evis.pagehit` -> `evis.after` -> `evis.state` -> `evis.dispatch` -> `.bridge`):**
   - When `evis.back` cannot keep the block on the current page, it branches to `evis.pagehit` (whereas a real data-stop branches to `evis.leave` with `Steps = 0`, permanently exiting to `evis.rest`).
   - `evis.pagehit` computes the exact minimal number of scalar turns required for `Sure` of the paged read stream (`Streams[S.Paged].Stride > 0`, enforced at `evis_vec_symbolic.cpp:2027`) to enter the next 4 KB page:
     ```text
     Ahead      = ((~Sure & 4095) / Stride) + 1     // strictly >= 1, <= 4096
     CanReenter = Ahead <= (Limit - K)              // no underflow: K <= Limit always holds
     HitSteps   = select CanReenter, Ahead, 0
     ```
   - `evis.after` checks `Done != KIn`:
     - Only when at least one vector turn executed on the current page (`Done > KIn`, hence `Done >= 1`) does `evis.state` evaluate `Final` at `Done - 1` and materialize `S.Kept` stack stores + updated PHIs.
     - When `Done == KIn` (e.g., `K = 0` near a page edge or data-stop on the first block of a page), `evis.state` is skipped so `Final(-1)` is never evaluated and `CurPhis` / `S.Kept` cells left by the previous bridge turn remain intact.
   - `evis.dispatch` branches on `Steps != 0`:
     - `Steps == 0` -> permanently enters `evis.rest` (original scalar loop `L`).
     - `Steps != 0` -> enters the cloned bounded scalar bridge (`BridgeHead .. evis.bridge.latch`), cloned once from `L` (after `formLCSSA`, with `cloneAndAdaptNoAliasScopes`, `ExitPhis` wired directly to `L`'s original exit blocks, and `evis.bridge.left` counting down `Steps` turns).
4. **Why Cloned Original Body `L` Is Required for `PROT_NONE` Soundness:**
   - On a record straddling a 4 KB boundary, the stopping record may have **only** `[:Sure]` bytes mapped before a `PROT_NONE` guard page while `[Sure .. Stride)` lies inside `PROT_NONE`.
   - Because the bridge executes the program's exact original loop body `L`, it preserves the exact load-before-branch order and bounds/early-exit checks: if the early exit fires on the straddling record, the bridge exits directly to `L`'s exit block without ever reading past `Sure` or touching the next page.
5. **Guaranteed Forward Progress & Termination Proof:**
   - Invariant at `evis.page`: `0 <= KIn <= Limit = Turns - Width`.
   - Every backedge `evis.bridge.done -> evis.page` comes from `Steps = Ahead >= 1` with `Ahead <= Limit - Done` and `Done >= KIn`, so `KIn' = Done + Ahead >= KIn + 1` and `KIn' <= Limit`. Thus `KIn` strictly increases on every outer iteration and terminates in at most `Limit + 1` iterations (zero infinite loops even at `PageTurns == 0`).
   - Furthermore, after `Ahead` bridge turns, `(Sure' & 4095) < Stride`. Since `PageBounds::safe()` guarantees `Reads.High - Reads.Low <= 2048` and `Width >= 4` implies `Stride <= 682`, `(Sure' & 4095) + (Reads.High - 1 - Reads.Sure) <= 681 + 2047 = 2728 < 4096`, guaranteeing `Same == true` immediately on re-entry into the new page (at most one bridge crossing per 4 KB page).
6. **Codegen Cleanliness:**
   - Both `evis.bridge.latch` and `evis.bridge.done` are tagged with `LoopGuard::markLoweredLatch(..., /*DisableVectorize=*/true, /*DisableUnroll=*/true, /*AlignBytes=*/0)` so LLVM does not re-vectorize or unroll the cold bridge.
   - Inspected compiled x86-64 assembly confirms `vzeroupper` appears only once at function exit (zero AVX-SSE transition penalties inside `evis.page` or `evis.fast`).

---

## 3. Build, Symbol Hygiene & Test Verification

All builds, test suites, and benchmarks ran behind `tools/evis_slot.py --slots 2` with `RUSTUP_TOOLCHAIN=nightly-2026-08-15`.

### Plugin Builds & Exported Symbol Hygiene
| Build | `-Wall -Wextra -Werror` Warnings | Exported Dynamic Symbols (`nm -D --defined-only`) |
|---|---:|---|
| Release (`target/evis/libevis.so`) | **0** | `llvmGetPassPluginInfo` only |
| ASan+UBSan (`target/evis/asan/libevis.so`) | **0** | `llvmGetPassPluginInfo` only |

### Automated Test Suites
| Suite | Result | Duration | Coverage Highlights |
|---|---:|---:|---|
| `tools/test_evis_vec_multipage.py` **(NEW)** | **12/12 PASS** | 7.6s | 25-page 40B→32B (`scene_40_to_32`) & 40B→8B (`rays_mp`, `default<O3>` + `lto<O3>`) all-page vectorization (`writes=317`, `pagehits=15..20`); **4.26× Callgrind Ir reduction** (`8,575,120 -> 2,012,670`); **5 workloads proved in Bitwuzla + Z3** (`324` queries `unsat`, 0 new SMT obligations); **3,360 `PROT_NONE` guard-page runs** (every offset `0..128` before page end, straddling bridge exits across pages 1..8 with `n += 500`, `K = 0` edge, Release + ASan+UBSan IR parity); 3-stream out-of-phase (40B/32B/24B across 16+ pages) + aliasing fallback; short loops `0..35` (zero vector/bridge entry below `W`); multi-loop `Far` outlining (including `preserve_mostcc`); stack-carried `S.Kept` + `Op::Init` across 12+ pages + guard pages |
| `tools/test_evis_vec_strided_speculative.py` | **19/19 PASS** | 15.1s | 7,392 guard-page runs, 420+148 dual-solver queries |
| `tools/test_evis_vec_split_streams.py` | **24/24 PASS** | 22.3s | 6,124 guard-page runs, 90 Release+ASan IR parity checks |
| `tools/test_evis_vec_strided.py` | **39/39 PASS** | 99.2s | Contiguous, FrameWeave, GatherScatter, `until` `preserve_mostcc` outlining (`default<O3>` + `lto<O3>`) |
| `tools/test_evis_vec_plugin.py` | **29/29 PASS** | 52.5s | 1.2M+ calls across `default<O3>` + `lto<O3>` |
| `tools/test_evis_cpp_fuzz_hardening.py` | **54/54 PASS** | 32.3s | Adversarial IR fuzzing, Release + ASan |
| `tools/test_evis_plugin_core.py` | **64/64 PASS** | 29.8s | Core plugin & golden contract fixtures |

**Total: 241/241 tests PASS across all 7 suites (Release + ASan+UBSan).**

---

## 4. Live `dev84.py` Proof of Impact (`cgmath_scene`)

Command:
```bash
python3 -B tools/evis_slot.py --slots 2 -- python3 -B tools/evis_bench/dev84.py \
  --plugin target/evis/libevis.so --only cgmath_scene \
  --steps survey,plan,build,count,time,report --mode dev --workers 2
```

| Revision | Instructions (`prev -> newest`) | Ir Speedup | Wall Time (`prev -> newest`) | Wall Speedup (95% CI) | Output |
|---|---:|---:|---:|---:|---|
| W2F baseline (single-page cap, 96/2,500 turns) | `4,744,033 -> 4,621,119` | `x1.027` | `0.405 -> 0.395 ms` | `x1.025` (`+-0.011 faster`) | `same` |
| **W2G (multi-page re-entry, all 25 pages / 2,500 turns)** | **`4,744,033 -> 1,140,038`** | **`x4.161`** | **`0.420 -> 0.055 ms`** | **`x7.609` (`+-0.133 faster`)** | **`same`** |

- Both `val2 count` and `val2 wall64` builds surveyed, proved, planned, and lowered all `9 x vec_lanes` entries cleanly with zero regressions.
- Multi-page re-entry eliminates `3,603,995` dynamic instructions (`-75.97%` Ir) and cuts wall-clock latency by **86.9%** (`7.609×` faster, bit-exact `same`).

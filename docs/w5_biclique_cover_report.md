# W5 Production Promotion: `VPSHUFB` SAT Biclique Byte-Class Cover & C++ Structural-Index Scanner Blueprint

**Branch:** `feat/synth-biclique` (base `c515066`)  
**Owned files:** `tools/pare_contract/isa_cover.py`, `tools/test_evis_biclique_cover.py`, `docs/w5_biclique_cover_report.md`  
**Verification rule:** All formal verification runs executed with `EVIS_NO_PROOF_CACHE=1` under `tools/evis_slot.py --slots 2`. Open corpora only (`Dev-84` 84 crates + open `Val-Fresh v3` 28 workloads; zero blind/sealed data accessed).

---

## 1. Production SAT Biclique Fallback in `tools/pare_contract/isa_cover.py`

### 1.1 Problem Statement
In `tools/pare_contract/isa_cover.py`, `_class_test(table, **how)` synthesizes a single-pair AVX2/SSSE3 nibble lookup (`pshufb_pair`: `(lo[b & 15] & hi[b >> 4]) != 0`) for any 256-byte membership predicate `S ⊆ {0..255}`. Previously, `_class_test` mapped each distinct non-empty high-nibble row `r ∈ {0..15}` to one dedicated bit plane `1 << k`, which deterministically covers all predicates with `<= 8` distinct non-empty rows in `~0.01 ms`, but returned nothing whenever `S` had `9..16` distinct non-empty high-nibble rows—even when the `16×16` Boolean membership matrix `M_S[hi, lo]` has **Boolean matrix rank `<= 8`** (a biclique cover of size `<= 8` over `GF_B`, where rows share overlapping bit planes via bitwise OR).

### 1.2 Production Architecture (`EVIS_SAT_BICLIQUE=auto|1|0`, default `auto`)
We promoted Prototype 1B/1C (`tools/evis_synth/exotic_isa_cegis.py`) into production `tools/pare_contract/isa_cover.py` while preserving **100% static purity** (`test_reads_nothing_but_json`: no `.ll`, no `re`/`regex`/`fnmatch`, no `subprocess` reference) and **100% proof-cache key isolation** (`test_pare_canonical_cache.py Keys`: `isa_cover` stays excluded from `("gate", ...)` keys).

1. **Zero-Regression Fast Path (`<= 8` distinct non-empty high-nibble rows):**
   - Completely untouched (`~0.01 ms`, zero SAT calls, identical `(low, high)` output).
2. **Exact Row/Column Compression & Fooling-Set Symmetry Breaking (`_biclique_structure`):**
   - Deduplicates identical non-empty rows (`<= 16`) and identical non-empty columns (`<= 16`), collapsing equivalent variables without losing any realizable cover.
   - Computes a greedy maximal **fooling set** `F = {(r_0, c_0), ..., (r_{m-1}, c_{m-1})}` of 1-entries where no two pairs can share a biclique (`(r_i, c_j) ∉ S` or `(r_j, c_i) ∉ S`).
   - **Exact `0.01 ms` lower bound:** If `|F| >= 9`, then `rank_B(M_S) >= |F| >= 9` is mathematically guaranteed and `synthesize_biclique_pair` returns `None` immediately without invoking any solver.
   - **Equi-satisfiable symmetry breaking:** When `|F| <= 8`, pinning bit `i` of `hi[r_i]` and `lo[c_i]` to `1` breaks `8! = 40,320` bit-plane permutations, cutting synthesis/UNSAT solve latency to `0.5–10 ms`.
3. **Step 1 — 1-Solver Fast Synthesis (`_solve_biclique_smt2`):**
   - Encodes the exact 8-biclique cover problem as pure `QF_BV` SMT-LIB2 (`(set-logic QF_BV)`, `lo_c`, `hi_r` as `(_ BitVec 8)`, `((lo_c & hi_r) != 0) <=> M[r,c]`).
   - Dispatches to the persistent `pare-bv-sat --serve --threads 1` worker (`pare_contract.solvers._L1_LEE` under `_L1_LEE_LOCK`), which already enforces `RLIMIT_CORE=0`, `PR_SET_DUMPABLE=0`, `PR_SET_PDEATHSIG=SIGKILL`, `atexit`, and `os.register_at_fork` cleanup (zero leaked subprocesses; fork-safe across `os.fork()`).
   - Falls back cleanly to `Bitwuzla` (via `pare_contract.solvers._bitwuzla`) when `pare-bv-sat` is unavailable or returns `unknown`.
   - Memoizes by 256-bit charset bitmask in `_BICLIQUE_CACHE` (bounded to 16,384 entries, returning fresh list copies; bypassed when `EVIS_SAT_BICLIQUE=0`). `looks_like()` keys its cache by `(shape, _sat_biclique_enabled())` so runtime mode toggles never return stale results.
4. **Step 2 — Exhaustive 256-Byte Concrete Check + Strict 2-Solver Formal Commit Gate (`verify_biclique_concrete` + `verify_biclique_smt2_dual`):**
   - **Concrete check:** Verifies `((lo[b & 15] & hi[b >> 4]) != 0) == ((bitmask >> b) & 1)` across all `256` byte values `0..255` (`< 0.05 ms`).
   - **Formal 2-solver commit gate:** Encodes closed pure-`QF_BV` negation of universal equivalence over `b : (_ BitVec 8)` using balanced 4-bit `ite` mux trees (`_mux16_smt` for `lo[b & 15]` and `hi[b >> 4]`):
     $$\exists\, b \in \mathrm{BV}_8:\; \bigl((\mathrm{lo}[b_{3:0}] \mathbin{\&} \mathrm{hi}[b_{7:4}]) \neq 0\bigr) \neq \mathrm{in\_set}(b)$$
     and requires **`unsat` from TWO independent solvers**:
     - Primary pair: `pare-bv-sat` + `Bitwuzla` (via `pare_contract.solvers`).
     - Fallback pair (if `pare-bv-sat` is absent/unknown): `Bitwuzla` + `Z3`.
     - If the two solvers ever disagree (`sat` vs `unsat`), raises `RuntimeError` immediately as a soundness alarm; if fewer than 2 independent solvers confirm `unsat`, the candidate is rejected (`None`).
5. **Polarity Constraint in `isa.py` / `independent_smt.py` (Complement `~S` & 2-Way Union):**
   - `isa.SPECS["pshufb_pair"]` and `independent_smt.X86["pshufb_pair"]` only accept positive-polarity `(low, high, test=False, hit=None)` (`(low[b & 15] & high[b >> 4]) != 0`); there is no `invert` flag in `isa.py` (not owned in this track).
   - Consequently, `isa_cover.py` only emits positive-polarity biclique pairs (guaranteed to pass `laws.check(..., sure=True)`!).
   - We measured complement `~S` and 2-way union ROI empirically on Dev-84 below so the follow-up track has exact data on adding `invert=True` to `isa.py` and `kClass_biclique` to Engine B.

---

## 2. Empirical Open-Corpus Measurement (Dev-84 + Open Val-Fresh v3)

### 2.1 Dev-84 Full Corpus A/B Audit (`84` Crates, `136` Survey Files, `25,521` Regions)
We ran an exact A/B sweep (`EVIS_SAT_BICLIQUE=0` vs `EVIS_SAT_BICLIQUE=1`) over all 136 latest survey contract files across `train` (`804e1226...`, 37 files, 7,853 regions), `val` (`b6368f42...`, 76 files, 11,318 regions), and `val2` (`043e62ba...`, 23 files, 6,350 regions) = **25,521 total regions (19,547 accepted, 8,598 loops)**.

| Metric | Baseline (`EVIS_SAT_BICLIQUE=0`) | New (`EVIS_SAT_BICLIQUE=1`) | Delta |
|---|---:|---:|---:|
| Total regions scanned (`train` + `val` + `val2`) | 25,521 | 25,521 | 0 |
| Accepted regions (`schema == pare.region_contract.v2`) | 19,547 | 19,547 | 0 |
| Total `ISACover` cuts proposed | **5,969** | **5,970** | **+1** |
| Baseline cuts preserved | 5,969 / 5,969 (**100.0%**) | 5,969 / 5,969 (**100.0%**) | **0 lost, 0 subsumed** |
| `pshufb_pair` cuts | 965 | **966** | **+1** |
| All other 21 ISA ops (`in_range`, `pshufb`, `pclmulqdq`, `bextr`, `bt`, `vpternlog`, etc.) | 5,004 | 5,004 | **0 change** |
| Full corpus A/B wall time (`EVIS_NO_PROOF_CACHE=1`) | — | 134.72 s | — |

#### Newly Unlocked `> 8`-Row Byte-Class Cut in Dev-84
| Split / Crate | Function & Region | `|S|` | Distinct Rows / Cols | Exact `rank_B(S)` | Cold Synth + 2-Solver Gate | Full `laws.check(..., sure=True)` |
|---|---|---:|---:|---:|---:|---|
| `val` / `jpeg_decoder` | `<jpeg_decoder::decoder::Decoder<&[u8]>>::decode_internal#S40` (`straight_block`, root=123, leaf=57) | **225** | **15 / 16** | **6** | **10.00 ms** | **`proved`** (12.29 ms) |

- **Mathematical structure of the real unlocked predicate:** The 225-byte set excludes row 0 (`0x00..0x0f`) and the 15-element shifted diagonal `{0x10, 0x21, 0x32, ..., 0xfe}`—i.e., `((b >> 4) != 0) && ((b >> 4) != ((b & 0xf) + 1))` (a real JPEG component sampling-factor validation check!). This is a **15-row Sperner / crown-graph complement matrix** (`15` distinct non-empty high-nibble rows, rejected by the deterministic `<= 8`-row path) whose exact Boolean rank is **`6`** (since $\binom{6}{3} = 20 \ge 15$). SAT biclique synthesis discovers a rank-6 `(lo[16], hi[16])` cover in `10.00 ms` (1-solver `pare-bv-sat` + exhaustive 256B check + 2-solver `pare-bv-sat + Bitwuzla` `unsat`), and the downstream full region gate proves it (`proved`, `12.29 ms`).

#### All `> 8`-Row Predicates Reaching `_class_test` in Dev-84 (Including Complement `~S` Analysis)
Across all 25,521 Dev-84 regions, **3 unique `> 8`-row predicates** (4 total occurrences) reached `_class_test`, all in `jpeg_decoder::decoder::Decoder::decode_internal#S40`:

| # | `|S|` | Rows / Cols | Fooling Set | Positive `rank_B(S)` | Pos Time | Complement `~S` Realizable? | Comp Time | Verdict |
|---|---:|---:|---:|---|---:|---|---:|---|
| 1 | 225 | 15 / 16 | 2 | **6 (UNLOCKED)** | 10.00 ms | No (`rank_B(~S) >= 9`) | 0.07 ms | **Emitted & Proved (`pshufb_pair`)** |
| 2 | 15 | 15 / 15 | **15** | Unrealizable (`>= 15`) | 0.04 ms | **YES (`rank_B(~S) <= 6`)** | 7.57 ms | Rejected (needs `invert=True` in `isa.py`) |
| 3 | 31 | 16 / 16 | **15** | Unrealizable (`>= 15`) | 0.06 ms | **YES (`rank_B(~S) = 6`)** | 6.56 ms | Rejected (exact complement of #1; needs `invert=True`) |

**Key takeaway on polarity:** Supporting `invert=True` in `isa.py:SPECS["pshufb_pair"]` and `independent_smt.py` would immediately **triple** `> 8`-row `_class_test` coverage on Dev-84 (`1 -> 3` unique predicates, `100%` of all `> 8`-row predicates reaching `_class_test`)! Note that synthetic extended-ASCII charsets (`latin1_ident_10rows`, `cp1252_token_10rows`) are positively realizable (`rank_B <= 8`) and already unlocked today without `invert`.

#### Dev-84 256-Byte Constant LUT Audit (Multi-Class / Bitmask Tables)
Scanning all 136 Dev-84 survey files revealed **23 unique 256-byte constant LUTs** (top crates: `json::codegen::DumpGenerator` [21 refs], `http::uri::Authority::from_shared` [15 refs], `texture2ddecoder::etc::decode_etc1` [15 refs], `texture2ddecoder::astc::decode_intseq` [10 refs], `claxon::frame::read_var_length_int` [7 refs], `lzfse_rust` [7+6 refs], `http::header::name::HeaderName::{from_static,from_bytes}` [6+5 refs], `http::uri::Uri::from_shared` [5 refs]).
- Deriving all non-zero, per-tag (`<= 16` unique values), and per-bit (`(lut[b] & (1<<k)) != 0`) binary predicates yields **184 unique byte-class predicates**: **173** have `<= 8` distinct rows (already covered by deterministic path) and **11** have `> 8` distinct rows.
- Of those 11 `> 8`-row bitmask predicates:
  - **2** are **positively SAT-biclique realizable** (`rows=9`, `|S|=128`, `4.06–7.44 ms`): `fst::raw::node::Node::fmt` `(lut&0x4)!=0` and `fst::raw::build::Builder::compile` `(lut&0x10)!=0`.
  - **9** have `rank_B(S) >= 9` and `rank_B(~S) >= 9` (1 in `fst` bit `0x8` + all 8 bits of the pseudo-random SHA-256 table in `sha2_const::Sha256::compress`, rejected in `0.10–1.95 ms`).

### 2.2 Open Val-Fresh v3 Audit (`28` Workloads, `60` `evis-wall` Lockfiles)
We inspected all 60 `evis-wall-*.evis-lock.json` artifacts in `~/.cache/evis-val-fresh-v3/build/`:

- **Applied lowerings across Val-Fresh v3 (`353` total):** `hint` (101), `seq_scan` (85), `vec_lanes` (70), `anti_slp` (45), `seq_parser_run` (35), `seq_subset_scan` (27), `seq_vec_prefix` (19), `unknown` (5), `vec_pixel` (4), `seq_hex_decode` (2).
- **Byte-class distribution across the `147` Engine-B byte scanners (`seq_scan` + `seq_subset_scan` + `seq_parser_run`):**
  `eq1` (47+5=52), `range` (21+10+25=56), `high` (5+4+9=18), `eq2` (8), **`full` (3+5=8)**, `sign` (5+2=7), `low` (5+1=6), `nib` (1).
- **Major Finding — 100% (8 / 8) of Val-Fresh v3 `class="full"` loops are over-paying for 6 tables / 11 instructions!**
  Because `tools/pare_opt_x86/byte_class.py` restricts `low`/`high` to charsets where all bytes `>= 0x80` are uniformly idle or uniformly stop, ANY byte class with mixed `>= 0x80` behavior falls back to `kClass_full` (**6 YMM constant tables, 11 instructions, 3 port-5 `vpshufb` ops**). Decoding all 8 Val-Fresh v3 `class="full"` plans reveals:

| Workload / Artifact | Function | Kind | `|stops|` | Distinct Rows | Exact Biclique Realizable? |
|---|---|---|---:|---:|---|
| `duktape_series` (`01-duktape.o`) | `duk_seal.pare.fast.0` | `seq_subset_scan` | 128 | **1** (`(b & 4) != 0`) | **YES** (`rank_B = 1`) |
| `duktape_series` (`01-duktape.o`) | `duk_seal_freeze_raw.pare.fast.0` | `seq_subset_scan` | 160 | **1** (`(b & 5) != 0`) | **YES** (`rank_B = 1`) |
| `duktape_series` (`01-duktape.o`) | `duk_seal_freeze_raw.pare.fast.1` | `seq_subset_scan` | 128 | **1** (`(b & 4) != 0`) | **YES** (`rank_B = 1`) |
| `kissat_coloring` (`76-substitute.o`) | `kissat_substitute` (×2 loops) | `seq_subset_scan` | 128 | **1** (`(b & 1) != 0`) | **YES** (`rank_B = 1`) |
| `piccolo` (`libpiccolo.rlib`) | `RegisterAllocator::allocate` | `seq_scan` | 128 | **1** (`(b & 1) == 0`) | **YES** (`rank_B = 1`) |
| `yada` (`libyada.rlib`) | `FindOffset::next` (×2 loops) | `seq_scan` | 128 | **1** (`(b & 1) == 0`) | **YES** (`rank_B = 1`) |

- **Non-empty Val-Fresh v3 skip reasons (`seq_scan` / `seq_hex_decode`):**
  - `8×` `"it never takes enough turns"` (`duk__hstring_get_charlen_slowpath`, `hickory_proto::Label::from_ascii`, `gbdt::gradient_boost` ×2, `serde_core::de`, `tiff::encoder`, `workloads_fresh` ×2) — blocked by `IDLE_MIN = 64` when average run length is short!
  - `2×` `"the table is not known to have 256 bytes"` (`data_encoding::Encoding::specification`).
  - `1×` `"byte 128 changes a value that is not a counter"` (`piccolo::table::raw`).

### 2.3 Why `isa_cover` Alone Isn't Enough — Full Dev-84 Missed Byte-Scanner Taxonomy
Across all **8,598 loops** in Dev-84, **1,398 loops** contain byte-level classification (stride-1 `i8` loads + byte comparisons or 256B LUTs). Classifying all 1,398 loops exposes the exact gap:

| Loop Category | Dev-84 Count | Share | Covered Today? | Representative Open-Corpus Functions |
|---|---:|---:|---|---|
| `variable_stride_or_cursor_scan` | 688 | 49.2% | Partial (`memchr`/hand-SIMD) | `memchr::memmem`, `f32/f64::from_str_radix` |
| `pure_0delta_byte_search` | 261 | 18.7% | **Yes** (`seq_scan` / `seq_subset_scan`) | `num_traits::from_str_radix`, `weezl::Tree::iterate`, `nghttp2_check_*`, `url::Url` |
| `counted_byte_fold_or_count` | 161 | 11.5% | Partial (`vec_lanes`) | `http::HeaderValue::from_shared`, `roxmltree::parse_start_tag`, `icu_locale_core::normalizing_eq` |
| `single_state_byte_scanner` | 134 | 9.6% | Partial (`seq_parser_run`) | `bitflags::ParseHex::parse_hex`, `pulldown_cmark::scanners::scan_listitem`, `scan_link_label_rest` |
| **`structural_emit_index_or_filtered_store`** | **122** | **8.7%** | **NO (MISSED!)** | **`csv_core::Reader::{read_field,read_record}`**, **`pulldown_cmark::FirstPass::parse_block`**, **`http::HeaderName::from_bytes`**, **`roxmltree::Stream::{consume_bytes,consume_reference}`**, **`num_bigint::from_str_radix`** |
| **`multi_state_lexer_or_delimiter_fsm`** | **14** | **1.0%** | **NO (MISSED!)** | **`pulldown_cmark::FirstPass::{parse_block,parse_paragraph,parse_fenced_code_block,scan_refdef_space}`** (+ `pare-bv-sat/src/smt2_parser.rs`) |
| `byte_transform_or_copy_loop` | 12 | 0.9% | Partial (`seq_subset_scan` copy1) | `http::Method::from_bytes`, `HeaderName::from_lowercase`, `csv_core::read_record`, `uuid::decode_hex32` |
| **`structural_emit_via_guarded_call_or_push`** | **6** | **0.4%** | **NO (MISSED!)** | `csv_core::ReaderBuilder::build`, `libbz2_rs_sys::handle_compress`, `difflib::get_close_matches`, `daachorse::DoubleArrayAhoCorasickBuilder::build` |

**Total directly missed structural-index / multi-state byte-scanner loops in Dev-84: `122 + 14 + 6 = 142` loops** (plus short-run validators gated by `IDLE_MIN = 64` in Val-Fresh v3, and `pare-bv-sat`'s own `smt2_parser.rs` lexer).

---

## 3. Concrete C++ Follow-Up Blueprint: Structural-Index SIMD Byte Scanner (`seq_struct_index`)

### 3.1 Real Open-Corpus Loop Shapes (Grounded in Dev-84, Val-Fresh v3 & `pare-bv-sat`)

1. **Shape A — Pure Structural-Position Collector (`out[k++] = (uint32_t|uint64_t)i`):**
   - *Corpus anchors:* JSON/CSV/HTTP structural indexers (`simdjson`-style Stage 1, `csv_core::Reader::read_record#L0` which writes 8-byte `ends[out_ends++] = out_pos` alongside 1-byte output, `pulldown_cmark::FirstPass::parse_block#L3/#L9/#L13/#L35` with `complete=True, phis=4, calls=0, stores=2..4` of 8-byte `usize` cursor/offsets).
   - *Scalar IR signature:* Single stride-1 `i8` load `b = in[i]`; byte-class predicate `P(b)` (`<= 8` rows OR SAT-biclique `rank_B <= 8` OR complement `~S`); conditional store `if (P(b)) { out[k] = base + i; k += 1; }` (32-bit or 64-bit index); monotonic `i` up to `n`; capacity bound `k < cap` (or proved `out_cap - k >= n - i`).
   - *AVX2/BMI1 kernel:* 32-byte `vmovdqu` → `kClass_biclique` (`vpshufb + vpshufb + vpand + vpcmpeqb + vpmovmskb`) → `uint32_t mask = ...`; while `mask != 0`: `uint32_t tz = tzcnt(mask); out[k++] = base + i + tz; mask = blsr(mask);` (or branchless 4-wide unrolled `tzcnt/blsr` tail).
2. **Shape B — Dual-Class Chunked Bitmask Lexer (`m_struct` + `m_nonws` driver):**
   - *Corpus anchors:* `pare-bv-sat/src/smt2_parser.rs` (`lex_all`, real Dev-84 SMT-LIB2 benchmark: **3.09 B/tok** average token length), `pulldown_cmark::FirstPass::{parse_paragraph,parse_fenced_code_block}` (`multi_state_lexer_or_delimiter_fsm`), `roxmltree::tokenizer::{parse_pi,parse_misc,Stream::consume_bytes}` (`complete=True, non_affine_phis=0, byte_cmps=3..4, stores=1, calls=0`).
   - *Why Shape B is mandatory for short tokens:* Computing BOTH `m_delim` and `m_nonws` from ONE 32-byte `vmovdqu` load (sharing the nibble-split `lo = b & 0x0f`, `hi = (b >> 4) & 0x0f`!) amortizes SIMD setup across all ~10 tokens inside a 32-byte chunk. Inside the chunk, skipping whitespace is a single-cycle scalar `tzcnt(m_nonws >> off)` and scanning to the next delimiter is `tzcnt(m_delim >> off)`—eliminating the per-token 32B reload overhead that caused a naive whitespace-only scanner to regress!
3. **Shape C — Delimiter-Skip + Field Copy (`seq_subset_scan` + `kClass_biclique` + output store):**
   - *Corpus anchors:* `csv_core::Reader::read_field#L0` (`complete=True, phis=4, nodes=99, exits=3, stores=[(8B), (1B)]`), `http::header::name::HeaderName::from_bytes#L1` (`complete=True, phis=2, nodes=62, exits=3, luts=1, isa_covers=['pshufb_pair'], stores=[(1B), (8B)]`), plus all 8 Val-Fresh v3 `class="full"` loops (`duktape`, `kissat`, `piccolo`, `yada`).
   - *Optimization:* Adding `kClass_biclique` (9 insns, 4 YMM constant tables) to `evis_seq_kernels.inc` upgrades BOTH `seq_scan` / `seq_subset_scan` (cutting 8/8 VF3 `full` loops from 6 tables / 11 insns / 3 `vpshufb` down to 4 tables / 9 insns / 2 `vpshufb`) AND feeds Shape A/B structural scanners for arbitrary rank-`<= 8` 256-byte charsets (`latin1_ident`, `cp1252_token`, `jpeg_decoder` crown, `fst` bitmask LUTs).

### 3.2 Exact Differentiation from Existing Engine A & Engine B Passes
| Pass | File | Output / Side Effect | Exit Semantics | Byte Classifier | Why It Misses Structural-Index Scanners |
|---|---|---|---|---|---|
| `seq_scan` | `evis_seq_lower.cpp` | **None** (`0`-delta skip) | First stop byte only (`tzcnt`) | `eq1..3, sign, range, low, high, full` | Rejects any store/index emit; stops after 1st match; `IDLE_MIN = 64` |
| `seq_subset_scan` | `evis_seq_subset_scan.cpp` | Contiguous `copy1` / `widen1to4` only | First stop byte only (`tzcnt`) | `sign, eq1..3, range, nib, high, low, full` | Cannot emit sparse indices `out[k++] = i` or consume multiple hits per 32B chunk |
| `seq_parser_run` | `evis_seq_parsers.cpp` | `0`-delta or contiguous copy until delimiter | First stop byte only | `eq1, nib, eq2..3, sign, range, low, high, full` | Single-state prefix skip only; cannot drain a bitmask of hits with `tzcnt/blsr` |
| `vec_dynout` | `evis_vec_dynout.cpp` | Compacted 8-wide values (`out[k++] = x[i]`) via 256-row LUT | Counted loop only (`n` known, no early exit) | 8-lane i32/i64 predicate | Only 8 lanes/iter (not 32 bytes/iter); emits *values*, not byte *indices*; rejects data-dependent early exits and capacity-checked `Vec::push` |
| **`seq_struct_index` (NEW)** | **`evis_seq_struct_index.cpp`** | **Sparse `i32`/`i64` index emission (`out[k++] = base + i`) OR chunked bitmask driver (`m_a, m_b`)** | **Counted OR capacity-bounded (`k < cap`) OR sentinel early-exit (`m_stop`)** | **`eq1..3, range, sign, nib, low, high, biclique, biclique_inv, full`** | **Directly covers Shape A + Shape B + upgrades all 8 VF3 `full` loops via `kClass_biclique`** |

### 3.3 Proposed `kClass_biclique` & `kClass_biclique_inv` Kernels (`evis_seq_kernels.inc`)
Unlike `kClass_low` / `kClass_high` (which pass `ymm0` directly as the `vpshufb` index and therefore force `lo[b]` to `0` whenever `b >= 0x80`), masking `ymm2 = ymm0 & 0x0f` clears bit 7 before `vpshufb`, making a **single `vpshufb` pair** valid across all 256 byte values `0x00..0xff` using only **4 YMM table registers** (`ymm3=lo`, `ymm4=hi`, `ymm5=0x0f`, `ymm6=0x00`, saving 2 YMM regs, 2 insns, and 1 port-5 `vpshufb` vs `kClass_full`):

```asm
; kClass_biclique: bit i set iff (lo[b&15] & hi[b>>4]) != 0 (9 insns, 4 table YMMs)
    vpand ymm2, ymm0, ymm5       ; ymm5 = 0x0f..0x0f (clears bit 7 -> all 256 bytes valid!)
    vpsrlw ymm1, ymm0, 4
    vpshufb ymm2, ymm3, ymm2     ; lo[b & 15]
    vpand ymm1, ymm1, ymm5       ; b >> 4
    vpshufb ymm1, ymm4, ymm1     ; hi[b >> 4]
    vpand ymm1, ymm1, ymm2
    vpcmpeqb ymm1, ymm1, ymm6    ; ymm6 = 0x00..0x00
    vpmovmskb eax, ymm1
    xor eax, -1                  ; match mask (or `test eax, eax` for kClass_biclique_inv)
```

*(Note: modifying `evis_seq_kernels.inc` updates `evisSeqKernelDigest()` automatically and invalidates old cached plans as designed.)*

### 3.4 Safety Checks & Formal Proof Obligations (SI-1 through SI-6)
Every `seq_struct_index` lowering MUST discharge six independent proof obligations (checked via dual-solver `pare-bv-sat + Bitwuzla`, falling back to `Bitwuzla + Z3`, with `EVIS_NO_PROOF_CACHE=1` CI tests and negative-mutant `sat` checks):

1. **SI-1 (256-Byte Predicate Equivalence — Dual-Solver `unsat`):**
   - Prove $\forall b \in \mathrm{BV}_8:\; \mathrm{KernelBit}(b) = P_{\mathrm{IR}}(b)$ (both positive `kClass_biclique` and complement `kClass_biclique_inv`), using `verify_biclique_smt2_dual()` + exhaustive 256-byte concrete verification + 1-bit mutant rejection test.
2. **SI-2 (Page-Safe 32-Byte Input Reads):**
   - Reuse `kScan`'s proven page-boundary check (`(rdi & 4095) > 4064` → aligned `vmovdqa [rdi & -32]` + `shrx` mask shift, OR scalar tail for `< 32` remaining bytes) so no vector load ever crosses into an unmapped page past `in + n`.
3. **SI-3 (Output Buffer Non-Aliasing & Capacity Safety):**
   - Prove `noalias(in[0..n), out[0..cap))` (via existing `stage0_clang_guards` runtime alias check or static LLVM `noalias`/distinct-object proof).
   - **Capacity invariant before each 32-byte chunk:** Require `cap - k >= 32` (fast path: unconditional `tzcnt/blsr` drain of all `popcnt(mask)` hits in the chunk without per-hit bounds checks!), OR compute `uint32_t c = popcnt(mask)` and require `k + c <= cap` before draining (falling back to exact scalar tail on the final chunk where `k + c > cap`, which also handles Rust `Vec::push` cold `reserve` paths safely!).
4. **SI-4 (Monotonic Index Order & Exact Count Equivalence):**
   - Closed `QF_BV` proof over a 32-bit mask `m`: draining `tz = tzcnt(m); emit(base + tz); m = blsr(m)` emits the exact strictly-increasing sequence `{j ∈ [0, 32) | (m >> j) & 1 == 1}` and increments `k` by exact `popcnt(m)` (verified up to 32-bit BV induction step: `blsr(m) = m & (m - 1)` clears only the lowest set bit `1 << tzcnt(m)` and leaves all higher bits untouched).
5. **SI-5 (Poison / `noundef` & Early-Exit Priority Equivalence):**
   - Freeze or prove `noundef` on input bytes before masking. When a sentinel exit class `m_stop` coexists with structural emit class `m_emit` (e.g., `csv_core` quote/EOF or JSON string quote), prove `m_emit_before_stop = m_emit & ((m_stop ^ (m_stop - 1)) >> 1)` (or `blsmsk` depending on inclusive/exclusive sentinel semantics) emits the exact prefix strictly before the first stop byte, then exits to the exact scalar landing block at `i + tzcnt(m_stop)`.
6. **SI-6 (State-Invariant Chunk Validity for Shape B):**
   - For multi-class chunked lexers (`m_struct`, `m_nonws`), prove that state transitions inside a 32-byte chunk only depend on bytes within that chunk and do not mutate `in[0..n)`, and that any escape/comment/string-literal entry (`m_escape != 0`) immediately falls back to scalar dispatch at the exact `tzcnt` offset.

### 3.5 Cost Model & Arbiter Thresholds (Avoiding Short-Token Regressions!)
Real hardware benchmarks already measured on i9-14900K P-core (`tools/evis_synth/pcore_bench.py`, vs Clang 23 `-O3 -march=native` which emitted 0% SIMD) give exact empirical guardrails:

| Workload | Avg Bytes / Hit | Naive Per-Token `ws` SIMD | Chunked 32B `vpshufb + vpmovmskb + tzcnt/blsr` | Takeaway for Arbiter |
|---|---:|---:|---:|---|
| `http_tchar` structural scan | ~16–32 B/hit | — | **20.36×** | Sparse hits (`popcnt(mask) <= 4` per 32B): huge win |
| JSON structural index scan | ~8–12 B/hit | — | **4.99×** | Medium hit density (`popcnt(mask) ~ 3–5` per 32B): massive win |
| Real Dev-84 SMT-LIB2 lex (`smt2_parser.rs`) | **3.09 B/tok** | **0.92× (REGRESSION!)** | **1.16×** (dual-mask `m_struct`+`m_nonws`) | Dense short tokens (`~10 hits / 32B`): **MUST** amortize over full 32B chunk; NEVER reload 32B per token! |

**Exact Arbiter Rules (`tools/evis_opt/arbiter.py`):**
1. **Minimum trip / buffer guard (`min_bytes`):**
   - Shape A (`seq_struct_index`, 1 class): `min_bytes = 64` (2× 32B chunks; scalar peel for `< 64` bytes, zero cold-startup regression on tiny strings like `hickory-proto` DNS labels `<= 63 B`).
   - Shape B (chunked dual-mask lexer): `min_bytes = 64` AND require **at least 2 bitmasks extracted per 32B load** (or `idle_bytes >= 220`, i.e., expected `<= 4.5 hits / 32B`). Reject single-mask per-token reload loops whenever expected `bytes_per_hit < 8` (preventing the `0.92×` regression observed on 3.09 B/tok SMT-LIB2!).
2. **Expected Hit-Density Gate (Static + Adaptive):**
   - For Shape A with `kClass_biclique` (9 SIMD insns per 32B + ~2.5 scalar insns per hit in `tzcnt/blsr` loop): break-even vs scalar (~4 insns/byte = 128 insns/32B) occurs at ~`47` hits/32B (always profitable whenever `n >= 64` and branch misprediction on `if (P(b))` is high, i.e., `10% <= |S|/256 <= 90%`, where scalar `cmov`/branch suffers ~15-cycle mispredicts!).
   - For dense-hit loops (`|S| > 224` or `< 4` idle bytes), emit `seq_struct_index` ONLY when `|S|` is the *sparse* polarity or when `kClass_biclique` replaces a branchy LUT with high mispredict rate; otherwise let scalar run.
3. **Short-Run `seq_scan` Peel Adjustment (Addressing VF3 `"it never takes enough turns"`):**
   - For `seq_scan` / `seq_subset_scan` using `kClass_biclique` (9 insns) vs `kClass_full` (11 insns), update `evis_opt/arbiter.py` class cost table so `biclique` inherits `low`/`high`'s cost tier (lower than `full`), and allow `peel = 8` + `min = 32` for `eq1`/`range`/`sign`/`biclique` when PGO/static hints show bounded buffers in `[32, 64)` bytes.

### 3.6 Exact Files to Touch in the Follow-Up C++ Track
| Layer | File | Exact Responsibility |
|---|---|---|
| C++ Assembly Kernels | `llvm-plugin/evis/evis_seq_kernels.inc` | Add `kClass_biclique`, `kClass_biclique_inv`, and `kStructIndexEmit32`/`64` (`vpshufb + vpmovmskb + tzcnt/blsr` chunk loop) |
| C++ Byte-Class Support | `llvm-plugin/evis/evis_seq_byterun.{h,cpp}` | Register `biclique` & `biclique_inv` in `classFits` / `classSkips` (4 tables: `lo, hi, 0x0f, 0x00`) |
| C++ New Lowering Pass | `llvm-plugin/evis/evis_seq_struct_index.cpp` *(NEW)* | Lower `seq_struct_index` plans (Shape A index collector + Shape B dual-mask chunk driver; page-safe 32B loads + `cap - k >= 32` fast loop + scalar tail) |
| C++ Engine B Dispatch | `llvm-plugin/evis/evis_seq.cpp`, `evis_plan.cpp`, `CMakeLists.txt` | Parse `seq_struct_index` plan schema, wire into Engine B `optimizer_early` hook, verify `noalias` guard attachment |
| Python Byte-Class Catalog | `tools/pare_opt_x86/byte_class.py` | Add `"biclique"` & `"biclique_inv"` (`TABLES = 4`) before `"full"` in `ORDERS["x86"]`, `ORDERS["parsers"]`, `ORDERS["subset"]`, calling `isa_cover.synthesize_biclique_pair()` (immediately upgrading 8/8 VF3 `full` plans!) |
| Python ISA Complement Polarity | `tools/pare_contract/isa.py`, `tools/pare_contract/independent_smt.py` | Add optional `invert=False` to `pshufb_pair` (unlocking the 2 complement-only `jpeg_decoder` 15-row predicates!) |
| Python Planner & Proofs | `tools/pare_opt_parsers/struct_index.py` *(NEW)*, `tools/pare_opt_parsers/struct_index_proofs.py` *(NEW)* | Recognize Shape A (`out[k++] = i`) and Shape B (`m_struct`+`m_nonws`) from region contracts; discharge SI-1..SI-6 via 2-solver `QF_BV` |
| Python Orchestrator & Arbiter | `tools/evis_opt/{seq.py,types.py,plan_schema.py,adapters.py,arbiter.py}` | Register `seq_struct_index` kind, cost-model density/trip gates (`min_bytes=64`, chunked multi-mask rule), and lockfile serialization |

---

## 4. Verification Summary (`EVIS_NO_PROOF_CACHE=1`, `tools/evis_slot.py --slots 2`)

| Test Suite | Command | Result | Notes |
|---|---|---:|---|
| **New SAT Biclique Suite** | `tools/test_evis_biclique_cover.py -v` | **9 / 9 PASS** | Fast `<=8` path (0 SAT calls), `latin1_ident_10rows`, `cp1252_token_10rows`, synthetic 12-row rank-7/8, 16-row rank-6 crown, end-to-end `ISACover` + `laws.check(..., sure=True)` gate proof, rank `>=9` rejection (fooling-set + direct SAT `unsat`), 2-solver 1-bit mutant `sat` rejection + soundness alarm, Bitwuzla+Z3 fallback, `EVIS_SAT_BICLIQUE=0` kill-switch + memoization, `os.fork()` safety + clean reap |
| **`pare_contract` Purity & Discovery** | `tools/test_pare_contract.py Recognizer.test_reads_nothing_but_json Discovery.test_pieces_that_are_one_instruction Discovery.test_every_single_bit_of_an_instruction_matters Discovery.test_an_instruction_nobody_looks_for_can_still_be_claimed -v` | **4 / 4 PASS** (14.74 s) | 0 static purity violations; 440 idiom contracts / 226 distinct |
| **Canonical Cache Isolation** | `tools/test_pare_canonical_cache.py Keys -v` | **6 / 6 PASS** (8.09 s) | `isa_cover` stays isolated from `("gate", ...)` cache keys; `reach` exact |
| **SAT Synth Regression** | `tools/test_evis_sat_synth.py -v` | **7 / 7 PASS** (16.43 s) | Zero regression in existing `evis_synth` prototypes |
| **Infra3 Pieces Regression** | `tools/test_evis_infra3_hooks.py Pieces -v` | **4 / 4 PASS** (36.56 s) | Zero regression in `ISACover` hook integration |
| **C5B Fixes Regression** | `tools/test_evis_c5b_fixes.py Narrow Crowds Loud -v` | **26 / 27 PASS** | 1 pre-existing unrelated failure in `Narrow.test_adapters_count_the_bytes` (line 131 passes 2 tables for `"low"` where `byte_class.TABLES["low"] == 4`; verified identical failure under `EVIS_SAT_BICLIQUE=0`) |
| **Module & Syntax Audit** | `tools/test_imports.py -v` | **2 / 2 PASS** (16.01 s) | All `tools/` modules parse and import cleanly |

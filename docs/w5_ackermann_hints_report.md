# Wave 5 · Layer-1 Bounded-Memory Pure-`QF_BV` Ackermannizer Report

*Worktree: `/home/micah/work/pare-ood/wt-synth-ackermann` (branch `feat/synth-ackermann`, base `c515066`).*  
*Engine: `pare-bv-sat --serve --threads 1` (`~/.cache/evis-solvers/pare-bv-sat/bin/pare-bv-sat`, git `b4ac028`) + stock Bitwuzla + Z3 4.16.*  
*All benchmarks ran cold (`EVIS_NO_PROOF_CACHE=1`), gated through `tools/evis_slot.py --slots 2`, strictly on open Dev-84 `train` and `val` corpora.*

---

## 1. Executive Summary

We promoted Prototype 2A (`tools/evis_synth/ackermann_abduce.py`) into a **100% formally sound, production-grade bounded-memory pure-`QF_BV` Ackermannizer** (`tools/pare_contract/ackermann.py`) wired cleanly into Layer-1 (`tools/pare_contract/solvers.py`) behind `EVIS_ACKERMANN_LEE=auto|1|0` (default `auto`).

**Headline Production Wins (Cold `EVIS_NO_PROOF_CACHE=1`, `EVIS_LEE_SAT=1`, `EVIS_ACKERMANN_LEE=0` vs `1`):**
- **`yazi::decode::inflate` (`budget=12s`, `workers=2`):** **`85.47 s → 60.42 s` wall (`1.41×` faster)**, **`167.7 s → 112.2 s` CPU (`1.49×` faster)**, **`timed_out: 1 → 0`** (eliminated the timeout completely!), `11/11` exact hint parity, `0` dropped hints.
- **Dev-84 `train` 8-crate slice (`105` looped functions, `608` regions: `yazi`, `lz4_flex`, `csv_core`, `base32`, `hex`, `pulldown_cmark`, `roxmltree`, `http`):** **`113.56 s → 87.84 s` wall (`1.29×` faster)**, **`235.3 s → 172.1 s` CPU (`1.37×` faster)**, **`timed_out: 1 → 0`**, strictly stronger loop version on `lz4_flex::copy_overlapping` (eliminating **both** panic exits `[5→7, 6→9]` instead of only 1), **`0/26` `recheck` errors** under stock `Bitwuzla + Z3` (`EVIS_LEE_SAT=0`).
- **Dev-84 `val` 6-crate slice (`56` looped functions, `808` regions: `libbz2_rs_sys`, `adler32`, `libflate`, `rkyv`, `idna`, `urlencoding`):** **`33.17 s → 29.46 s` wall (`1.13×` faster)**, **`62.1 s → 50.1 s` CPU (`1.24×` faster)**, **`17 → 19` hints (`+2` rescued hints, `0` dropped)**, **`0/19` `recheck` errors** under stock `Bitwuzla + Z3` (`EVIS_LEE_SAT=0`).
- **Real Dev-84 `QF_AUFBV` panic-loop contracts (`72` queries with `Memory(b, "M")` across `36` contracts):**
  - Default zero-trust Option B (`InBitwuzla(orig)` + `pare-bv-sat(Ack)`): **`6,934.7 ms → 2,481.2 ms` (`2.79×` faster)** in `Session.refute`, **`6,442.1 ms → 3,547.9 ms` (`1.82×` faster)** in `solvers.refute(smt2)`.
  - Pure-`QF_BV` Option A (`pare-bv-sat(Ack)` + `Bitwuzla(Ack)`): **`6,934.7 ms → 1,887.1 ms` (`3.67×` faster)** in `Session.refute` (`63/72 = 87.5%` Ackermannized; `9/72` exceeding `max_selects=24` fell back cleanly to `Bitwuzla + Z3`).
  - **Verdict parity:** **`0` disagreements across `360` solver checks (`100%` parity)**.
- **Layer-1 `unsat` 2nd-solver acceleration (`754` real `evis-opt-hints` queries, `workers=0`):** **`173 / 173` (`100.0%`)** of all `unsat` proofs verified by `{Bitwuzla, pare-bv-sat(Ack)}`, with **`0` `InZ3` fallbacks (`0.0%`)** and **`0` bailouts**.
- **Critical `fraig=False` Discovery:** Turning off `pare-bv-sat`'s full AIG FRAIG SAT-sweeping on non-XOR queries (`fraig = (bvxor_count >= 32)`) delivered a **`9.08×` speedup** on real `QF_AUFBV` contracts (`8,553 ms → 942 ms`) and a **`10.91×` speedup** on `yazi::decode::inflate` (`5,090 ms → 467 ms`, `5.8 ms/query` average), while preserving `fraig=True` for `>= 32 bvxor` CRC/GF(2) proofs.

---

## 2. Architecture & Mathematical Soundness (`tools/pare_contract/ackermann.py`)

### 2.1 Dual-Path Design
`tools/pare_contract/ackermann.py` provides a unified `lower(formula, ...)` entrypoint backed by two exact engines:
1. **`ackermannize_terms(assertions, exact_tables=..., ...)`** — Zero-parse native lowering directly from `pare_contract.terms.Term` DAGs (~`0.2 ms`/query, `148×` faster than SMT-LIB2 re-parsing). Eliminates `(select M addr)` and uninterpreted `lut` calls (`exact_tables=False`) into pure `QF_BV` while preserving exact `t{i}` symbol names for model extraction and `verify_term_model(...)` concrete model certification.
2. **`ackermannize_z3(assertions, ...)` & `ackermannize_smt2(text, ...)`** — Full sort-checked Z3 AST / SMT-LIB2 lowering supporting `(select A r)`, nested `(store A w v)`, bounded array-returning `(ite c A B)`, and arbitrary multi-argument BV/Bool uninterpreted functions `f(x_1, ..., x_m)`.

### 2.2 Strict Eligibility Guard (Fail-Closed Bailout to `None`)
Any formula containing an unsupported construct bails out immediately to `None` (routing cleanly to the original `QF_AUFBV` `Bitwuzla + Z3` solvers):
- **Quantifiers & lambdas:** `forall`, `exists`, `lambda`, bound variables (`z3.is_quantifier`, `z3.is_var`).
- **Array equalities & disequalities:** `(= A B)` or `(distinct A B)` where operands have `Array` sort (including `(= (store M w v) M)`).
- **Non-base array constructors:** `const` arrays (`(as const ...)` / `Z3_OP_CONST_ARRAY`), `as-array`, `map`, `default`, `array-ext`.
- **Non-BV/Bool sorts:** `FloatingPoint`, `Int`, `Real`, `String`, datatypes, nested arrays `(Array I (Array I E))`, multi-dimensional arrays (`Z3_get_array_arity != 1`), or UFs taking/returning an `Array`.
- **Bounded caps:** `max_selects=24`, `max_uf_calls=24`, `max_axioms=256`, `max_store_ites=64`, `max_array_ites=4`, incremental `(push)/(pop)` scripts, and `RecursionError` protection.
- **Post-lowering belt-and-suspenders check:** Every output AST node is verified to have strictly `BitVec` or `Bool` sort with zero remaining non-nullary UFs or `(Array ` tokens before emission.

### 2.3 Exact Modular Affine Non-Aliasing & Read-Over-Write Soundness Proof
Let `F` be an eligible quantifier-free `QF_AUFBV` formula.
1. **Modular Affine Comparison over `Z / 2^W Z`:** Each BV subexpression `e` of width `W` is decomposed into `(c, {a_k: coeff_k})` modulo `2^W` through `bvadd`, `bvsub`, `bvneg`, `bvnot` (`~x ≡ (2^W - 1) - x mod 2^W`), constant `bvmul`, and constant `bvshl` (`0 <= sh < W`; `sh >= W => 0`). Two expressions `e_1, e_2` of identical width `W` with identical atom map `{a_k: coeff_k}` satisfy:
   $$e_1 - e_2 \equiv (c_1 - c_2) \pmod{2^W} \quad \forall \sigma$$
   - If `(c_1 - c_2) & ((1 << W) - 1) == 0`: `e_1 == e_2` is a tautology (e.g., `a + 0` vs `a + 2^64`, or `a + 255` vs `a - 1` in BV8) — **NEVER pruned**; sites share the same Ackermann variable.
   - If `(c_1 - c_2) & ((1 << W) - 1) != 0`: `e_1 == e_2` is unsatisfiable in `Z / 2^W Z` for EVERY assignment **including wraparound** (in the group `(Z / 2^W Z, +)`, `x + c_1 = x + c_2 ⇔ c_1 ≡ c_2 mod 2^W`), so omitting `(=> (= e_1 e_2) (= v_1 v_2))` drops only a tautology `(=> false ...)`.
   - If atom maps differ (e.g. `128*x + a` vs `a` in BV8): **NEVER pruned**; full congruence axiom is emitted.
2. **Exact Read-Over-Write (`store`) & Bounded Array-`ite` Elimination:**
   - `(select (store A w v) r)` rewrites to `v` if `r == w (mod 2^W)`, to `(select A r)` if `r - w == c != 0 (mod 2^W)`, and otherwise to `(ite (= r w) v (select A r))`.
   - `(select (ite c A B) r)` rewrites to `(ite c (select A r) (select B r))` within `max_array_ites=4`.
3. **Equisatisfiability (`Sat(F) ⇔ Sat(Ack(F))`):**
   - `(⇒)` Every axiom added (`store` read-over-write, array-`ite` lifting, functional congruence) is a valid theorem of `QF_AUFBV`. Therefore any model of `F` extends to a model of `Ack(F)`, so **`Ack(F)` `unsat` strictly implies `F` `unsat` (ZERO false-UNSAT guaranteed!)**.
   - `(⇐)` Conversely, because no extensional array equalities or quantifiers exist in `F`, any model of `Ack(F)` defines consistent concrete functions `M(addr)` and `f(args)` satisfying `F`. Moreover, on the `Term` path, `verify_term_model(...)` concretely evaluates `ts` and verifies functional consistency of every `M` and `lut` UF in `< 0.05 ms` before accepting any `pare-bv-sat` `sat` model.

---

## 3. Layer-1 Solver Integration & Lifecycle Safety (`tools/pare_contract/solvers.py`)

### 3.1 Controls & Cache Fingerprinting
- **`EVIS_ACKERMANN_LEE=auto|1|0`** (default `auto`): active whenever `EVIS_ACKERMANN_LEE != "0"`, `EVIS_LEE_SAT != "0"`, and `pare-bv-sat` is installed & executable.
- **`_how()` shared cache fingerprint:** preserves `"lee_xor"` when `EVIS_LEE_SAT` is active and adds `"ack_lee": f"{ackermann.VERSION}:{lee_ver}"` when `_ackermann_enabled()` is True, ensuring deterministic cache isolation between `EVIS_ACKERMANN_LEE=0` and `1`.
- **Internal tuning knobs** (benchmarked in Section 4):
  - `EVIS_ACKERMANN_ORDER=second|after_kept|first` (default **`second`**)
  - `EVIS_ACKERMANN_VERIFY=auto|orig|ack` (default **`auto`**)

### 3.2 Option A vs Option B Dual-Solver Architecture Trade-Off
We benchmarked **both** independent dual-solver verification architectures on real Dev-84 workloads:

| Architecture | Solver 1 | Solver 2 (`unsat` check) | `yazi::decode::inflate` (`budget=12s`, `w=2`) | 72 Real `QF_AUFBV` Contracts (`Session.refute`) | Trust Boundary |
|---|---|---|---:|---:|---|
| Baseline (`EVIS_ACKERMANN_LEE=0`) | `InBitwuzla` (orig `QF_AUFBV`) | `InZ3` (orig `QF_AUFBV`) | `85.47 s` (`timed_out=1`) | `6,934.7 ms` | Bitwuzla + Z3 |
| **Option B — Default (`order=second, verify=orig`)** | **`InBitwuzla` (orig `QF_AUFBV`, `Kept` incremental)** | **`pare-bv-sat` (`Ack(some)`, `fraig=False`)** *(Z3 fallback)* | **`60.42 s` (`1.41×`, `timed_out=0`)** | **`2,481.2 ms` (`2.79×`)** | **Zero-Trust Ackermannizer** (Bitwuzla proves original `QF_AUFBV` directly!) |
| Option B (`order=after_kept, verify=orig`) | `Kept` (50ms) → `pare-bv-sat(Ack)` | `InBitwuzla` (orig `QF_AUFBV`) | `72.40 s` (`1.18×`, `timed_out=1`) | `2,445.4 ms` (`2.84×`) | Zero-Trust Ackermannizer |
| Option A (`order=after_kept, verify=ack`) | `Kept` (50ms) → `pare-bv-sat(Ack)` | `Bitwuzla` (pure `QF_BV` `Ack(F)`) | `71.50 s` (`1.20×`, `timed_out=1`) | `2,111.0 ms` (`3.28×`) | Ackermannizer in TCB (~200 LOC) |
| **Option A (`order=first, verify=ack`)** | **`pare-bv-sat` (`Ack(F)`, `fraig=False`)** | **`Bitwuzla` (pure `QF_BV` `Ack(F)`)** | — | **`1,887.1 ms` (`3.67×`)** | Ackermannizer in TCB (~200 LOC) |

**Why Default = Option B (`order=second, verify=auto`) Wins Production `evis-opt-hints`:**
1. On real `evis-opt-hints` regions, `~58%` of queries are easy `sat` queries that `InBitwuzla.Kept` resolves incrementally in `0.2–0.5 ms` without serializing SMT-LIB2, and `~15%` are genuinely `unknown` queries where running `pare-bv-sat` *before* `InBitwuzla` causes double timeouts (`72.40 s` vs `60.42 s` on `yazi`).
2. Replacing `InZ3` in `Session._second` with `pare-bv-sat(Ack(some), fraig=False)` eliminates **100%** of slow `InZ3` calls on `unsat` proofs (where Z3 was `7.9×–170×` slower than `Bitwuzla(Ack)` / `pare-bv-sat(Ack)`), rescues proofs where Z3 previously timed out (`lz4_flex::copy_overlapping`, `libflate_lz77::flush`), AND keeps the Ackermannizer **zero-trust** because `InBitwuzla` independently refuted the original `QF_AUFBV` `Term`s!
3. When `InBitwuzla` returns `unknown` on a bounded-memory `QF_AUFBV` query (`has_mem_or_uf`) or generous-budget query (`limit > MIDDLE_MS`), the rescue path invokes `pare-bv-sat(Ack)` + `Bitwuzla(Ack)` / `InZ3` automatically, capturing Option A's `19.7×` Bitwuzla pure-`QF_BV` speedup whenever array-lemma refinement stalls.
4. For `>= 32 bvxor` queries (`limit > MIDDLE_MS`), Ackermannization unlocks `pare-bv-sat(..., fraig=True)` as primary solver on bounded-memory `QF_AUFBV` XOR/CRC queries too.

### 3.3 `Hung` (`SIGALRM`) & Fork Safety in `_L1LeeProc`
- `_L1LeeProc.close(kill=True)` atomically detaches `self.proc = None; self.buf = bytearray()` *before* closing FDs / `kill()` / `wait()`, and marks `proc.returncode = 0` when detached in a forked child (`kill=False`) to prevent `ResourceWarning`.
- `_L1LeeProc.ask(...)` wraps the entire `select.poll` / `os.write` / `os.read` loop in `try ... except BaseException: self.close(kill=True); raise`. If `census.limited`'s `SIGALRM` raises `Hung` mid-request, the child is immediately killed and cleared so the next query spawns a clean `pare-bv-sat --serve --threads 1` process with zero pipe desync or stale buffered verdicts.
- `os.register_at_fork` cleanly locks around `fork()` and detaches the parent's pipe in every child worker.

---

## 4. End-to-End Dev-84 `evis-opt-hints` & `QF_AUFBV` Benchmarks

All runs: `EVIS_NO_PROOF_CACHE=1`, `EVIS_LEE_SAT=1`, `tools/evis_slot.py --slots 2`, `budget=12s`, `workers=2`.

### 4.1 Real `evis-opt-hints` Planner A/B (`EVIS_ACKERMANN_LEE=0` vs `1`)

| Benchmark | Regions | Baseline Wall / CPU (`ack=0`) | Ackermann Wall / CPU (`ack=1`) | Wall / CPU Speedup | Timed-Out (`0→1`) | Hints (`0→1`) | Stock `Bitwuzla+Z3` `recheck` (`EVIS_LEE_SAT=0`) |
|---|---:|---:|---:|---:|:---:|:---:|:---:|
| **`yazi::decode::inflate`** (2 fns) | 46 | `85.47 s` / `167.7 s` | **`60.42 s` / `112.2 s`** | **`1.41×` / `1.49×`** | **`1 → 0`** | `11 → 11` (`0` dropped) | — (`11/11` identical) |
| **Dev-84 `train` 8 crates** (`105` fns) | 608 | `113.56 s` / `235.3 s` | **`87.84 s` / `172.1 s`** | **`1.29×` / `1.37×`** | **`1 → 0`** | **`26 → 26`** *(stronger `lz4_flex` version: 2 exits vs 1!)* | **`0 / 26` bad (`100%` PASS)** |
| **Dev-84 `val` 6 crates** (`56` fns) | 808 | `33.17 s` / `62.1 s` | **`29.46 s` / `50.1 s`** | **`1.13×` / `1.24×`** | `0 → 0` | **`17 → 19` (`+2` rescued, `0` dropped)** | **`0 / 19` bad (`100%` PASS)** |

**Rescued Proofs Audited Individually Against Stock `Bitwuzla + Z3` (`PATIENT_MS=30s`):**
1. `lz4_flex::block::decompress::copy_overlapping` (`train`): under `ack=0`, Z3 timed out on panic exit 1 so `versions.py` could only guard exit 0 (`block 5→7`). Under `ack=1`, `pare-bv-sat(Ack)` verified exit 1 immediately, yielding a strictly stronger loop version eliminating **both** panic exits (`block 5→7` AND `block 6→9`). Stock `Bitwuzla + Z3` `recheck` (`EVIS_LEE_SAT=0`, `30 s`): **`0` errors**.
2. `libflate_lz77::DefaultLz77Encoder::flush` (`val`, `h0d5fcc9adaf9cea9` + 1 sibling): under `ack=0`, Z3 timed out twice at `limit=300 ms` (`7.4 s` CPU); under `ack=1`, proved on the first `limit=300 ms` check (`2.7 s` CPU, **`2.74×` faster**). Stock `Bitwuzla + Z3` `recheck` (`EVIS_LEE_SAT=0`, `30 s`): **`0` errors**.

### 4.2 Real Dev-84 `QF_AUFBV` Panic-Loop Contracts (`72` Queries Across `36` Contracts)

| Mode | `solvers.refute(smt2)` (ms) | Speedup | `Session.refute(ts)` (ms) | Speedup | Ack Lowered (`txt` / `sess`) | Disagreements |
|---|---:|---:|---:|---:|:---:|:---:|
| Baseline (`EVIS_ACKERMANN_LEE=0`, `BZ+Z3`) | `6,442.1` | `1.00×` | `6,934.7` | `1.00×` | `0/72` / `0/72` | `0` |
| **Default Option B (`second` + `orig`)** | **`3,547.9`** | **`1.82×`** | **`2,481.2`** | **`2.79×`** | `33/72` / `33/72` *(100% of eligible `unsat`)* | **`0`** |
| Option B (`after_kept` + `orig`) | `3,475.3` | `1.85×` | `2,445.4` | `2.84×` | `33/72` / `33/72` | `0` |
| Option A (`after_kept` + `ack`) | `3,597.1` | `1.79×` | `2,111.0` | `3.28×` | `63/72` / `33/72` | `0` |
| **Option A (`first` + `ack`)** | `3,722.5` | `1.73×` | **`1,887.1`** | **`3.67×`** | **`63/72` / `63/72` (`87.5%`)** | **`0`** |

**Per-Solver Micro-Breakdown on the `63` Eligible `QF_AUFBV` Queries (`30 sat / 33 unsat`):**
- `ackermannize_terms`: **`13.5 ms`** (`0.21 ms/query`) vs `ackermannize_smt2`: `2,000.9 ms` (`31.8 ms/query`).
- `pare-bv-sat(Ack, fraig=True)`: `8,553.2 ms` (`unsat=6,237.2`, `sat=2,316.0`) → **`pare-bv-sat(Ack, fraig=False)`: `942.1 ms` (`unsat=804.5`, `sat=137.5` — `9.08×` faster!)**.
- `Bitwuzla(orig QF_AUFBV)`: `850.6 ms` (`unsat=735.5`, `sat=115.1`) → **`Bitwuzla(Ack pure QF_BV)`: `204.1 ms` (`unsat=37.4` — `19.7×` faster on `unsat`!)**.
- `Z3(orig QF_AUFBV)`: `6,686.2 ms` (`unsat=6,373.8`, `sat=312.4`).

---

## 5. Verification & Regression Test Results

| Test Suite | Result | Coverage |
|---|:---:|---|
| `tools/test_evis_ackermann_hints.py` | **PASS (`10/10`, `1.43 s`)** | BV wraparound mod `2^W` (`a+0` vs `a+2^64`, `a+128+128`, `a+255` vs `a-1`, `128*x+a`), nonzero offset pruning at `2^64-1`, 8-byte contiguous loads, `store` read-over-write aliasing & chains, nested `select` in `store`, bounded array-`ite`, symbolic `select` & multi-arg BV/Bool UF congruence, strict bailouts (`= M1 M2`, quantifiers, `const`-array, FP, Int, nested/2D arrays, UF on Array, caps, name collisions), `verify_term_model`, 50-query randomized differential fuzzing, `EVIS_ACKERMANN_LEE=0|1|auto` & fingerprints, lying-solver `Disagreement` (both bogus `unsat` and bogus `sat`), crash/unknown/garbage fallback, `Hung` (`SIGALRM`) pipe recovery, and `os.fork()` isolation. |
| `tools/test_evis_lee_sat.py` | **PASS (`8/8`)** | Existing Lee-SAT 2-of-N dual-quorum, `--threads 1`, `PR_SET_PDEATHSIG`, fingerprints, and Layer-1 pure-BV XOR `CLOCK` parity. |
| `tools/test_pare_contract.py` (`Verifier`, `RedTeam`, `Rewriter`, `Deep.test_discovery_says_the_same_every_time`, `Deep.test_the_proof_cache`) | **PASS (`38/38`)** | All 21 RedTeam soundness traps (`M1..M6`, `B1..B8`, `P1..P6`, `S1L`), exhaustive 4-bit counterexample check, rewriter solver checks, proof cache integrity, and word-for-word discovery determinism under reversed region order + `5×` clock scaling. |

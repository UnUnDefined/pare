# Independent Compiler Design Review — Beyond SIMD Bridge

> **Reviewer:** Gemini Neon (via Google Antigravity)  
> **Inputs reviewed:** the project handoff (2026-12-20 handoff & review brief) and the inspected `simd-bridge` architecture up through commit `04b9a66` (`SPEC.md`, `proof/synthesis/README.md`, `tools/discover/src/pattern.rs`, `tools/specialize.py`, `examples/synthesis/src/lib.rs`, `results/specialized/README.md`).
> **Scope discipline:** Independent design review only — no repository files were edited or published. Recommendations below are explicitly distinguished from the local Codex proposals in the original handoff.

---

## 1. Executive Critique: Challenging the Current Approach

The current prototype already demonstrates rare engineering discipline: keeping native `-C opt-level=3 -C target-cpu=native` Rust as the control, separating train/validate/holdout, publishing negative results (`triangular`, `affine`, `blend`, the 29 repeat losses), and binding linked ELF bytes to two independent AnTT checkers.

However, the measured numbers expose **four structural weaknesses** that will stall the project if you keep scaling the current architecture linearly:

### 1.1 The Attribution Mirage Behind 160/264
Look closely at *what actually won* on the original 264-case matrix:
- The dispatcher selected **generated Rust specialization in 260/264 cases** and **verified Rattle AVX2 assembly in only 4/264 cases (1.5%)**.
- The new algebraic `blend` rewrite won **0 of 44** cases as plain Rust.
- `tools/specialize.py` emits a runtime `is_x86_feature_detected!("avx2")` branch plus up to **64 monomorphized `fixed::<N>` match arms** (`match dst.len() { ... }`).
- In a single-length, hot-buffer microbenchmark loop, the CPU's branch predictor hits 100% on `match dst.len()` and the single active `fixed::<N>` stays pinned in L1i.

**Diagnosis:** Most of the current single-call gains are **not** coming from proof-guided algebraic superoptimization or verified assembly — they are coming from **length specialization eliminating LLVM's dynamic vector-tail epilogue** under ideal L1i/BTB conditions. That is a fragile foundation for real applications, where call lengths vary dynamically and 64 monomorphized copies blow out L1i and BTB capacity.

### 1.2 Why the 264/264 Single-Call Stretch Goal Is a Trap
**Challenge:** Drop **264/264 single-call wins** as an optimization target; **keep the 264-case suite intact and separate from fusion** as a calibration ceiling and zero-regression gate.

On the original six kernels (`scaled_add`, `saturating`, `distance`, `blend`, `threshold`, `mix`), 264/264 at $\ge 1.10\times$ (10/12 pairs) with an arbitrary runtime key `k` is **physically unattainable honestly**:
1. **At `len = 1` (11 of the 29 persistent losses):** The unmodified Rust body is ~5–8 instructions. Any non-inlined wrapper, runtime dispatch table, or feature check costs more cycles than the entire computation.
2. **At `len = 65,536` and `1,048,576` (8 of the 29 persistent losses):** At 4–8 MiB working sets, simple 2-load + 1-store maps (`scaled_add`, `blend`) are L3/DRAM bandwidth-bound. Arithmetic changes have near-zero leverage unless a load or store is eliminated outright (which is mathematically impossible for an arbitrary non-degenerate runtime key `k`).
3. **Noise floor (160 primary / 158 repeat / only 141 won both):** Roughly 17–19 cases sit right on the $1.10\times$ boundary, flipping with microarchitectural jitter.

Chasing 264/264 on irreducible kernels pressures the compiler into overfitting to the 11 benchmark lengths and inflating code size. A serious optimizer should pursue **large, structural work elimination ($2\times$–$10{,}000\times$)** where work is genuinely redundant and **provably zero-overhead passthrough ($\approx 1.00\times$, emitting no wrapper at all)** where LLVM is already at the hardware roof.

### 1.3 The Inverted Trust Cone
Your strongest formal machinery currently guards your smallest production footprint:

```mermaid
flowchart LR
    A["Rust Source (.rs)"] -->|"UNCHECKED: syn syntax only"| B["Map / Series IR"]
    B -->|"CHECKED: Z3 per-lane / induction"| C["Reduced IR"]
    C -->|"UNCHECKED: 260/264 (98.5%)"| D["Generated Rust + AVX2 Intrinsics"]
    D -->|"rustc / LLVM"| E["Final Binary (Rust path)"]
    C -->|"CHECKED: 4/264 (1.5%)"| F["Rattle ASM + 2x AnTT + ELF SHA-256"]
    F --> G["Final Binary (ASM path)"]
```

- **98.5% of selected kernels** traverse two unchecked translations: `Rust source -> IR` (`syn` syntax matching without name/type/macro resolution) and `IR -> generated Rust/AVX2 intrinsics -> LLVM`.
- **1.5% of selected kernels** receive full binary-level AnTT proofs.

**Better path:** Invert the verification investment. Make **typed compiler-IR extraction + dual-ended LLVM-IR translation validation** cover **100%** of emitted Rust kernels (closing both ends of the 98.5% path), and treat Rattle/AnTT as an opt-in high-assurance backend reserved for kernels that demonstrably beat LLVM codegen or require binary-level ELF certificates.

### 1.4 Source-Level Blindness to What LLVM Already Eliminates
In `simd-series`, LLVM `-O3` already closed `triangular` and `affine`, causing the tool's generated formulas to lose 9/11 and 6/11 cases; in `simd-superopt`, `blend`'s plain-Rust algebraic rewrite won 0/44.

**Principle:** Never search for, emit, or benchmark a transformation against the *source AST* alone. Query **`rustc -C opt-level=3 --emit=llvm-ir` first** as a "work-remaining oracle." If LLVM already closed the loop or emitted identical/fewer instructions and memory ops, **do not emit a candidate**.

---

## 2. Naming & Command Scheme (Three Coherent Options + Selection)

Codex's handoff proposed `Corollary` (with `Equal` and `Invariant` as alternatives). Below are three coherent naming and CLI architectures designed to outgrow SIMD cleanly.

| Criterion | Option A: **Pare** (`cargo pare`) *(Recommended)* | Option B: **Lemma** (`cargo lemma`) *(Runner-up)* | Option C: **Corollary** (`cargo corollary`) *(Codex proposal)* |
|---|---|---|---|
| **Core metaphor** | *To pare away* unnecessary work (loads, ops, loops, dispatch) while preserving exact semantics. | A small, independently proved fact justifying an optimization step. | A result that follows from a proved relationship. |
| **Signal to Rust devs** | Immediately conveys *work reduction* beyond SIMD; short, distinct, punchy (4 chars). | Strong formal-methods clarity; short (5 chars); slightly proof-heavy over performance. | Mathematically accurate, but longer to type (9 chars) and abstract. |
| **CLI verb structure** | 5 verbs mapped 1-to-1 to trust boundaries. | 5 verbs mapped to compiler pipeline. | 6 verbs (splits `search` and `prove` at top level, risking unproved artifacts). |
| **Namespace check** | Must verify `crates.io` / GitHub availability before adoption. | Must verify `crates.io` / GitHub (`lemma` is a common NLP/logic name). | Must verify `crates.io` / GitHub (Codex noted availability unchecked). |

### Command Schemes Compared

1. **Option A — `cargo pare` (Selected)**
   - `cargo pare find` — Scan Rust crate/files, inspect post-LLVM IR (`rustc -O --emit=llvm-ir`) to identify *uneliminated* work (maps, reductions, recurrences, redundant loads), and report exact rejection reasons.
   - `cargo pare derive` — Search equivalent/guarded/short-circuiting rewrites under strict time/memory/code-size budgets, prove obligations (Z3 + dual-ended LLVM-IR validation), and write self-contained proof bundles. *(Never emits an unproved candidate.)*
   - `cargo pare measure` — Run paired ablations (original vs lowered vs rewritten vs entry point) on both the fixed matrix and the adversarial mixed-size/cold-I-cache control; freeze policy; run holdout.
   - `cargo pare emit` — Generate minimal-footprint Rust modules, compile-time `const N` helpers, opt-in Rattle leaves, reviewable diff/patch, and `pare.lock.json`.
   - `cargo pare audit` — Zero-execution offline verifier: re-check source digests, SMT proofs, LLVM-IR validation certificates, AnTT/ELF bindings, and policy provenance.

2. **Option B — `cargo lemma`**
   - `cargo lemma scan` / `opt` / `bench` / `apply` / `verify`. Very clean, closely mirrors `pare`, strongest if you want to position the project primarily as a *verified compiler toolkit*.

3. **Option C — `cargo corollary` (Codex)**
   - `cargo corollary scan` / `search` / `prove` / `bench` / `emit` / `audit`. Good continuity with the handoff, but **recommended adjustment even if kept**: fold `prove` into `search` (or require `prove` before any candidate enters `bench`) so unproved candidates cannot leak downstream, and keep `audit` as the standalone offline re-checker.

**Selection: `Pare` (`cargo pare`).** It puts the *actual user value* ("provably remove work LLVM couldn't") front and center, avoids SIMD lock-in, stays 4 letters long on the command line, and enforces a 5-stage trust boundary (`frontend -> derive/prove -> measure -> emit -> audit`). Keep existing `cargo simd-*` aliases intact until the new pipeline reaches full parity.

---

## 3. Three High-Leverage Technical Shifts

### 3.1 Surprising Optimization That Removes Real Work (Beyond SIMD): SMT-Discovered Absorbing-State Short-Circuiting + Abductive Collapse Guards

The handoff rightly notes that `split_add`'s 25,882× win applies to a scalar loop, not *"a million arbitrary memory values."* Here is a mathematically crisp optimization that **genuinely eliminates up to 99%+ of memory reads on arbitrary runtime arrays**, works on plain Rust folds/maps where LLVM is blind, and requires only tiny bit-vector proofs:

1. **Absorbing-State Chunked Early Exit (for Reductions & Scans):**
   Many real Rust loops fold over slices with saturating arithmetic, clamping, bitmasks, or wrapping products:
   ```rust
   // Example: saturating cost accumulator, clamped budget, or bitwise mask fold
   for &x in src {
       acc = acc.saturating_add(x.wrapping_shr(2)).min(cap);
   }
   ```
   Ask Z3 a single quantifier query over the loop step $F(\text{acc}, x, k)$:
   $$\exists\, A(\text{acc}, k).\;\forall\, \text{acc}, x, k.\;\; A(\text{acc}, k) \implies F(\text{acc}, x, k) = \text{acc}$$
   Z3 automatically discovers absorbing fixed points or regions — e.g., `acc >= cap` (clamped saturating add), `acc == u32::MAX` (`saturating_add` / bitwise OR), `acc == 0` (`min` / bitwise AND / `wrapping_mul`). Once proved (alongside absence of mid-loop panics/side effects), emit a **chunked SIMD/unrolled fold that tests $A(\text{acc}, k)$ once every 64 elements (256 bytes / 4 cache lines)**.
   - **When saturation/zeroing happens early:** Stops streaming megabytes of memory immediately ($10\times$–$1000\times$ real wall-clock win on arbitrary slice data!).
   - **When it never triggers (adversarial worst case):** One branch per 64 elements ($\approx 1$–2 cycles per 64 words = $<1\%$ overhead, verified against the no-harm gate).

2. **Z3-Abduced Parameter Collapse Guards (for Maps & Loops):**
   Instead of hardcoding `k == 0`, `k == 1`, `k == !0`, ask Z3 to *abduce* cheap scalar predicates $P(k)$ (intervals, bitmasks, power-of-two) under which $f(d, s, k)$ collapses to:
   - **No-op** ($f \equiv d$, eliminating 100% of loads + stores): e.g., on `threshold` (`d.max(s.saturating_sub(k) >> 3)`), Z3 automatically discovers `k >= 0xFFFF_FFF8` makes the entire slice loop a 0-ns no-op after the length check.
   - **Constant fill (`memset`)** ($f \equiv c$, eliminating 100% of loads): e.g., `distance` at `k == 0` becomes `dst.fill(0)`, cutting DRAM traffic by $3\times$.
   - **Write-only transform** ($f$ independent of `d`, eliminating `dst` reads / Read-For-Ownership cache traffic): e.g., stock reconciliation `min(s, c) + s.saturating_sub(c) == s`, or generalized conditional dead-read guards.

### 3.2 Validating the Rust-to-Model Translation: Dual-Ended `rustc --emit=llvm-ir` Translation Validation

Codex proposed adding a typed Rust MIR extractor and cross-checking it with the `syn` scanner. Moving off `syn` is necessary, **but cross-checking two custom frontends still leaves both frontends — AND the entire Rust/AVX2 code generator (98.5% of wins!) — unvalidated.**

**Proposal:** Validate **both ends** directly against the LLVM IR emitted by `rustc` itself:
1. Compile the original Rust function (and the generated candidate) via `rustc -C opt-level=1 --emit=llvm-ir` (using minimal cleanup passes: `mem2reg`/SROA without destructive vectorization, OR directly extracting the lowered lane/guard/loop CFG).
2. Lift the LLVM IR of the original function's guard + lane body into SMT bit-vectors using either **Alive2** (poison/UB-aware) or a small, independent, audit-grade LLVM-IR-to-SMT lifter ($\approx 400$–600 LoC) covering the strict scalar/slice/intrinsic subset.
3. Discharge **two independent equivalence checks**:
   - **Frontend TV:** $\text{SMT}(\text{LLVM\_IR}_{\text{orig}}) \equiv \text{Model}_{\text{orig}}$ (with exact panic-condition equivalence: equal-length guard triggers *before* any write or early return). Because `rustc` has already performed full name resolution, type checking, macro expansion (`assert_eq!`), and trait/method resolution, shadowed `u32`, shadowed macros, operator overloads, and panic-order discrepancies are caught **automatically**.
   - **Backend TV:** $\text{SMT}(\text{LLVM\_IR}_{\text{cand}}) \equiv \text{Model}_{\text{cand}}$ (including vector lane semantics for AVX2 `_mm256_*` intrinsics lowered to LLVM vector IR!). This closes the 260/264 verification gap without writing AnTT proofs for every Rust kernel.
4. **Bonus Reuse:** Also run `rustc -C opt-level=3 --emit=llvm-ir` on the original function to check whether LLVM *already* closed a loop or simplified the expression before searching or emitting anything.

**Honest residual TCB:** `rustc` frontend-to-LLVM-IR lowering, LLVM machine-code lowering (unless Rattle/AnTT also checks the final ELF), the small LLVM-IR-to-SMT lifter, and Z3 itself. Crucially, the lifter must **reject** any IR relying on `nsw`/`nuw`/undef/poison shortcuts unless verified under Alive2's refinement semantics.

### 3.3 Stopping Regressions on Real Applications: Zero-Cost-Fallback Compilation + Bounded-I-Cache Tiering + Adversarial No-Harm Gate

To eliminate the 29 persistent losses, the 19-case repeatability churn, and the hidden real-app L1i/BTB cliff:

1. **Delete the 64-arm `fixed::<N>` runtime switch.** Replace it with:
   - **A single compact 3-tier runtime body** (scalar `0..8`, compact unrolled 256-bit `8..64`, main aligned/unrolled loop `>= 64`) capped at **$\le 1.5\text{ KiB}$ `.text` per kernel**;
   - **Compile-time `pub fn <name>_fixed<const N: usize>(...)`** ONLY for call sites where `N` is statically known (zero runtime branch, zero dispatch table);
   - **Zero-wrapper fallback:** If a kernel does not beat unmodified Rust under the strict gate, emit **no wrapper and no runtime dispatch** — keep the direct unmodified call.
   - **Zero-cost CPU gate:** Under `-C target-cpu=native` (or `#[cfg(target_feature = "avx2")]`), omit `is_x86_feature_detected!("avx2")` entirely; on portable builds, resolve once via ELF `IFUNC` or a cached function pointer at process/module init rather than per-call branching inside short wrappers.
2. **Adversarial Multi-Regime Promotion Gate ("No-Harm Invariant"):**
   Every promoted optimization must survive **three** independent checks on held-out inputs:
   - **Original 264-case fixed matrix** (preserved intact, never fused): track exact win/loss counts AND require **no catastrophic tail regression** (95% bootstrap lower confidence bound of paired speedup $\ge 0.97\times$ on every length, including `N = 1` and `N = 1,048,576`, unless explicitly marked compile-time-only).
   - **Adversarial mixed-regime workload:** Randomly interleaved lengths (uniform across short/medium/large + power-of-two±1), varying alignments, fresh runtime keys (mixing ordinary + sparse special keys), and an **I-cache / BTB stressor** (cycling across multiple kernels + dummy code pads between calls). Require **median $\ge 1.02\times$** and **5th-percentile paired speedup $\ge 0.98\times$**.
   - **Binary size cap:** Reject `.text` growth $> 1.5\text{ KiB}$ per function unless median speedup exceeds $1.50\times$.

---

## 4. Ranked Evaluation Matrix

| Rank | Initiative | Expected Benefit | Engineering Cost | Proof Risk | Falsifiable Experiment That Could Disprove It |
|---:|---|---|---|---|---|
| **1** | **4-Way Ablation + Adversarial Mixed-Regime Harness (PR 1)** | **Very High (Diagnostic/Strategic):** Immediately reveals how much of 160/264 is `fixed::<N>` vs algebra vs ASM, and exposes hidden I-cache/BTB regressions. | **Low** (3–4 days) | **None** (measurement & audit infrastructure) | Run the 4-way ablation + randomized mixed-size/cold-I-cache control on the existing 6 + 5 kernels; if `specialized_unrewritten` and `specialized_rewritten` are statistically indistinguishable AND mixed-size median drops $< 1.00\times$, the current specialization strategy is disproved. |
| **2** | **Dispatch Diet + Bounded-I-Cache Tiering + No-Harm Gate (PR 2)** | **High:** Directly targets the 29 persistent losses (especially 11/29 at `len=1`) and prevents real-app slowdowns. | **Low–Medium** (4–6 days) | **Low** (reuses existing lane/bounds proofs; guard order checked) | Re-run the exact 264 fixed + mixed-regime holdout. Disproved if persistent losses at `len=1` do not drop from 11 to $\le 1$, OR if removing the 64-arm switch loses $>25\%$ of repeatable wins on the mixed-regime workload. |
| **3** | **Dual-Ended `rustc --emit=llvm-ir` Translation Validation + MIR Frontend** | **Very High (Trust + Precision):** Closes the biggest TCB hole (syntax→model AND model→Rust/AVX2 for 98.5% of wins) AND acts as a post-LLVM work oracle. | **Medium–High** (2–3 weeks) | **Medium** (must model LLVM `poison`/`nsw`/`nuw`/aliasing conservatively; false negatives acceptable, false positives fatal) | Construct a 12-case adversarial mutation suite (shadowed `u32`, shadowed `assert_eq!`, reversed panic order, signed/unsigned AVX2 intrinsic bug, UB-triggering shift). Disproved if **any** unsound mutation passes validation or $>20\%$ of valid clean kernels fail to validate. |
| **4** | **SMT Absorbing-State Short-Circuiting + Z3-Abduced Collapse Guards** | **Very High (Real Work Removal):** Delivers genuine $2\times$–$1000\times$ wins on arbitrary memory slices, not 10% micro-tweaks. | **Medium** (2 weeks) | **Low–Medium** (small $\forall x$ fixed-point proof; must prove zero skipped panics/effects) | Benchmark 8 real-world-shaped reductions/maps across 3 data distributions: early-absorbing (1%, 10% prefix), late-absorbing (50%), and **never-absorbing** (worst case). Disproved if never-absorbing regresses $>2\%$ OR early-absorbing fails to beat LLVM `-O3` by $\ge 2\times$. |
| **5** | **E-Graphs (`egg`/`egglog`) + CEGIS + Post-LLVM Cost Filter** | **Medium–High:** Finds deeper algebraic & memory-traffic rewrites (dead-load, factoring) missed by bounded enumeration, while stopping zero-gain rewrites (`blend`, `triangular`). | **Medium** (2 weeks) | **Low** (e-graph only *proposes*; Z3 + LLVM-IR TV still verifies every accepted rewrite) | Under equal wall-clock search budget, run against the current bounded enumerator on a 20-kernel corpus (10 hand-crafted + 10 extracted from real Rust crates). Disproved if it discovers 0 new verified kernels that beat native `rustc -O3` by $\ge 1.15\times$ on holdout. |
| **6** | **Generalized Recurrence Lifting (Polynomial Binomials + $O(\log n)$ Modular Affine Matrix Power)** | **Medium (Niche-High):** Extends loop elimination beyond affine sums to polynomial sums and linear congruential / hash-step recurrences over $\mathbb{Z}/2^{32}\mathbb{Z}$. | **Medium** (1.5–2 weeks) | **Medium** (overflow/carry hazards in division by $k!$ mod $2^{32}$ require exact 2-adic / bit-exact induction proofs) | Test on 10 scalar recurrence kernels (5 LLVM closes, 5 LLVM misses). Disproved if the post-LLVM oracle fails to skip the 5 LLVM-closed controls OR if Z3 induction times out on degree $\le 3$ / matrix-power lemmas. |
| **7** | **Portable Scalar / AArch64 NEON + Real-Crate Corpus & Cargo Integration** | **High (Adoption):** Proves utility outside toy synthetic benchmarks and x86-only Linux hosts. | **High** (3–4 weeks) | **Low** (target-specific claims kept strictly separated; rollback on regression) | Run end-to-end on 5–10 open-source Rust crates (image, DSP, hashing, compression) using their own upstream test + benchmark suites. Disproved if $<2$ crates achieve a repeatable whole-benchmark win ($\ge 1.05\times$) without regressions. |

---

## 5. Ambitious 90-Day Roadmap & Longer Research Direction

### 90-Day Execution Plan (6 Two-Week Milestones)

| Weeks | Milestone | Key Deliverables | Falsifiable Exit Gate |
|---|---|---|---|
| **1–2** | **Honest Baseline, Ablation & Dispatch Diet (PR 1 + PR 2)** | 4-way paired ablation harness; adversarial mixed-size/cold-I-cache suite; i9-14900K desktop baseline; delete 64-arm jump table; add compile-time `const N` entry points & No-Harm Gate. | Preserve original 264 matrix; cut persistent `len=1` losses from 11 to $\le 1$; mixed-regime 5th-percentile $\ge 0.98\times$ and `.text` growth $\le 1.5\text{ KiB}$/kernel. |
| **3–4** | **Closing the TCB: MIR Extraction + Dual-Ended LLVM-IR TV** | Narrow `rustc` MIR extractor + `rustc --emit=llvm-ir` frontend/backend validator (Alive2 or conservative SMT lifter) + post-LLVM work-remaining filter. | 12/12 adversarial semantic traps rejected with counterexamples; 100% of accepted Rust/AVX2 kernels pass Backend TV; `triangular` & `affine` automatically skipped as already LLVM-closed. |
| **5–6** | **E-Graphs + CEGIS + Z3-Abduced Collapse Guards** | `egg`/`egglog` rewrite explorer fed by Z3 counterexamples; automatic synthesis of collapse predicates $P(k)$ (no-op, `memset`, write-only `memcpy`, shift-reduction). | Under equal budget, discover $\ge 3$ new work-eliminating rewrites missed by old search, each independently proved and winning $\ge 1.25\times$ on holdout. |
| **7–8** | **Absorbing-State Short-Circuiting & Generalized Recurrences** | SMT fixed-point discovery + 64-element chunked early-exit codegen for reductions; degree-$\le 3$ binomial sums & $O(\log n)$ affine modular recurrences. | Early-absorbing slice folds win $\ge 3\times$ vs LLVM `-O3` while never-absorbing worst-case stays $\ge 0.98\times$; every formula passes base+step Z3 induction with negative overflow tests failing. |
| **9–10** | **Real-World Rust Crate Audit & Target Portability** | Scan 5–10 real Rust crates (`image`, `crc32fast`/`adler`, DSP, compression, physics); add portable scalar + AArch64 NEON backend (measured on real ARM hardware only). | Publish full hit-rate, false-positive, compile-time, binary-size, and whole-app speedup ledger (including zero-win crates); keep x86 and ARM evidence strictly separate. |
| **11–12** | **Opt-In `cargo pare` Release, Proof Cache & Rollback** | Content-addressed proof cache, reproducible `pare.lock.json`, `cargo pare audit` zero-exec verifier, automatic rollback on holdout regression, and public benchmark dossier. | Reproduce $\ge 2$ whole-application wins on fresh held-out inputs with 0 silent edits, 0 unverified paths, and 100% offline audit reproducibility. |

### Longer Research Direction (6–18 Months): Rust-Encapsulated Proof-Carrying Incrementalization

Codex's handoff sketched a compelling longer bet: letting an untrusted model/search engine propose whole-algorithm changes (like summarizing repeated scans into sufficient statistics), checked by a small verifier, while noting that *"an algebraic identity alone cannot authorize caching across mutations."*

**The deeper architectural breakthrough is to exploit Rust's borrow checker (`&mut self` encapsulation) as the mutation-soundness boundary:**
- In C/C++, proving that cached sufficient statistics stay valid across mutations requires global whole-program alias analysis (nearly intractable).
- In Rust, if a data structure owns a private `Vec<u32>` inside a sealed module/struct `S`, **the Rust type system guarantees that no external code can mutate that buffer without calling one of `S`'s `&mut self` methods** (barring `unsafe` / interior mutability, which the extractor strictly forbids).
- Therefore, an untrusted LLM or synthesis engine can propose a **whole representation upgrade** — e.g., replacing an $O(N)$ repeated range-sum / sliding-min / threshold-count / prefix-XOR scan over `S` with an incrementally maintained summary (running aggregate, prefix array, Fenwick tree, or monotone deque) — **paired with a relational abstraction invariant** $I(S_{\text{orig}}, S_{\text{opt}})$.
- A small independent SMT/Verus/Lean checker only has to prove **local method-by-method simulation** across the sealed struct's constructors, `&mut self` mutators, and `&self` queries:
  1. **Init:** $I(S_{\text{orig}}^0, S_{\text{opt}}^0)$
  2. **Every mutator $m$:** $I(s, s') \implies I(m_{\text{orig}}(s), m_{\text{opt}}(s'))$
  3. **Every query $q$:** $I(s, s') \implies q_{\text{orig}}(s) = q_{\text{opt}}(s')$
- That turns Rust's ownership model into a **scalable, compositional proof-carrying algorithmic optimizer** — transforming $O(N \cdot Q)$ workloads into $O(N + Q \log N)$ or $O(N + Q)$ with mathematically airtight mutation safety and zero global alias analysis.

---

## 6. Detailed Design of the First Two Pull Requests

> [!IMPORTANT]
> Both PRs keep the **original 264 single-call benchmark matrix intact, unmodified, and strictly separate from fusion**, preserve the native `rustc -C opt-level=3 -C target-cpu=native` baseline, and publish all regressions beside wins.

---

### PR 1 — Attribution Ablation, Adversarial Controls & Zero-Execution Audit Schema

**Goal:** Answer the single most important empirical question before changing codegen: *how much of the 160/264 result comes from algebraic rewriting vs `fixed::<N>` specialization vs Rattle assembly vs hot-I-cache microbenchmark effects?*

#### 1. Concrete Interfaces

**CLI extension (preserving existing commands & defaults):**
```sh
cargo simd-superopt <source> --against-source --ablate \
    --mixed-control --bootstrap 2000 --sizes ... --layouts ... --out <dir>

cargo simd-superopt --audit <dir> --source <source> --strict-schema
```

**Canonical `CandidateRecord` JSON schema (`candidate_record.v1.json`):**
```json
{
  "schema_version": "1.0.0",
  "kernel_id": "string",
  "source_digest_sha256": "hex64",
  "normalized_expr_orig": "string",
  "normalized_expr_cand": "string",
  "guard_predicate": "true | eq(k,0) | ...",
  "assumptions": ["disjoint_slices", "equal_len_checked_before_write", "avx2"],
  "target_triple": "x86_64-unknown-linux-gnu",
  "target_cpu_flags": ["avx2", "fma", "bmi2"],
  "arm_kind": "native_orig | specialized_unrewritten | specialized_rewritten | rattle_scheduled | full_dispatch",
  "proof_status": "proved_z3 | proved_z3_and_antt | control_unmodified | rejected",
  "proof_time_ms": 14.2,
  "timing_phase": "train | validate | holdout_fixed | holdout_mixed",
  "text_size_bytes": 412,
  "code_digest_sha256": "hex64",
  "metrics": {
    "median_ns_native": 18.4,
    "median_ns_candidate": 16.1,
    "median_paired_speedup": 1.143,
    "speedup_ci95_low": 1.112,
    "speedup_ci95_high": 1.174,
    "p05_paired_speedup": 1.041,
    "pairs_won": 11,
    "pairs_total": 12,
    "repetitions_per_sample": 50000
  }
}
```

**Ablation Harness Entry Points (generated Rust benchmark driver):**
- `bench_arm_native_orig(dst, src, k)` — unmodified source function (compiled with `-C opt-level=3 -C target-cpu=native`, `#[inline(never)]`)
- `bench_arm_spec_unrewritten(dst, src, k)` — specialization machinery applied to the **original unrewritten** expression
- `bench_arm_spec_rewritten(dst, src, k)` — identical specialization machinery applied to the **Z3-proved rewritten** expression
- `bench_arm_rattle_scheduled(dst, src, k)` — optional Rattle/AnTT assembly when supported
- `bench_arm_full_dispatch(dst, src, k)` — complete per-call dispatcher entry point

All five arms run in **paired interleaved order** (randomized per-pair A/B execution order recorded in the audit log, matching lengths, alignments, and freshly seeded inputs, separate from the training seed).

#### 2. Adversarial Mixed-Regime Control (`--mixed-control`)
In addition to the intact 264-case fixed matrix:
- Generate a deterministic held-out schedule of 2,048 calls drawing `(kernel, length, offset_pair, key_class)` unpredictably:
  - Lengths drawn from `[1, 2, 3, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 257, 513, 1024, 4096, 16384, 65536]` (including **unseen lengths** absent from the training matrix!).
  - Keys drawn as 85% random ordinary `u32`, 5% `0`, 5% `1`, 5% `u32::MAX`.
  - Optional I-cache pressure mode interleaving calls across all kernels + a 64 KiB read-only instruction pad between batches so BTB/L1i warming cannot mask jump-table bloat.
- Emit a separate `mixed_control/summary.csv` and `ablation/summary.csv` (never merged into the original 264-case summary).

#### 3. Required Tests & Negative Mutation Controls
1. **Zero-exec audit enforcement:** Auditor runs with subprocess execution of archived workers disabled/asserted unreachable and deterministically reconstructs the frozen policy solely from `train`/`validate` records + digests.
2. **Six mandatory negative controls** (each must exit non-zero at its named check):
   - Mutate `guard_predicate` in a record → fails proof/guard digest check.
   - Mutate `normalized_expr_cand` → fails Z3 re-check.
   - Permute paired sample order / inject duplicate timestamps → fails pairing integrity check.
   - Flip 1 byte in compiled benchmark binary `.text` (for Rattle/code digest) → fails binary digest check.
   - Edit frozen policy choice after holdout → fails policy provenance check.
   - Attempt to leak holdout data into policy selection → unit test asserts train/validate-only input boundary.

#### 4. Explicit Stopping Conditions for PR 1
- **Accept & merge PR 1 when:** All 6 negative controls fail as intended; existing 264-case command runs unchanged and matches the prior reporting format; desktop baseline on the i9-14900K is recorded across two independent fresh-input runs (`primary` and `repeat`) with full 4-way ablation + mixed-control tables published (including all regressions).
- **Diagnostic pivot trigger (feeds directly into PR 2):**
  - If ablation shows that `specialized_unrewritten` accounts for $>80\%$ of the 264-case wins AND `mixed_control` shows median speedup $< 1.00\times$ or 5th-percentile $< 0.90\times$, **explicitly log that finding in the decision record** and immediately prioritize deleting the 64-arm jump table in PR 2 rather than adding more `fixed::<N>` arms.
- **Abort / fix harness first if:** Same-binary repeat variance causes $>15\%$ of the 264 cases to flip sign between two back-to-back runs on the pinned i9-14900K P-core (in which case fix CPU pinning via `taskset` on a single P-core before trusting any measurements).

---

### PR 2 — Zero-Cost-Fallback Dispatch Diet, Const-Generic Entry Points & No-Harm Gate

**Goal:** Eliminate the 29 persistent losses (starting with the 11 `len=1` losses and 64-word/large-buffer regressions), stop I-cache bloat, and ensure the emitted code is safe to adopt in real Rust applications.

#### 1. Concrete Interfaces

**Generated Rust module API (preserving the standard slice signature):**
```rust
/// Normal slice API — bounded-I-cache compact entry point (<= 1.5 KiB .text).
/// If tuning selects unmodified Rust for all regimes, this compiles directly
/// to a `#[inline(always)]` passthrough to the original function (zero wrapper tax).
pub fn apply(dst: &mut [u32], src: &[u32], k: u32);

/// Compile-time length-specialized entry point for call sites with known N.
/// Zero runtime dispatch table; LLVM folds loops & tails at compile time.
#[inline(always)]
pub fn apply_fixed<const N: usize>(dst: &mut [u32; N], src: &[u32; N], k: u32);

/// Compile-time key-specialized entry point for call sites with constant key K.
/// Unlocks proved algebraic collapse (no-op / memset / write-only copy / shifts)
/// with zero runtime branch.
#[inline(always)]
pub fn apply_const_key<const K: u32>(dst: &mut [u32], src: &[u32]);
```

**Codegen & Policy CLI Flags:**
```sh
cargo simd-superopt <source> --against-source --tune \
    --max-text-bytes 1536 \
    --no-harm-p05 0.98 \
    --no-harm-fixed-lcb 0.97 \
    --dispatch-mode compact-tiered   # vs legacy-64arm (retained as ablation control!)
```

**Core Internal Implementation Changes:**
1. **Replace the 64-arm `match dst.len()` jump table** in `apply` with a **3-tier compact lowering** (`0..8` inline scalar/128-bit, `8..64` compact 256-bit unrolled + masked/overlapping-vector tail without reading out-of-bounds, `>= 64` streaming 4×256-bit main loop + single overlapping tail load/store when `len >= 8`!).
   - *Key micro-optimization for `N = 9..63` and `N = 64`:* A single **overlapping unaligned 256-bit tail** (compute the last 8 elements at `len - 8` for pure pointwise `dst[i] = f(dst[i], src[i], k)` **only when proven idempotent on overlap OR computed before storing the penultimate vector!** Wait — careful! If `dst[i]` is read AND written in-place, overlapping a *write* to `dst[len-8..len]` after already writing `dst[j..j+8]` would **re-read mutated `dst` elements** and corrupt the result! The safe, standard SIMD trick is: **load the final overlapping tail vector from `dst[len-8..]` and `src[len-8..]` into a register BEFORE the penultimate store, OR use masked/128+scalar cleanup!**). Enforcing Z3/Backend-TV on the exact tail code prevents this exact class of subtle SIMD corruption bug!
2. **Eliminate per-call CPU-feature check on native targets:** Use `#[cfg(target_feature = "avx2")]` at compile time when AVX2 is enabled statically; use a one-time atomic/IFUNC init only for portable builds.
3. **Zero-cost passthrough:** When the cost/tuning model keeps original Rust (e.g., `N = 1` or bandwidth-bound `N >= 65536` with no eliminated load/store), emit direct untouched passthrough — never count a fallback as a win.
4. **Enforce strict guard-before-write:** Every special-key shortcut (`k == 0`, `k == !0`, or Z3-abduced guard) MUST execute `assert_eq!(dst.len(), src.len())` *before* returning early or filling/copying.

#### 2. Required Tests
- **Edge-case & safety suite:** `len = 0`, `1`, `2..17`, `31`, `32`, `33`, `63`, `64`, `65`, `127`, `128`, `129`, `257`; non-canonical parameter order (`(src, dst)`, `(k, dst, src)`); single-slice in-place transforms; length-mismatch panic test **specifically under every special-key shortcut** (`k == 0`, `k == 1`, `k == !0`, verifying panic occurs and 0 bytes of `dst` are modified); canary/guard-page out-of-bounds checks; non-AVX2 portable fallback path.
- **Widened-oracle differential test:** Compare `apply`, `apply_fixed::<N>`, and `apply_const_key::<K>` against a `u64`-widened reference across random + adversarial corner values (`0`, `1`, `u32::MAX`, `u32::MAX - 1`, `0x8000_0000`, `1234567`).
- **Code-size assertion:** Parse ELF `.text` symbol sizes via `nm`/`objdump` and assert `compact-tiered` symbol size $\le 1536$ bytes.

#### 3. Benchmark Controls
- **Control A (intact):** Original 264-case fixed matrix (primary + independent fresh-input repeat), reporting: won-both, lost-both, worst single-case LCB, and median speedup.
- **Control B (new):** `compact-tiered` vs `legacy-64arm` vs `native_orig` on the **adversarial mixed-regime + cold-I-cache control** from PR 1.
- **Control C (const-generic):** Call-site-known `apply_fixed::<N>` and `apply_const_key::<K>` vs unmodified Rust with identical call-site constant `N` / `K` (ensuring LLVM also gets to see the constant on the baseline side — **fair comparison**, never pitting a const-generic candidate against a runtime-length `#[inline(never)]` baseline!).

#### 4. Explicit Stopping Conditions for PR 2
- **Accept & merge PR 2 when ALL hold:**
  1. Persistent losses on the 264-case matrix at `len = 1` drop from **11 to $\le 1$** (and zero persistent losses below `0.97×` LCB at `len = 1`).
  2. Total persistent losses (`lost both`) on the 264-case matrix drop by **$\ge 50\%$** (from 29 to $\le 14$) without any fallback counted as a win.
  3. On the adversarial mixed-regime control, `compact-tiered` achieves **5th-percentile paired speedup $\ge 0.98\times$** AND beats `legacy-64arm` on both `.text` size ($\le 1.5\text{ KiB}$/kernel) and mixed-regime tail latency.
  4. All safety, panic-before-write, guard-page, and widened-oracle tests pass.
- **Stop & reconsider if:** Removing the 64-arm jump table drops repeatable fixed-matrix wins below 90/264 *without* improving mixed-regime performance — in that case, publish the negative result honestly, keep the original Rust untouched for runtime-length single calls on irreducible kernels, and pivot immediately to Weeks 3–8 (LLVM-IR Translation Validation + genuine work-eliminating rewrites: collapse guards, absorbing-state early exit, and generalized recurrences), where speedups come from **eliminating work** rather than out-branching LLVM.

# ADR-0001: Pare — Proof-Guided Work-Eliminating Compiler with Verified Rattle Machine Code

- **Date:** 2026-12-20
- **Status:** Accepted
- **Authors:** Micah (owner), Gemini Neon (independent review & lead architect), GPT-6.3 Astra (`xhigh`, co-architect)
- **Base snapshot:** `simd-bridge` commit `04b9a66` (pinned Rattle `3237c1496bb7566637d2bacf51c67d8c984d4e56`)

## Decision

1. **Product identity & CLI:** Adopt **Pare** (`cargo pare` with 5 trust-boundary verbs: `find`, `derive`, `measure`, `emit`, `audit`). Preserve all existing `cargo simd-*` aliases and the original 264 single-call matrix intact and strictly separate from fusion.
2. **Reframe the 264 single-call matrix:** Keep the 264-case suite as an honest calibration ceiling and strict zero-regression gate rather than overfitting to hit 264/264 on irreducible bandwidth-bound or 1-word kernels.
3. **Close the Inverted Trust Cone:**
   - Add **dual-ended `rustc --emit=llvm-ir` translation validation** (`LLVM_IR(orig) == Model(orig)` and `LLVM_IR(cand) == Model(cand)`) plus a **post-LLVM work-remaining oracle** so we never emit rewrites LLVM `-O3` already closed.
   - Expand **Rattle + Dual AnTT (`antt` + `antt-core`) ELF binary verification** beyond simple maps to genuinely work-eliminating transformations traditional compilers cannot synthesize or prove:
     - Superoptimized & write-only (dead-load-eliminated) AVX2 map kernels with microarchitectural scheduling tuned on the Intel Core i9-14900K.
     - **SMT-discovered absorbing-state early-exit AVX2 reductions** (`vpcmpeqd` + `vpmovmskb` + `jnz` + `vextracti128` + `vpshufd` horizontal fold) verified down to exact linked ELF bytes.
     - **Closed-form polynomial modular sums and $O(\log n)$ affine modular recurrences** compiled directly into AnTT-verified x86-64 machine code.
4. **Stop real-application regressions:**
   - Implement PR 1 (4-way paired ablation, adversarial mixed-size/mixed-key/cold-I-cache control, `CandidateRecord` schema, 6 mandatory negative mutation controls, zero-exec offline audit).
   - Implement PR 2 (dispatch diet removing 64-arm jump-table bloat, compact `.text`-capped tiering, compile-time `apply_fixed::<N>` / `apply_const_key::<K>`, zero-cost passthrough, and adversarial No-Harm Gate).
5. **Measure-Fix-Verify discipline:** Every claim is backed by pinned single-P-core Intel Core i9-14900K measurements (primary + fresh-input repeat + adversarial mixed control) against `-C opt-level=3 -C target-cpu=native` Rust. Every negative result and remaining loss is published beside wins.

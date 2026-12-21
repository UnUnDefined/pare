"""Pare Anthropic `x86-model` Deep Formalization Engine (`axioms: none`, `holes: 0`).

Wave-2 integration package for Fable (`pare_x86opt`) and Astra (`pare_x86_loopsynth`):
1. `bitwise_prover`: Reflective bitwise & effect-tree AnTT proof engine closing 77/77
   previously refused Train-50 obligations (165/165 rewrites) with `axioms: none`.
2. `loop_theorem`: Parametric arbitrary-length (`∀ n : Nat`) inductive machine-code
   loop theorem generator directly over `X86` (`decodeBytes` + `Instr.dispatch`).
   `full_theorem`: the whole-function theorem for `synth_adx_add_carry(unroll=8)`, all 250
   bytes from entry to `ret`, at any load address (`docs/tierA_adx_add_carry_theorem.md`).
3. `isa_miner`: Full Raptor-Lake (i9-14900K) formal ISA catalog (`GFNI`, `VPCLMULQDQ`,
   `AVX-VNNI`, `VAES`, `SHA-NI`, `BMI1`, `BMI2`, `ADX`, `MOVBE`, `FMA/POPCNT/LZCNT/CRC32`)
   with zero-axiom AnTT capability/equivalence theorems, `uiCA -arch RKL`, and native benchmarks.
"""

from .antt_runner import (
    AnTTCheckResult,
    available,
    clean_package_artifacts,
    parse_antt_verdicts,
    populate_isolated_cache,
    run_antt_project,
)
from .bitwise_prover import (
    ADVERSARIAL_FALSE_TRAPS,
    POSITIVE_CONTROL_JOB,
    BitwiseCertResult,
    RewriteJob,
    certify_batch,
    certify_rewrite,
    load_refused_x86opt_jobs,
    replay_x86opt_refused,
    verify_adversarial_traps,
    verify_bitwise_library,
)
from .full_theorem import (
    FullCertResult,
    KernelTrap,
    certify_adx_add_carry_full,
    check_trap,
    kernel_layout,
    kernel_traps,
    verify_layout_matches_loopsynth,
)
from .isa_miner import (
    IsaGemEntry,
    IsaTheoremsResult,
    benchmark_host_raptor_lake_native,
    benchmark_raptor_lake_uica,
    detect_host_cpuinfo_flags,
    mine_x86_model_raptor_lake_catalog,
    run_full_isa_mining_report,
    verify_raptor_lake_theorems,
)
from .loop_theorem import (
    LoopCertResult,
    LoopCertSpec,
    adx_add_carry_loop8_spec,
    adx_add_carry_tail_spec,
    certify_all_loopsynth_kernels,
    certify_inductive_loop,
    mutated_sub_clobbers_cf_trap_spec,
    mutated_wrong_stride_trap_spec,
    verify_loop_prelude,
    verify_specs_match_loopsynth,
)

__all__ = [
    # AnTT runner
    "AnTTCheckResult",
    "available",
    "parse_antt_verdicts",
    "populate_isolated_cache",
    "clean_package_artifacts",
    "run_antt_project",
    # Deliverable 1: Bitwise & Memory ProgEq Prover
    "ADVERSARIAL_FALSE_TRAPS",
    "POSITIVE_CONTROL_JOB",
    "RewriteJob",
    "BitwiseCertResult",
    "verify_bitwise_library",
    "certify_rewrite",
    "certify_batch",
    "load_refused_x86opt_jobs",
    "replay_x86opt_refused",
    "verify_adversarial_traps",
    # Deliverable 2: Arbitrary-Length (∀ n : Nat) Inductive Loop Theorem Engine
    "LoopCertSpec",
    "LoopCertResult",
    "adx_add_carry_tail_spec",
    "adx_add_carry_loop8_spec",
    "mutated_sub_clobbers_cf_trap_spec",
    "mutated_wrong_stride_trap_spec",
    "verify_loop_prelude",
    "verify_specs_match_loopsynth",
    "certify_inductive_loop",
    "certify_all_loopsynth_kernels",
    # Whole-function theorem for `synth_adx_add_carry(unroll=8)` (250 / 250 bytes)
    "FullCertResult",
    "KernelTrap",
    "kernel_layout",
    "verify_layout_matches_loopsynth",
    "certify_adx_add_carry_full",
    "kernel_traps",
    "check_trap",
    # Deliverable 3: Full Raptor-Lake Formal ISA Mining Engine
    "IsaGemEntry",
    "IsaTheoremsResult",
    "detect_host_cpuinfo_flags",
    "mine_x86_model_raptor_lake_catalog",
    "verify_raptor_lake_theorems",
    "benchmark_raptor_lake_uica",
    "benchmark_host_raptor_lake_native",
    "run_full_isa_mining_report",
]

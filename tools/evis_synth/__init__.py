"""Experimental SAT-guided synthesis prototypes powered by Lee's `pare-bv-sat`.

Self-contained research package (new files only) evaluating three SAT synthesis
directions for Eviscerate:
  1. `exotic_isa_cegis`: Exotic x86-64 ISA CEGIS synthesizer
     (GFNI vgf2p8affineqb, BMI2 pdep/pext/bzhi, PCLMULQDQ, VPSHUFB biclique).
  2. `ackermann_abduce`: Bounded-memory pure-QF_BV Ackermannizer +
     incremental abductive guard synthesis for Layer-1 loop contracts.
  3. `corpus_audit`: Empirical ROI audit across open Dev-84, Val-Fresh v3,
     and `pare-bv-sat` source loops.
"""

from .lee_client import (
    DualVerifyResult,
    LeeClient,
    SoundnessError,
    dual_verify_smt2,
    find_pare_bv_sat,
    solve_bitwuzla,
    solve_z3,
)

__all__ = [
    "DualVerifyResult",
    "LeeClient",
    "SoundnessError",
    "dual_verify_smt2",
    "find_pare_bv_sat",
    "solve_bitwuzla",
    "solve_z3",
]

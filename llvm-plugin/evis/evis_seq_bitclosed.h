// evis_seq_bitclosed.h - Engine B, kind seq_bitclosed: formally verified closed-form bit-manipulation loops.
//
// Two general, mathematically closed-form bit-manipulation loop families (32-bit and 64-bit):
//   1. Select (`pdep` / `tzcnt`, requires +bmi2 +bmi):
//        select_blsr_mask   iterative lowest-set-bit clearing `x &= x - 1` (or `x ^= x & -x`) for `r` steps -> `pdep(~0 << r, x)`
//        select_bitscan     bit-by-bit scan counting matching bits up to rank `r` -> `tzcnt(pdep(1 << r, x))`
//   2. Unary prefix (`lzcnt` / `tzcnt`, requires +lzcnt for leading / +bmi for trailing):
//        unary_{l1,l0,t1,t0}      word-shifting unary prefix count & residual word with shift-by-width guard
//        unary_idx_{l1,l0,t1,t0}  indexed bit-cursor unary prefix count with optional refill/EOF fallback
//
// Post-merge wiring into evis_seq.cpp, evis_plan.cpp, build_evis.sh, plan_schema.py, types.py, and evis_opt/seq.py
// is documented in docs/w4_bitclosed_report.md.
#ifndef EVIS_SEQ_BITCLOSED_H
#define EVIS_SEQ_BITCLOSED_H

#include "evis_seq.h"

namespace evis::seq {

inline constexpr const char kBitclosedKind[] = "seq_bitclosed";

namespace detail {
// Appends one JSON line per candidate (or refused near-candidate) loop to <OutDir>/bitclosed.jsonl.
void surveyBitclosed(llvm::Function &F, llvm::StringRef Print, llvm::StringRef OutDir);
// Lowers one proved seq_bitclosed plan entry. Returns true iff IR was rewritten.
bool lowerBitclosed(LoopSite &S);
// Emits standalone IR kernel functions `evis_seq_bitclosed_*` for llc + SMT + x86-model verification.
void emitBitclosedKernels(llvm::Module &M);
} // namespace detail

// Public wrappers matching evis_seq.h naming.
void surveyBitclosedFunction(llvm::Function &F, llvm::StringRef Print, llvm::StringRef OutDir);
bool lowerBitclosedLoop(LoopSite &S);
void emitBitclosedKernels(llvm::Module &M);

// Parameter schema check for kind "seq_bitclosed" (null if valid, else diagnostic string).
const char *badBitclosedParams(const llvm::json::Object &P);

} // namespace evis::seq

#endif // EVIS_SEQ_BITCLOSED_H

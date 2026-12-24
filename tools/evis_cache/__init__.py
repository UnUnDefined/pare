"""Answers and proofs that all worktrees of this user share, signed and checked every time they are read.

  config          where they are, how they are turned off, the key, which solvers
  canon_smt2      one way to write an SMT-LIB2 text
  smt_cache       what both solvers said about a text. Found by the text alone, so no edit of our own code makes it wrong or loses it
  artifact_cache  results of whole proofs, found by what the caller says they depend on

EVIS_NO_PROOF_CACHE=1 turns all of it off.
"""
from .types import CacheStats, SmtCacheHit  # noqa: F401

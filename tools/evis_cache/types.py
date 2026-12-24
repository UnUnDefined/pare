"""What the caches hand out. Nothing here can be changed after it was made."""
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class SmtCacheHit:
    """One question that both solvers gave the same definite answer to. The costs are those of the run that asked them."""
    key: str
    bz_res: str
    z3_res: str
    bz_ms: float
    z3_ms: float
    note: object = None  # what the caller put next to it, as JSON values

    @property
    def ms(self):
        return self.bz_ms + self.z3_ms


@dataclass(frozen=True, slots=True)
class CacheStats:
    """Counts of one process, since it started or since the cache was opened."""
    hits: int = 0
    misses: int = 0
    stored: int = 0
    refused: int = 0  # answers that are not kept: unknown, a disagreement, a text that is not understood
    rejected: int = 0  # entries that did not pass the checks when they were read
    conflicts: int = 0  # the same question with another answer than before. Both are thrown away
    errors: int = 0  # the file could not be read or written. The work goes on without it

    @property
    def asked(self):
        return self.hits + self.misses

    @property
    def hit_rate(self):
        return self.hits / self.asked if self.asked else 0.0

"""Canonical QF_BV loop specifications for general symbolic x86-64 vector synthesis.

Zero hardcoded crate names, function names, or fixed byte predicates: every
predicate is represented as an exact 256-bit truth table over all 256 byte
values (0..255), and every pure byte transform is represented as an exact
256-entry byte map (0..255 -> 0..255).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
from typing import Callable, Optional, Tuple


ALL_256_MASK = (1 << 256) - 1
LOW_128_MASK = (1 << 128) - 1
HIGH_128_MASK = ALL_256_MASK ^ LOW_128_MASK


@dataclass(frozen=True)
class BytePredicate:
    """Exact 256-bit boolean predicate ``P: BV8 -> Bool`` over ALL 256 bytes."""

    bits256: int

    def __post_init__(self) -> None:
        if not isinstance(self.bits256, int) or not (0 <= self.bits256 <= ALL_256_MASK):
            raise ValueError("bits256 must be an unsigned 256-bit integer")

    def eval_byte(self, b: int) -> bool:
        return bool((self.bits256 >> (b & 0xFF)) & 1)

    def complement(self) -> "BytePredicate":
        return BytePredicate(self.bits256 ^ ALL_256_MASK)

    @property
    def low_128(self) -> int:
        return self.bits256 & LOW_128_MASK

    @property
    def high_128(self) -> int:
        return (self.bits256 >> 128) & LOW_128_MASK

    def is_uniform_high(self) -> bool:
        hi = self.high_128
        return hi == 0 or hi == LOW_128_MASK

    def is_constant(self) -> bool:
        return self.bits256 == 0 or self.bits256 == ALL_256_MASK

    def popcount(self) -> int:
        return self.bits256.bit_count()

    def matching_bytes(self) -> Tuple[int, ...]:
        return tuple(b for b in range(256) if (self.bits256 >> b) & 1)

    def to_lut256(self) -> bytes:
        return bytes(1 if ((self.bits256 >> b) & 1) else 0 for b in range(256))

    def digest(self) -> str:
        return hashlib.sha256(self.bits256.to_bytes(32, "little")).hexdigest()[:16]

    @classmethod
    def from_callable(cls, fn: Callable[[int], bool]) -> "BytePredicate":
        bits = 0
        for b in range(256):
            if fn(b):
                bits |= 1 << b
        return cls(bits256=bits)

    @classmethod
    def from_bytes(cls, matching: Tuple[int, ...] | list[int] | set[int]) -> "BytePredicate":
        bits = 0
        for b in matching:
            bits |= 1 << (b & 0xFF)
        return cls(bits256=bits)


@dataclass(frozen=True)
class ByteTransform:
    """Exact 256-entry pure byte transform ``T: BV8 -> BV8``."""

    table: Tuple[int, ...]

    def __post_init__(self) -> None:
        if len(self.table) != 256:
            raise ValueError(f"ByteTransform table must have 256 entries, got {len(self.table)}")
        if any(not isinstance(v, int) or not (0 <= v <= 255) for v in self.table):
            raise ValueError("ByteTransform entries must be integers in 0..255")

    def eval_byte(self, b: int) -> int:
        return self.table[b & 0xFF]

    def is_identity(self) -> bool:
        return all(self.table[b] == b for b in range(256))

    def is_constant(self) -> Optional[int]:
        v0 = self.table[0]
        return v0 if all(v == v0 for v in self.table) else None

    def to_bytes(self) -> bytes:
        return bytes(self.table)

    def digest(self) -> str:
        return hashlib.sha256(self.to_bytes()).hexdigest()[:16]

    @classmethod
    def identity(cls) -> "ByteTransform":
        return cls(tuple(range(256)))

    @classmethod
    def from_callable(cls, fn: Callable[[int], int]) -> "ByteTransform":
        return cls(tuple(int(fn(b)) & 0xFF for b in range(256)))


VALID_LOOP_KINDS = (
    "scan_until",
    "all_match",
    "count_match",
    "scan_and_copy",
    "lane_map",
    "lane_reduce",
)


@dataclass(frozen=True)
class LoopSpec:
    """Canonical lifted specification of an inner byte loop.

    Semantics by ``kind``:
      - ``scan_until``: returns smallest ``i in 0..len`` where ``predicate(src[i])``
        is True, else ``len``. (When ``param_kind == "eq_byte"``, ``src[i] == param``;
        when ``param_kind == "ne_byte"``, ``src[i] != param``.)
      - ``all_match``: returns ``1`` iff ``predicate(src[i])`` is True for all
        ``i in 0..len``, else ``0``.
      - ``count_match``: returns ``sum_{i=0..len-1} (1 if predicate(src[i]) else 0)``
        as ``u64``.
      - ``scan_and_copy``: ``i = 0; while i < len { b = src[i]; if predicate(b) break;
        dst[i] = transform(b); i += 1; } return i``.
      - ``lane_map``: ``for i in 0..len { dst[i] = transform(src[i]); }``.
      - ``lane_reduce``: ``acc = init; for i in 0..len { acc = reduce_op(acc, transform(src[i])); }``.
    """

    kind: str
    predicate: Optional[BytePredicate] = None
    transform: Optional[ByteTransform] = None
    reduce_op: Optional[str] = None  # "add" | "xor" | "or" | "and"
    param_kind: Optional[str] = None  # None | "eq_byte" | "ne_byte" | "xor_byte"
    direction: str = "forward"  # "forward" | "backward"
    location: str = "<synthetic>"
    crate: str = ""
    function: str = ""
    header_block: str = ""
    loop_blocks: Tuple[str, ...] = ()
    uses_global_lut: bool = False
    metadata: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.kind not in VALID_LOOP_KINDS:
            raise ValueError(f"unsupported loop kind: {self.kind}")
        if self.direction not in ("forward", "backward"):
            raise ValueError(f"unsupported direction: {self.direction}")
        if self.kind in ("scan_until", "all_match", "count_match"):
            if self.predicate is None and self.param_kind is None:
                raise ValueError(f"{self.kind} requires predicate or param_kind")
        if self.kind == "scan_and_copy":
            if self.predicate is None and self.param_kind is None:
                raise ValueError("scan_and_copy requires stop predicate")
        if self.kind == "lane_map":
            if self.transform is None and self.param_kind is None:
                raise ValueError("lane_map requires transform or param_kind")
        if self.kind == "lane_reduce":
            if self.reduce_op not in ("add", "xor", "or", "and"):
                raise ValueError(f"unsupported reduce_op: {self.reduce_op}")

    @property
    def has_non_uniform_high_bits(self) -> bool:
        return self.predicate is not None and not self.predicate.is_uniform_high()

    def effective_transform(self) -> ByteTransform:
        return self.transform if self.transform is not None else ByteTransform.identity()

    def spec_id(self) -> str:
        parts = [self.kind, self.direction, self.param_kind or "", self.reduce_op or ""]
        if self.predicate is not None:
            parts.append("P:" + self.predicate.digest())
        if self.transform is not None:
            parts.append("T:" + self.transform.digest())
        return hashlib.sha256("|".join(parts).encode()).hexdigest()[:16]

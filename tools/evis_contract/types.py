"""The records of the shared fact blackboard. Plain frozen data: no logic beyond a few properties, nothing imported but the standard library.

Names and meanings follow section 1.2 of the architecture blueprint. Fields that are not in it have a default and stand last.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class Interval:
    """Bounds of a value of w bits, read as unsigned and as signed. Both hold at once."""
    w: int
    umin: int
    umax: int
    smin: int
    smax: int


@dataclass(frozen=True, slots=True)
class KnownBits:
    """Bit i of `zero` is set if bit i of the value is 0 for certain, and `one` likewise. No bit is in both."""
    w: int
    zero: int
    one: int


@dataclass(frozen=True, slots=True)
class StreamFact:
    """One address of a load or store: it moves by a constant, or not at all, or nobody knows how."""
    effect_idx: int
    rw: str  # "r" or "w"
    base_node: int | None  # the root of the address, a node without carried values
    base_sym: str | None  # what the root is called. Two streams with one name start a known distance apart
    start_offset: int | None  # bytes from base_sym at turn 0
    stride_bytes: int | None  # bytes per turn, None if that is not a constant
    elem_bytes: int
    object_id: int  # -1 if unknown
    guarded: bool
    extent_proved: bool


@dataclass(frozen=True, slots=True)
class StreamGroup:
    """Streams of one base and one stride: the fields of a record that a turn looks at."""
    base_sym: str
    stride_bytes: int
    fields: tuple[tuple[int, int, str, int], ...]  # (offset from the first field, bytes, rw, effect), sorted
    contiguous: bool  # the fields leave no gap in one stride
    is_strided_aos: bool  # more than one field, or a stride longer than the longest field


@dataclass(frozen=True, slots=True)
class TableFact:
    """A lookup: a base that does not change and an index with a small bound."""
    effect_idx: int
    global_id: int  # -1 for a table that only the running program knows
    base_node: int | None
    index_node: int | None  # the offset in bytes
    elem_bytes: int
    size_bytes: int | None  # of a constant table, else what the bound of the index allows
    immutable_bytes: bool  # the contract has the bytes


@dataclass(frozen=True, slots=True)
class BlockFact:
    effect_idx: int
    kind: str  # an effect of schema.BULK, mem_compare, mem_find, or "fixed_cell" for an address that never moves
    dst_base: str | None
    src_base: str | None
    const_len: int | None
    may_overlap: bool


@dataclass(frozen=True, slots=True)
class NoundefFact:
    safe_phis: frozenset[int]  # never undef and never poison
    noundef_nodes: frozenset[int]
    maybe_undef_nodes: frozenset[int]
    maybe_poison_nodes: frozenset[int]
    refused: tuple[str, ...]  # what noundef_gate has against the contract
    disjoint_or_discharged: frozenset[int]  # `or disjoint` whose sides have no common bit
    vec_index_discharged: frozenset[int]  # index of an insertelement that is inside the vector


@dataclass(frozen=True, slots=True)
class PhiFact:
    phi_idx: int
    node_idx: int
    width: int
    is_affine: bool
    affine_step: int | None  # signed, None if it is not a constant
    depends_on_phis: frozenset[int]
    depends_on_data: bool
    op_histogram: tuple[tuple[str, int], ...]
    is_float: bool


@dataclass(frozen=True, slots=True)
class CFGStructure:
    kind: str  # schema.KINDS
    shape: str  # straight_line, acyclic_diamond, nested_inner_loop, helper_calls or guarded_fast_path
    node_count: int
    inst_count: int
    optsize: bool
    llvm_vectorized: bool | None
    trip_bounded: bool
    constant_trip_max: int | None  # turns at most
    has_data_dependent_exit: bool
    has_panic_exit: bool
    panic_exits: tuple[int, ...]
    inner_loop_ids: tuple[str, ...]
    callee_ids: tuple[str, ...]
    has_grow_call_pattern: bool
    has_pointer_chasing: bool
    has_float: bool
    has_stores: bool
    has_clamp_or_floor: bool
    has_internal_branches: bool = False
    has_value_facts: bool = False  # a range or nonnull with noundef, an entry condition, an assume, or a no_poison_fact that always holds
    has_informed_select: bool = False  # a select whose condition is about a value that something is known about


@dataclass(frozen=True, slots=True)
class FloatLemmaFacts:
    has_float: bool
    fp_ops: frozenset[str]
    nan_payload_observed: bool  # the bits of a NaN that arithmetic made may decide something
    dual_proved_hits: tuple[str, ...]  # lemmas that would be used here, each proved by both solvers
    bitwuzla_only_hits: tuple[str, ...]  # lemmas that could be used here and that Z3 does not confirm. Never used unless asked for


@dataclass(frozen=True, slots=True)
class ReductionCandidate:
    """phi' = op(phi, element), and nothing else in a turn looks at phi. A guess for evis_vec to prove."""
    phi_idx: int
    op: str
    width: int
    identity: int
    element_node: int


@dataclass(frozen=True, slots=True)
class RegionSummary:
    """What the regions that run this one may know about it. The facts come from the contract, the claim from a proof."""
    region_id: str
    digest: str
    pure: bool
    bounded: bool
    can_panic: bool
    reads_args: frozenset[int]  # -1 in it: memory that is not reached through an argument
    writes_args: frozenset[int]
    noundef_outputs: tuple[bool, ...]
    output_intervals: tuple[Interval, ...]
    proved_claim_kind: str | None
    proved_claim_json: dict | None
    output_nodes: tuple[int, ...] = ()  # of a loop: which of its nodes each output is


@dataclass(frozen=True, slots=True)
class FactBlackboard:
    region_id: str
    digest: str
    intervals: tuple[Interval, ...]  # by node
    known_bits: tuple[KnownBits, ...]  # by node
    streams: tuple[StreamFact, ...]
    stream_groups: tuple[StreamGroup, ...]
    same_base_rw_pairs: tuple[tuple[int, int], ...]  # (writing stream, reading stream), numbers of `streams`
    tables: tuple[TableFact, ...]
    blocks: tuple[BlockFact, ...]
    noundef: NoundefFact
    phis: tuple[PhiFact, ...]
    cfg: CFGStructure
    fp: FloatLemmaFacts
    reductions: tuple[ReductionCandidate, ...]
    strided_aos: tuple[StreamGroup, ...]
    child_summaries: dict[str, RegionSummary]
    elapsed_ms: float
    usable: bool = True  # the contract is complete, or complete up to a fallback call
    # Four guesses about a shape, for the engines of Wave G. A guess may only be too generous.
    has_monotonic_byte_cursor: bool = False  # a byte is loaded at a cursor that moves on by 0 to blackboard.SHORT_STEP bytes, as the data decides
    has_monotonic_write_cursor: bool = False  # something is stored at a place that a carried value decides about which is no counter
    has_varint_shape: bool = False  # bytes of which the highest bit is asked for and the others are put together, here or in a loop inside
    has_pure_summarized_callee: bool = False  # every function that is called here has a summary, comes back, and writes only through its arguments

    @property
    def state_phis(self):
        """Carried values that are no counters."""
        return tuple(p for p in self.phis if not p.is_affine)


@dataclass(frozen=True, slots=True)
class RouteConfig:
    lang: str = "rust"  # "rust", "c" or "cpp"
    enable_vec_prefix: bool = True
    enable_overlap_copy: bool = True
    min_constant_trip: int = 8  # LLVM unrolls loops with fewer turns by itself
    max_nodes: int = 2000


@dataclass(frozen=True, slots=True)
class RoutePlan:
    mode: str  # "compile" or "census"
    engines: tuple[str, ...]
    sub_passes: tuple[str, ...]
    skip_reasons: dict[str, str] = field(default_factory=dict)  # engine or pass -> why not
    smt_skipped: bool = False  # nothing to ask in compile mode

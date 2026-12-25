"""What an engine hands to the arbiter, and what the arbiter says about it.

A candidate is proved before it is made: without a proof there is no object. All of these are immutable. The names of engines, kinds and
hooks are those of the architecture blueprint, section 3.1. `plan_kind` and its neighbours are the names in evis.plan.v1.
"""
import math
from dataclasses import dataclass, field

from evis_opt import plan_schema

# (engine, kind) -> (section of the plan, engine there, kind there)
_LOW, _HINT = "stage2_lowering", "stage1_hints"
PLACES = {
    ("evis_vec", "lanes"): (_LOW, "vec", "vec_lanes"),
    ("evis_vec", "copy"): (_LOW, "vec", "vec_copy"),
    ("evis_vec", "pixel"): (_LOW, "vec", "vec_pixel"),  # or pixel_kernels, if nobody knows in which loop
    ("evis_vec", "vec_prefix"): (_LOW, "seq", "seq_vec_prefix"),
    ("evis_vec", "apart_guard"): ("stage0_clang_guards", "vec", "apart_guard"),
    **{("evis_seq", k): (_LOW, "seq", f"seq_{k}") for k in ("scan", "limbs", "hex_decode", "hex_encode", "adler4", "crc32c", "crc32c_step", "crc_fold", "vec_prefix", "subset_scan", "varint_decode", "bitbuf_refill", "bitclosed")},
    ("evis_seq", "state_skip"): (_LOW, "seq", "seq_parser_run"),
    ("evis_seq", "prefix_xor"): (_LOW, "seq", "seq_parser_bits"),
    **{("evis_hints", k): (_HINT, "hints", k) for k in ("edge", "bit", "table", "version")},
    ("evis_hints", "anti_slp"): ("stage3_anti_slp", "hints", "anti_slp"),
}
HOOKS = {"OptimizerEarly": "optimizer_early", "VectorizerStart": "vectorizer_start"}


@dataclass(frozen=True)
class CostVector:
    scalar_uops_per_turn: float      # what a turn of the loop costs as it is
    kernel_uops_per_turn: float      # what it costs in the kernel, once that runs
    entry_overhead_uops: float       # guards, alias checks, setup, vzeroupper: paid once each time the kernel is entered
    peel_turns: int                  # turns made as before, in front of all that
    min_turns: int                   # the kernel is not entered with fewer turns left than this
    code_size_bytes: int             # new bytes in the function (or in the helper, if outlined)
    outlined: bool                   # the kernel is a function of its own, not inlined, 64-byte aligned
    beats_llvm_vec_measured: bool = False  # timed: at least 1.15x faster than LLVM's own code from min_turns on
    short_exit_uops: float | None = None   # what a run pays that ends within the peeled turns. None: entry_overhead_uops
    # New fields go behind the others and have a default: planners give the ones above by position, and answers from before are read back by name.
    inline_bytes: int | None = None  # what stays in the function: the way to a helper and all copies of a turn, or a whole kernel. None: nobody said, see `arbiter.size_factor`
    helper_bytes: int = 0            # what goes into a function of its own
    has_runtime_backoff: bool = False  # the kernel notices that it does not pay, and leaves the loop alone for a while
    spill_ops: int = 0               # instructions of one block that go to the stack
    slp_uops: float | None = None    # what a turn costs as it is once LLVM's SLP pass has been there. None: as scalar_uops_per_turn says

    def __post_init__(self):
        for k in ("scalar_uops_per_turn", "kernel_uops_per_turn", "entry_overhead_uops", "peel_turns", "min_turns", "code_size_bytes", "short_exit_uops", "inline_bytes", "helper_bytes",
                  "spill_ops", "slp_uops"):
            x = getattr(self, k)
            if x is None and k in ("short_exit_uops", "inline_bytes", "slp_uops"):
                continue
            if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or x < 0:
                raise ValueError(f"{k} = {x!r}")
        for k in ("peel_turns", "min_turns"):  # numbers of turns go into the plan, which has no fractions
            if not isinstance(getattr(self, k), int):
                raise ValueError(f"{k} = {getattr(self, k)!r}, not a whole number")
        for k in ("outlined", "beats_llvm_vec_measured", "has_runtime_backoff"):
            if not isinstance(getattr(self, k), bool):
                raise ValueError(f"{k} = {getattr(self, k)!r}, neither True nor False")

    @property
    def scalar(self):
        """What a turn costs without the kernel, whatever LLVM still makes of it"""
        return self.scalar_uops_per_turn if self.slp_uops is None else self.slp_uops

    @property
    def steady(self):
        """S_steady: how many times cheaper a turn is in the kernel"""
        return self.scalar / max(0.1, self.kernel_uops_per_turn)

    @property
    def breakeven(self):
        """N*: the number of turns that earn back the entry"""
        return math.ceil(self.entry_overhead_uops / max(0.1, self.scalar - self.kernel_uops_per_turn))

    @property
    def short_exit(self):
        """What a run pays that ends after a few turns. Peeling only helps if it covers the runs in question."""
        return self.short_exit_uops if self.short_exit_uops is not None and self.peel_turns >= 8 else self.entry_overhead_uops


@dataclass(frozen=True)
class LoopFacts:
    """What the gates have to know about the loop. No defaults for the first four: whoever does not know has to say what is assumed."""
    data_dependent_exit: bool        # data ends the loop early in normal use (an error exit does not count)
    depth: int                       # 1: no loop around it
    function_loops: int              # loops in the function
    llvm_vectorized: bool            # LLVM makes vector code of it by itself
    parents: tuple = ()              # headers of the loops around it, outermost first
    tables: int = 0                  # lookup tables that the loop reads
    max_turns: int | None = None     # more turns than this are impossible
    idle_bytes: int | None = None    # state_skip, prefix_xor: size of the set that is skipped
    states_replaced: int | None = None  # prefix_xor: states with branches that it takes the place of
    # From loop_profile.evisprof, if there is one. Without a profile (`has_pgo`) these are LLVM's guesses, about 32 turns for any loop. They say which of two places is the
    # hotter one, and nothing about how many turns a loop makes: `max_turns` and `min` never come from here.
    header_freq_milli: int | None = None  # visits of the header for 1000 calls of the function
    backedge_ppm: int | None = None  # of a million of them, those that come back
    is_leaf: bool = False            # the function calls nothing, so it has not aligned its stack for a call
    has_pgo: bool = False

    def __post_init__(self):
        for k in ("data_dependent_exit", "llvm_vectorized", "is_leaf", "has_pgo"):
            if not isinstance(getattr(self, k), bool):
                raise ValueError(f"{k} = {getattr(self, k)!r}, neither True nor False")
        for k, least in (("depth", 1), ("function_loops", 0), ("tables", 0), ("max_turns", 0), ("idle_bytes", 0), ("states_replaced", 0), ("header_freq_milli", 0), ("backedge_ppm", 0)):
            x = getattr(self, k)
            if x is None and k not in ("depth", "function_loops", "tables"):
                continue
            if isinstance(x, bool) or not isinstance(x, int) or x < least:
                raise ValueError(f"{k} = {x!r}, not a whole number from {least} on")
        if not isinstance(self.parents, tuple) or any(isinstance(p, bool) or not isinstance(p, int) for p in self.parents):
            raise ValueError(f"parents = {self.parents!r}, not a tuple of headers")

    @property
    def entry_freq_milli(self):
        """How often the loop is entered for 1000 calls of the function, or None"""
        if self.header_freq_milli is None or self.backedge_ppm is None:
            return None
        return self.header_freq_milli * (1 - self.backedge_ppm / 1e6)


@dataclass(frozen=True)
class OptCandidate:
    engine: str                      # evis_vec | evis_seq | evis_hints
    kind: str                        # see PLACES
    module: str
    function: str
    hook: str                        # OptimizerEarly | VectorizerStart
    ir_fingerprint: str
    header_block: int                # -1: not about one loop
    region_id: str
    contract_digest: str
    params: dict                     # goes into the plan as it is
    cost: CostVector | None          # hints and guards have none
    proof_id: str
    evidence: dict = field(default_factory=dict)
    loop: LoopFacts | None = None

    def __post_init__(self):
        if (self.engine, self.kind) not in PLACES:
            raise ValueError(f"evis.plan.v1 has no place for {self.engine}:{self.kind}")
        if self.hook not in HOOKS:
            raise ValueError(f"{self.engine}:{self.kind} {self.function}: no such hook: {self.hook}")
        if not isinstance(self.function, str) or isinstance(self.header_block, bool) or not isinstance(self.header_block, int):
            raise ValueError(f"{self.label}: a function that is no name, or a header that is no number")
        if not isinstance(self.params, dict):
            raise ValueError(f"{self.label}: params = {self.params!r:.80}, not a dict")
        if not isinstance(self.cost, (CostVector, type(None))) or not isinstance(self.loop, (LoopFacts, type(None))):
            raise ValueError(f"{self.label}: cost or loop is of another type")
        if not isinstance(self.proof_id, str) or not self.proof_id.strip():
            raise ValueError(f"{self.label}: not proved")
        if self.replaces and (self.cost is None or self.loop is None):
            raise ValueError(f"{self.label}: a kernel needs a cost and the facts of its loop")
        try:
            plan_schema.canonical_json(self.params, skip_top_key=None)  # raises if the plugin would read something else
        except plan_schema.PlanError as why:
            raise plan_schema.PlanError(f"{self.label}: params{str(why).removeprefix('$')}") from why

    @property
    def label(self):
        return f"{self.engine}:{self.kind} {self.function}#{self.header_block}"

    @property
    def section(self):
        return "pixel_kernels" if self.kind == "pixel" and self.header_block < 0 else PLACES[self.engine, self.kind][0]

    @property
    def plan_engine(self):
        return PLACES[self.engine, self.kind][1]

    @property
    def plan_kind(self):
        return PLACES[self.engine, self.kind][2]

    @property
    def plan_hook(self):
        return HOOKS[self.hook]

    @property
    def replaces(self):
        """Is this a kernel in place of a loop?"""
        return self.section in ("stage2_lowering", "pixel_kernels")

    @property
    def slot(self):
        """At most one winner for each of these. The same key as in `PlanLoader`, which has no module: a plan is for one crate."""
        return self.function, self.plan_hook, self.header_block


ACCEPTED, REJECTED, LOST, OUTER, INSIDE, REQUIRES, DUPLICATE = "accepted", "margin_rejected", "superseded", "superseded_by_outer", "inside_replaced_loop", "requires_dropped_hint", "duplicate"


@dataclass(frozen=True)
class Gate:
    name: str
    passed: bool
    says: str                        # with the numbers


@dataclass(frozen=True)
class ArbiterDecision:
    candidate: OptCandidate
    verdict: str                     # one of the words above
    reason: str
    gates: tuple = ()
    score: float | None = None
    min_turns: int | None = None     # that the arbiter asks for
    winner: str | None = None        # label of the candidate that this one lost to
    entry_id: str | None = None      # its id in the plan

    def as_dict(self):
        c = self.candidate
        out = {"engine": c.engine, "kind": c.kind, "plan_kind": c.plan_kind, "module": c.module, "function": c.function, "hook": c.plan_hook, "header": c.header_block, "region": c.region_id,
               "contract": c.contract_digest, "proof": c.proof_id, "verdict": self.verdict, "reason": self.reason, "entry": self.entry_id, "winner": self.winner}
        if c.cost:
            out["cost"] = {**{k: getattr(c.cost, k) for k in c.cost.__dataclass_fields__}, "steady_speedup": round(c.cost.steady, 3), "breakeven_turns": c.cost.breakeven}
            out.update(score=None if self.score is None else round(self.score, 4), min_turns=self.min_turns, gates=[{"gate": g.name, "passed": g.passed, "says": g.says} for g in self.gates])
        if c.loop:
            out["loop"] = {k: list(v) if isinstance(v, tuple) else v for k, v in ((k, getattr(c.loop, k)) for k in c.loop.__dataclass_fields__)}
        return out


@dataclass(frozen=True)
class ArbiterResult:
    decisions: tuple                 # one for every candidate that came in, in that order

    @property
    def accepted(self):
        return [d for d in self.decisions if d.verdict == ACCEPTED]

    def count(self):
        out = {}
        for d in self.decisions:
            out[d.verdict] = out.get(d.verdict, 0) + 1
        return out

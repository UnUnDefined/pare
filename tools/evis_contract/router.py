"""Which engines are worth a solver's time for a region, read off its blackboard.

    plan = router.route(bb)                      compile mode: only what can end in faster code
    plan = router.route(bb, mode="census")       everything, as Layer 1 does without a router
    names = router.wanted_hacks(plan)            the plug-ins of Layer 1 that these passes can use, None for all of them

A plan proves nothing and hides nothing. What an engine is not asked about stays the code that LLVM made, and `skip_reasons` says for each
engine and each of its passes what was missing. A trigger may only be too generous: a loop that an engine could take and that is skipped
here is a mistake, one that is asked about in vain costs time. Triggers follow section 1.4 of the architecture blueprint, and section 5.3 of the
one for Wave G. Where they are wider than there, the line says why.
"""
from .types import FactBlackboard, RouteConfig, RoutePlan

DEFAULT = RouteConfig()
ENGINES = {
    "evis_vec": ("vec.lanes", "vec.pixel", "vec.map_synth", "vec.reduce", "vec.strided", "vec.vec_prefix", "vec.apart_guard", "vec.coldexit", "vec.dynout"),
    "evis_seq": ("seq.scan", "seq.limbs", "seq.hex", "seq.adler", "seq.crc", "seq.parser_skip", "seq.overlap_copy", "seq.subset_scan", "seq.varint"),
    "evis_hints": ("hints.edge", "hints.version"),
}
# The names of the plug-ins of pare_contract, those that ask about any region first.
ALL_LAYER1_PLUGINS = ("small_table", "loop_family", "algebra", "straight_line", "mixers", "float_laws", "branches", "composed", "varlen",
                      "branchless_codec", "isa_cover", "dead_guard")
# What Layer 1 can say that a pass has a use for. The planners of the kernels start from `recognize`, which is loop_family, or from the contract
# itself; what algebra, branches and float_laws know about a loop is what is to be rewritten by hand or by a new kernel. A dead edge or a bound
# that is checked once needs conditions that always come out the same, and nothing else.
NEEDS = {
    "vec.lanes": ("loop_family", "algebra", "float_laws", "branches"),
    "vec.pixel": ("loop_family", "algebra", "branches"),
    "vec.map_synth": ("loop_family", "algebra"),
    "vec.reduce": ("loop_family", "algebra"),
    "vec.strided": ("loop_family", "algebra", "float_laws", "branches"),
    "vec.vec_prefix": ("algebra", "branches"),
    "vec.apart_guard": ("loop_family", "algebra"),
    "seq.scan": ("loop_family", "branches"),
    "seq.limbs": ("loop_family",),
    "seq.hex": ("loop_family", "algebra"),
    "seq.adler": ("loop_family", "algebra"),
    "seq.crc": ("loop_family", "algebra"),
    "seq.parser_skip": ("loop_family", "branches"),
    "seq.overlap_copy": ("loop_family",),
    # The planners of Wave G read the contract and no claim. These are the plug-ins that say something about the same loops.
    "vec.coldexit": ("loop_family", "algebra", "float_laws", "branches"),
    "vec.dynout": ("loop_family", "branches"),
    "seq.subset_scan": ("loop_family", "branches"),
    "seq.varint": ("loop_family",),
    "hints.edge": ("dead_guard",),
    "hints.version": ("dead_guard",),
}


class RouteDecision(RoutePlan):
    """A RoutePlan that also says it the other way round: is there anything to ask a solver?"""
    __slots__ = ()
    run_smt = property(lambda self: not self.smt_skipped)


def _all(why):
    return {e: why for e in ENGINES}


def _bailout(bb, config):
    """({engine: why it is not asked}, the only passes that are left or None for all of them)."""
    cfg = bb.cfg
    if bb.noundef.refused:
        return _all(f"undef and poison: {bb.noundef.refused[0]}"), ()
    if not bb.usable:
        if not cfg.has_grow_call_pattern:
            return _all("the contract is not complete"), ()
        return {"evis_seq": "the contract is not complete", "evis_hints": "the contract is not complete"}, ("vec.vec_prefix",)
    if cfg.kind == "straight_block":
        return _all("a piece between loops"), ()
    # A push may load the buffer again in each turn. And a parser that goes on by one to four letters has a pointer that data moves, but it follows no list.
    if cfg.has_pointer_chasing and not (cfg.has_panic_exit or cfg.has_grow_call_pattern or _has(bb, "monotonic_byte_cursor", "monotonic_write_cursor", "varint_shape")):
        return _all("an address is loaded from memory or carried without a stride"), ()
    skip, left = {}, None
    if cfg.optsize:
        skip, left = dict.fromkeys(("evis_vec", "evis_seq"), "the function is meant to be small"), ("hints.edge",)
    elif cfg.constant_trip_max is not None and cfg.constant_trip_max < config.min_constant_trip and not cfg.has_grow_call_pattern:
        # With a push the turns are those until the first call that makes room: none for a new vector.
        skip, left = dict.fromkeys(("evis_vec", "evis_seq"), f"at most {cfg.constant_trip_max} turns"), ENGINES["evis_hints"]
    if cfg.node_count > config.max_nodes:
        if not cfg.has_panic_exit:
            return _all(f"{cfg.node_count} nodes"), ()
        skip, left = dict.fromkeys(("evis_vec", "evis_seq"), f"{cfg.node_count} nodes"), ("hints.edge",)
    return skip, left


def _has(bb, *names):
    """Facts of Wave G. A blackboard from somewhere else may not know them, and then they are not there."""
    return any(getattr(bb, f"has_{n}", False) for n in names)


def _triggers(bb, config):
    """pass -> [(does it hold, what is missing if not)]."""
    cfg, states, streams = bb.cfg, bb.state_phis, bb.streams
    reads = [s for s in streams if s.rw == "r" and s.stride_bytes]
    writes = [s for s in streams if s.rw == "w" and s.stride_bytes]
    shape = lambda xs: sorted((s.elem_bytes, s.stride_bytes) for s in xs)  # noqa: E731
    r, w = shape(reads), shape(writes)
    loop = cfg.kind == "loop", "no loop"
    alone = cfg.shape != "guarded_fast_path", "only a fast path"
    ints = not cfg.has_float, "floating point"
    flat = not cfg.inner_loop_ids and not cfg.callee_ids, "runs another region"
    fresh = not states, "a value is carried that is no counter"
    straight = not cfg.has_pointer_chasing, "an address is loaded from memory"
    ours = not cfg.llvm_vectorized, "LLVM has vectors for it"
    one_byte = r.count((1, 1)) == 1, "not one byte per turn"
    acts = cfg.has_data_dependent_exit or cfg.has_stores, "the data decides nothing"
    affine = any(p.is_affine for p in bb.phis), "no counter"
    guarded = cfg.shape == "guarded_fast_path" or cfg.has_panic_exit, "no way out that is cold"
    total = sum(n for n, _ in r)
    # Besides loops with a cursor its planner takes copies, as runs of bytes or one by one, and those that write more than they read in every turn.
    moves = any(b.kind.startswith("bulk_copy") for b in bb.blocks) or len(r) == 1 and r == w or sum(n for n, _ in w) > total > 0
    pixels = {(s.rw, s.base_sym, s.stride_bytes) for s in streams}
    step = {abs(s) for _, s in r}
    return {
        "vec.lanes": [loop, alone, (not cfg.inner_loop_ids, "runs an inner loop"), (bool(writes) or cfg.has_stores, "writes nothing"), fresh, straight, (not cfg.llvm_vectorized or bb.tables, ours[1])],
        # Streams are counted by their base: three bytes read and four written are two areas and not seven. Bytes that are only moved or
        # negated need no clamp, but there LLVM's vectors are as good.
        "vec.pixel": [loop, ints, (cfg.has_clamp_or_floor or not cfg.llvm_vectorized, "nothing is rounded or clamped, and " + ours[1]), (1 <= len(pixels) <= 6, f"{len(pixels)} areas of memory"),
                      (all(s.elem_bytes in (1, 2) for s in streams), "accesses of more than two bytes"), (bool(writes), "writes nothing that moves"), fresh],
        "vec.map_synth": [loop, ints, (r == [(1, 1)] and w == [(1, 1)], "not one byte in and one byte out"), fresh],
        "vec.reduce": [loop, (bool(bb.reductions), "no reduction"),  # one that also writes is as good
                       (not cfg.has_data_dependent_exit, "the data decides when it ends"), ours],
        "vec.strided": [loop, (bool(bb.strided_aos), "no records"), (all(abs(g.stride_bytes) <= 4096 for g in bb.strided_aos), "records of more than 4096 bytes"), fresh, ours],
        # Also if the data decides when it ends: where the vector is not a local one, "it is full" is itself a comparison of two loads.
        "vec.vec_prefix": [(config.enable_vec_prefix, "switched off"), loop, (cfg.has_grow_call_pattern, "no call that makes room"), (not cfg.inner_loop_ids, flat[1])],
        "vec.apart_guard": [(config.lang in ("c", "cpp"), "Rust says what is apart"), loop,
                            (any(a.base_sym != b.base_sym for a in writes for b in reads), "nothing that could overlap"), ours],
        "seq.scan": [loop, ints, alone, one_byte, (cfg.inst_count <= 64, "a long turn"), (acts[0] or states, acts[1])],
        "seq.limbs": [loop, ints, (r == [(8, 8)] * 2 and w == [(8, 8)], "not two numbers in and one out"), (len(states) == 1 and states[0].width == 64, "no carry of 64 bits")],
        "seq.hex": [loop, ints, ((r, w) in (([(1, 2)] * 2, [(1, 1)]), ([(1, 1)], [(1, 2)] * 2)), "not one byte for two"), fresh],
        "seq.adler": [loop, ints, (r == [(1, 4)] * 4 and not w, "not four bytes per turn"), (len(states) == 8 and all(p.width == 32 for p in states), "not eight sums")],
        "seq.crc": [loop, ints, (not cfg.has_stores, "writes memory"), (bool(r) and step == {total} and 64 % total == 0, "the message is not read from front to back"),
                    (len(states) == 1 and states[0].width in (16, 32, 64), "no remainder that is carried"),
                    (bool(states) and (bool(bb.tables) or any(op == "xor" for op, _ in states[0].op_histogram)), "neither a table nor an exclusive or")],
        "seq.parser_skip": [loop, ints, one_byte, (1 <= len(states) <= 4, f"{len(states)} carried values"), (cfg.inst_count <= 96, "a long turn"), acts],
        "seq.overlap_copy": [(config.enable_overlap_copy, "switched off"), loop, (bool(bb.same_base_rw_pairs), "reads and writes different areas"),
                             (len(r) == 1 and r == w, "not one value read and written per turn")],
        # The planner takes a loop that ends at a cold call as well as one with checks that panic, so `alone` is not asked here.
        "vec.coldexit": [loop, guarded, (bool(writes) or cfg.has_stores, "writes nothing"), fresh],
        "vec.dynout": [loop, (_has(bb, "monotonic_write_cursor") or moves, "nothing is stored at a cursor"), (cfg.inst_count <= 200, "a long turn")],
        "seq.subset_scan": [loop, ints, (one_byte[0] or _has(bb, "monotonic_byte_cursor"), one_byte[1]), (cfg.inst_count <= 96, "a long turn"),
                            (acts[0] or states, acts[1])],  # one that only counts some of the bytes has a carried value and nothing else
        "seq.varint": [loop, ints, (_has(bb, "varint_shape"), "no numbers of 7 bits per byte")],
        "hints.edge": [alone, (cfg.has_panic_exit or cfg.has_internal_branches or cfg.has_informed_select, "no edge or select that could be dead"),
                       (cfg.has_value_facts or bb.noundef.disjoint_or_discharged or bb.noundef.vec_index_discharged, "nothing is known about any value")],
        "hints.version": [loop, alone, (cfg.has_panic_exit, "no panic"), (cfg.trip_bounded, "no bound on the turns"), (cfg.inst_count <= 80, "a long turn"), affine],
    }


def wanted_hacks(decision: RoutePlan) -> frozenset[str] | None:
    """Names of the plug-ins of pare_contract that are of use to these passes, None for all. A pass that nobody has listed in NEEDS may need any."""
    if decision.mode == "census" or any(p not in NEEDS for p in decision.sub_passes):
        return None
    return frozenset(name for p in decision.sub_passes for name in NEEDS[p])


def route(bb: FactBlackboard, mode: str = "compile", config: RouteConfig = DEFAULT) -> RouteDecision:
    if mode == "census":
        return RouteDecision("census", ("census_all",), ALL_LAYER1_PLUGINS)
    if mode != "compile":
        raise ValueError(f"no such mode: {mode}")
    skip, left = _bailout(bb, config)
    if left == ():
        return RouteDecision(mode, (), (), skip, True)
    triggers = _triggers(bb, config)
    engines, passes = [], []
    for engine, names in ENGINES.items():
        if engine in skip:
            continue
        found = False
        for name in names:
            if left is not None and name not in left:
                skip[name] = next(iter(skip.values()), "not for this region")
                continue
            why = next((why for holds, why in triggers[name] if not holds), None)
            if why is None:
                found = True
                passes.append(name)
            else:
                skip[name] = why
        if found:
            engines.append(engine)
        else:
            skip[engine] = "no pass has a trigger"
    return RouteDecision(mode, tuple(engines), tuple(passes), skip, not engines)

"""Induction on bytes consumed, independent of LLVM's choice of cursor.

The state immediately before byte k consists of the previous d outputs
and the untouched suffix. A peeled seed aliases the first d input bytes.
A zero seed describes the same scan starting at byte zero.
"""
from functools import cache

import z3 as z

from .bounds import available
from .bv import Pointer, VECTORS, bv, lift
from .chunks import one
from .llvm import Reject, require


def lanes(ty):
    if ty == "i8":
        return 1
    require(ty in VECTORS and VECTORS[ty][1] == 8, "chunk_type")
    return VECTORS[ty][0]


def expanded(tv):
    """Reconstruct loop-invariant integer expressions from verified SSA."""
    @cache
    def get(v):
        require(v.bb not in tv.r.blocks, "chunk_length")
        if (v.op in ("add", "sub", "and", "or", "xor", "trunc", "zext", "sext")
                or v.op in ("shl", "lshr") and v.args[1].num is not None
                or v.op == "icmp" and v.args[0].ty.startswith("i")
                or v.op == "select" and v.ty.startswith("i")):
            return lift(v, get, tv.check)
        return tv.get(v)
    return get


def full_length(tv, bound, extra, step):
    """The leaf needs the peeled bytes too. Find a real dominating operand
    even when the loop bound is a reassociated or narrowed expression."""
    get = expanded(tv)
    wanted = get(bound) + extra
    if not extra:
        length = bound
    else:
        length = None
        for x in tv.fn.values.copy().values():
            if (x.ty != "i64" or x.op not in ("add", "sub", "shl", "zext", "and")
                    or not available(tv, x)):
                continue
            try:
                equal = z.simplify(get(x) == wanted)
            except Reject:
                continue
            if z.is_false(equal):
                continue
            if not z.is_true(equal):
                if not tv.proof.limit:
                    raise Reject("solver_budget")
                solver = z.SolverFor("QF_BV")
                solver.set(timeout=min(30, tv.proof.limit))
                solver.add(z.Not(equal))
                if solver.check() != z.unsat:
                    continue
            tv.check(equal, "chunk_length")
            length = x
            break
    require(length and available(tv, length), "chunk_length")
    n = get(length)
    require(length.num is None or tv.start + step <= length.num <= 2**63-1, "chunk_length")
    # A wrapped length below the threshold never reaches the leaf.
    tv.check(z.Implies(z.UGE(n, tv.site["threshold"]),
                       z.And(z.UGE(n, tv.start + step),
                             (n - tv.start) & (step - 1) == 0)), "chunk_partition")
    return length


def recurrence(tv, dst, k, history):
    """Check every read at its program point, including loads forwarded
    from an earlier write in the same group. No disjointness assumption."""
    d, step = tv.stride, len(tv.writes)
    original = [z.BitVec(f"source_{i}", 8) for i in range(step)]
    equations = []
    for p, x, done in tv.reads:
        require(p.root is dst, "chunk_memory")
        # A sample suggests the relative address. The actual address must
        # be identical for every symbolic k admitted by the induction.
        relative = z.simplify(z.substitute(p.offset - k, (tv.k, bv(0))))
        require(z.is_bv_value(relative), "chunk_address")
        j = relative.as_signed_long()
        require(-tv.start <= j < step, "chunk_bounds")
        tv.check(p.offset == k + j, "chunk_address")
        if j < 0:
            value = history[d + j]
        elif j < done:
            value = tv.writes[j][1]
        else:
            value = original[j]
        equations.append(x == value)
    for j, (addr, _, _) in enumerate(tv.writes):
        require(addr.root is dst, "chunk_memory")
        tv.check(addr.offset == k + j, "chunk_address")
    tv.path = z.And(tv.path, *equations)
    for j, (_, value, _) in enumerate(tv.writes):
        prev = history[j] if j < d else tv.writes[j-d][1]
        tv.check(value == original[j] + prev, "chunk_value")


def prove(tv):
    r, fn, d = tv.r, tv.fn, tv.stride
    require(not r.early and not r.dag and r.loads and r.stores, "chunk_cfg")
    step = sum(lanes(v.args[0].ty) for v in r.stores)
    require(step in (1, 2, 4, 8, 16, 32) and all(lanes(v.ty) for v in r.loads),
            "chunk_unroll")
    carries = [v for v in r.phis if v.ty == "i8" or v.ty in VECTORS]
    indices = [v for v in r.phis if v.ty == "i64"]
    cursors = [v for v in r.phis if v.ty == "ptr"]
    require(len(indices) <= 1 and len(cursors) <= 1 and
            len(carries + indices + cursors) == len(r.phis), "chunk_state")
    seeds = [r.initial[v] for v in carries]
    peeled = not seeds or any(v.op == "load" for v in seeds)
    tv.start = d if peeled else 0
    factor = step // d if carries or any(v.ty in VECTORS for v in r.loads) else step
    require(factor in (1, 2, 4, 8) and (not carries or step % d == 0), "chunk_unroll")

    test = fn.blocks[r.latch][-1].args[0]
    require(test.op == "icmp" and not test.pred.startswith("s"), "chunk_latch")
    bound = one([x for x in test.args if x.bb not in r.blocks], "chunk_bound")
    extra = 0
    if bound.ty == "ptr":
        require(bound.op == "gep" and bound.scale == 1 and len(bound.args) == 2,
                "end_pointer")
        dst = bound.args[0]
        end, bound = bound, bound.args[1]
    else:
        end = None
        if peeled and seeds:
            seed = one([x for x in seeds if x.op == "load" and x.args[0].local and
                        x.args[0].op != "gep"], "chunk_seed") if len(seeds) > 1 else seeds[0]
            require(seed.op == "load", "chunk_seed")
            dst = seed.args[0]
        else:
            dst = r.stores[0].args[1]
            while dst.op == "gep" and dst.bb in r.blocks:
                dst = dst.args[0]
            if dst in cursors:
                dst = r.initial[dst]
    require(dst.local and available(tv, dst), "chunk_base")
    tv.get(dst)
    j = tv.k
    k = j + tv.start
    if indices:
        index = indices[0]
        init = r.initial[index]
        if init.num in (0, tv.start):
            tv.env[index], tv.states[index] = j + init.num, j + init.num + step
            if end is None:
                extra = tv.start - init.num + (step if index in test.args else 0)
        else:
            require(bound.num in (0, step) and not peeled, "chunk_counter")
            bound = init
            tv.env[index], tv.states[index] = tv.get(bound) - j, tv.get(bound) - j - step
    require(bound.ty == "i64", "chunk_length")
    tv.length = full_length(tv, bound, extra, step)
    tv.n = tv.get(tv.length)
    if extra:
        tv.env[bound] = tv.n - extra
    if end:
        tv.env[end] = Pointer(dst, tv.get(bound), end.ordered)
    for phi in cursors:
        init = r.initial[phi]
        if init is not dst:
            require(init.op == "gep" and init.args[0] is dst and init.scale == 1 and
                    init.args[-1].num == tv.start, "chunk_cursor")
        offset = j if init is dst else k
        tv.env[phi] = Pointer(dst, offset, r.update[phi].ordered and (init is dst or init.ordered))
        tv.states[phi] = Pointer(dst, offset + step)
    require(tv.states, "missing_induction")
    tv.u = step
    tv.domain = tv.path = z.And(z.UGE(tv.n, tv.start + step),
                                z.ULE(j, tv.n - tv.start - step),
                                j & (step-1) == 0, (tv.n - tv.start) & (step-1) == 0)
    tv.check(z.And(z.UGT(k+step, k), z.ULE(k+step, tv.n)), "chunk_bounds")
    # execute() checks the relative latch, so express the end relative
    # to the same zero-based counter as the header.
    history = [z.BitVec(f"history_{i}", 8) for i in range(d)]
    assignments = []
    for phi in carries:
        seed = r.initial[phi]
        count = lanes(phi.ty)
        if peeled:
            require(seed.op == "load" and seed.bb == r.pre, "chunk_seed")
            seed.memory_check()
            pre = fn.blocks[r.pre]
            require(all(x.op in ("load", "gep", "add", "and", "sub", "icmp", "select")
                        for x in pre[pre.index(seed)+1:-1]), "seed_clobber")
            ptr = seed.args[0]
            if ptr is dst:
                lane = 0
            else:
                require(ptr.op == "gep" and ptr.args[0] is dst and ptr.scale == 1,
                        "chunk_seed")
                lane = ptr.args[-1].num
        else:
            initial = tv.get(seed)
            for x in initial if isinstance(initial, tuple) else (initial,):
                tv.check(x == 0, "chunk_seed")
            last = [v.args[0] for v in r.stores]
            require(r.update[phi] in last, "chunk_carry")
            lane = sum(lanes(x.ty) for x in last[:last.index(r.update[phi])]) - step + d
        require(lane is not None and 0 <= lane <= d-count, "chunk_seed")
        assignments.extend(range(lane, lane+count))
        tv.env[phi] = history[lane] if count == 1 else tuple(history[lane:lane+count])
    require(not carries or sorted(assignments) == list(range(d)), "chunk_carry")
    tv.n -= tv.start
    tv.execute()
    tv.n += tv.start
    recurrence(tv, dst, k, history)
    for phi in carries:
        current, updated = tv.get(phi), tv.get(r.update[phi])
        for a, b in zip(current, updated) if isinstance(current, tuple) else [(current, updated)]:
            lane = next(i for i, x in enumerate(history) if x is a)
            tv.check(b == tv.writes[step-d+lane][1], "chunk_carry")
    tv.args = [dst, tv.length]
    tv.site.update(args=[x.token() for x in tv.args], chunks=d if carries else 1)
    tv.empty = None
    tv.exits()
    tv.site["tv_proof"] = tv.proof.prove(r.digest(tv.cert), factor)
    return tv.site

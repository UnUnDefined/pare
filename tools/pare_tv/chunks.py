"""Compose an unrolled carry scan and a scalar remainder.

An isolated call for the main group would strand the last carry values.
Recognize a two-loop region, verify both transitions and the transfer
PHIs, and return to the shared exit after all complete chunks.
"""
import hashlib

import z3 as z

from .bv import PURE, Pointer, bv, lift
from .llvm import require


def one(values, reason):
    require(len(values) == 1, reason)
    return next(iter(values))


def candidate(tv):
    r = tv.r
    return (tv.scan and tv.bits == 8 and len(r.stores) >= 2
            and all(x.args[0].ty == "i8" for x in r.stores)
            and any(x.ty == "i64" and x.num == 0 for x in r.initial.values())
            and r.head == r.latch and not r.early and len(tv.fn.succ[r.normal]) == 2)


def prove(tv):
    fn, main, d = tv.fn, tv.r, tv.stride
    # Index loops count individual bytes after a peeled prefix. Iterators
    # over chunks count complete groups of d bytes, even in the tail.
    indexed = any(x.ty == "i64" and x.num == d for x in main.initial.values())
    zero = any(x.ty == "ptr" for x in main.initial.values())
    require(indexed or zero or d == 1, "chunk_cursor")
    unit = 1 if indexed else d
    peel = d if indexed or not zero else 0
    unroll, extra = divmod(len(main.stores), unit)
    require(not extra and unroll in (2, 4, 8), "chunk_unroll")
    join = main.normal
    tailpre = one([b for b in fn.succ[join] if len(fn.succ[b]) == 1], "tail_entry")
    folded = fn.succ[tailpre][0] in fn.succ[join]
    if folded:
        require(unroll == 2, "tail_count")
        exit_bb = fn.succ[tailpre][0]
        tail = remainder = None
    else:
        tail = type(tv)(fn, fn.succ[tailpre][0], tv.cert)
        tail.proof = tv.proof
        remainder = tail.r
        exit_bb = remainder.normal
        require(remainder.head == remainder.latch and not remainder.early and
                remainder.pre == tailpre and exit_bb in fn.succ[join], "tail_exit")
    require(fn.blocks[exit_bb][0].op != "phi", "tail_exit")
    dispatch = one(fn.pred[main.pre], "chunk_dispatch")
    guard = one(fn.pred[dispatch], "chunk_guard")
    require(set(fn.succ[dispatch]) == {main.pre, tailpre} and
            set(fn.succ[guard]) == {dispatch, exit_bb} and
            fn.succ[main.pre] == [main.head] and fn.pred[join] == [main.latch] and
            set(fn.pred[tailpre]) == {dispatch, join}, "chunk_edges")
    for b in (guard, dispatch, main.pre, join, tailpre):
        require(fn.blocks[b][-1].op == "br", "chunk_branch")
    region = main.blocks | (set() if folded else remainder.blocks) | {join, tailpre}
    require(len(region) == 4 - folded and exit_bb not in region and main.pre not in region,
            "chunk_overlap")
    for b in region:
        for v in fn.blocks[b]:
            require(all(user.bb in region for user, _ in fn.users[v]), "chunk_escape")

    # The split is in chunk units. The division lives above the redirected
    # edge and is only recognized with the exact constant divisor.
    def count(bound):
        test = fn.blocks[bound.latch][-1].args[0]
        require(test.op == "icmp" and test.pred == "eq" and
                fn.succ[bound.latch][1] == bound.head, "chunk_latch")
        return one([x for x in test.args if x.bb not in region], "chunk_bound")

    bulk = count(main)
    adjusted = indexed and bulk.op == "add"
    mask = bulk.args[0] if adjusted else bulk
    require(mask.ty == "i64" and mask.op == "and" and
            mask.args[1].num in (2**64-unroll, 2**63-unroll), "chunk_partition")
    total = mask.args[0]
    if not folded:
        rest = count(remainder)
        require(rest.ty == "i64" and rest.op == "and" and rest.args[0] is total
                and rest.args[1].num == unroll-1, "chunk_partition")
    if adjusted:
        require(peel % unroll == 0 and bulk.args[1].num == 2**64-peel-unroll,
                "chunk_offset")
        n = total
    elif peel:
        require(total.op == "add" and total.args[1].num == 2**64-peel, "chunk_offset")
        n = total.args[0]
    elif d == 1:
        n = total
    else:
        require(total.op == "add", "chunk_count")
        div, inc = total.args
        require(inc.num == 1 and
                ((div.op == "lshr" and d in (2, 4) and div.args[1].num == d.bit_length()-1)
                 or (div.op == "udiv" and div.args[1].num == d)), "chunk_divisor")
        sub = div.args[0]
        require(sub.op == "add" and sub.args[1].num == 2**64-d, "chunk_offset")
        n = sub.args[0]
    require(n.local and n.ty == "i64", "chunk_length")
    # For N >= d the quotient of (N-d) by d, plus 1, is the quotient
    # of N by d. Parameterize by the Euclidean quotient and remainder.
    q, rem = z.BitVecs("chunks rem", 64)
    length = q*unit + rem + peel
    domain = z.And(z.UGT(q, 0), z.ULE(q, (2**63-1-peel)//unit), z.ULT(rem, unit))
    tv.env[total] = length if adjusted else q
    if unit > 1:
        tv.env[sub] = length - d
        tv.env[div] = q - 1
    big = (tv.env[total] & mask.args[1].num) - (peel if adjusted else 0)
    small = tv.env[total] & (unroll-1)
    tv.proof.check(z.Implies(domain, z.And(
        big + small == q, z.ULE(big, q), z.ULT(small, unroll),
        big & (unroll-1) == 0, (big != 0) == z.UGE(q, unroll))), "chunk_partition")

    def guard_pred(b, dest, length_expr):
        cond = fn.blocks[b][-1].args[0]
        require(cond.op == "icmp" and not cond.pred.startswith("s"), "chunk_guard")
        env = {n: length_expr}
        if b == dispatch and unit > 1:
            env[div] = q - 1

        def get(x):
            if x in env:
                return env[x]
            if x.num is not None:
                return bv(x.num, 64)
            require(x.op in ("add", "icmp"), "chunk_guard_expression")
            return lift(x, get, tv.check)

        return main.branch(b, dest, get)

    raw_n = z.BitVec("original_length", 64)
    entry = guard_pred(guard, dispatch, raw_n)
    if peel and not indexed:
        prev = one(fn.pred[guard], "chunk_guard")
        require(fn.blocks[prev][-1].op == "br" and set(fn.succ[prev]) == {guard, exit_bb},
                "chunk_guard")
        entry = z.And(guard_pred(prev, guard, raw_n), entry)
    tv.proof.check(entry == z.UGE(raw_n, unit + peel), "chunk_guard")
    tv.proof.check(z.Implies(domain, guard_pred(dispatch, main.pre, length)
                            == z.UGE(q, unroll)), "chunk_dispatch")

    # Both control blocks are bypassed. Require a pure remainder test and
    # prove every assume on the incoming edge used by the original loop.
    if not folded:
        tv.env[rest] = small
    elif unit == 1:
        cond = fn.blocks[join][-1].args[0]
        require(cond.op == "icmp", "tail_guard")
        rest = one([x for x in cond.args if x.op == "and"], "chunk_partition")
        require(rest.args[0] is total and rest.args[1].num == 1, "chunk_partition")
        tv.env[rest] = small
    tv.path = domain
    for b in ([join] if folded else [join, tailpre]):
        for v in fn.blocks[b][:-1]:
            if v.op == "phi" and b == tailpre:
                continue
            require(v.op in ("icmp", "and") or (v.op == "call" and v.intrinsic == "llvm.assume"),
                    "chunk_bridge")
            tv.instruction(v)
        if b == join:
            tv.check(main.branch(join, tailpre, tv.get) == (small != 0), "tail_guard")
            tv.path = z.And(domain, small != 0)

    # A peeled initial element must come from a load in the dispatch block.
    # Ensure it cannot be invalidated before reaching the transformed edge.
    first = None
    if indexed:
        current = main.stores[0].args[1]
        while current.op == "gep" and current.bb in region:
            current = current.args[0]
        dst = current
        if any(v.ty == "i8" for v in main.phis):
            first = one([s for s in main.initial.values() if s.ty == "i8"], "chunk_seed")
            require(d == 1 and first.op == "load" and first.bb == dispatch and
                    first.args[0] is dst, "chunk_seed")
            first.memory_check()
            after = fn.blocks[dispatch][fn.blocks[dispatch].index(first)+1:] + fn.blocks[main.pre]
            require(all(x.op in ("add", "and", "icmp", "br") for x in after), "seed_clobber")
    elif peel:
        first = one([s for s in main.initial.values() if s.ty == "i8"], "chunk_seed")
        require(first.op == "load" and first.bb == dispatch, "chunk_seed")
        first.memory_check()
        after = fn.blocks[dispatch][fn.blocks[dispatch].index(first)+1:] + fn.blocks[main.pre]
        require(all(x.op in ("add", "and", "icmp", "br") for x in after), "seed_clobber")
        dst = first.args[0]
        current = one({x.args[0] for x in main.code if x.op == "gep"
                       and x.args[0].bb not in region}, "chunk_base")
        require(current.op == "gep" and current.scale == 1 and current.args[0] is dst
                and current.args[-1].num == 1, "chunk_base")
    else:
        dst = one([s for s in main.initial.values() if s.ty == "ptr"], "chunk_base")
        current = dst
    require(dst.local and dst.ty == "ptr", "chunk_pointer")

    def segment(part, factor, bound, prefix, previous):
        r = part.r
        require(len(r.stores) == factor*unit and (indexed or len(r.loads) == len(r.stores)) and
                all(v.ty == "i8" for v in r.loads) and
                all(v.args[0].ty == "i8" for v in r.stores), "chunk_footprint")
        # The local counter is reset in the tail. The data cursor and
        # per-lane accumulators are transferred from the main latch.
        j = z.BitVec("chunk_index" if previous is None else "tail_index", 64)
        k = prefix + j
        part.env[bulk] = big - unroll if adjusted else big
        if not folded:
            part.env[rest] = small
        part.path = z.And(z.UGE(bound, factor), z.ULE(j, bound-factor),
                          j & (factor-1) == 0, bound & (factor-1) == 0)
        expected, lanes, transferred = {}, {}, {}
        for phi, init in r.initial.items():
            if init.num == 0 and phi.ty == "i64":
                part.env[phi], expected[phi] = j, j + factor
                if peel and not indexed:
                    transferred[r.update[phi]] = "cursor"
                continue
            if previous is not None:
                require(init.op == "phi" and init.bb == tailpre, "chunk_transfer")
                role = previous.get(init.incoming[join])
                require(role is not None, "chunk_transfer")
            elif indexed and phi.ty == "i64" and init.num == d:
                role = "cursor"
            elif phi.ty == "ptr":
                require(init is current, "chunk_cursor")
                role = "cursor"
            else:
                require(init is first if peel else init.num == 0, "chunk_seed")
                role = None
            if role == "cursor":
                if peel:
                    require(phi.ty == "i64", "chunk_index")
                    start = k + d if indexed else k
                    part.env[phi], expected[phi] = start, start + factor
                else:
                    require(phi.ty == "ptr", "chunk_cursor")
                    part.env[phi] = Pointer(current, k*d)
                    expected[phi] = Pointer(current, (k+factor)*d)
                transferred[r.update[phi]] = role
            else:
                last = [v.args[0] for v in r.stores[-d:]]
                require(phi.ty == "i8" and r.update[phi] in last, "chunk_carry")
                lane = last.index(r.update[phi])
                require(previous is None or role == lane, "chunk_transfer")
                transferred[r.update[phi]] = lane
                lanes[lane] = part.env[phi] = z.BitVec(f"carry{factor}_{lane}", 8)
        require(len(lanes) == d or indexed and not lanes, "chunk_carry")
        for v in r.code:
            part.instruction(v)
        for phi, want in expected.items():
            actual = part.get(r.update[phi])
            if isinstance(want, Pointer):
                require(actual.root is current, "chunk_cursor")
                actual, want = actual.offset, want.offset
            part.check(actual == want, "chunk_step")
        part.check(r.branch(r.latch, r.head, part.get) == z.ULT(j + factor, bound),
                   "chunk_latch")
        if indexed:
            from .horizontal import recurrence
            part.k, part.start = j, d
            history = [lanes.get(i, z.BitVec(f"prev_{factor}_{i}", 8)) for i in range(d)]
            recurrence(part, dst, k+d, history)
            return transferred
        for i, ((p, x, done), (out, y, _)) in enumerate(zip(part.reads, part.writes)):
            require(p.root is out.root is current and done <= i, "chunk_memory")
            offset = k*d+i
            part.check(z.And(p.offset == offset, out.offset == offset), "chunk_address")
            carry = lanes[i] if i < d else part.writes[i-d][1]
            part.check(y == x + carry, "chunk_value")
        return transferred

    # A complete group fits in q, hence every byte through its last lane
    # fits in the rounded slice, including the peeled byte for d=1.
    last = z.BitVec("last_chunk", 64)
    # Prove strict monotonicity by one-step induction and the endpoint
    # bound separately. This avoids a large multiplier comparison for d=3.
    tv.proof.check(z.Implies(z.ULT(last, (2**63-1-peel)//unit),
                             z.ULT(last*unit + peel, (last+1)*unit + peel)), "chunk_step_bounds")
    tv.proof.check(z.Implies(domain, z.ULT(q*unit + peel - 1, length)), "chunk_bounds")
    state = segment(tv, unroll, big, bv(0), None)
    digest = main.digest(tv.cert)
    if folded:
        # For U=2 the remainder is a straight-line block. Validate all
        # effects and the actual transfers before executing one last step.
        from .horizontal import recurrence
        tv.reads, tv.writes = [], []
        tv.path = z.And(domain, small == 1)
        tv.start = d if indexed else 0
        history = [z.BitVec(f"tail_carry_{i}", 8) for i in range(d)]
        for v in fn.blocks[tailpre][:-1]:
            if v.op == "phi":
                role = state.get(v.incoming[join])
                require(role is not None, "chunk_transfer")
                if role == "cursor":
                    tv.env[v] = big + d if indexed else Pointer(dst, big*d)
                else:
                    tv.env[v] = history[role]
                continue
            require(v.op in PURE or v.op in ("load", "store"), "chunk_bridge")
            if v.op in ("load", "store"):
                v.memory_check()
                require((v.ty if v.op == "load" else v.args[0].ty) == "i8", "chunk_type")
            tv.instruction(v)
        require(len(tv.writes) == unit, "tail_count")
        recurrence(tv, dst, big*unit + peel, history)
    else:
        segment(tail, 1, small, big, state)
        digest = hashlib.sha256((digest + remainder.digest(tv.cert)).encode()).hexdigest()
    tv.site.update(exit=exit_bb, args=[dst.token(), n.token()], incoming={}, chunks=unit,
                   tv_proof=tv.proof.prove(digest, unroll))
    main.blocks.update(region)
    return tv.site


def vector_scan(tv):
    """Compose a vector prologue with the unrolled four-channel scan.

    Redirect the edge *before* the dispatch. A main-loop-only substitution
    would lose the carry produced by the first few pixels.
    """
    fn, main = tv.fn, tv.r
    factor = len(main.stores)
    require(factor in (2, 4, 8), "chunk_unroll")
    join, done = main.pre, main.normal
    pro = one([b for b in fn.pred[join] if b in fn.succ[b]], "chunk_prologue")
    first = type(tv)(fn, pro, tv.cert)
    first.proof = tv.proof
    prefix = first.r
    dispatch = prefix.pre
    guard = one(fn.pred[dispatch], "chunk_guard")
    region = {dispatch, pro, join, main.head}
    require(len(region | {guard, done}) == 6
            and prefix.normal == join and set(fn.pred[join]) == {dispatch, pro}
            and set(fn.succ[dispatch]) == {join, pro}
            and set(fn.succ[guard]) == {dispatch, done}
            and set(fn.succ[join]) == {done, main.head}
            and fn.blocks[done][0].op != "phi", "chunk_edges")
    for b in region:
        require(all(user.bb in region for v in fn.blocks[b] for user, _ in fn.users[v]),
                "chunk_escape")
    for b in (guard, dispatch, join):
        require(fn.blocks[b][-1].op == "br", "chunk_branch")

    cursor = one([v for v in prefix.phis if v.ty == "ptr"], "chunk_cursor")
    carry = one([v for v in prefix.phis if v.ty == "<4 x i8>"], "chunk_carry")
    counter = one([v for v in prefix.phis if v.ty == "i64" and prefix.initial[v].num == 0],
                  "chunk_counter")
    remain = one(set(prefix.phis) - {cursor, carry, counter}, "chunk_count")
    dst, length = prefix.initial[cursor], prefix.initial[remain]
    require(dst.local and dst.bb not in region and length.bb not in region
            and length.ty == "i64" and length.op == "and"
            and length.args[1].num in (2**63-4, 2**64-4), "chunk_length")
    raw = tv.get(length.args[0])
    n = tv.env[length] = raw & length.args[1].num
    first.env = tv.env.copy()
    for x in first.get(prefix.initial[carry]):
        first.check(x == 0, "chunk_seed")
    cond = fn.blocks[guard][-1].args[0]
    require(cond.op == "icmp", "chunk_guard")
    tv.env[cond] = lift(cond, tv.get, tv.check)
    tv.check(main.branch(guard, dispatch, tv.get) == (n != 0), "chunk_guard")

    # Both sides of the join transfer exactly the same three roles.
    roles = {}
    for phi, init in main.initial.items():
        require(init.op == "phi" and init.bb == join, "chunk_transfer")
        role = one([v for v in (cursor, remain, carry)
                    if init.incoming[dispatch] is prefix.initial[v]
                    and init.incoming[pro] is prefix.update[v]], "chunk_transfer")
        require(role not in roles, "chunk_transfer")
        roles[role] = phi
    require(len(roles) == 3, "chunk_transfer")

    group = factor * 4
    small = n & (group - 1)
    tv.path = z.UGE(n, tv.site["threshold"])
    tv.check(z.And(z.ULT(small, group), small & 3 == 0, z.ULT(small, n),
                   (n - small) & (group - 1) == 0), "chunk_partition")
    for b in (dispatch, join):
        for inst in fn.blocks[b][:-1]:
            if inst.op == "phi" and b == join:
                continue
            require(inst.op in ("add", "sub", "and", "lshr", "icmp"), "chunk_bridge")
            tv.instruction(inst)
        if b == dispatch:
            tv.check(main.branch(b, pro, tv.get) == (small != 0), "chunk_dispatch")
            first.env = tv.env.copy()
        else:
            tv.check(main.branch(b, main.head, tv.get) == z.ULT(small, n), "chunk_join")

    def segment(part, step, start, end, states):
        r = part.r
        require(r.head == r.latch and not r.early and
                len(r.loads) == len(r.stores) == step//4 and
                all(v.ty == "<4 x i8>" for v in r.loads) and
                all(v.args[0].ty == "<4 x i8>" for v in r.stores), "chunk_footprint")
        k = z.BitVec(f"byte_index{step}", 64)
        part.path = z.And(z.UGE(n, tv.site["threshold"]), z.UGE(k, start),
                          z.ULT(k, end), (end-k) & (step-1) == 0)
        part.check(z.And(z.UGT(k+step, k), z.ULE(k+step, end),
                         z.ULT(k+step-1, n)), "chunk_bounds")
        part.env[states[cursor]] = Pointer(dst, k)
        part.env[states[remain]] = n - k
        lanes = tuple(z.BitVec(f"byte_carry{step}_{j}", 8) for j in range(4))
        part.env[states[carry]] = lanes
        if part is first:
            part.env[counter] = z.LShR(k, 2)
        for inst in r.code:
            part.instruction(inst)
        if part is first:
            part.check(part.get(r.update[counter]) == z.LShR(k+step, 2), "chunk_counter")
        ptr = part.get(r.update[states[cursor]])
        require(ptr.root is dst, "chunk_cursor")
        part.check(z.And(ptr.offset == k+step,
                         part.get(r.update[states[remain]]) == n-(k+step)), "chunk_step")
        part.check(r.branch(r.latch, r.head, part.get) == z.ULT(k+step, end), "chunk_latch")
        for i, ((addr, x, writes), (out, y, _)) in enumerate(zip(part.reads, part.writes)):
            require(addr.root is out.root is dst and writes <= i, "chunk_memory")
            part.check(z.And(addr.offset == k+i, out.offset == k+i), "chunk_address")
            prev = lanes[i] if i < 4 else part.writes[i-4][1]
            part.check(y == x + prev, "chunk_value")
        for j, x in enumerate(part.get(r.update[states[carry]])):
            part.check(x == part.writes[step-4+j][1], "chunk_carry")

    segment(first, 4, bv(0), small, {v: v for v in (cursor, remain, carry)})
    segment(tv, group, small, n, roles)
    digest = hashlib.sha256((prefix.digest(tv.cert) + main.digest(tv.cert)).encode()).hexdigest()
    main.blocks.update(region)
    tv.site.update(preheader=guard, header=dispatch, args=[dst.token(), length.token()],
                   incoming={}, chunks=4, tv_proof=tv.proof.prove(digest, factor))
    return tv.site

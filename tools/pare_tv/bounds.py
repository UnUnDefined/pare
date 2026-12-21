"""Witnesses for non-empty subranges at the redirected edge."""
from functools import cache

import z3 as z

from .bv import Pointer, bv, compare, lift
from .llvm import Reject, require


def guards(fn, region):
    """Only mandatory edges, excluding backedges of enclosing loops."""
    b, dst = region.pre, region.head
    seen = set()
    while b not in seen and b not in region.blocks:
        seen.add(b)
        term = fn.blocks[b][-1]
        if term.op == "br" and len(set(fn.succ[b])) == 2:
            yield term.args[0], fn.succ[b][0] == dst
        for inst in fn.blocks[b][:-1]:
            if inst.op == "call" and inst.args and inst.args[0].op == "icmp":
                try:
                    if inst.intrinsic == "llvm.assume":
                        yield inst.args[0], True
                except Reject:
                    pass
        parents = fn.pred[b]
        if len(parents) > 1:
            before = fn.reachable(skip=b)
            parents = [p for p in parents if p in before]
        if len(parents) != 1 or len(seen) >= 16:
            break
        b, dst = parents[0], b


def available(tv, value):
    return (value.bb not in tv.r.blocks and
            (value.bb is None or value.bb == tv.r.pre or
             tv.r.pre not in tv.fn.reachable(skip=value.bb)))


def difference(tv, start_ptr, end_ptr, first, last, *, ordered=False):
    """Match dominating SSA expressions, then prove the guard independently.

    first/last are offsets at a common root. For two explicit pointers
    use their actual integer addresses, never an assumed common ordering.
    """
    @cache
    def integer(x):
        require(x.ty == "i64" and x.bb not in tv.r.blocks, "end_pointer")
        if x.op in ("add", "sub"):
            return lift(x, integer, tv.check)
        if x.op == "xor" and x.args[1].num == 2**64-1:
            return -integer(x.args[0]) - 1
        if x.op == "ptrtoint":
            return lift(x, tv.get, tv.check)
        return tv.get(x)

    safe = []
    if last is None:
        tv.explicit_end = True

        def raw(p):
            return z.BitVec(f"base{p.ref}", 64)
        start, end = raw(start_ptr), raw(end_ptr)
        ordered = True
    else:
        start, end = bv(0), integer(last)
        for x in first:
            nxt = start + integer(x)
            safe.append(z.UGE(nxt, start))
            start = nxt
    delta = end - start
    # Filter syntactically first. Dominance and the actual equality are
    # checked even for expressions normalized by the simplifier.
    for length in tv.fn.values.copy().values():
        if (length.op not in ("add", "sub") or length.ty != "i64"
                or not available(tv, length)):
            continue
        try:
            equal = integer(length) == delta
        except Reject:
            continue
        if z.is_true(z.simplify(equal, bv_sort_ac=True)):
            break
    else:
        raise Reject("end_pointer")
    tv.check(equal, "end_pointer")
    facts = []
    for cond, take in guards(tv.fn, tv.r):
        if cond.op != "icmp" or cond.pred.startswith("s"):
            continue
        a, b = cond.args
        if a.ty == "i64":
            test = compare(cond.pred, integer(a), integer(b))
        elif (a.ty == "ptr" and end_ptr and {a, b} == {start_ptr, end_ptr}
              and (ordered or cond.pred in ("eq", "ne"))):
            x, y = (start, end) if a is start_ptr else (end, start)
            test = compare(cond.pred, x, y)
        else:
            continue
        facts.append(test == take)
    require(facts, "length_guard")
    # Keep equality apart from the ordering proof. Normalizing the
    # commutative sums avoids bit-blasting equivalent reassociations.
    different = z.simplify(start != end, bv_sort_ac=True)
    tv.check(z.Implies(z.And(*facts), different), "length_guard")
    tv.check(z.Implies(z.And(*facts), z.And(z.ULE(start, end), *safe)), "adjusted_length")
    return length


def pointer_range(tv, start, end):
    require(start.local and end.local and start is not end, "end_pointer")
    ordered = False
    if end.op == "gep" and end.scale == 1 and len(end.args) == 2:
        root = start
        offsets = []
        ordered = end.ordered
        while root is not end.args[0] and root.op == "gep":
            require(root.scale == 1 and len(root.args) == 2 and len(offsets) < 8,
                    "pointer_comparison")
            ordered &= root.ordered
            offsets.append(root.args[1])
            root = root.args[0]
        if root is end.args[0]:
            length = difference(tv, start, end, reversed(offsets), end.args[1], ordered=ordered)
        else:
            length = difference(tv, start, end, None, None)
            ordered = True
    else:
        length = difference(tv, start, end, None, None)
        ordered = True
    tv.suffix, tv.end = start, end
    tv.n = tv.env[length] = z.BitVec("suffix_length", 64)
    tv.env[end] = Pointer(start, tv.n, ordered)
    return length


def index_range(tv, cursor, end):
    first = tv.r.initial[cursor]
    require(first.local and first is not end and first.ty == "i64", "cursor_start")
    tv.cursor, tv.origin, tv.absolute_end = cursor, first, end
    tv.suffix = True
    length = difference(tv, None, None, [first], end)
    # The transition is universal in the relative length. Preserve the
    # endpoint identity without a BV subtraction inside every k-bound.
    tv.n = z.BitVec("cursor_length", 64)
    if end.num is None:
        tv.env[end] = tv.get(first) + tv.n
    else:
        tv.env[first] = tv.get(end) - tv.n
    tv.env[length] = tv.n
    for phi, init in tv.r.initial.items():
        if phi.ty == "ptr" and init.op == "gep" and init.args[-1] is first:
            tv.env[init] = lift(init, tv.get, tv.check)
    return length


def sub_pointer(tv, base):
    for inst, index in tv.fn.users[base]:
        if (index == 0 and inst.op == "gep" and len(inst.args) == 2
                and inst.args[1] is tv.origin and inst.scale == 1 and available(tv, inst)):
            ptr = lift(inst, tv.get, tv.check)
            require(ptr.root is base, "cursor_pointer")
            tv.check(ptr.offset == tv.get(tv.origin), "cursor_pointer")
            return inst
    raise Reject("cursor_pointer")

"""Witnesses for non-empty subranges at the redirected edge."""

import z3 as z

from . import egraph
from .bv import BINARY, Pointer, bv, compare, lift, width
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
    if tv.fn.values.get(value.ref) is not value:
        return False
    if value.bb is None:
        return value in tv.fn.params or value.num is not None or value.null
    if value.bb in tv.r.blocks:
        return False
    if value.bb not in tv.dominates:
        tv.dominates[value.bb] = (value.bb == tv.r.pre or
                                  tv.r.pre not in tv.fn.reachable(skip=value.bb))
    return tv.dominates[value.bb]


def byte_path(ptr, stop=None):
    """Return the raw GEP chain in evaluation order, preserving provenance."""
    chain = []
    while ptr is not stop and ptr.op == "gep":
        require(len(chain) < 24, "expression_depth")
        if ptr.scale != 1 or ptr.args[-1].ty != "i64":
            break
        chain.append(ptr)
        ptr = ptr.args[0]
    return ptr, chain[::-1]


class Entry:
    """Independent BV replay before introducing ANY transition abstractions."""

    def __init__(self, tv):
        self.tv, self.env = tv, {}

    def get(self, v, depth=0):
        if v in self.env:
            return self.env[v]
        require(depth <= 32 and len(self.env) < 256, "expression_budget")
        require(v.bb not in self.tv.r.blocks, "loop_variant_bound")
        if v.num is not None:
            return bv(v.num, width(v.ty))
        require(v.local, "undef_or_poison")
        if v.op == "xor" and v.ty == "i64" and v.args[1].num == 2**64-1:
            result = -self.get(v.args[0], depth+1) - 1
        elif v.op in BINARY or v.op in ("ptrtoint", "trunc", "sext", "zext", "icmp", "select", "gep"):
            result = lift(v, lambda x: self.get(x, depth+1), self.tv.proof.check)
        elif v.ty == "ptr":
            result = Pointer(v, bv(0))
        else:
            result = z.BitVec(f"entry{len(self.env)}", width(v.ty))
        self.env[v] = result
        return result

    def facts(self, ordered_pair=None):
        facts = []
        for cond, take in guards(self.tv.fn, self.tv.r):
            if cond.op in ("and", "or", "xor", "select") and cond.ty == "i1":
                try:
                    facts.append(self.get(cond) == int(take))
                except Reject:
                    pass
                continue
            if cond.op != "icmp" or cond.pred.startswith("s"):
                continue
            a, b = cond.args
            if a.ty not in ("ptr", "i64") or any(not available(self.tv, v) for v in (a, b)):
                continue
            try:
                x, y = self.get(a), self.get(b)
                if a.ty == "ptr" and ordered_pair and {a, b} == ordered_pair:
                    x, y = address(x), address(y)
                test = compare(cond.pred, x, y)
            except Reject:
                continue
            facts.append(test == take)
        # On a join, an incoming condition is not individually mandatory.
        # Use their disjunction only when it covers every predecessor.
        fn, pre = self.tv.fn, self.tv.r.pre
        parents = fn.pred[pre]
        if 1 < len(parents) <= 4:
            incoming = []
            for parent in parents:
                term = fn.blocks[parent][-1]
                if term.op != "br" or len(set(fn.succ[parent])) != 2:
                    break
                cond = term.args[0]
                if (cond.op != "icmp" or cond.pred.startswith("s") or
                        not all(available(self.tv, v) for v in cond.args)):
                    break
                try:
                    incoming.append(self.get(cond) == int(fn.succ[parent][0] == pre))
                except Reject:
                    break
            else:
                facts.append(z.Or(*incoming))
        require(facts, "length_guard")
        return z.And(*facts)

    def offset(self, chain, safe):
        total = bv(0)
        for gep in chain:
            nxt = total + self.get(gep.args[-1])
            safe.append(z.UGE(nxt, total))
            total = nxt
        return total


def address(ptr):
    return z.BitVec(f"base{ptr.root.ref}", 64) + ptr.offset


def candidates(tv, operands):
    # Do not enumerate every local of a large function in the e-graph.
    # Prefer direct operands, then nearby definitions using those operands.
    seen, todo = {}, list(operands)
    while todo and len(seen) < 24:
        x = todo.pop(0)
        if x in seen:
            continue
        seen[x] = None
        if x.ty == "i64" and x.local and available(tv, x):
            yield x
        if x.op in ("gep", "ptrtoint", "select", "zext", "trunc", "sext", *BINARY):
            todo.extend(x.args)
    for v in reversed(tv.fn.blocks[tv.r.pre]):
        if v not in seen and v.ty == "i64" and v.op in ("select", "zext", "trunc", *BINARY):
            yield v
    users = dict.fromkeys(v for x in seen for v, _ in tv.fn.users[x])
    for v in list(users):
        if v.op == "ptrtoint":
            users.update((user, None) for user, _ in tv.fn.users[v])
    for v in users:
        if (v.bb != tv.r.pre and v not in seen and v.ty == "i64"
                and v.op in ("select", "zext", "trunc", *BINARY) and available(tv, v)):
            yield v


def difference(tv, first, last):
    pointer = first.ty == "ptr"
    goal = ("Sub", ("Addr", last), ("Addr", first)) if pointer else ("Sub", last, first)
    choices = []
    for v in candidates(tv, [first, last]):
        if v not in (first, last):
            choices.append(v)
        if len(choices) >= 16:
            break
    length = egraph.propose(goal, choices)
    # Use original LLVM operands, never the extracted syntax, for all proofs.
    entry = Entry(tv)
    safe = []
    if pointer:
        base, left = byte_path(first)
        root, right = byte_path(last)
        if root is base:
            b = entry.offset(right, safe)
            facts = entry.facts()
            # Each unsigned index must fit in the remaining range. By
            # induction this proves both prefix no-wrap and start <= end,
            # without bit-blasting an extra reassociation of the full sum.
            a, room = bv(0), b
            for gep in left:
                index = gep.args[-1]
                offset = entry.get(index)
                # LLVM can fold nested byte GEPs into one sum. When the
                # IR computes n-x, prove x <= n and y <= n-x directly.
                # This stronger witness also rules out a wrapped sum.
                split = None
                if index.op == "add" and len(left) == len(right) == 1:
                    end = right[0].args[-1]
                    split = next((j for j, x in enumerate(index.args)
                                  if any(v in entry.env and v.op == "sub" and v.args == [end, x]
                                         for v, _ in tv.fn.users[x])), None)
                if split is not None:
                    x, y = entry.get(index.args[split]), entry.get(index.args[1-split])
                    safe.extend((z.ULE(x, room), z.ULE(y, room - x)))
                else:
                    safe.append(z.ULE(offset, room))
                a, room = a + offset, room - offset
            tv.ordered_end = all(v.ordered for v in left + right)
        else:
            # A separately supplied absolute end is usable only with a
            # proved unsigned address order. Never rebase a foreign GEP.
            require(first.op != "gep" and last.op != "gep", "pointer_comparison")
            require(all(user.op == "icmp" for user, _ in tv.fn.users[last]
                        if user.bb in tv.r.blocks), "pointer_provenance")
            tv.explicit_end = tv.ordered_end = True
            a, b = address(entry.get(first)), address(entry.get(last))
            safe.append(z.ULE(a, b))
            facts = entry.facts({first, last})
    else:
        a, b = entry.get(first), entry.get(last)
        safe.append(z.ULE(a, b))
        facts = entry.facts()
    delta = b - a
    if length is None:
        # LLVM also encodes -x as (~x)+1. Retain the affine matcher for
        # expressions beyond the saturation budget. Replay either witness.
        for candidate in choices:
            try:
                equality = entry.get(candidate) == delta
            except Reject:
                continue
            if z.is_true(z.simplify(equality, bv_sort_ac=True)):
                length = candidate
                break
    require(length is not None and length not in (first, last), "end_pointer")
    tv.verify_witness(length, entry, delta, "end_pointer")
    tv.proof.check(z.Implies(facts, z.simplify(a != b, bv_sort_ac=True)), "length_guard")
    tv.proof.check(z.Implies(facts, z.And(*safe)), "adjusted_length")
    return length


def pointer_range(tv, start, end):
    require(start.local and end.local and start is not end, "end_pointer")
    length = difference(tv, start, end)
    tv.suffix, tv.end = start, end
    tv.n = tv.env[length] = z.BitVec("suffix_length", 64)
    tv.env[end] = Pointer(start, tv.n, tv.ordered_end)
    return length


def index_range(tv, cursor, end):
    first = tv.r.initial[cursor]
    require(first.local and first is not end and first.ty == "i64", "cursor_start")
    tv.cursor, tv.origin, tv.absolute_end = cursor, first, end
    tv.suffix = True
    length = difference(tv, first, end)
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
    choices, todo = [], [base]
    while todo and len(choices) < 12:
        for inst, index in tv.fn.users[todo.pop(0)]:
            if (index == 0 and inst.op == "gep" and available(tv, inst)
                    and inst.scale == 1 and inst.args[-1].ty == "i64"):
                choices.append(inst)
                todo.append(inst)
                if len(choices) == 12:
                    break
    ptr = egraph.propose(("Gep", base, tv.origin), choices)
    require(ptr is not None and available(tv, ptr), "cursor_pointer")
    root, chain = byte_path(ptr, base)
    require(root is base, "cursor_pointer")
    entry = Entry(tv)
    safe = []
    offset = entry.offset(chain, safe)
    tv.proof.check(offset == entry.get(tv.origin), "cursor_pointer")
    if len(chain) > 1:
        tv.proof.check(z.Implies(entry.facts(), z.And(*safe)), "adjusted_length")
    return ptr


def remaining(tv, bound):
    """Match the latch input. The complete recurrence and latch are replayed."""
    if bound.num != 0 or tv.u != 1:
        return None
    test = tv.bound_test
    for phi, update in tv.r.update.items():
        if (phi.ty == "i64" and update in test.args and update.op in ("add", "sub")
                and phi in update.args and tv.r.initial[phi].local):
            return phi
    return None


def nonempty(tv):
    """Prove a mandatory non-empty guard across intervening pure blocks."""
    entry = Entry(tv)
    n = entry.get(tv.length)
    tests = []
    for cond, take in guards(tv.fn, tv.r):
        if (cond.op == "icmp" and not cond.pred.startswith("s") and
                cond.args[0].ty in ("i64", "ptr") and available(tv, cond)):
            tests.append((cond, take))
    for positive, op in ((True, "Ne"), (False, "Eq")):
        choices = [v for v, take in tests if take == positive][:8]
        candidate = egraph.propose((op, tv.length, 0), choices)
        if candidate is not None:
            require((candidate, positive) in tests, "unrelated_guard")
            tv.proof.check((entry.get(candidate) == int(positive)) == (n != 0), "length_guard")
            break
    else:
        # Stronger unsigned comparisons may only be useful in combination.
        tv.proof.check(z.Implies(entry.facts(), n != 0), "length_guard")
    if tv.length.op == "add":
        a, b = tv.length.args
        safe = (z.UGE(entry.get(a), -bv(b.num)) if b.num is not None and b.num >= 1 << 63
                else z.UGE(n, entry.get(a)))
        tv.proof.check(z.Implies(entry.facts(), safe), "adjusted_length")
    if tv.no_underflow:
        # The transition uses independent, generalized lengths. Reconstruct
        # every subtraction in the same entry environment as the guards.
        safe = [z.UGE(entry.get(v.args[0]), entry.get(v.args[1]))
                for v in tv.extent_terms if v.op == "sub"]
        tv.proof.check(z.Implies(entry.facts(), z.And(*safe)), "adjusted_length")


def _live_extents(tv):
    """Walk a mandatory edge chain backwards, stopping at lifetime barriers.

    A parameter fact holds at function entry. An assume holds at its call.
    An intervening call may free or remap the buffer. Do not carry either
    fact across such a call, a join, or a backedge.
    """
    fn, b = tv.fn, tv.r.pre
    seen = set()
    while b not in seen and b not in tv.r.blocks:
        seen.add(b)
        if fn.blocks[b][-1].op not in ("br", "switch"):
            return
        for inst in reversed(fn.blocks[b][:-1]):
            if inst.op == "call":
                if inst.dereferenceable_bundles:
                    yield from inst.dereferenceable_bundles
                else:
                    try:
                        if inst.intrinsic != "llvm.assume":
                            return
                    except Reject:
                        return
        if b == fn.entry:
            for param in fn.params:
                if param.ty == "ptr" and param.dereferenceable:
                    yield param, param.dereferenceable
            return
        if len(fn.pred[b]) != 1:
            return
        b, = fn.pred[b]


def require_dereferenceable(tv, ptr, length):
    """Prove the *entire* byte extent for a potentially overreading search.

    Replay original entry operands. In particular don't use the transition's
    generalized length, a path after the hit, or a wrapped offset + length.
    """
    entry = Entry(tv)
    witnesses = []
    for base, count in _live_extents(tv):
        root, chain = byte_path(ptr, base)
        if root is not base:
            continue
        if not isinstance(count, int) and not available(tv, count):
            continue
        capacity = bv(count) if isinstance(count, int) else entry.get(count)
        # Subtract only after proving room for each nonnegative GEP.
        checks = []
        for gep in chain:
            delta = entry.get(gep.args[-1])
            checks.extend((delta >= 0, z.ULE(delta, capacity)))
            capacity = capacity - delta
        witnesses.append(z.And(*checks, z.ULE(entry.get(length), capacity)))
    require(witnesses, "unproved_dereferenceable")
    facts = z.BoolVal(True)
    if length.num is None:
        try:
            facts = entry.facts()
        except Reject as exc:
            if str(exc) != "length_guard":
                raise
    tv.proof.check(z.Implies(facts, z.Or(*witnesses)), "unproved_dereferenceable")

"""Discover a natural loop from the verified CFG. Never infer edges from labels."""
import hashlib
import json
import re

import z3 as z

from .bv import INTRINSIC, PURE, VECTORS, VECTOR_CALL
from .llvm import require


class Region:
    def __init__(self, fn, head, *, multi_entry=False):
        self.fn, self.head = fn, head
        require(head in fn.blocks and head in fn.reachable(), "missing_header")
        before = fn.reachable(skip=head)
        outside = [b for b in fn.pred[head] if b in before]
        back = [b for b in fn.pred[head] if b not in before]
        require(len(back) == 1 and 1 <= len(outside) <= (4 if multi_entry else 1), "loop_entry")
        # A plan redirects exactly one incoming edge. Other entries retain
        # their original header PHIs, guards and scalar transitions.
        self.pre = next((b for b in outside if len(fn.succ[b]) == 2
                         and fn.blocks[b][-1].op == "br"), outside[0])
        self.latch = back[0]
        require(fn.succ[self.pre].count(head) == 1, "loop_entry")
        require(fn.blocks[self.pre][-1].op == "br", "preheader_branch")
        body, stack = {head}, back[:]
        while stack:
            b = stack.pop()
            if b not in body:
                require(b not in before and len(body) < 64, "multiple_entry")
                body.add(b)
                stack.extend(fn.pred[b])
        # Delete the unique backedge. Every body block must now appear in
        # topological order, with no second entry or inner cycle.
        self.order, self.early, self.dag = [], {}, False
        pending = set(body)
        while pending:
            ready = [b for b in pending if b == head or not pending.intersection(fn.pred[b])]
            require(ready, "loop_cfg")
            for b in sorted(ready):
                term = fn.blocks[b][-1]
                require(term.op in ("br", "switch"), "loop_cfg")
                if term.op == "switch":
                    require(term.args[0].ty == "i8" and len(fn.succ[b]) <= 257, "switch_type")
                cont = set(fn.succ[b]) & body
                exits = set(fn.succ[b]) - body
                require(cont and len(exits) <= 1, "loop_cfg")
                if b == self.latch:
                    require(term.op == "br" and cont == {head} and len(exits) == 1,
                            "latch_branch")
                    self.normal = exits.pop()
                elif exits:
                    self.early[b] = exits.pop()
                if len(cont) > 1 or term.op == "switch":
                    self.dag = True
                self.order.append(b)
                pending.remove(b)
        require(self.order[0] == head and self.order[-1] == self.latch
                and self.normal != self.pre, "loop_cfg")
        self.bridge = {}
        for src, dst in list(self.early.items()):
            if dst != self.normal and fn.succ[dst] == [self.normal] and set(fn.pred[dst]) == {src}:
                require(fn.blocks[dst][-1].op == "br", "bridge_branch")
                self.bridge[src] = dst
                self.early[src] = self.normal
        self.blocks = body | set(self.bridge.values())
        destinations = set(self.early.values())
        require(len(destinations) <= 1 and self.pre not in destinations, "exit_count")
        if len(outside) > 1:
            # Match the native region walk. A subsequent traversal must
            # return through this same preheader, never a sibling entry.
            pending = [self.normal, *destinations]
            seen = {self.pre}
            while pending:
                b = pending.pop()
                if b not in seen:
                    require(b not in self.blocks, "exit_reentry")
                    seen.add(b)
                    pending.extend(fn.succ[b])
        self.hit = next(iter(destinations), None)
        self.split = self.hit is not None and self.hit != self.normal
        self.code = [v for b in self.order for v in fn.blocks[b]]
        self.phis = [v for v in fn.blocks[head] if v.op == "phi"]
        require(self.phis, "header_phi")
        self.dag |= any(v.op == "phi" and v.bb != head for v in self.code)
        require(not self.dag or len(body) <= 8, "loop_cfg")
        self.initial = {v: v.incoming[self.pre] for v in self.phis}
        self.update = {v: v.incoming[self.latch] for v in self.phis}
        self.loads = [v for v in self.code if v.op == "load"]
        self.stores = [v for v in self.code if v.op == "store"]
        for b in self.order + list(self.bridge.values()):
            for v in fn.blocks[b]:
                for size, ty in re.findall(r"<(\d+) x (i\d+|float|double)>", v.ty):
                    bits = int(ty[1:]) if ty.startswith("i") else 32 if ty == "float" else 64
                    require(int(size) * bits < 256, "wide_vector")
                require("<" not in v.ty or v.ty in VECTORS, "vector_type")
                if v.op in ("br", "switch"):
                    continue
                if b not in body:
                    require(v.op in PURE, "bridge_effect")
                require(v.op in PURE or v.op in ("load", "store", "phi"), "unsupported_" + v.op)
                if v.op in ("load", "store"):
                    v.memory_check()
                if v.op == "call":
                    require(v.intrinsic in ("llvm.assume", "llvm.experimental.noalias.scope.decl")
                            or INTRINSIC.fullmatch(v.intrinsic)
                            or VECTOR_CALL.fullmatch(v.intrinsic), "untrusted_call")
        # A pure hit block may build a suffix slice for the caller. Keep
        # it as the split destination, with the proved index as its input.
        # Its whitelist was checked above, including every intervening call.
        if len(self.early) == len(self.bridge) == 1:
            src, dst = next(iter(self.bridge.items()))
            if any(v.op in ("gep", "add", "sub") and
                   any(user.bb == self.normal for user, _ in fn.users[v])
                   for v in fn.blocks[dst]):
                self.bridge.clear()
                self.blocks.remove(dst)
                self.early[src] = self.hit = dst
                self.split = True
        self.exits = {self.normal: [(self.latch, None)]}
        for i, (src, dst) in enumerate(self.early.items()):
            self.exits.setdefault(dst, []).append((self.bridge.get(src, src), i))

    def edges(self, b, get):
        term, dst = self.fn.blocks[b][-1], self.fn.succ[b]
        if term.op == "switch":
            val = get(term.args[0])
            cases = [val == get(x) for x in term.cases]
            tests = [z.Not(z.Or(*cases)), *cases]
        elif len(dst) == 1:
            tests = [z.BoolVal(True)]
        else:
            test = get(term.args[0]) == 1
            tests = [test, z.Not(test)]
        result = {}
        for target, test in zip(dst, tests):
            result[target] = z.Or(result.get(target, False), test)
        return result

    def branch(self, b, dst, get):
        require(self.fn.blocks[b][-1].op == "br" and len(set(self.fn.succ[b])) == 2
                and dst in self.fn.succ[b], "conditional_branch")
        return get(self.fn.blocks[b][-1].args[0]) == int(self.fn.succ[b][0] == dst)

    def digest(self, cert):
        """Canonical first-use numbers for blocks, arguments and definitions."""
        ids = {}

        def number(x):
            return ids.setdefault(x, len(ids))

        def operand(x):
            return (x.ty, x.num, None if x.num is not None else number(x))

        rows = [cert]
        for b in self.order + list(self.bridge.values()):
            rows.append((number(b), list(map(number, self.fn.succ[b]))))
            for v in self.fn.blocks[b]:
                extra = None
                args = v.args
                if v.op == "call":
                    extra, args = v.intrinsic, args[:-1]
                elif v.op == "gep":
                    extra = v.scale, v.ordered
                elif v.op == "shufflevector":
                    extra = v.mask
                elif v.op == "icmp":
                    extra = v.pred
                elif v.op == "phi":
                    extra = list(map(number, v.sources))
                elif v.op == "switch":
                    args = [args[0], *v.cases]
                elif v.op == "br":
                    args = args[:1] if len(args) == 3 else []
                elif v.op in ("extractvalue", "insertvalue"):
                    extra = v.index
                rows.append((number(v), v.op, v.ty, extra, list(map(operand, args))))
        return hashlib.sha256(json.dumps(rows).encode()).hexdigest()

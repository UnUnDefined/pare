"""Discover a natural loop from the verified CFG. Never infer edges from labels."""
import hashlib
import json
import re

from .bv import INTRINSIC, PURE
from .llvm import require


class Region:
    def __init__(self, fn, head):
        self.fn, self.head = fn, head
        require(head in fn.blocks and head in fn.reachable(), "missing_header")
        before = fn.reachable(skip=head)
        outside = [b for b in fn.pred[head] if b in before]
        back = [b for b in fn.pred[head] if b not in before]
        require(len(outside) == len(back) == 1, "loop_entry")
        self.pre, self.latch = outside[0], back[0]
        require(fn.blocks[self.pre][-1].op == "br", "preheader_branch")
        body, stack = {head}, back[:]
        while stack:
            b = stack.pop()
            if b not in body:
                require(b not in before and len(body) < 64, "multiple_entry")
                body.add(b)
                stack.extend(fn.pred[b])
        # Each iteration is a spine with optional early exits. Reject inner
        # cycles and diamonds rather than silently skipping their effects.
        self.order, self.early = [], {}
        b = head
        while True:
            require(b not in self.order and fn.blocks[b][-1].op == "br", "loop_cfg")
            self.order.append(b)
            successors = fn.succ[b]
            cont = [t for t in successors if t in body]
            require(len(cont) == 1, "loop_cfg")
            exits = [t for t in successors if t not in body]
            if b == self.latch:
                require(cont == [head] and len(exits) == 1, "latch_branch")
                self.normal = exits[0]
                break
            if exits:
                self.early[b] = exits[0]
            b = cont[0]
        require(body == set(self.order) and self.normal != self.pre, "loop_cfg")
        self.bridge = {}
        for src, dst in list(self.early.items()):
            if dst != self.normal and fn.succ[dst] == [self.normal] and fn.pred[dst] == [src]:
                require(fn.blocks[dst][-1].op == "br", "bridge_branch")
                self.bridge[src] = dst
                self.early[src] = self.normal
        self.blocks = body | set(self.bridge.values())
        destinations = set(self.early.values())
        require(len(destinations) <= 1 and self.pre not in destinations, "exit_count")
        self.hit = next(iter(destinations), None)
        self.split = self.hit is not None and self.hit != self.normal
        self.code = [v for b in self.order for v in fn.blocks[b]]
        self.phis = [v for v in self.code if v.op == "phi"]
        require(self.phis and all(v.bb == head for v in self.phis), "header_phi")
        self.initial = {v: v.incoming[self.pre] for v in self.phis}
        self.update = {v: v.incoming[self.latch] for v in self.phis}
        self.loads = [v for v in self.code if v.op == "load"]
        self.stores = [v for v in self.code if v.op == "store"]
        for b in self.order + list(self.bridge.values()):
            for v in fn.blocks[b]:
                for size, ty in re.findall(r"<(\d+) x (i\d+|float|double)>", v.ty):
                    bits = int(ty[1:]) if ty.startswith("i") else 32 if ty == "float" else 64
                    require(int(size) * bits < 256, "wide_vector")
                require("<" not in v.ty, "vector_type")
                if v.op == "br":
                    continue
                if b not in body:
                    require(v.op in PURE, "bridge_effect")
                require(v.op in PURE or v.op in ("load", "store", "phi"), "unsupported_" + v.op)
                if v.op in ("load", "store"):
                    v.memory_check()
                if v.op == "call":
                    require(v.intrinsic in ("llvm.assume", "llvm.experimental.noalias.scope.decl")
                            or INTRINSIC.fullmatch(v.intrinsic), "untrusted_call")
        self.exits = {self.normal: [(self.latch, None)]}
        for i, (src, dst) in enumerate(self.early.items()):
            self.exits.setdefault(dst, []).append((self.bridge.get(src, src), i))

    def branch(self, b, dst, get):
        require(len(self.fn.succ[b]) == 2, "conditional_branch")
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
                    extra = v.scale
                elif v.op == "icmp":
                    extra = v.pred
                elif v.op == "phi":
                    args = [self.initial[v], self.update[v]]
                elif v.op == "br":
                    args = args[:1] if len(args) == 3 else []
                elif v.op in ("extractvalue", "insertvalue"):
                    extra = v.index
                rows.append((number(v), v.op, v.ty, extra, list(map(operand, args))))
        return hashlib.sha256(json.dumps(rows).encode()).hexdigest()

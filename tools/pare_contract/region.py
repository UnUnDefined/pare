"""One object per region the extractor describes, whether it is a loop or a whole function.

    from pare_contract import region
    for r in region.load("contracts/"):          # a .jsonl file or a directory of them
        print(r.id, r.kind, r.complete, r.llvm)

`RegionContract` adds no facts. It gives all kinds of contract the same shape, finds the nested loops and
the functions a region calls, and attaches what LLVM made of the function in the end (`pare.llvm_post_opt.v1`). The JSON
stays available as `contract`. Nothing here is proved until `check()` or a plug-in's gate says so.

`complete` means the whole region, whatever happens. A region that is only described up to a call without
a contract is `guarded` instead, never both. Code that can work with either has to ask for `usable`.
"""
import functools
import hashlib
import json

from . import proof_cache, schema, verify


def without_names(contract):
    """The contract without its metadata, as canonical JSON: equal text, equal claims."""
    return json.dumps({k: v for k, v in contract.items() if k != "metadata"}, sort_keys=True)


def deep_digest(own, children):
    """One digest for a region and everything it runs. `children`: region id -> their digests."""
    return hashlib.sha256(json.dumps([own, sorted(children.items())]).encode()).hexdigest() if children else own


def _tuples(x):
    return tuple(map(_tuples, x)) if isinstance(x, list) else x


@functools.lru_cache(256)
def _checked(text, limit, strict):
    contract = json.loads(text)
    write = lambda r: [r.ok, r.problems, [r.stats.queries, r.stats.sampled, r.stats.rewritten, r.stats.failed], r.lost]  # noqa: E731
    read = lambda x: verify.SelfCheck(x[0], x[1], verify.Stats(*x[2]), list(map(_tuples, x[3])))  # noqa: E731
    return proof_cache.answer(lambda: verify.check_self(contract), "check_self", without_names(contract), limit, strict, write=write, read=read)


class RegionContract:
    def __init__(self, contract, post_opt=None, regions=None):
        self.contract = schema.validate(contract)
        self.post_opt = post_opt
        self.regions = regions if regions is not None else {}  # id -> RegionContract, one compiler process
        self.scan = None  # what pare-scan saw (scan.Seen), if it was asked

    def __repr__(self):
        return f"<{self.kind} {self.id}{'' if self.complete else ' fast path only' if self.guarded else ' incomplete'}>"

    kind = property(lambda self: self.contract["kind"])
    is_loop = property(lambda self: self.kind == "loop")
    is_piece = property(lambda self: self.kind == "straight_block")  # of a function, between its loops
    metadata = property(lambda self: self.contract["metadata"])
    id = property(lambda self: self.metadata["region_id"])
    function = property(lambda self: self.metadata["function"])
    name = property(lambda self: self.metadata["demangled"])
    complete = property(lambda self: schema.full(self.contract))
    guarded = property(lambda self: self.contract["contract_complete"] and schema.guarded(self.contract))
    usable = property(lambda self: self.contract["contract_complete"])
    declined = property(lambda self: sorted({u["reason"] for u in self.contract["unaccounted"]}))

    @functools.cached_property
    def has_float(self):
        """Floating point is part of what it computes. Then only claims about its integers can be proved."""
        return schema.has_float(self.contract)

    @property
    def args(self):
        """Arguments of the function. For a loop they are known only if the whole function was summarized."""
        c = self.contract
        return c["args"] if not self.is_loop else c.get("function", {}).get("args")

    @property
    def effects(self):
        """(effect, footprint) in program order."""
        return list(zip(self.contract["effects"], self.contract["footprint"]["ranges"]))

    @property
    def panics(self):
        """Exits that end in a panic. They are part of what the region does."""
        return [x for x in self.contract["exits"] if x["target_kind"] == "noreturn_panic"]

    @property
    def bounded(self):
        """Is there an upper bound on the work? A transition_only loop has none, nor has a function that runs one."""
        if self.is_loop:
            return self.contract["trip"]["trip_bounded"]
        return all(e.get("child_bounded", True) and e.get("callee_bounded", True) for e in self.contract.get("effects", ()))

    @property
    def fallbacks(self):
        """Exits of a guarded region where it stops being described."""
        return [x for x in self.contract["exits"] if x["target_kind"] == "fallback"]

    @property
    def children(self):
        """Regions this one runs as a single step (`loop_call`, `fn_call`). None for one without a contract."""
        return [self.regions.get(e["child" if e["kind"] == "loop_call" else "callee"]) for e in self.contract.get("effects", ()) if e["kind"] in schema.CALLS]

    def below(self):
        """All regions this one runs, and those that they run."""
        out, stack = {}, [self]
        while stack:
            for r in stack.pop().children:
                if r is not None and r.id not in out:
                    out[r.id] = r
                    stack.append(r)
        return list(out.values())

    @property
    def llvm(self):
        """What the finished code of the function looks like: 'vectorized', 'scalar', or None if the
        function is no longer there (inlined everywhere) or was not reported."""
        return None if self.post_opt is None else "vectorized" if self.post_opt["is_vectorized"] else "scalar"

    def text(self):
        return without_names(self.contract)

    @property
    def digest(self):
        return hashlib.sha256(self.text().encode()).hexdigest()

    def deep(self, above=()):
        """The digest of this region and of all it runs, however deep."""
        inside = {e["child" if e["kind"] == "loop_call" else "callee"] for e in self.contract.get("effects", ()) if e["kind"] in schema.CALLS}
        known = {name: self.regions.get(name) for name in inside}
        return deep_digest(self.digest, {name: "missing" if r is None else "itself" if name in above else r.deep((*above, self.id)) for name, r in known.items()})

    def check(self):
        """`verify.check_self` on the contract as it is now, and for nested loops and called functions, whether
        what is said about them agrees with their own contracts. Remembered by content, so an edited contract is
        checked again."""
        r = _checked(json.dumps(self.contract, sort_keys=True), verify.TIMEOUT_MS, verify.STRICT_SMT)
        wrong = self._child_problems()
        return verify.SelfCheck(False, r.problems + wrong, r.stats, r.lost + [("child",)] * len(wrong)) if wrong else r

    def _child_problems(self):
        """A call sums up another region. The outer contract alone cannot show that it does so rightly."""
        out, nodes = [], self.contract["body"]["nodes"] if self.usable else ()
        for i, e in enumerate(self.contract.get("effects", ())):
            if e["kind"] == "fn_call":
                out += [f"effect {i}: {e['callee']}: {what}" for what in self._callee_problems(e, nodes)]
            if e["kind"] != "loop_call":
                continue
            r = self.regions.get(e["child"])
            if r is None or not r.complete:
                out.append(f"effect {i}: no complete contract for the nested loop {e['child']}")
                continue
            c, inner = r.contract, r.contract["body"]["nodes"]
            same = lambda pairs: all(there < len(inner) and nodes[here]["w"] == inner[there]["w"] for here, there in pairs)  # noqa: E731
            if len(e["args"]) != len(c["live_ins"]) or not same(zip(e["args"], (v["node"] for v in c["live_ins"]))) or not same(e["outs"]):
                out.append(f"effect {i}: values passed to or from the nested loop do not fit")
            if len(e["exits"]) != len(c["exits"]):
                out.append(f"effect {i}: the nested loop has other exits")
            if any(schema.writes(x) for x in c["effects"]) and not e["writes"]:
                out.append(f"effect {i}: the nested loop writes memory")
            if any(x["reads"] if x["kind"] in schema.CALLS else not schema.writes(x) or x["kind"] in schema.COPIES for x in c["effects"]) and not e["reads"]:
                out.append(f"effect {i}: the nested loop reads memory")
        return out

    def _callee_problems(self, e, nodes):
        """What an fn_call leaves out or gets wrong about the function."""
        r = self.regions.get(e["callee"])
        if r is None or not r.complete or r.is_loop:
            return ["no complete contract for the called function"]
        out, c, inner = [], r.contract, r.contract["body"]["nodes"]
        if [nodes[n]["w"] for n in e["args"]] != [a["w"] for a in c["args"]]:
            out.append("arguments do not fit")
        if [nodes[n]["w"] for n in e["returns"]] != [inner[n]["w"] for n in c["exits"][c["returns"][0]]["values"]]:
            out.append("returned values do not fit")
        if r.panics and not e["can_panic"]:
            out.append("it can panic")
        if e["callee_bounded"] and not r.bounded:
            out.append("it may run forever")
        for what, places in (("reads", self._memory_of(c, e, False)), ("writes", self._memory_of(c, e, True))):
            if -1 not in e[what] and not places <= set(e[what]):
                out.append(f"it {what} memory that is not listed")
        return out

    def _memory_of(self, c, e, write):
        """Objects of this region that the contract c, called by e, reads or writes. -1: could be anything."""
        out = set()

        def add(o):
            x = c["objects"][o] if o >= 0 else {"kind": "unknown"}
            if x["kind"] == "alloca":  # gone when it returns
                return
            if x["kind"] == "argument" and x["arg"] < len(e["arg_objects"]):
                out.add(e["arg_objects"][x["arg"]])
                return
            g = c["globals"][x["global"]] if x["kind"] == "global" else None
            mine = [(i, self.contract["globals"][y["global"]]) for i, y in enumerate(self.contract["objects"]) if y["kind"] == "global"]
            out.update([i for i, h in mine if g and (g["name"] == h["name"] if g["name"] else g == h)] or [-1])  # without a name: all that could be it
        for x, r in zip(c["effects"], c["footprint"]["ranges"]):
            if x["kind"] in schema.CALLS:
                for o in x["writes" if write else "reads"]:
                    add(o)
            elif r["kind"] != "lut":
                for s in schema.streams(x, r):
                    if s.write is write:
                        add(s.object)
        return out

    def settled(self):
        """The region without the claims that cannot be proved (see `verify.settle`)."""
        return self if self.check().ok else self.weaker(verify.settle(self.contract)[0])

    def weaker(self, contract):
        """The same nodes with fewer claims about them. Whatever a run could do before it still can, so what a scan ruled
        out stays ruled out."""
        r = RegionContract(contract, self.post_opt, self.regions)
        r.scan = self.scan
        return r

    def run(self, args, data, places=None, limit=100000):
        """Execute the contract on integers, nested loops and called functions included."""
        return verify.run_concrete(self.contract, args, data, places, limit, {k: r.contract for k, r in self.regions.items() if r.complete})


def load(path):
    """Every region the plugin wrote to a file or directory."""
    out = schema.load(path)
    final = {(d["module"], d["function"]): d for d in out.post_opt}
    modules, regions = {}, []
    for c in out.contracts:
        m = c["metadata"]
        r = RegionContract(c, final.get((m["module"], m["function"])), modules.setdefault(m["module"], {}))
        r.regions[r.id] = r
        regions.append(r)
    return regions

"""One object per region the extractor describes, whether it is a loop or a function without loops.

    from pare_contract import region
    for r in region.load("contracts/"):          # a .jsonl file or a directory of them
        print(r.id, r.kind, r.complete, r.llvm)

`RegionContract` adds no facts. It gives both kinds of contract the same shape, finds the nested loops a
loop calls, and attaches what LLVM made of the function in the end (`pare.llvm_post_opt.v1`). The JSON
stays available as `contract`. Nothing here is proved until `check()` or a plug-in's gate says so.
"""
import functools
import hashlib
import json

from . import schema, verify


@functools.lru_cache(4096)
def _checked(text):
    return verify.check_self(json.loads(text))


class RegionContract:
    def __init__(self, contract, post_opt=None, regions=None):
        self.contract = schema.validate(contract)
        self.post_opt = post_opt
        self.regions = regions if regions is not None else {}  # id -> RegionContract, one compiler process

    def __repr__(self):
        return f"<{self.kind} {self.id}{'' if self.complete else ' incomplete'}>"

    kind = property(lambda self: self.contract["kind"])
    is_loop = property(lambda self: self.kind == "loop")
    metadata = property(lambda self: self.contract["metadata"])
    id = property(lambda self: self.metadata["region_id"])
    function = property(lambda self: self.metadata["function"])
    name = property(lambda self: self.metadata["demangled"])
    complete = property(lambda self: self.contract["contract_complete"])
    declined = property(lambda self: sorted({u["reason"] for u in self.contract["unaccounted"]}))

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
        """Is there an upper bound on the work? A transition_only loop has none."""
        return not self.is_loop or self.contract["trip"]["trip_bounded"]

    @property
    def children(self):
        """Loops this one runs as a single step (`loop_call`), as regions. None for one without a contract."""
        return [self.regions.get(e["child"]) for e in self.contract.get("effects", ()) if e["kind"] == "loop_call"]

    @property
    def llvm(self):
        """What the finished code of the function looks like: 'vectorized', 'scalar', or None if the
        function is no longer there (inlined everywhere) or was not reported."""
        return None if self.post_opt is None else "vectorized" if self.post_opt["is_vectorized"] else "scalar"

    def text(self):
        """The contract without its metadata, as canonical JSON: equal text, equal claims."""
        return json.dumps({k: v for k, v in self.contract.items() if k != "metadata"}, sort_keys=True)

    @property
    def digest(self):
        return hashlib.sha256(self.text().encode()).hexdigest()

    def check(self):
        """`verify.check_self` on the contract as it is now, and for nested loops, whether what is said
        about them agrees with their own contracts. Remembered by content, so an edited contract is
        checked again."""
        r = _checked(json.dumps(self.contract, sort_keys=True))
        wrong = self._child_problems()
        return verify.SelfCheck(False, r.problems + wrong, r.stats, r.lost + [("child",)] * len(wrong)) if wrong else r

    def _child_problems(self):
        """A loop_call sums up another region. The outer contract alone cannot show that it does so rightly."""
        out, nodes = [], self.contract["body"]["nodes"] if self.complete else ()
        for i, e in enumerate(self.contract.get("effects", ())):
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
            if any(x["reads"] if x["kind"] == "loop_call" else not schema.writes(x) or x["kind"] in schema.COPIES for x in c["effects"]) and not e["reads"]:
                out.append(f"effect {i}: the nested loop reads memory")
        return out

    def settled(self):
        """The region without the claims that cannot be proved (see `verify.settle`)."""
        return self if self.check().ok else RegionContract(verify.settle(self.contract)[0], self.post_opt, self.regions)

    def run(self, args, data, places=None, limit=100000):
        """Execute the contract on integers, nested loops included."""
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

"""A turn of a loop that needs several engines at once: version 2 of the text, as evis_vec_walker.cpp writes it. tools/fixtures/walker_turns.json has one for each rule.

It is a turn of `coldexit_proofs.py` with these besides:

  asks      what a block looks at before the guards about data are known, with the lowest (first_min) and the highest byte (sure) that a turn reads for certain
  folds     phi = phi op node, in the turns in which `mask` holds (null: in all). With `strict_order` it is a sum of floating-point numbers that takes one number after the
            other, as the loop does: `reduce_proofs.ORDERED`. A block has one number for it and no lanes
  cursors   phi moves by `unit` in the turns in which `mask` holds. An entry of `outs` with `cursor` writes at the root of its stream + stride * J, where J is
            how many turns have moved the cursor since the fast loop began. The root is what it is at that moment. All cursors with one mask have one J
  at, bytes in place of phi: the slot or the cursor lies in memory, at an address that does not move. `vec.len` is one, if the compiler loads it again in each turn
  kept      what goes back into memory behind the fast loop. `now` is what the last turn leaves there. With `cursor`: what the last turn that moved this cursor leaves, and nothing
            if none did. A node `kept` in it is how many of these turns there were
  blocks    the bytes at addresses that do not move, all that a turn reads or writes there
  scratch   stack slots that live no longer than a turn. What a turn reads there it has written itself
  callees   functions that the turn runs
  lookahead so many turns more stay with the loop, besides the last one, which always does
  rewind    may a block begin at an earlier turn, so that it does not touch the next page?
  freeze    the loop has a freeze of its own: no shift may be without a value, whether somebody uses it or not

`refused` is the table of what goes together. evis_vec_walker.cpp has the same one, and this one counts.
"""
from pare_opt_x86_ext import coldexit_proofs, reduce_proofs, turns

VERSION = 2
KEYS = {"v", "nodes", "streams", "count", "stop", "once", "apart", "beside", "asks", "folds", "cursors", "callees", "lookahead", "rewind", "freeze", "slots", "outs", "looks", "first",
        "blocks", "kept", "late", "tables", "scratch", "paged", "copy"}
REASSOC = "fadd_reassoc"  # a sum of floating-point numbers of which the program says that its order does not matter
ORDERED = reduce_proofs.ORDERED  # sums of which the program says no such thing. They keep their order
SIZES = {1: 16, 2: 8, 4: 8}  # bytes of an element that can be put next to others -> how many of them go into one vector: `dynout_proofs.SIZES`
MOST_AHEAD = 3  # `proofs.entrance_queries`
MOST_FOLDS, MOST_CURSORS = 4, 2


def need(ok, why):
    if not ok:
        raise ValueError(why)


class Turn(coldexit_proofs.Turn):
    def __init__(self, text):
        d = turns.parse(text)
        need(isinstance(d, dict) and d.get("v") == VERSION and KEYS <= set(d) <= KEYS | {"live"}, "a turn of another version")
        super().__init__(dict(d, scratch=[]))  # there a turn with stack slots is one of another kind. Here they are areas like all others
        self.well_formed(d)
        self.d = d
        self.folds, self.cursors, self.ahead = d["folds"], d["cursors"], d["lookahead"]
        self.masks = list(dict.fromkeys(c["mask"] for c in self.cursors))  # each different one once: cursors that move in the same turns have one count
        self.mask_of = [self.masks.index(c["mask"]) for c in self.cursors]
        self.moved = [o for o in d["outs"] if "cursor" in o]  # what is stored where a cursor stands
        self.cursor_of = {o["stream"]: o["cursor"] for o in self.moved}
        self.guards = self.below([g["node"] for g in d["stop"]])  # what has to be known before a block does anything
        self.described_well()

    @staticmethod
    def well_formed(d):
        """What `turns.described` does not know: everything that only these turns have. Before anybody looks at it, so that a text of any kind is refused and never a TypeError"""
        whole = turns.whole
        node = lambda x: whole(x) and 0 <= x < len(d["nodes"])  # noqa: E731
        need(isinstance(d["scratch"], list) and all(isinstance(x, dict) and whole(x["lo"], x["hi"]) and node(x["root"]) for x in d["scratch"]), "invalid scratch area")
        need(all(isinstance(x["op"], str) for x in d["folds"]), "a reduction with something else than an operation")
        need(isinstance(d["callees"], list), "callees that are not a list")
        need(whole(d["lookahead"]), "a lookahead that is no number")
        need(all(node(x["node"]) and (x["mask"] is None or node(x["mask"])) for x in d["folds"]) and all(node(x["mask"]) for x in d["cursors"]), "a mask or a number that is not there")
        need(all(0 <= x["stream"] < len(d["streams"]) for x in d["asks"]), "a page of a stream that is not there")

    def described_well(self):
        """Whatever the numbers in the text say about each other"""
        d, nodes = self.d, self.nodes
        phis = [x["phi"] for k in ("slots", "folds", "cursors") for x in d[k] if "phi" in x]
        need(len(set(phis)) == len(phis), "a carried value that is there twice")
        need(all(("phi" in x) != ("at" in x) and ("at" in x) == ("bytes" in x) for k in ("slots", "cursors") for x in d[k]) and all("phi" in x and "at" not in x for x in d["folds"]), "a carried value that is nowhere, or a reduction that lies in memory")
        need(all(nodes[f["node"]]["w"] == f["width"] and (f["mask"] is None or nodes[f["mask"]]["w"] == 1) for f in self.folds), "a reduction of another width")
        need(all(nodes[c["mask"]]["w"] == 1 and c["unit"] for c in self.cursors), "a cursor that does not move")
        need(len(self.cursor_of) == len(self.moved) and all(0 <= c < len(self.cursors) for c in self.cursor_of.values()), "a stream with two cursors, or with one that is not there")
        need(all((k in self.cursor_of) == ("cursor" in o) for o in d["outs"] for k in (o["stream"],)), "a stream that is written with a cursor and without one")
        for o in d["outs"]:
            s = self.streams[o["stream"]]
            need(s["writes"] and o["elements"], "a store into something that is only read")
            need("cursor" not in o or not s["reads"], "a turn that reads what it has put at a cursor")
        need(not any(nodes[i]["op"] in ("turn", "load", "start") for s in self.streams + self.looks for i in self.below([s["root"]])), "an area that moves with the data")
        need(not any(nodes[i]["op"] == "load" for k in ("count", "once") for i in self.below([g["node"] for g in d[k]])), "a count that depends on data")
        need(self.early == {i for i in self.guards if nodes[i]["op"] == "load"}, "a load in the wrong phase")
        need(d["rewind"] in ("none", "idempotent") and 0 <= self.ahead <= MOST_AHEAD, "a turn of another kind")
        need(len({a["stream"] for a in d["asks"]}) == len(d["asks"]) and all(a["first_min"] <= a["low"] <= a["sure"] < a["high"] for a in d["asks"]), "a page that is asked about in another way")
        self.state_well()

    def state_well(self):
        """The same for what lies in memory"""
        d, nodes = self.d, self.nodes
        ops = lambda i: {nodes[j]["op"] for j in self.below([i])}  # noqa: E731
        size = lambda i: nodes[i]["w"] // 8  # noqa: E731
        mine = [x for k in ("slots", "cursors") for x in d[k] if "at" in x]
        need(not any(ops(i) & {"turn", "load", "start", "kept"} for i in [x["at"] for x in mine] + [x["root"] for k in ("blocks", "scratch") for x in d[k]]), "state that moves")
        need(all(x["lo"] < x["hi"] for k in ("blocks", "scratch") for x in d[k]) and all(x["bytes"] in (1, 2, 4, 8) for x in mine), "state of another size")
        for s in d["slots"]:
            begin = nodes[s["first"]]
            need("at" not in s or begin["op"] == "init" and begin["a"] == [s["at"]] and size(s["first"]) == size(s["form"]) == size(s["now"]) == s["bytes"], "state that begins with something else than what is in memory")
        taken = set()
        for x in d["kept"]:
            k, here = self.block_of(x), range(x["off"], x["off"] + size(x["now"]))
            need(nodes[x["now"]]["w"] % 8 == 0 and d["blocks"][k]["writes"] and not taken & {(k, i) for i in here}, "state that is put back twice, or where nothing is written")
            taken |= {(k, i) for i in here}
            if "cursor" in x:
                need(0 <= x["cursor"] < len(self.cursors) and not ops(x["now"]) & {"turn", "load", "start"} and not self.counts(self.below([x["now"]])), "state of a cursor that depends on the turn")
                need({nodes[j]["c"][0] for j in self.below([x["now"]]) if nodes[j]["op"] == "kept"} <= {str(self.mask_of[x["cursor"]])}, "state that counts the turns of another cursor")
        roots = self.results() + [s[k] for s in d["slots"] for k in ("first", "form")] + [g["node"] for k in ("count", "once") for g in d[k]] + [x["root"] for x in self.streams]
        roots += [x[k] for x in self.looks for k in ("root", "index", "bound") if x[k] is not None] + [x["now"] for x in d["kept"] if "cursor" not in x]
        need(not any(nodes[j]["op"] == "kept" for j in self.below(roots)), "how many turns have moved a cursor, where nobody knows it")

    def block_of(self, x):
        """Which of `blocks` an entry of `kept` lies in"""
        end = x["off"] + self.nodes[x["now"]]["w"] // 8
        some = [k for k, y in enumerate(self.d["blocks"]) if y["root"] == x["root"] and y["lo"] <= x["off"] and end <= y["hi"]]
        need(len(some) == 1, "state that is nowhere")
        return some[0]

    def carried(self):
        """The same turn, with everything that only changes a fold or a cursor as if it were carried on from turn to turn: whoever asks about all that a turn needs, or about
        who looks at the bits of a NaN, has to be told of these too. A number that goes into a sum of such numbers is not looked at. A sum that keeps its order is one more operation, and
        what comes out of it is carried on bit for bit."""
        extra = [{"op": ORDERED[f["op"]], "w": f["width"], "a": [f["node"], f["node"]], "c": []} for f in self.folds if f["op"] in ORDERED]
        roots = [f["mask"] for f in self.folds if f["mask"] is not None] + [c["mask"] for c in self.cursors] + [f["node"] for f in self.folds if f["op"] != REASSOC] + [len(self.nodes) + i for i in range(len(extra))]
        # What a cursor leaves in memory is made of a count and of what does not change (`state_well`), so no number of a turn is in there
        kept = [x for x in self.d["kept"] if "cursor" not in x or any(self.nodes[i]["op"] in turns.ARITHMETIC for i in self.below([x["now"]]))]
        return Turn(dict(self.d, nodes=[*self.d["nodes"], *extra], kept=kept, slots=[*self.slots, *({"phi": 1 << 32 | i, "first": n, "form": n, "now": n} for i, n in enumerate(roots))]))

    def results(self):
        """All nodes that a turn does something with"""
        d = self.d
        return [n for o in d["outs"] for _, n in o["elements"]] + [g["node"] for g in d["stop"]] + [s["now"] for s in self.slots] + [x[k] for x in self.folds for k in ("node", "mask") if x[k] is not None] + [c["mask"] for c in self.cursors] \
            + [x["now"] for x in d["kept"] if "cursor" not in x]


def refused(turn):
    """Why a block may not do all of this together, or None"""
    d, folds, cursors = turn.d, turn.folds, turn.cursors
    looked = {x["load"] for x in turn.looks}
    if any(turn.nodes[i]["op"] == "load" for i in turn.below([x["now"] for x in turn.slots + d["kept"]])):
        return "the loop goes on with something that its last turn has loaded, and behind the fast loop it would be loaded again"
    if any(ask and k >= len(turn.streams) + len(d["blocks"]) for _, k, ask in d["beside"]):
        return "a table that may lie in a stack slot"
    if looked & turn.guards:
        return "a guard needs a table, and nothing is looked up before the guards are known"
    if any(a["high"] - a["low"] < abs(turn.streams[a["stream"]]["stride"]) for a in d["asks"]):
        return "a guard reads elements with gaps, and a block may touch a page that no turn reads"
    if any(a["first_min"] < 0 or turn.streams[a["stream"]]["stride"] <= 0 for a in d["asks"]):
        return "a guard that reads backwards"
    if any(len(o["elements"]) > 1 for o in turn.moved):
        return "a turn that stores several elements, and a cold way out" if d["stop"] else "a turn that stores several elements at a cursor"
    if any(c["in_place"] for c in cursors):
        return "a filter in place, and a block that would begin at an earlier turn" if d["rewind"] != "none" else "a filter in place"
    if d["rewind"] != "none" and (folds or cursors):
        return "a block that would begin at an earlier turn, and a number that would count it twice"
    if d["rewind"] != "none" and any(s["reads"] and s["writes"] for s in turn.streams):
        return "a block that goes back would read what it has written"
    if any(f["op"] in ("fadd", "fmul", "fmin", "fmax") for f in folds):
        return "a sum of floating-point numbers, whose order decides how it is rounded"
    if any(f["op"] not in reduce_proofs.OPS and not (f["op"] in (REASSOC, *ORDERED) and f["width"] in reduce_proofs.ORDERED_WIDTHS) or f["width"] not in reduce_proofs.WIDTHS for f in folds):
        return "a reduction with an operation that is not known"
    if any(f.get("strict_order", False) is not (f["op"] in ORDERED) for f in folds):
        return "a sum that does not say whether it keeps its order"
    if len(cursors) > 1 and any(f["mask"] is not None for f in folds):
        return "several cursors, and a number that only some turns change"
    if len(folds) > MOST_FOLDS or len(cursors) > MOST_CURSORS:
        return "more numbers to carry than there are registers for"
    if d["stop"] and turn.ahead:
        return "data can end the loop before the turn that reads what this one looks at"
    if bool(d["stop"]) != bool(d["asks"]):
        return "a guard on data that nothing is asked for"
    if not (d["outs"] or folds or cursors):
        return "a turn that does nothing"
    for o in turn.moved:
        (off, n), s = o["elements"][0], turn.streams[o["stream"]]
        size = turn.nodes[n]["w"] // 8
        if size not in SIZES or s["stride"] != size or (s["lo"], s["hi"]) != (off, off + size):
            return "elements of a size that nobody can put next to each other"
    return None


def lanes_of(turn):
    """How many turns a block may have. Eight elements at a time go next to each other, and what is loaded and compared for them has to fit into registers."""
    some = coldexit_proofs.LANES
    if turn.cursors:
        some = [w for w in some if w % 8 == 0 and all(w <= SIZES[turn.nodes[o["elements"][0][1]]["w"] // 8] for o in turn.moved) and w <= 16]
    return tuple(some)

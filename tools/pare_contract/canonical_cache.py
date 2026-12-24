"""The same region in two crates, written down as the same words, and what was proved about it.

    from pare_contract import canonical_cache as cc
    store = cc.Store("target/pare-canonical/proofs.sqlite")
    row, how = cc.discover(contract, children, store)    # census.discover_region, or the claims that were proved about the same region in another crate
    cc.remember_questions(store)                         # and every question to the solvers that took a while is asked once

A contract as the plugin writes it says where the code came from: names, block and instruction numbers, the order in which values were met. So two crates with
the same loop hardly ever have the same text. `canonical` writes the region again without that. Equal text is the same region.

What has to be believed, when something is found in the store:

  a region     Nothing. The claims are only taken as something to try. They are rewritten to the numbers of the region at hand, and the gate of hacks.py proves
               them there from scratch, with both solvers. A hit saves the search. If one claim does not get through, everything is done as if there were no store.
               `same_region` compares the two contracts before that, with code of its own, so that a wrong number costs no time either.
  a question   `sat` and `unknown` can only make a proof fail. Where `sat` comes with values, they are tried out. For `unsat` the store is believed: it is signed with the
               key of the user, was found by the same solvers.py and terms.py with the same solvers, and the full text of the question is compared, not only its hash.
               `same_question` checks that the text says what the terms say. With verify.STRICT_SMT the store is not asked.

Kept in the words of a region, because it is part of what it means: every flag that makes poison, fast-math flags, widths, constants, table contents, ranges, alignment,
aliasing, the order of effects, which exits panic, and whatever a new plugin may say in a yes/no or text field that is not known here (`noundef`, say). A field that is not
known here and could be a reference (a number, a list) makes the region `NotCanonical`: it is searched as always.

Left out: names of functions, blocks and values, positions, provenance, and facts that share no variable with anything the region does.
"""
import collections
import functools
import hashlib
import hmac
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import zlib
from pathlib import Path
from typing import NamedTuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pare_contract import proof_cache, schema, solvers  # noqa: E402
from pare_contract.terms import run_terms  # noqa: E402

VERSION = 1  # of the canonical form


class NotCanonical(ValueError):
    """This region has something that is not understood here. It is proved and stored under its own words."""


COMMUTES = frozenset("add mul and or xor eq ne umin umax smin smax uadd_sat sadd_sat uadd_ov sadd_ov umul_ov smul_ov".split())  # not on floating point: payloads of NaN
EFFECT_NODES = ("guard", "addr", "dst", "lhs", "ptr", "src", "rhs", "value", "len", "val", "object_offset", "second_object_offset")
RANGE_NODES = ("base", "start", "stride", "index", "bound", "lo", "hi")
OUTSIDE = ("arg", "oload", "opaque")  # for a loop: a value from before it, about which nothing is known but what the facts say
POINTER = ("dereferenceable", "dereferenceable_or_null", "align", "noalias", "nonnull", "readonly", "writeonly")
SAME = {  # fields whose value is the same in both
    "node": ("op", "w", "v", "pred"),
    "effect": ("kind", "volatile", "atomic", "per_iteration_noalias_metadata", "bytes", "align", "src_align", "nontemporal", "ordered", "child_bounded", "callee_bounded", "can_panic"),
    "range": ("kind", "is_affine", "extent_proved", "start_bytes", "stride_bytes", "offset_lo", "offset_hi", "scale", "inclusive", "max_advance"),
    "exit": ("target_kind", "effects_on_the_way", "effects_before", "continuation", "absent"),
    "dependence": ("relation", "obligation", "per_iter_noalias_ignored", "stores", "others"),
    "object": ("identified", "size", "escapes", *POINTER),
    "global": ("variable", "global_mutable", "interposable", "externally_initialized", "definitive_initializer", "thread_local", "immutable", "size", "bytes", "align"),
    "live_in": ("ptr", "dominates_header", "range", *POINTER),
    "arg": ("w", "ptr", "range", *POINTER),
    "phi": ("ptr", "fmf"),
    "trip": ("trip_kind", "trip_bounded", "constant_max"),
    "count": ("exact",),
}
COSMETIC = {  # fields that say where something came from
    "effect": ("block", "load_after_store", "mssa_hint"),
    "range": ("source", "text"),
    "exit": ("to_block", "noreturn_callee"),
    "live_in": ("kind", "arg", "name", "made_at"),
    "arg": ("kind", "component", "arg", "made_at"),
    "phi": ("made_at",),
    "trip": ("text",),
    "count": ("source",),
}
OTHER = {  # fields that `canonical` and `same_region` treat one by one
    "node": ("x", "a", "f", "fmf"),
    "effect": ("ord", "inst", "object", "second_object", "global", "second_global", "child", "callee", "args", "selectors", "exits", "outs", "returns", "reads", "writes", "arg_objects", *EFFECT_NODES),
    "range": ("cursor_phi", "second", *RANGE_NODES),
    "exit": ("ord", "from_block", "in_call", "cond", "values", "live_outs"),
    "dependence": ("store_object", "other_object"),
    "object": ("kind", "arg", "global", "opaque"),
    "global": ("name",),
    "live_in": ("node", "def"),
    "phi": ("node", "init", "next", "affine"),
    "trip": ("exact", "symbolic_max", "counted_exits"),
    "count": ("block", "count", "requires"),
}
TOP = {"schema", "kind", "contract_complete", "region_mode", "has_fallback_exit", "fallback", "fallback_guard", "metadata", "live_ins", "trip", "direct_live_outs", "live_outs_made_at", "args",
       "continuations", "outputs", "effects", "footprint", "exits", "returns", "accounting", "function", "body", "objects", "globals", "unaccounted"}
BODY = {"phis", "backedge", "no_poison_facts", "assumes", "entry_conditions", "opaque", "nodes"}
SAYS = ("has_undef", "undef_decides", "has_float")  # of the metadata: what the checker reads
META = {*SAYS, *"""blocks demangled depth follows_loop function header header_block hook inlined_calls inlined_inner_loops innermost instructions leads_to_loop locs loop_depth loop_index
        loop_simplify_form module opt_level optsize parent_header region_id rotated source starts_at target""".split()}


def _hash(*x):
    return hashlib.blake2b(repr(x).encode(), digest_size=10).hexdigest()


def _json(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":"))


def _plain(what, x):
    """The fields that mean the same in every crate. One that is not known here is kept if it cannot be a reference."""
    out = {}
    for k, v in x.items():
        if k in SAME[what]:
            out[k] = v
        elif k not in OTHER.get(what, ()) and k not in COSMETIC.get(what, ()):
            if v is not None and not isinstance(v, (bool, str)):
                raise NotCanonical(f"{what}: field {k}")
            out[k] = v
    return out


class Canon:
    """One region in canonical words, and which number of the original each of its numbers stands for."""

    def __init__(self, contract, nodes, phis, live_ins, args, names, below):
        self.contract, self.nodes, self.phis, self.live_ins, self.args, self.names, self.below = contract, nodes, phis, live_ins, args, names, below
        self.text = _json({"says": {k: contract["metadata"].get(k) for k in SAYS}, **{k: v for k, v in contract.items() if k != "metadata"}})
        self.key = hashlib.sha256(self.text.encode()).hexdigest()
        self.here = {old: new for new, old in enumerate(nodes)}  # original node -> canonical node


class _Region:
    """Works out the canonical form of one contract."""

    def __init__(self, contract, below, names, asked=()):
        self.c, self.below, self.names = contract, below, names  # region id -> Canon, global name -> canonical name or None
        self.asked = asked  # nodes of a nested loop whose values the region around it reads
        self.nodes, self.loop = contract["body"]["nodes"], contract["kind"] == "loop"
        for what, x, known in (("contract", contract, TOP), ("body", contract["body"], BODY), ("metadata", contract["metadata"], META)):
            if set(x) - known:
                raise NotCanonical(f"{what}: field {min(set(x) - known)}")
        self.live_ins, self.phis = contract.get("live_ins", ()), contract["body"].get("phis", ())
        self.calls = {i: below[e["child" if e["kind"] == "loop_call" else "callee"]] for i, e in enumerate(contract["effects"]) if e["kind"] in schema.CALLS}
        self.main, self.facts = self._roots(), self._facts()
        self._leaves()
        self.keep = self._relevant()
        self.live = self._reach([n for _, n in self.main] + [n for f in self.keep for n in f[1:]] + list(self.asked))
        self._label()
        self._number()

    # -- what there is -----------------------------------------------------------------------------
    def _roots(self):
        """(place, node) for everything the region does, in program order."""
        c, out = self.c, []
        for i, e in enumerate(c["effects"]):
            out += [((i, k), e[k]) for k in EFFECT_NODES if e.get(k) is not None]
            if i in self.calls:
                args = e["args"] if e["kind"] == "fn_call" else [e["args"][j] for j in self.calls[i].live_ins]
                out += [((i, what, j), n) for what, some in (("args", args), ("selectors", e["selectors"]), ("exits", e["exits"]), ("returns", e.get("returns", ()))) for j, n in enumerate(some)]
                out += [((i, "out", there), here) for there, here in self._outs(i, e)]
        for i, x in enumerate(c["exits"]):
            out.append((("exit", i), x["cond"]))
            out += [(("result", i, j), n) for j, n in enumerate(x.get("values", ()))]
            out += [(("after", i, j, k), n) for j, some in enumerate(x.get("live_outs", ())) for k, n in enumerate(some)]
        if self.loop:
            out.append((("on",), c["body"]["backedge"]))
        return out

    def _outs(self, i, e):
        """(term of the nested loop in its canonical numbers, node here), in that order."""
        here = self.calls[i].here
        if any(there not in here for _, there in e.get("outs", ())):
            raise NotCanonical("a value of a nested loop that the loop does not compute")
        return sorted((here[there], n) for n, there in e.get("outs", ()))

    def _later(self):
        """What the contract says about its own effects: footprints and counts."""
        out = []
        for i, r in enumerate(self.c["footprint"]["ranges"]):
            for j, x in enumerate((r, r["second"]) if "second" in r else (r,)):
                out += [(("range", i, j, k), x[k]) for k in RANGE_NODES if x.get(k) is not None]
        if self.loop:
            t = self.c["trip"]
            out += [(("trip", k), t[k]) for k in ("exact", "symbolic_max") if t[k] is not None]
            out += [(("count", i, k), x[k]) for i, x in enumerate(t["counted_exits"]) for k in ("count", "requires") if x[k] is not None]
        return out

    def _facts(self):
        """Things that are taken for granted: (kind, node) or (kind, node, condition)."""
        c, body = self.c, self.c["body"]
        out = [("no poison", n, g) for n, g in body["no_poison_facts"]] + [("assume", n, g) for n, g in body["assumes"]] + [("entry", n) for n in body["entry_conditions"]]
        fn = c.get("function", {})
        if self.loop and fn.get("complete") and fn["enter"] is not None:  # one more condition on entry, says verify.Region.entry_hypotheses
            out.append(("entry", fn["enter"]))
        return list(dict.fromkeys(out))

    def _reach(self, roots):
        """Every node these depend on, with the carried values and live-ins that come up on the way."""
        seen, stack = set(), list(roots)
        while stack:
            i = stack.pop()
            if i in seen:
                continue
            seen.add(i)
            n = self.nodes[i]
            stack += n.get("a", ())
            if n["op"] == "livein" and self.live_ins[n["x"]]["def"] is not None:
                stack.append(self.live_ins[n["x"]]["def"])
            if n["op"] in ("exit", "loopout"):
                raise NotCanonical(f"{n['op']} in the region itself")
        return seen

    def _leaves(self):
        """For each node a number with one bit for every variable it depends on."""
        self.main += [(("phi", i, k), n) for i, p in enumerate(self.phis) for k, n in
                      (("node", p["node"]), ("init", p["init"]), ("next", p["next"]), *((k, p["affine"][k]) for k in ("start", "step") if p["affine"]))]
        self.main += self._later()
        self.bits = bits = [0] * len(self.nodes)
        for i, n in enumerate(self.nodes):  # operands come first
            for a in n.get("a", ()):
                bits[i] |= bits[a]
            if "a" not in n and n["op"] != "const":
                bits[i] = 1 << i
        for v in self.live_ins:  # a live-in is another name for a value from before the loop
            if v["def"] is not None:
                self.bits = None
        if self.bits is None:
            self.bits = bits
            same = {v["node"]: v["def"] for v in self.live_ins if v["def"] is not None}
            for i, n in enumerate(self.nodes):
                if "a" in n:
                    bits[i] = 0
                    for a in n["a"]:
                        bits[i] |= bits[a]
                elif i in same:
                    bits[i] |= self._below(same[i])

    def _below(self, i):
        out, stack, seen = 0, [i], set()
        while stack:
            j = stack.pop()
            if j not in seen:
                seen.add(j)
                n = self.nodes[j]
                stack += n.get("a", ())
                out |= 1 << j if "a" not in n and n["op"] != "const" else 0
        return out

    def _relevant(self):
        """The facts that share a variable with what the region does, or with another such fact."""
        known, left, out = 0, list(self.facts), []
        for _, n in self.main:
            known |= self.bits[n]
        while True:
            now = [f for f in left if any(self.bits[n] & known for n in f[1:])]
            if not now:
                return out
            out += now
            left = [f for f in left if f not in now]
            for f in now:
                for n in f[1:]:
                    known |= self.bits[n]

    # -- an order that does not depend on names --------------------------------------------------
    def _outside(self, n):
        """Is this a value from before the loop, whatever made it? An address of a stack slot stays what it is."""
        return self.loop and n["op"] in OUTSIDE and not (n["op"] == "opaque" and self.c["body"]["opaque"][n["x"]] == "alloca")

    def _own(self, i, n):
        """What a leaf is, apart from its number."""
        op, w, x = n["op"], n["w"], n.get("x")
        if op == "const":
            return op, w, n["v"]
        if self._outside(n):
            return "outside", w
        if op == "phi":
            return op, w, _json(_plain("phi", self.phis[x]))
        if op == "livein":
            return op, w, _json(_plain("live_in", self.live_ins[x]))
        if op == "global":
            return op, self._content(x)
        if op == "opaque":
            return op, w, self.c["body"]["opaque"][x]
        if op in ("undef", "call_exit", "call_out"):  # told apart by where they are used
            return op, w
        return op, w, x  # arg of a function, load, mem_result, iter: the number means something

    def _content(self, x):
        g = self.c["globals"][x]
        return _hash(sorted(_plain("global", g).items()), bool(g["name"]))

    def _label(self, rounds=3):
        """A number for each node that depends on what it is made of and what it is used for, and on no name. Two nodes can have the same one: then their order
        is left as it was, which can cost a hit and nothing else."""
        order, nodes = sorted(self.live), self.nodes
        self.kids = {i: nodes[i].get("a", ()) for i in order}
        self.swap = {i for i in order if nodes[i]["op"] in COMMUTES}
        extra = {i: (nodes[i]["op"], nodes[i]["w"], sorted(nodes[i].get("f", ())), nodes[i].get("fmf") and sorted(nodes[i]["fmf"]), sorted((k, v) for k, v in _plain("node", nodes[i]).items() if k not in ("op", "w", "v")))
                 for i in order if self.kids[i]}
        label = {i: _hash(self._own(i, nodes[i])) for i in order if not self.kids[i]}
        placed = collections.defaultdict(list)
        for at, n in self.main:
            placed[n].append(str(at if at[0] != "phi" else at[2]))  # the number of a carried value is not a place
        for f in self.keep:
            for j, n in enumerate(f[1:]):
                placed[n].append(f"{f[0]} {j}")
        for n in self.asked:
            placed[n].append("read afterwards")
        for _ in range(rounds):
            up, used = {}, {i: list(placed.get(i, ())) for i in order}
            for i in order:
                if self.kids[i]:
                    below = [up[a] for a in self.kids[i]]
                    up[i] = _hash(extra[i], sorted(below) if i in self.swap else below)
                else:
                    up[i] = label[i]
            down = {}
            for i in reversed(order):
                down[i] = _hash(up[i], sorted(used[i]))
                for j, a in enumerate(self.kids[i]):
                    used[a].append(f"{down[i]} {0 if i in self.swap else j}")
            label = {i: down[i] for i in order if not self.kids[i]}
            for p in self.phis:
                a = p["affine"]
                label[p["node"]] = _hash(down[p["node"]], down[p["init"]], down[p["next"]], a and (down[a["start"]], down[a["step"]]))
            for v in self.live_ins:
                if v["node"] in label and v["def"] is not None:
                    label[v["node"]] = _hash(down[v["node"]], down[v["def"]])
        self.label = {**down, **label}
        for i in self.swap:
            self.kids[i] = sorted(self.kids[i], key=lambda a: (nodes[a]["op"] == "const", self.label[a]))

    def _number(self):
        """New numbers in the order in which one meets things when reading the program."""
        self.order, self.new, met = [], {}, {k: [] for k in ("phi", "livein", "outside", "undef", "opaque", "global", "arg")}
        after = {"phi": lambda x: [self.phis[x]["next"], self.phis[x]["init"], *((self.phis[x]["affine"][k] for k in ("start", "step")) if self.phis[x]["affine"] else ())]}
        self.met = met

        def visit(top):
            stack = [top]
            while stack:
                i = stack[-1]
                todo = [a for a in self.kids[i] if a not in self.new] if i not in self.new else ()
                if todo:
                    stack.append(todo[0])
                    continue
                stack.pop()
                if i in self.new:
                    continue
                self.new[i] = len(self.order)
                self.order.append(i)
                n = self.nodes[i]
                kind = "outside" if self._outside(n) else n["op"]
                if kind in met:
                    x = i if kind == "outside" else n["x"]
                    if x not in met[kind]:
                        met[kind].append(x)
        for at, n in self.main:
            if at[0] not in ("phi", "range", "trip", "count"):
                visit(n)
        done = 0
        rest = sorted(range(len(self.phis)), key=lambda i: self.label[self.phis[i]["node"]])
        while done < len(self.phis):
            if done == len(met["phi"]):  # carried and never looked at
                visit(self.phis[next(i for i in rest if i not in met["phi"])]["node"])
            for n in after["phi"](met["phi"][done]):
                visit(n)
            done += 1
        for at, n in self.main:
            visit(n)
        for n in sorted(self.asked, key=self.label.get):
            visit(n)
        for f in sorted(self.keep, key=lambda f: (f[0], [self.label[n] for n in f[1:]])):
            for n in f[1:]:
                visit(n)
        done = 0
        while done < len(met["livein"]):
            d = self.live_ins[met["livein"][done]]["def"]
            if d is not None:
                visit(d)
            done += 1

    # -- the canonical contract ------------------------------------------------------------------
    def build(self):
        c, new, met, loop = self.c, self.new, self.met, self.loop
        phi, live_in = ({x: i for i, x in enumerate(met[k])} for k in ("phi", "livein"))
        ref = lambda n: None if n is None else new[n]  # noqa: E731
        self.objects, self.globals = [], list(met["global"])
        opaque, words, outside = {}, [], set()
        for i in self.order:
            n = self.nodes[i]
            if self._outside(n):
                if "x" in n and (n["op"], n["x"]) in outside:  # the words would not say that the two are equal. The plugin does not do this
                    raise NotCanonical("a value from before the loop is there twice")
                outside.add((n["op"], n.get("x")))
                opaque[i] = len(words)
                words.append("value")
            elif n["op"] == "opaque":
                opaque[i] = opaque["slot", n["x"]] = len(words)
                words.append(c["body"]["opaque"][n["x"]])

        def object_(o):
            if o < 0:
                return o
            if o not in self.objects:
                self.objects.append(o)
            return self.objects.index(o)

        def global_(g):
            if g < 0:
                return g
            if g not in self.globals:
                self.globals.append(g)
            return self.globals.index(g)
        effects, results = [], {"call_exit": [], "call_out": []}
        events = {x: i for i, x in enumerate(sorted([e["ord"] for e in c["effects"]] + [x["ord"] for x in c["exits"]]))}
        roles = []
        for i, e in enumerate(c["effects"]):
            x = {**_plain("effect", e), "ord": events[e["ord"]], "block": 0, "inst": i, **{k: ref(e[k]) for k in EFFECT_NODES if k in e}}
            if i in self.calls:
                child, name = self.calls[i], "child" if e["kind"] == "loop_call" else "callee"
                x[name] = child.contract["metadata"]["region_id"]
                x["args"] = [ref(n) for n in (e["args"] if name == "callee" else [e["args"][j] for j in child.live_ins])]
                x.update({k: [ref(n) for n in e[k]] for k in ("selectors", "exits", "returns") if k in e})
                if "outs" in e:
                    x["outs"] = [[ref(n), there] for there, n in self._outs(i, e)]
                x.update({k: sorted({object_(o) for o in e[k]}) for k in ("reads", "writes")})
                if "arg_objects" in e:
                    x["arg_objects"] = [object_(o) for o in e["arg_objects"]]
                results["call_exit"] += e["selectors"]
                results["call_out"] += e["returns"] if "returns" in e else [n for _, n in self._outs(i, e)]
            else:
                x.update({k: object_(e[k]) for k in ("object", "second_object") if k in e})
                x.update({k: global_(e[k]) for k in ("global", "second_global") if k in e})
            effects.append(x)
            roles.append({"load": ["load", "load"], "store": ["store", "store"], "loop_call": ["-", "child"], "fn_call": ["call", "call"], "mem_compare": ["call", "compare"], "mem_find": ["call", "compare"]}.get(e["kind"], ["call", "bulk"]))

        def range_(r):
            if r["kind"] == "child":
                return dict(r)
            x = {**_plain("range", r), **{k: ref(r[k]) for k in RANGE_NODES if k in r}}
            if "cursor_phi" in r:
                x["cursor_phi"] = phi[r["cursor_phi"]]
            if "second" in r:
                x["second"] = range_(r["second"])
            return x
        blocks, exits, panics = {}, [], {}
        for e in c["exits"]:
            x = {**_plain("exit", e), "ord": events[e["ord"]], "from_block": blocks.setdefault(e["from_block"], len(blocks)) if loop else 0, "to_block": None, "cond": ref(e["cond"])}
            if "noreturn_callee" in e:
                x["noreturn_callee"] = f"panic{panics.setdefault(e['noreturn_callee'], len(panics))}"
            call = self._panics_in(e)
            if call is not None:
                x["in_call"] = call
            if "values" in e:
                x["values"] = [ref(n) for n in e["values"]]
            if "live_outs" in e:
                x["live_outs"] = [[ref(n) for n in some] for some in e["live_outs"]]
            exits.append(x)
        facts = {k: sorted([ref(n) for n in f[1:]] for f in self.keep if f[0] == k) for k in ("no poison", "assume", "entry")}
        body = {"no_poison_facts": facts["no poison"], "assumes": facts["assume"], "entry_conditions": [n for n, in facts["entry"]], "opaque": words}
        if loop:
            body["phis"] = [self._phi(self.phis[i], ref) for i in met["phi"]]
            body["backedge"] = ref(c["body"]["backedge"])
        if schema.guarded(c):
            roles.append(["-", "fallback_path"])
        roles.append(["-", "term"])
        said = [n for k in ("call_exit", "call_out") for n in results[k]]
        number = {n: i for k in ("call_exit", "call_out") for i, n in enumerate(results[k])}
        if len(set(said)) != len(said):
            raise NotCanonical("one result of two calls")
        body["nodes"] = []
        for i in self.order:
            n = self.nodes[i]
            y = {**_plain("node", n)}
            if self.kids[i]:
                y["a"] = [new[a] for a in self.kids[i]]
            for k in ("f", "fmf"):
                if k in n:
                    y[k] = sorted(n[k])
            op = n["op"]
            if i in opaque:
                y.update(op="opaque", x=opaque[i])
            elif op in ("phi", "livein", "undef"):
                y["x"] = {"phi": phi, "livein": live_in}[op][n["x"]] if op != "undef" else met["undef"].index(n["x"])
            elif op == "global":
                y["x"] = global_(n["x"])
            elif op in ("call_exit", "call_out"):
                if i not in number:
                    raise NotCanonical("a result of no call")
                y["x"] = number[i]
            elif "x" in n:
                y["x"] = n["x"]
            body["nodes"].append(y)
        ranges = [range_(r) for r in c["footprint"]["ranges"]]
        dependences = [{**_plain("dependence", d), "store_object": object_(d["store_object"]), "other_object": object_(d["other_object"])} for d in c["footprint"]["dependences"]]
        dependences = [json.loads(t) for t in sorted({_json({**d, "stores": sorted(d["stores"]), "others": sorted(d["others"])}) for d in dependences})]
        marks = [{"header": "", "trip": 0}] if c["kind"] == "function" and not any(e["kind"] == "loop_call" for e in effects) else []
        out = {"schema": c["schema"], "kind": c["kind"], "contract_complete": True, "unaccounted": [], "region_mode": c.get("region_mode", "full"), "has_fallback_exit": bool(c.get("has_fallback_exit")), "effects": effects,
               "footprint": {"ranges": ranges, "dependences": dependences}, "exits": exits, "body": body, "accounting": {"instructions": len(roles), "roles": roles},
               "metadata": {"module": "", "function": "region", "demangled": "region", "region_id": "region", "header": "#0", "instructions": len(roles), "inlined_inner_loops": marks, "inlined_calls": [],
                            **{k: c["metadata"][k] for k in SAYS if k in c["metadata"]}}}
        if "fallback" in c:
            out["fallback_guard"] = [ref(n) for n in c["fallback_guard"]]
            out["fallback"] = {"exits": c["fallback"]["exits"], "instead_of": [{"reason": r} for r in sorted({x["reason"] for x in c["fallback"]["instead_of"]})]}
        args = None
        if loop:
            out["live_ins"] = [{**_plain("live_in", self.live_ins[i]), "kind": "value", "node": ref(self.live_ins[i]["node"]), "def": ref(self.live_ins[i]["def"])} for i in met["livein"]]
            t = c["trip"]
            out["trip"] = {**_plain("trip", t), "exact": ref(t["exact"]), "symbolic_max": ref(t["symbolic_max"]),
                           "counted_exits": [{**_plain("count", x), "source": "said", "block": blocks.setdefault(x["block"], len(blocks)), "count": ref(x["count"]), "requires": ref(x["requires"])} for x in t["counted_exits"]]}
            out["direct_live_outs"] = sorted([ref(n)] for n in self.asked)
        else:
            used = {n["x"] for i in self.order for n in (self.nodes[i],) if n["op"] == "arg"}
            args = list(range(len(c["args"])))
            out["args"] = [_plain("arg", a) if i in used else {"w": a["w"], "ptr": a["ptr"], "nonnull": False} for i, a in enumerate(c["args"])]
            out["returns"] = c["returns"]
            for k, some in (("continuations", ("kind",)), ("outputs", ("kind", "w"))):
                if k in c:
                    out[k] = [{f: x[f] for f in some} for x in c[k]]
        out["objects"] = [self._object(c["objects"][o], opaque, global_) for o in self.objects]
        names, out["globals"] = self._globals()
        return Canon(out, self.order, met["phi"], met["livein"], args, names, dict(self.below))

    def _panics_in(self, x):
        """The effect that is a call in which this exit panics. None if that call was replaced by the body of the function: then the panic is one of the region's own."""
        for i in self.calls if "in_call" in x else ():
            e = self.c["effects"][i]
            if e["inst"] == x["in_call"] and (e["kind"] == "loop_call" or e["can_panic"] and e["exits"][1] == x["cond"]):
                return i
        return None

    def _phi(self, p, ref):
        a = p["affine"]
        if a is not None and set(a) - {"start", "step", "source", "nuw", "nsw"}:
            raise NotCanonical("phi: affine")
        return {**_plain("phi", p), "node": ref(p["node"]), "init": ref(p["init"]), "next": ref(p["next"]), "affine": a and {"start": ref(a["start"]), "step": ref(a["step"]), "nuw": a["nuw"], "nsw": a["nsw"], "source": "said"}}

    def _object(self, o, opaque, global_):
        x = {**_plain("object", o), "kind": o["kind"] if not self.loop or o["kind"] in ("alloca", "global") else "value"}
        if "arg" in o and not self.loop:
            x["arg"] = o["arg"]
        if "global" in o:
            x["global"] = global_(o["global"])
        if "opaque" in o and ("slot", o["opaque"]) in opaque:
            x["opaque"] = opaque["slot", o["opaque"]]
        return x

    def _globals(self):
        """Named by what is in them. Two with the same content stay two: nobody says that they have the same address."""
        names, out, count = {}, [], collections.Counter()
        for x in self.globals:
            g, name = self.c["globals"][x], self.c["globals"][x]["name"]
            if name:  # one without a name stays without: schema.global_name takes care of those
                if self.names is not None:
                    new = self.names[name]
                else:
                    base = self._content(x)
                    count[base] += 1
                    new = f"g{base}" + (f"#{count[base]}" if count[base] > 1 else "")
                names[name] = new
            out.append({**_plain("global", g), "name": names.get(name, "")})
        return names, out


class Family:
    """A region and all regions it runs, in canonical words."""

    def __init__(self, root, below):
        self.root, self.below = root, below  # Canon, region id of the original -> Canon
        self.contract = root.contract
        self.children = {x.contract["metadata"]["region_id"]: x.contract for x in below.values()}
        texts = {x.contract["metadata"]["region_id"]: x.text for x in below.values()}
        self.text = "\n".join([f"canonical form {VERSION}", root.text, *(texts[k] for k in sorted(texts))])
        self.key = hashlib.sha256(self.text.encode()).hexdigest()


def _runs(c):
    return [e["child" if e["kind"] == "loop_call" else "callee"] for e in c.get("effects", ()) if e["kind"] in schema.CALLS]


def _all(contract, children, names=None):
    """({region id: Canon} below, Canon of the region itself)."""
    done, open_ = {}, set()

    asks, todo, seen = collections.defaultdict(set), [contract], set()  # what is read of a nested loop. `children` can hold regions that have nothing to do with this one
    while todo:
        c = todo.pop()
        for e in c.get("effects", ()):
            asks[e.get("child")].update(n for _, n in e.get("outs", ()))
        for name in {n for n in _runs(c) if n in children} - seen:
            seen.add(name)
            todo.append(children[name])

    def one(c, asked=()):
        for name in _runs(c):
            if name in done:
                continue
            if name in open_ or name not in children or name == contract["metadata"]["region_id"]:
                raise NotCanonical("a region that runs itself" if name in children or name in open_ else "a region without a contract")
            open_.add(name)
            x = one(children[name], tuple(sorted(asks[name])))
            x.contract["metadata"]["region_id"] = f"region {x.key[:40]}"
            done[name] = x
        if not c["contract_complete"]:
            raise NotCanonical("not complete")
        return _Region(c, done, names, asked).build()
    root = one(contract)
    return done, root


def canonical(contract, children=None):
    """The Family of a valid, complete contract. Raises NotCanonical if there is something in it that this file does not know."""
    children = children or {}
    try:
        below, root = _all(contract, children)
        maps = [x.names for x in (root, *below.values())]
        one_way, other_way = {}, {}
        if all(one_way.setdefault(a, b) == b and other_way.setdefault(b, a) == a for m in maps for a, b in m.items()):
            return Family(root, below)
        names, count = {}, collections.Counter()  # the same content twice in one family: names are given out for all of it at once
        for x in (root, *below.values()):
            for a, b in x.names.items():
                if a not in names:
                    base = b.split("#")[0]
                    count[base] += 1
                    names[a] = f"{base}#{count[base]} in all"
        below, root = _all(contract, children, names)
        return Family(root, below)
    except (KeyError, IndexError, TypeError) as e:
        raise NotCanonical(f"not in the form that is known here: {e!r}") from e


# -- is it the same region? --------------------------------------------------------------------------------------

def same_region(contract, canon):
    """None if the canonical contract says about this region what the region says about itself, or less, with the numbers that `canon` says stand for each
    other. Else what is different. Written without `_Region`, on purpose: from it comes only the list of numbers."""
    try:
        return _Same(contract, canon).problem()
    except (KeyError, IndexError, TypeError, ValueError) as e:
        return f"cannot be compared: {e!r}"


class _Same:
    def __init__(self, contract, canon):
        self.a, self.b, self.canon = contract, canon.contract, canon
        self.loop, self.pairs, self.back = contract["kind"] == "loop", {}, {}

    def one(self, kind, x, y):
        """Number x there stands for number y here, always, and for no other."""
        return self.pairs.setdefault((kind, x), y) == y and self.back.setdefault((kind, y), x) == x

    def at(self, n):
        return None if n is None else self.canon.nodes[n]

    def fields(self, what, x, y):
        """All fields that are neither numbers of something nor only about where it came from. One that this file has never heard of counts too."""
        skip = {*OTHER.get(what, ()), *COSMETIC.get(what, ())}
        return all(x.get(k) == y.get(k) for k in {*x, *y} - skip)

    def problem(self):
        a, b, nodes = self.a, self.b, self.canon.nodes
        for k, x in (("nodes", nodes), ("carried values", self.canon.phis), ("live-ins", self.canon.live_ins)):
            if len(set(x)) != len(x):
                return f"{k}: two for one"
        if len(b["body"]["nodes"]) != len(nodes) or any(a[k] != b[k] for k in ("schema", "kind", "contract_complete")) or a.get("returns") != b.get("returns") or a.get("region_mode", "full") != b["region_mode"]:
            return "another kind of region"
        if any(a["metadata"].get(k) != b["metadata"].get(k) for k in SAYS) or schema.guarded(a) != schema.guarded(b) or bool(a.get("has_fallback_exit")) != b["has_fallback_exit"]:
            return "another promise about the whole"
        for step in (self._nodes, self._carried, self._effects, self._exits, self._facts, self._footprint, self._things):
            what = step()
            if what is not None:
                return what
        return None

    def _nodes(self):
        a, b = self.a["body"], self.b["body"]
        for i, x in enumerate(b["nodes"]):
            j = self.at(i)
            y = a["nodes"][j]
            if x["op"] == "opaque" and b["opaque"][x["x"]] == "value" and self.loop and y["op"] in OUTSIDE:
                if y["op"] == "opaque" and a["opaque"][y["x"]] == "alloca" or x["w"] != y["w"] or not self.one("opaque", x["x"], ("node", j)):
                    return f"node {i}: not just some value from before"
                continue
            mine, theirs = [self.at(n) for n in x.get("a", ())], list(y.get("a", ()))
            if x["op"] != y["op"] or not self.fields("node", x, y) or any(sorted(x.get(k) or ()) != sorted(y.get(k) or ()) or (k in x) != (k in y) for k in ("f", "fmf")):
                return f"node {i}: another operation, or with other flags"
            if any(n >= i for n in x.get("a", ())) or mine != theirs and (x["op"] not in COMMUTES or sorted(mine) != sorted(theirs)):
                return f"node {i}: other operands"
            if ("x" in x) != ("x" in y):
                return f"node {i}: about something else"
            if "x" in x:
                n, m, op = x["x"], y["x"], x["op"]
                ok = {"phi": lambda: self.canon.phis[n] == m, "livein": lambda: self.canon.live_ins[n] == m, "opaque": lambda: b["opaque"][n] == a["opaque"][m] and self.one("opaque", n, ("slot", m)),
                      "global": lambda: self.one("global", n, m)}.get(op, lambda: self.one(op, n, m) if op in ("undef", "call_exit", "call_out") else n == m)()
                if not ok:
                    return f"node {i}: about something else"
        return None

    def _carried(self):
        if not self.loop:
            for x, y in zip(self.b["args"], self.a["args"]):
                if x != {k: v for k, v in y.items() if k not in COSMETIC["arg"]} and x != {"w": y["w"], "ptr": y["ptr"], "nonnull": False}:
                    return "an argument about which more is said"
            brief = lambda c: [[{k: x[k] for k in some} for x in c.get(what, ())] for what, some in (("continuations", ("kind",)), ("outputs", ("kind", "w")))]  # noqa: E731
            return None if len(self.b["args"]) == len(self.a["args"]) and brief(self.a) == brief(self.b) else "other arguments, or other results"
        x, y = self.b["body"]["phis"], self.a["body"]["phis"]
        if sorted(self.canon.phis) != list(range(len(y))) or len(x) != len(y) or self.at(self.b["body"]["backedge"]) != self.a["body"]["backedge"]:
            return "other carried values, or it goes on under another condition"
        for i, p in enumerate(x):
            q = y[self.canon.phis[i]]
            if not self.fields("phi", p, q) or any(self.at(p[k]) != q[k] for k in ("node", "init", "next")) or (p["affine"] is None) != (q["affine"] is None):
                return f"carried value {i} moves differently"
            if p["affine"] and (any(self.at(p["affine"][k]) != q["affine"][k] for k in ("start", "step")) or any(p["affine"][k] != q["affine"][k] for k in ("nuw", "nsw"))):
                return f"carried value {i} is counted differently"
        for i, v in enumerate(self.b["live_ins"]):
            w = self.a["live_ins"][self.canon.live_ins[i]]
            if not self.fields("live_in", v, w) or self.at(v["node"]) != w["node"] or self.at(v["def"]) != w["def"]:
                return f"live-in {i} is another"
        return None

    def _order(self, c):
        ords = [e["ord"] for e in c["effects"]] + [e["ord"] for e in c["exits"]]
        return sorted(range(len(ords)), key=ords.__getitem__)

    def _effects(self):
        x, y = self.b["effects"], self.a["effects"]
        if len(x) != len(y) or len(self.b["exits"]) != len(self.a["exits"]) or self._order(self.a) != self._order(self.b):
            return "other effects, or in another order"
        below = {old: c for old, c in self.canon.below.items()}
        for i, (e, f) in enumerate(zip(x, y)):
            ok = self.fields("effect", e, f) and all((k in e) == (k in f) and self.at(e.get(k)) == f.get(k) for k in EFFECT_NODES)
            ok = ok and all((k in e) == (k in f) for k in OTHER["effect"]) and all([self.at(n) for n in e.get(k, ())] == list(f.get(k, ())) for k in ("selectors", "exits", "returns"))
            ok = ok and all(self._thing("object", e[k], f[k]) for k in ("object", "second_object") if k in e) and all(self._thing("global", e[k], f[k]) for k in ("global", "second_global") if k in e)
            ok = ok and all(self._some(e.get(k, ()), f.get(k, ())) for k in ("reads", "writes"))
            if ok and e["kind"] in schema.CALLS:
                k = "child" if e["kind"] == "loop_call" else "callee"
                child = below[f[k]]
                ok = e[k] == child.contract["metadata"]["region_id"] and [self.at(n) for n in e["args"]] == ([f["args"][j] for j in child.live_ins] if k == "child" else list(f["args"]))
                ok = ok and sorted((self.at(n), child.nodes[m]) for n, m in e.get("outs", ())) == sorted(map(tuple, f.get("outs", ())))
                ok = ok and [self._thing("object", o, p) for o, p in zip(e.get("arg_objects", ()), f.get("arg_objects", ()))].count(False) == 0 and len(e.get("arg_objects", ())) == len(f.get("arg_objects", ()))
            if not ok:
                return f"effect {i} is another"
        return None

    def _thing(self, kind, x, y):
        return x == y if x < 0 or y < 0 else self.one(kind, x, y)

    def _some(self, xs, ys):
        """Two sets of objects. Which stands for which is known from the effects by now, or it is the same for all that are left."""
        known = {y for x in xs for y in (self.pairs.get(("object", x)) if x >= 0 else x,) if y is not None}
        left, more = [x for x in xs if x >= 0 and ("object", x) not in self.pairs], [y for y in ys if y not in known]
        same = lambda x, y: self._object(self.b["objects"][x], self.a["objects"][y])  # noqa: E731
        return len(set(xs)) == len(set(ys)) and known <= set(ys) and len(left) == len(more) and all(any(same(x, y) and self.one("object", x, y) for y in more if ("object", y) not in self.back) for x in left)

    def _object(self, o, p):
        kind = o["kind"] == p["kind"] or self.loop and o["kind"] == "value" and p["kind"] not in ("alloca", "global")
        return kind and self.fields("object", o, p)

    def _exits(self):
        for i, (x, y) in enumerate(zip(self.b["exits"], self.a["exits"])):
            if not self.fields("exit", x, y) or self.at(x["cond"]) != y["cond"] or [self.at(n) for n in x.get("values", ())] != list(y.get("values", ())) or \
                    [[self.at(n) for n in some] for some in x.get("live_outs", ())] != [list(some) for some in y.get("live_outs", ())] or self.loop and not self.one("block", x["from_block"], y["from_block"]):
                return f"exit {i} is another"
            if "in_call" in x and self.a["effects"][x["in_call"]]["inst"] != y.get("in_call"):
                return f"exit {i} is in another call"
        return None

    def _facts(self):
        """Every fact there has to be one here. The other way round is not needed."""
        a, b, fn = self.a["body"], self.b["body"], self.a.get("function", {})
        for k in ("no_poison_facts", "assumes"):
            if not {(self.at(n), self.at(g)) for n, g in b[k]} <= set(map(tuple, a[k])):
                return f"{k}: more than is known"
        known = {*a["entry_conditions"], *([fn["enter"]] if self.loop and fn.get("complete") and fn["enter"] is not None else [])}
        return None if {self.at(n) for n in b["entry_conditions"]} <= known else "it starts under a condition that is not known"

    def _footprint(self):
        x, y = self.b["footprint"], self.a["footprint"]
        if len(x["ranges"]) != len(y["ranges"]):
            return "other footprints"

        def same(r, s):
            if r["kind"] == "child" or s["kind"] == "child":
                return r == s
            return self.fields("range", r, s) and all(self.at(r.get(k)) == s.get(k) for k in RANGE_NODES) and ("cursor_phi" in r) == ("cursor_phi" in s) and \
                ("cursor_phi" not in r or self.canon.phis[r["cursor_phi"]] == s["cursor_phi"]) and ("second" in r) == ("second" in s) and ("second" not in r or same(r["second"], s["second"]))
        if not all(map(same, x["ranges"], y["ranges"])):
            return "another footprint"
        here = lambda o: o if o < 0 else self.pairs.get(("object", o))  # noqa: E731
        words = lambda d, o, p: _json({**{k: v for k, v in d.items() if k not in OTHER["dependence"]}, "stores": sorted(d["stores"]), "others": sorted(d["others"]), "at": [o, p]})  # noqa: E731
        if {words(d, here(d["store_object"]), here(d["other_object"])) for d in x["dependences"]} != {words(d, d["store_object"], d["other_object"]) for d in y["dependences"]}:
            return "other dependences"
        if self.loop:
            t, u = self.b["trip"], self.a["trip"]
            if not self.fields("trip", t, u) or any(self.at(t[k]) != u[k] for k in ("exact", "symbolic_max")) or len(t["counted_exits"]) != len(u["counted_exits"]):
                return "another number of turns"
            for p, q in zip(t["counted_exits"], u["counted_exits"]):
                if not self.fields("count", p, q) or any(self.at(p[k]) != q[k] for k in ("count", "requires")) or not self.one("block", p["block"], q["block"]):
                    return "another number of turns before an exit"
        return None

    def _things(self):
        names = {}
        for (kind, x), y in list(self.pairs.items()):
            if kind == "object":
                o, p = self.b["objects"][x], self.a["objects"][y]
                if not self._object(o, p) or ("global" in o) != ("global" in p) or "global" in o and not self._thing("global", o["global"], p["global"]) or "arg" in o and o["arg"] != p.get("arg"):
                    return f"object {x} is another"
        for (kind, x), y in self.pairs.items():
            if kind == "global":
                g, h = self.b["globals"][x], self.a["globals"][y]
                if not self.fields("global", g, h) or bool(g["name"]) != bool(h["name"]) or g["name"] and self.canon.names.get(h["name"]) != g["name"]:
                    return f"global {x} has another content"
                names[g["name"]] = names.get(g["name"], 0) + bool(g["name"])
        said = {k: sum(kind == k for kind, _ in self.pairs) for k in ("object", "global")}
        if said["object"] != len(self.b["objects"]) or said["global"] != len(self.b["globals"]) or any(n > 1 for n in names.values()):
            return "something in it that is used nowhere, or two that have become one"
        return None


# -- a question to the solvers ---------------------------------------------------------------------------

OPS = {op: i + 1 for i, op in enumerate("const sym lin xor ite eq0 zext sext ext concat lut select and or mul ult slt shl lshr ashr udiv urem sdiv srem".split())}
SWAPS = frozenset(("and", "or", "mul", "xor"))


class Goal(NamedTuple):
    """Can all of some terms of one bit be 1 at once? Without the names of the unknowns in it."""
    text: str  # a line per term, the terms it is made from before it, then the terms in question. An unknown is a number
    terms: tuple  # the term behind each line, and for a sum behind `= 0`, whether the line says it negated
    unknowns: tuple  # the symbol or memory behind each number

    @property
    def key(self):
        return hashlib.sha256(self.text.encode()).hexdigest()


class Goals:
    """The canonical words for questions about the terms of one Builder."""

    def __init__(self):
        self.shapes, self.inside, self.tables = {}, {}, {}  # by term id: a number for how it is made, whatever its unknowns are; the unknowns in it. Hashes of tables

    def _below(self, ts, known):
        """The terms that these are made from, and themselves, parts first. Nothing below what is in `known`."""
        out, seen, stack = [], set(), [(t, False) for t in reversed(ts)]
        while stack:
            t, done = stack.pop()
            if done:
                out.append(t)
            elif t.id not in seen and t.id not in known:
                seen.add(t.id)
                stack.append((t, True))
                stack.extend((a, False) for a in t.args)
        return out

    def _table(self, data):
        if data not in self.tables:
            self.tables[data] = hashlib.sha256(data).hexdigest()
        return self.tables[data]

    def _shape(self, t, up, unknown):
        """A number for a term, from the numbers of its parts. Equal terms have equal ones, whatever order the Builder met them in."""
        op, code = t.op, OPS[t.op]
        if op == "const":
            return hash((code, t.w, t.val))
        if op == "sym":
            return hash((code, t.w, unknown.get(t.val, 0)))
        if op == "select":
            return hash((code, unknown.get(t.val, 0), up[t.args[0].id]))
        if op == "lin":
            return hash((code, t.w, self._sum(t, up)[0]))
        if op == "eq0" and t.args[0].op == "lin":
            return hash((code, t.args[0].w, min(self._sum(t.args[0], up)[0], self._sum(t.args[0], up, True)[0])))
        a = [up[x.id] for x in t.args]
        if op in SWAPS:
            a.sort()
        return hash((code, t.w, int(self._table(t.val[1])[:15], 16) if op == "lut" else t.val or 0, *a))

    @staticmethod
    def _sum(t, up, negated=False):
        """(constant, coefficients and parts in canonical order), and that order."""
        top, (c, ks) = (1 << t.w) - 1, t.val
        if negated:
            c, ks = -c & top, [-k & top for k in ks]
        order = sorted(range(len(ks)), key=lambda i: (up[t.args[i].id], ks[i]))
        return (c, *(x for i in order for x in (ks[i], up[t.args[i].id]))), order

    def parts(self, ts, exact):
        """The questions into which this one falls: no two of them have an unknown in common. If one of them has no answer, the whole has none.
        A table that is not spelled out is an unknown function."""
        for t in self._below(ts, self.shapes):
            self.shapes[t.id] = self._shape(t, self.shapes, {})
            own = {(t.op, t.val)} if t.op in ("sym", "select") else {("lut", t.val[1], t.w)} if t.op == "lut" else ()
            below = {id(x): x for x in (self.inside[a.id] for a in t.args)}.values()
            self.inside[t.id] = next(iter(below)) if len(below) == 1 and not own else frozenset(own).union(*below)
        groups = []
        for t in {t.id: t for t in ts}.values():
            mine = self.inside[t.id] if not exact else frozenset(x for x in self.inside[t.id] if x[0] != "lut")
            met = [g for g in groups if g[0] & mine]
            groups = [g for g in groups if not g[0] & mine] + [(mine.union(*(g[0] for g in met)), [*(x for g in met for x in g[1]), t])]
        return [g[1] for g in groups]

    def sketch(self, part, exact):
        """The same for all questions with the same canonical words. Takes next to no time, so most misses are found out here."""
        return hash((exact, *sorted(self.shapes[t.id] for t in part)))

    def canonical(self, part, exact, rounds=3):
        """The Goal. Unknowns are told apart by where they occur, as in the colour refinement of graphs, then numbered in the order in which they are met."""
        order, up, unknown = self._below(part, {}), self.shapes, {}
        users = {}
        for t in order:
            if t.op in ("sym", "select"):
                users.setdefault(t.val, []).append(t)
        for _ in range(rounds):
            if len(set(unknown.values())) == len(users) or len(users) < 2:
                break
            context = {t.id: [] for t in order}
            for t in part:
                context[t.id].append(1)
            down = {}
            for t in reversed(order):
                down[t.id] = d = hash((up[t.id], *sorted(context[t.id])))
                if t.op == "lin":
                    top = 1 << t.w
                    for a, k in zip(t.args, t.val[1]):
                        context[a.id].append(hash((d, min(k, top - k))))
                else:
                    for i, a in enumerate(t.args):
                        context[a.id].append(hash((d, 0 if t.op in SWAPS else i)))
            before = len(set(unknown.values()))
            unknown = {v: hash((unknown.get(v, 0), *sorted(down[t.id] for t in ts))) for v, ts in users.items()}
            if len(set(unknown.values())) == before:
                break
            up = {}
            for t in order:
                up[t.id] = self._shape(t, up, unknown)
        lines, terms, at, numbers = [], [], {}, {}

        def parts_of(t, negated):
            if t.op == "lin":
                (c, *_), inner = self._sum(t, up, negated)
                return [(t.args[i], False) for i in inner]
            if t.op == "eq0" and t.args[0].op == "lin":
                a = t.args[0]
                return [(a, self._sum(a, up, True)[0] < self._sum(a, up)[0])]
            return [(a, False) for a in (sorted(t.args, key=lambda x: up[x.id]) if t.op in SWAPS else t.args)]

        def write(t, negated, inner):
            if t.op == "lin":
                top = (1 << t.w) - 1
                k = dict(zip((a.id for a in t.args), t.val[1]))
                val = [(-t.val[0] if negated else t.val[0]) & top, [(-k[a.id] if negated else k[a.id]) & top for a, _ in inner]]
            elif t.op in ("sym", "select"):
                val = numbers.setdefault(t.val, len(numbers))
            elif t.op == "lut":
                val = [self._table(t.val[1]), len(t.val[1])]
            else:
                val = t.val
            return [t.op, t.w, [at[a.id, n] for a, n in inner], val]
        wanted = [(t, False) for t in sorted(part, key=lambda t: up[t.id])]
        stack = [(x, None) for x in reversed(wanted)]
        while stack:
            (t, negated), inner = stack.pop()
            if (t.id, negated) in at:
                continue
            if inner is None:
                inner = parts_of(t, negated)
                stack.append(((t, negated), inner))
                stack.extend((x, None) for x in reversed(inner))
            else:
                line = write(t, negated, inner)
                at[t.id, negated] = len(lines)
                lines.append(line)
                terms.append((t, negated))
        return Goal(_json([exact and any(t.uses("lut") for t in part), lines, [at[x[0].id, False] for x in wanted]]), tuple(terms), tuple(numbers))


def same_question(text, part, exact, terms, unknowns):
    """Does this text ask about these terms? Each line has to say what its term is, with each unknown under a number of its own. The order of the
    parts can differ where that changes nothing. None, or what is wrong."""
    spelled, lines, wanted = json.loads(text)
    if spelled != (exact and any(t.uses("lut") for t in part)) or len(lines) != len(terms) or len(set(unknowns)) != len(unknowns):
        return "not the same kind of question"
    if sorted(terms[i][0].id for i in wanted) != sorted({t.id for t in part}) or any(terms[i][1] for i in wanted):
        return "not about the same terms"
    for i, ((op, w, args, val), (t, negated)) in enumerate(zip(lines, terms)):
        if (op, w, len(args)) != (t.op, t.w, len(t.args)) or any(not 0 <= a < i for a in args):
            return f"line {i} is another term"
        mine, theirs, top = [terms[a] for a in args], [a.id for a in t.args], (1 << w) - 1
        if negated and op != "lin" or any(n for _, n in mine) and op != "eq0":  # x = 0 and -x = 0 are the same, and nothing else is
            return f"line {i} has the wrong sign"
        if op == "lin":
            sign = -1 if negated else 1
            ok = val[0] == sign * t.val[0] & top and sorted(zip((a.id for a, _ in mine), val[1])) == sorted((a, sign * k & top) for a, k in zip(theirs, t.val[1]))
        elif op in ("sym", "select"):
            ok = 0 <= val < len(unknowns) and unknowns[val] == t.val and [a.id for a, _ in mine] == theirs
        elif op == "lut":
            ok = val == [hashlib.sha256(t.val[1]).hexdigest(), len(t.val[1])] and [a.id for a, _ in mine] == theirs
        else:
            ok = val == t.val and (sorted(a.id for a, _ in mine) == sorted(theirs) if op in SWAPS else [a.id for a, _ in mine] == theirs)
        if not ok:
            return f"line {i} says something else"
    return None


def _solve(self, ts, exact, limit):
    """`Session.refute` with a store behind it."""
    from pare_contract import verify
    self.given = None
    whole = frozenset(t.id for t in ts), exact and any(t.uses("lut") for t in ts)
    if _kept is None or whole in self.asked or verify.STRICT_SMT:
        return _plain_refute(self, ts, exact, limit)
    goals = self.__dict__.setdefault("goals", Goals())
    parts = goals.parts(ts, exact)
    parts += [list({t.id: t for t in ts}.values())] if len(parts) > 1 else []
    sketches, code = [goals.sketch(p, exact) for p in parts], _code("question")
    for p, s in zip(parts, sketches):
        if not _kept.met(s, code):
            continue
        q = goals.canonical(p, exact)
        said = _kept.get("question", q.key, code, limit, q.text)
        if said is None or same_question(q.text, p, exact, q.terms, q.unknowns) is not None:
            continue
        r, model = said
        if r == "unsat" or p is parts[-1]:  # one part without an answer is enough. Anything else has to be about all of it
            if r == "sat" and model is not None:
                self.given = {v: x for v, x in zip(q.unknowns, model) if x is not None}
                if not all(run_terms(list(ts), lambda t: self.given.get(t.val, 0), lambda *_: 0)):
                    continue  # it does not do what it is said to do
            self.asked[whole], self.new = (r, limit), self.given is not None
            _kept.saved += 1
            return r
    start = time.process_time()
    r = _plain_refute(self, ts, exact, limit)
    took = 1000 * (time.process_time() - start)
    if took >= WORTH_MS and (r != "unknown" or took > limit / 2):  # else the clock ran out for another reason than the question
        q, model = goals.canonical(parts[-1], exact), None
        if r == "sat":
            found = _plain_example(self, ts, exact)
            model = found and [found.get(v) for v in q.unknowns]
        _kept.put("question", q.key, code, r, limit, q.text, model, sketches[-1])
    return r


def _example(self, ts, exact):
    return self.given if self.__dict__.get("given") is not None else _plain_example(self, ts, exact)


_plain_refute, _plain_example, _kept = solvers.Session.refute, solvers.Session.example, None


def remember_questions(store):
    """From now on, this process asks the store before it asks the solvers. None ends that. What is proved in the meantime depends on this file as well, so
    the keys of the proof cache say so."""
    global _kept
    _kept = store
    solvers.Session.refute, solvers.Session.example = (_plain_refute, _plain_example) if store is None else (_solve, _example)
    proof_cache.also(() if store is None else ("canonical_cache",))


# -- the store -----------------------------------------------------------------------------------------------

STATUS = {"proved": 2, "refuted": 2, "unsat": 2, "sat": 2, "unknown": 1}  # an answer replaces a weaker one, never the other way round
SEED = "seed"  # instead of the code of a checker: from somebody else
WORTH_MS = 3  # a question that took less is not written down: to look it up would take as long


class Store:
    """What was found out, by canonical hash, code of the checker, versions of the solvers, and limit. One SQLite file for all processes.

    An answer holds for any limit. That there was none within a limit is kept too, and good for that limit or a smaller one: whoever has more
    time tries again. Every entry has the full canonical words with it and they are compared, so that a hash that happens to be the same is a miss.
    Every entry is signed with the key of proof_cache.py. `seed` reads entries that somebody else made: they are not signed, and `get` only gives
    them to those who ask for seeds, which is `discover`, and it proves them again."""

    def __init__(self, path, write=True):
        self.path, self.write, self.links = Path(path), write, {}
        self.hits, self.misses, self.rejected, self.saved, self.failed = 0, 0, 0, 0, 0
        self.versions = repr(proof_cache._versions())
        if write:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._do("PRAGMA journal_mode=WAL")
            self._do("""CREATE TABLE IF NOT EXISTS answers (kind TEXT, hash TEXT, code TEXT, versions TEXT, status TEXT, most INTEGER, words BLOB, answer TEXT, sketch INTEGER, mac TEXT,
                        PRIMARY KEY (kind, hash, code, versions)) WITHOUT ROWID""")
            self._do("CREATE INDEX IF NOT EXISTS by_sketch ON answers (sketch, code)")

    def _do(self, *what):
        """In a connection of this process: one that was open before a fork must not be used after it."""
        me = os.getpid(), threading.get_ident()
        if me not in self.links:
            self.links[me] = sqlite3.connect(self.path if self.write else f"file:{self.path}?mode=ro", timeout=60, isolation_level=None, uri=not self.write)
            self.links[me].execute("PRAGMA synchronous=NORMAL")
        return self.links[me].execute(*what).fetchall()

    def _try(self, *what):
        """A file that is damaged, full or locked for too long is as good as an empty one. The run goes on."""
        try:
            return self._do(*what)
        except sqlite3.Error:
            self.failed += 1
            return []

    def _mac(self, *fields):
        return hmac.new(proof_cache.secret(), repr(fields).encode(), hashlib.sha256).hexdigest()

    def met(self, sketch, code):
        """Can there be an answer to a question with this sketch? What other processes write in the meantime counts."""
        return bool(self._try("SELECT 1 FROM answers WHERE sketch = ? AND code = ? LIMIT 1", (sketch, code)))

    def get(self, kind, key, code, limit, words, seeds=False):
        """(status, answer) or None. `seeds`: also what nobody vouches for, if there is nothing else. It was found by who knows what version of the checker,
        so only claims are taken from there, and never that there are none."""
        rows = self._try("SELECT status, most, words, answer, sketch, mac, code, versions FROM answers WHERE kind = ? AND hash = ? AND (code = ? AND versions = ? OR code = ?)",
                        (kind, key, code, self.versions, SEED if seeds else code))
        for status, most, packed, answer, sketch, mac, *of in sorted(rows, key=lambda r: r[6] == SEED):
            if of[0] == SEED:
                ok = seeds and mac is None and status == "proved"
            else:
                ok = of[1] == self.versions and hmac.compare_digest(mac or "", self._mac(kind, key, *of, status, most, packed, answer, sketch))
            try:
                if not ok or zlib.decompress(packed).decode() != words:
                    raise ValueError("not signed, or about something else")
                said = json.loads(answer)
            except (ValueError, TypeError, zlib.error):
                self.rejected += 1
                continue
            if status != "unknown" or limit <= most:
                self.hits += 1
                return status, said
        self.misses += 1
        return None

    def put(self, kind, key, code, status, limit, words, answer=None, sketch=0):
        if not self.write or code != SEED and not proof_cache.unchanged():  # see there: nobody knows which code this is from
            return
        packed, answer = zlib.compress(words.encode()), _json(answer)
        row = kind, key, code, self.versions, status, limit, packed, answer, sketch
        mac = self._mac(*row) if code != SEED else None
        self._try("""INSERT INTO answers VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT DO UPDATE SET status = excluded.status, most = excluded.most, words = excluded.words, answer = excluded.answer,
                    sketch = excluded.sketch, mac = excluded.mac WHERE answers.status = 'unknown' AND (excluded.status != 'unknown' OR excluded.most > answers.most) OR answers.code = 'seed'""", (*row, mac))

    def book(self):
        """All regions that are explained, as JSON that can be given to somebody else."""
        from pare_contract import census
        rows = self._do("SELECT hash, words, answer FROM answers WHERE kind = 'region' AND status = 'proved' ORDER BY hash")
        some = [{"hash": h, "words": zlib.decompress(w).decode(), "answer": json.loads(a)} for h, w, a in rows]
        return {"form": VERSION, "regions": [r for r in some if r["answer"]["level"] in census.EXPLAINED]}

    def seed(self, book):
        """Takes in what `book` gave out. Returns how many."""
        some = [r for r in book["regions"] if book["form"] == VERSION and hashlib.sha256(r["words"].encode()).hexdigest() == r["hash"]]
        for r in some:
            self.put("region", r["hash"], SEED, "proved", 0, r["words"], r["answer"])
        return len(some)


@functools.lru_cache(4)
def opened(path):
    return Store(path)


@functools.lru_cache(None)
def _code(kind):
    """What an answer of this kind depends on."""
    if kind == "question":
        return proof_cache._digest({proof_cache.HERE / "proof_cache.py", proof_cache.HERE / "canonical_cache.py", *proof_cache.sources("solvers.Session", "solvers.refute", "terms.run_terms")})
    return proof_cache.code(("everything about",))


# -- claims, from one numbering to the other -------------------------------------------------------------------

class Words:
    """Rewrites claims about a region. `here`: from canonical numbers to those of the region, else the other way. A number that has no counterpart
    raises KeyError: then the claim is about something that `canonical` left out."""

    def __init__(self, canon, here=True):
        turn = lambda pairs: dict(pairs) if here else {b: a for a, b in pairs}  # noqa: E731
        self.node, self.phi, self.name = turn(enumerate(canon.nodes)), turn(enumerate(canon.phis)), turn((b, a) for a, b in canon.names.items())
        self.region = turn((x.contract["metadata"]["region_id"], old) for old, x in canon.below.items())
        ids, self.below, self.argument = {x.contract["metadata"]["region_id"]: x for x in canon.below.values()}, {}, {}
        for i, e in enumerate(canon.contract["effects"]):
            if e["kind"] in schema.CALLS:
                child = ids[e["child" if e["kind"] == "loop_call" else "callee"]]
                self.below[i] = child, here
                if e["kind"] == "loop_call":  # only what the loop uses is handed to it
                    self.argument[i] = turn(enumerate(child.live_ins))

    def output(self, name):
        """The name of something a turn puts out."""
        what, _, which = name.partition(" ")
        if what == "state":
            n, _, more = which.partition(" ")
            return f"state {self.phi[int(n)]}" + (f" {more}" if more else "")
        if what == "argument":
            i, _, j = which.partition(".")
            return f"argument {i}.{self._argument(int(i), int(j))}"
        return name

    def _argument(self, i, j):
        return self.argument[i][j] if i in self.argument else j

    def formula(self, x):
        """A formula, or anything that has formulas in it."""
        if isinstance(x, dict):
            return self.fields(x)
        if not isinstance(x, (list, tuple)):
            return x
        if len(x) == 2 and x[0] in ("node", "next"):
            return [x[0], (self.node if x[0] == "node" else self.phi)[x[1]]]
        return [self.formula(y) for y in x]

    def part(self, i, claim):
        child, here = self.below[i]
        return [i, Words(child, here).claim(claim)]

    def field(self, k, v, of):
        """One field of a claim, or of a law or a case inside it."""
        if k == "claim":
            return v
        if k == "states":  # laws, or numbers of carried values, or those with their formulas
            return [self.fields(x) if isinstance(x, dict) else self.phi[x] if isinstance(x, int) else [self.phi[x[0]], self.formula(x[1])] for x in v]
        if k in ("bounds", "invariants"):
            return [[self.phi[i], x] for i, x in v]
        if k == "forms":
            return [[self.output(name), self.formula(x)] for name, x in v]
        if k == "readings":
            return [[self.node[i], self.formula(x)] for i, x in v]
        if k in ("leaves", "nodes"):
            return [None if i is None else self.node[i] for i in v]
        if k in ("root", "node") or k == "index" and of.get("what") == "node":
            return self.node[v]
        if k == "cursor":
            return None if v is None else self.phi[v]
        if k == "parts":
            return [self.part(i, x) for i, x in v]
        if k == "outputs":
            return [[what, i, self._argument(i, j) if what == "argument" else j, self.formula(x)] for what, i, j, x in v]
        if k == "contract":
            return self.contract(v)
        return self.formula(v)

    def fields(self, x):
        return {k: self.field(k, v, x) for k, v in x.items()}

    claim = fields

    def contract(self, c):
        """The other side of a SameAs. It has numbers of its own, so only names change: those of globals, and of the regions it runs."""
        effects = [{**e, **{k: self.region[e[k]] for k in ("child", "callee") if k in e}} for e in c["effects"]]
        meta = {**c["metadata"], "module": "", "function": "region", "demangled": "region", "region_id": "region:rewritten", "source": ""}
        return {**c, "effects": effects, "globals": [{**g, "name": self.name.get(g["name"], g["name"])} for g in c["globals"]], "metadata": meta}


# -- a region that was met before --------------------------------------------------------------------------------

BROKEN = (LookupError, TypeError, ValueError, AttributeError, RecursionError)  # what comes of a contract or a claim that is written in a way not known here
NOTED = ("SameAs", "Cover", "DeadGuard", "FloatIdentity", "FloatDeadGuard", "FloatEqual")  # what is shown for these can come from the plug-in


class _Told:
    """Stands in for a plug-in: it does not look for anything, it says what was proved about the same region elsewhere. The gate judges it like any other."""
    floats, one, last, purse = True, False, False, None

    def __init__(self, name, candidates):
        self.name, self.candidates = name, candidates
        self.whole = True

    def accepts(self, region):
        return True

    def propose_all(self, region):
        return self.candidates


def _told(family, proofs):
    from pare_contract import hacks
    words, out = Words(family.root), {}
    for p in proofs:
        out.setdefault(p["by"], []).append(hacks.Candidate(p["by"], hacks.from_words(json.loads(_json(words.claim(p["claim"])))), p["note"]))
    return [_Told(name, some) for name, some in out.items()]


def discover(contract, children, store, search=None, new=True):
    """(what census.discover_region says about a region, how it was found). Without a hit, and if a claim from the store does not get through the gate here,
    this is census.discover_region itself, and what it finds is stored. `new`: False to store nothing.

    A hit saves the search and nothing else: the region is checked, and every claim is proved, as if a plug-in had just thought of it. So a wrong entry,
    a wrong hash or a wrong number in a claim can cost time and never makes a proof. The plug-ins of the process are replaced meanwhile, so this is
    for a process that does one thing at a time, as the workers of census.py do."""
    from pare_contract import census, hacks
    search = search or census.discover_region
    try:
        family = canonical(contract, children)
    except BROKEN as e:
        return search(contract, children), f"not canonical: {e}"
    mode = hacks.mode_of()  # in compile mode only a part of the plug-ins is asked, so what comes out is no answer for a census
    code = _code("region") + ("" if mode == "census" else f" {mode}")
    found = store.get("region", family.key, code, census.BUDGET, family.text, seeds=True)
    if found is not None and same_region(contract, family.root) is None:
        try:
            told, everything, about_all, about_parts, before = _told(family, found[1]["proofs"]), hacks.everything, hacks.about_all, hacks.about_parts, (found[1]["sound"], len(found[1]["proofs"]), found[1]["over"])
        except BROKEN:
            told = None
        if told is not None:
            hacks.everything = lambda: told
            hacks.about_all = lambda: told
            hacks.about_parts = lambda: ()
            try:
                row = search(contract, children)
            finally:
                hacks.everything, hacks.about_all, hacks.about_parts = everything, about_all, about_parts
            if (row["sound"], len(row["proofs"])) == before[:2] and not row["errors"]:
                return {**row, "over": before[2]}, "hit"  # what a longer search could still find is as open as it was
    row = search(contract, children)
    if new and not row["errors"]:
        words, proofs, lost = Words(family.root, here=False), [], 0
        for p in row["proofs"]:
            try:
                proofs.append({"by": p["by"], "claim": words.claim({"claim": p["says"], **p["claim"]}), "note": p["what"] if p["says"] in NOTED else {}})
            except BROKEN:
                lost += 1
        if not lost:
            store.put("region", family.key, code, "unknown" if row["over"] else "proved" if row["proofs"] else "refuted", census.BUDGET, family.text, {"sound": row["sound"], "over": row["over"], "level": census.verdict(row)[0], "proofs": proofs})
    return row, "miss" if found is None else "refused"


# -- the book of idioms ---------------------------------------------------------------------------------------------

IDIOMS = r"""#![allow(clippy::all)]
const fn crc32(poly: u32) -> [u32; 256] { let mut t = [0; 256]; let mut i = 0; while i < 256 { let mut c = i as u32; let mut k = 0; while k < 8 { c = if c & 1 != 0 { poly ^ (c >> 1) } else { c >> 1 }; k += 1; } t[i] = c; i += 1; } t }
const fn crc16(poly: u16) -> [u16; 256] { let mut t = [0; 256]; let mut i = 0; while i < 256 { let mut c = (i as u16) << 8; let mut k = 0; while k < 8 { c = if c & 0x8000 != 0 { poly ^ (c << 1) } else { c << 1 }; k += 1; } t[i] = c; i += 1; } t }
const fn crc64(poly: u64) -> [u64; 256] { let mut t = [0; 256]; let mut i = 0; while i < 256 { let mut c = i as u64; let mut k = 0; while k < 8 { c = if c & 1 != 0 { poly ^ (c >> 1) } else { c >> 1 }; k += 1; } t[i] = c; i += 1; } t }
const fn unhex() -> [u8; 256] { let mut t = [255; 256]; let mut i = 0; while i < 10 { t[48 + i] = i as u8; i += 1; } let mut i = 0; while i < 6 { t[65 + i] = 10 + i as u8; t[97 + i] = 10 + i as u8; i += 1; } t }
static IEEE: [u32; 256] = crc32(0xedb88320);
static CASTAGNOLI: [u32; 256] = crc32(0x82f63b78);
static CCITT: [u16; 256] = crc16(0x1021);
static ANSI: [u16; 256] = crc16(0x8005);
static XZ: [u64; 256] = crc64(0xc96c5795d7870f42);
static UNHEX: [u8; 256] = unhex();
static HEX: &[u8; 16] = b"0123456789abcdef";
static BASE64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

// checksums
#[inline(never)] pub fn crc32_iter(s: u32, d: &[u8]) -> u32 { let mut c = !s; for &b in d { c = IEEE[((c ^ b as u32) & 0xff) as usize] ^ (c >> 8); } !c }
#[inline(never)] pub fn crc32_fold(s: u32, d: &[u8]) -> u32 { !d.iter().fold(!s, |c, &b| IEEE[(c as u8 ^ b) as usize] ^ (c >> 8)) }
#[inline(never)] pub fn crc32c_iter(s: u32, d: &[u8]) -> u32 { let mut c = !s; for &b in d { c = CASTAGNOLI[((c ^ b as u32) & 0xff) as usize] ^ (c >> 8); } !c }
#[inline(never)] pub fn crc32_bitwise(d: &[u8]) -> u32 { let mut c = !0u32; for &b in d { c ^= b as u32; for _ in 0..8 { c = if c & 1 != 0 { (c >> 1) ^ 0xedb88320 } else { c >> 1 }; } } !c }
#[inline(never)] pub fn crc16_ccitt(s: u16, d: &[u8]) -> u16 { let mut c = s; for &b in d { c = CCITT[((c >> 8) ^ b as u16) as usize & 0xff] ^ (c << 8); } c }
#[inline(never)] pub fn crc16_ansi(s: u16, d: &[u8]) -> u16 { let mut c = s; for &b in d { c = ANSI[((c >> 8) ^ b as u16) as usize & 0xff] ^ (c << 8); } c }
#[inline(never)] pub fn crc64_xz(s: u64, d: &[u8]) -> u64 { let mut c = !s; for &b in d { c = XZ[(c as u8 ^ b) as usize] ^ (c >> 8); } !c }
#[inline(never)] pub fn adler_plain(d: &[u8]) -> u32 { let (mut a, mut b) = (1u32, 0u32); for &x in d { a = (a + x as u32) % 65521; b = (b + a) % 65521; } b << 16 | a }
#[inline(never)] pub fn adler_blocks(d: &[u8]) -> u32 { let (mut a, mut b) = (1u32, 0u32); for c in d.chunks(5552) { for &x in c { a += x as u32; b += a; } a %= 65521; b %= 65521; } b << 16 | a }
#[inline(never)] pub fn fletcher16(d: &[u8]) -> u16 { let (mut a, mut b) = (0u16, 0u16); for &x in d { a = (a + x as u16) % 255; b = (b + a) % 255; } b << 8 | a }
#[inline(never)] pub fn internet_sum(d: &[u8]) -> u16 { let mut s = 0u32; for c in d.chunks_exact(2) { s += u16::from_be_bytes([c[0], c[1]]) as u32; } while s >> 16 != 0 { s = (s & 0xffff) + (s >> 16); } !(s as u16) }
#[inline(never)] pub fn byte_sum(d: &[u8]) -> u8 { d.iter().fold(0u8, |a, &b| a.wrapping_add(b)) }
#[inline(never)] pub fn byte_xor(d: &[u8]) -> u8 { d.iter().fold(0u8, |a, &b| a ^ b) }

// hashes
#[inline(never)] pub fn fnv1a_32(d: &[u8]) -> u32 { let mut h = 0x811c9dc5u32; for &b in d { h ^= b as u32; h = h.wrapping_mul(0x01000193); } h }
#[inline(never)] pub fn fnv1a_64(d: &[u8]) -> u64 { let mut h = 0xcbf29ce484222325u64; for &b in d { h ^= b as u64; h = h.wrapping_mul(0x100000001b3); } h }
#[inline(never)] pub fn fnv1a_64_from(s: u64, d: &[u8]) -> u64 { let mut h = s; for b in d.iter() { h ^= *b as u64; h = h.wrapping_mul(0x100000001b3); } h }
#[inline(never)] pub fn djb2(d: &[u8]) -> u32 { d.iter().fold(5381u32, |h, &b| h.wrapping_mul(33).wrapping_add(b as u32)) }
#[inline(never)] pub fn sdbm(d: &[u8]) -> u32 { d.iter().fold(0u32, |h, &b| (b as u32).wrapping_add(h << 6).wrapping_add(h << 16).wrapping_sub(h)) }
#[inline(never)] pub fn java_hash(d: &[u8]) -> u32 { d.iter().fold(0u32, |h, &b| h.wrapping_mul(31).wrapping_add(b as u32)) }
#[inline(never)] pub fn murmur_mix(mut h: u64) -> u64 { h ^= h >> 33; h = h.wrapping_mul(0xff51afd7ed558ccd); h ^= h >> 33; h = h.wrapping_mul(0xc4ceb9fe1a85ec53); h ^ h >> 33 }
#[inline(never)] pub fn fx_words(d: &[u64]) -> u64 { d.iter().fold(0u64, |h, &w| (h.rotate_left(5) ^ w).wrapping_mul(0x517cc1b727220a95)) }

// looking for bytes
#[inline(never)] pub fn position(d: &[u8], x: u8) -> Option<usize> { d.iter().position(|&b| b == x) }
#[inline(never)] pub fn rposition(d: &[u8], x: u8) -> Option<usize> { d.iter().rposition(|&b| b == x) }
#[inline(never)] pub fn find_index(d: &[u8], x: u8) -> usize { let mut i = 0; while i < d.len() && d[i] != x { i += 1; } i }
#[inline(never)] pub fn contains(d: &[u8], x: u8) -> bool { d.contains(&x) }
#[inline(never)] pub fn contains_u32(d: &[u32], x: u32) -> bool { d.contains(&x) }
#[inline(never)] pub fn newline(d: &[u8]) -> Option<usize> { d.iter().position(|&b| b == b'\n') }
#[inline(never)] pub fn nul(d: &[u8]) -> Option<usize> { d.iter().position(|&b| b == 0) }
#[inline(never)] pub fn find_two(d: &[u8]) -> Option<usize> { d.iter().position(|&b| b == b'"' || b == b'\\') }
#[inline(never)] pub fn find_control(d: &[u8]) -> Option<usize> { d.iter().position(|&b| b < 0x20 || b == b'"' || b == b'\\') }
#[inline(never)] pub fn count_byte(d: &[u8], x: u8) -> usize { d.iter().filter(|&&b| b == x).count() }
#[inline(never)] pub fn count_lines(d: &[u8]) -> usize { d.iter().filter(|&&b| b == b'\n').count() }
#[inline(never)] pub fn skip_spaces(d: &[u8], mut i: usize) -> usize { while i < d.len() && matches!(d[i], b' ' | b'\t' | b'\n' | b'\r') { i += 1; } i }
#[inline(never)] pub fn skip_ascii_space(d: &[u8]) -> usize { d.iter().take_while(|b| b.is_ascii_whitespace()).count() }
#[inline(never)] pub fn skip_digits(d: &[u8], mut i: usize) -> usize { while i < d.len() && d[i].is_ascii_digit() { i += 1; } i }
#[inline(never)] pub fn all_digits(d: &[u8]) -> bool { d.iter().all(|b| b.is_ascii_digit()) }
#[inline(never)] pub fn all_hex(d: &[u8]) -> bool { d.iter().all(|b| b.is_ascii_hexdigit()) }
#[inline(never)] pub fn all_alphanumeric(d: &[u8]) -> bool { d.iter().all(|b| b.is_ascii_alphanumeric()) }
#[inline(never)] pub fn identifier(d: &[u8]) -> usize { d.iter().take_while(|b| b.is_ascii_alphanumeric() || **b == b'_').count() }
#[inline(never)] pub fn is_ascii(d: &[u8]) -> bool { d.is_ascii() }
#[inline(never)] pub fn is_ascii_loop(d: &[u8]) -> bool { for &b in d { if b >= 128 { return false; } } true }
#[inline(never)] pub fn trim_end(mut d: &[u8]) -> &[u8] { while let [rest @ .., b' ' | b'\t' | b'\r' | b'\n'] = d { d = rest; } d }

// comparing and copying
#[inline(never)] pub fn equal(a: &[u8], b: &[u8]) -> bool { a == b }
#[inline(never)] pub fn equal_no_case(a: &[u8], b: &[u8]) -> bool { a.eq_ignore_ascii_case(b) }
#[inline(never)] pub fn equal_always(a: &[u8], b: &[u8]) -> bool { a.len() == b.len() && a.iter().zip(b).fold(0, |x, (p, q)| x | (p ^ q)) == 0 }
#[inline(never)] pub fn common_prefix(a: &[u8], b: &[u8]) -> usize { a.iter().zip(b).take_while(|(p, q)| p == q).count() }
#[inline(never)] pub fn copy(d: &mut [u8], s: &[u8]) { for (x, y) in d.iter_mut().zip(s) { *x = *y; } }
#[inline(never)] pub fn lower(d: &mut [u8]) { d.make_ascii_lowercase() }
#[inline(never)] pub fn upper(d: &mut [u8]) { d.make_ascii_uppercase() }
#[inline(never)] pub fn xor_key(d: &mut [u8], k: &[u8]) { for (x, y) in d.iter_mut().zip(k) { *x ^= *y; } }
#[inline(never)] pub fn xor_byte(d: &mut [u8], k: u8) { for x in d { *x ^= k; } }
#[inline(never)] pub fn mask_ws(d: &mut [u8], k: [u8; 4]) { for (i, x) in d.iter_mut().enumerate() { *x ^= k[i & 3]; } }
#[inline(never)] pub fn fill(d: &mut [u8], x: u8) { for b in d { *b = x; } }
#[inline(never)] pub fn fill_words(d: &mut [u32], x: u32) { d.fill(x) }
#[inline(never)] pub fn reverse(d: &mut [u8]) { d.reverse() }
#[inline(never)] pub fn swap_words(d: &mut [u32]) { for x in d { *x = x.swap_bytes(); } }
#[inline(never)] pub fn match_copy(d: &mut [u8], at: usize, back: usize, n: usize) { for i in at..at + n { d[i] = d[i - back]; } }

// sums and extremes
#[inline(never)] pub fn sum_u8(d: &[u8]) -> u64 { d.iter().map(|&x| x as u64).sum() }
#[inline(never)] pub fn sum_u32(d: &[u32]) -> u32 { d.iter().fold(0, |a: u32, &b| a.wrapping_add(b)) }
#[inline(never)] pub fn sum_u64(d: &[u64]) -> u64 { d.iter().fold(0, |a: u64, &b| a.wrapping_add(b)) }
#[inline(never)] pub fn sum_usize(d: &[usize]) -> usize { d.iter().sum() }
#[inline(never)] pub fn max_u32(d: &[u32]) -> Option<u32> { d.iter().copied().max() }
#[inline(never)] pub fn min_u32(d: &[u32]) -> Option<u32> { d.iter().copied().min() }
#[inline(never)] pub fn max_u8(d: &[u8]) -> u8 { d.iter().fold(0, |a, &b| a.max(b)) }
#[inline(never)] pub fn dot(a: &[i32], b: &[i32]) -> i32 { a.iter().zip(b).fold(0, |s: i32, (x, y)| s.wrapping_add(x.wrapping_mul(*y))) }
#[inline(never)] pub fn sum_f32(d: &[f32]) -> f32 { d.iter().sum() }
#[inline(never)] pub fn sum_f64(d: &[f64]) -> f64 { d.iter().sum() }
#[inline(never)] pub fn popcount(d: &[u64]) -> u32 { d.iter().map(|x| x.count_ones()).sum() }
#[inline(never)] pub fn prefix_sum(d: &mut [u32]) { let mut s = 0u32; for x in d { s = s.wrapping_add(*x); *x = s; } }
#[inline(never)] pub fn histogram(d: &[u8], n: &mut [u32; 256]) { for &b in d { n[b as usize] += 1; } }

// numbers in text
#[inline(never)] pub fn parse_u32(d: &[u8]) -> Option<u32> { let mut n = 0u32; for &b in d { let x = b.wrapping_sub(b'0'); if x > 9 { return None; } n = n.checked_mul(10)?.checked_add(x as u32)?; } Some(n) }
#[inline(never)] pub fn parse_u64(d: &[u8]) -> Option<u64> { let mut n = 0u64; for &b in d { let x = b.wrapping_sub(b'0'); if x > 9 { return None; } n = n.checked_mul(10)?.checked_add(x as u64)?; } Some(n) }
#[inline(never)] pub fn parse_wrapping(d: &[u8]) -> u64 { d.iter().fold(0u64, |n, &b| n.wrapping_mul(10).wrapping_add((b - b'0') as u64)) }
#[inline(never)] pub fn from_str_u32(s: &str) -> Option<u32> { s.parse().ok() }
#[inline(never)] pub fn from_str_u64(s: &str) -> Option<u64> { s.parse().ok() }
#[inline(never)] pub fn from_str_usize(s: &str) -> Option<usize> { s.parse().ok() }
#[inline(never)] pub fn from_str_hex(s: &str) -> Option<u32> { u32::from_str_radix(s, 16).ok() }
#[inline(never)] pub fn parse_hex(d: &[u8]) -> Option<u32> { let mut n = 0u32; for &b in d { let x = match b { b'0'..=b'9' => b - b'0', b'a'..=b'f' => b - b'a' + 10, b'A'..=b'F' => b - b'A' + 10, _ => return None }; n = n << 4 | x as u32; } Some(n) }
#[inline(never)] pub fn write_decimal(mut n: u64, d: &mut [u8; 20]) -> usize { let mut i = 20; loop { i -= 1; d[i] = b'0' + (n % 10) as u8; n /= 10; if n == 0 { return i; } } }
#[inline(never)] pub fn digits(mut n: u64) -> usize { let mut k = 1; while n >= 10 { n /= 10; k += 1; } k }
#[inline(never)] pub fn hex_encode(s: &[u8], d: &mut [u8]) { for (x, y) in s.iter().zip(d.chunks_exact_mut(2)) { y[0] = HEX[(x >> 4) as usize]; y[1] = HEX[(x & 15) as usize]; } }
#[inline(never)] pub fn hex_encode_to_string(s: &[u8]) -> String { let mut out = String::with_capacity(2 * s.len()); for &b in s { out.push(HEX[(b >> 4) as usize] as char); out.push(HEX[(b & 15) as usize] as char); } out }
#[inline(never)] pub fn hex_value(b: u8) -> Option<u8> { match b { b'0'..=b'9' => Some(b - b'0'), b'a'..=b'f' => Some(b - b'a' + 10), b'A'..=b'F' => Some(b - b'A' + 10), _ => None } }
#[inline(never)] pub fn hex_decode(s: &[u8], d: &mut [u8]) -> bool { for (x, y) in s.chunks_exact(2).zip(d) { let (a, b) = (UNHEX[x[0] as usize], UNHEX[x[1] as usize]); if a | b > 15 { return false; } *y = a << 4 | b; } true }
#[inline(never)] pub fn base64_encode(s: &[u8], d: &mut [u8]) { for (x, y) in s.chunks_exact(3).zip(d.chunks_exact_mut(4)) { let n = (x[0] as u32) << 16 | (x[1] as u32) << 8 | x[2] as u32; for i in 0..4 { y[i] = BASE64[(n >> (18 - 6 * i) & 63) as usize]; } } }

// UTF-8
#[inline(never)] pub fn char_width(b: u8) -> usize { if b < 0x80 { 1 } else if b < 0xe0 { 2 } else if b < 0xf0 { 3 } else { 4 } }
#[inline(never)] pub fn count_chars(s: &str) -> usize { s.chars().count() }
#[inline(never)] pub fn count_starts(d: &[u8]) -> usize { d.iter().filter(|&&b| b as i8 >= -0x40).count() }
#[inline(never)] pub fn boundary(d: &[u8], mut i: usize) -> usize { while i < d.len() && d[i] as i8 <= -0x41 { i += 1; } i }
#[inline(never)] pub fn encode_utf8(c: char, d: &mut [u8; 4]) -> usize { c.encode_utf8(d).len() }
#[inline(never)] pub fn valid(d: &[u8]) -> bool { std::str::from_utf8(d).is_ok() }
#[inline(never)] pub fn find_char(s: &str, c: char) -> Option<usize> { s.find(c) }
#[inline(never)] pub fn trim(s: &str) -> &str { s.trim() }

// integers in bytes
#[inline(never)] pub fn varint(d: &[u8]) -> Option<(u64, usize)> { let (mut n, mut k) = (0u64, 0); for (i, &b) in d.iter().enumerate() { if k > 63 { return None; } n |= ((b & 127) as u64) << k; if b < 128 { return Some((n, i + 1)); } k += 7; } None }
#[inline(never)] pub fn put_varint(mut n: u64, d: &mut [u8]) -> usize { let mut i = 0; while n > 127 { d[i] = n as u8 | 128; n >>= 7; i += 1; } d[i] = n as u8; i + 1 }
#[inline(never)] pub fn zigzag(n: i64) -> u64 { (n << 1 ^ n >> 63) as u64 }
#[inline(never)] pub fn unzigzag(n: u64) -> i64 { (n >> 1) as i64 ^ -((n & 1) as i64) }
#[inline(never)] pub fn read_be(d: &[u8]) -> u64 { d.iter().fold(0, |n, &b| n << 8 | b as u64) }
#[inline(never)] pub fn read_le(d: &[u8]) -> u64 { d.iter().rev().fold(0, |n, &b| n << 8 | b as u64) }
#[inline(never)] pub fn be_words(s: &[u8], d: &mut [u32; 16]) { for (x, y) in s.chunks_exact(4).zip(d) { *y = u32::from_be_bytes([x[0], x[1], x[2], x[3]]); } }
#[inline(never)] pub fn reverse_bits(mut x: u32, n: u32) -> u32 { let mut r = 0; for _ in 0..n { r = r << 1 | x & 1; x >>= 1; } r }

// limbs, and structures
#[inline(never)] pub fn add_limbs(a: &mut [u64], b: &[u64]) -> bool { let mut c = false; for (x, y) in a.iter_mut().zip(b) { let (s, p) = x.overflowing_add(*y); let (s, q) = s.overflowing_add(c as u64); *x = s; c = p | q; } c }
#[inline(never)] pub fn sub_limbs(a: &mut [u64], b: &[u64]) -> bool { let mut c = false; for (x, y) in a.iter_mut().zip(b) { let (s, p) = x.overflowing_sub(*y); let (s, q) = s.overflowing_sub(c as u64); *x = s; c = p | q; } c }
#[inline(never)] pub fn mul_limb(a: &mut [u64], m: u64) -> u64 { let mut c = 0u128; for x in a { c += *x as u128 * m as u128; *x = c as u64; c >>= 64; } c as u64 }
#[inline(never)] pub fn mul_add_limb(a: &mut [u64], b: &[u64], m: u64) -> u64 { let mut c = 0u128; for (x, y) in a.iter_mut().zip(b) { c += *y as u128 * m as u128 + *x as u128; *x = c as u64; c >>= 64; } c as u64 }
#[inline(never)] pub fn div_limb(a: &mut [u64], m: u64) -> u64 { let mut r = 0u128; for x in a.iter_mut().rev() { r = r << 64 | *x as u128; *x = (r / m as u128) as u64; r %= m as u128; } r as u64 }
#[inline(never)] pub fn lower_bound(d: &[u32], x: u32) -> usize { let (mut l, mut h) = (0, d.len()); while l < h { let m = l + (h - l) / 2; if d[m] < x { l = m + 1; } else { h = m; } } l }
#[inline(never)] pub fn insertion_sort(d: &mut [u32]) { for i in 1..d.len() { let x = d[i]; let mut j = i; while j > 0 && d[j - 1] > x { d[j] = d[j - 1]; j -= 1; } d[j] = x; } }
#[inline(never)] pub fn gcd(mut a: u64, mut b: u64) -> u64 { while b != 0 { let t = a % b; a = b; b = t; } a }
#[inline(never)] pub fn power(mut b: u64, mut e: u32) -> u64 { let mut r = 1u64; while e != 0 { if e & 1 != 0 { r = r.wrapping_mul(b); } b = b.wrapping_mul(b); e >>= 1; } r }
#[inline(never)] pub fn push_all(d: &mut Vec<u8>, s: &[u8]) { for &b in s { d.push(b); } }
#[inline(never)] pub fn extend(d: &mut Vec<u8>, s: &[u8]) { d.extend_from_slice(s) }
"""
FLAGS = "-C opt-level=3 -C target-cpu=x86-64-v3 -C debuginfo=2 -C codegen-units=1 --cap-lints allow".split()  # as the crates of runtime_bench.py are built


def idioms(where):
    """[(contract, regions it can run)] of everything in IDIOMS, compiled now. `where`: a directory that does not exist yet."""
    from pare_contract import census
    where = Path(where)
    where.mkdir(parents=True)
    (where / "idioms.rs").write_text(IDIOMS)
    env = {k: v for k, v in os.environ.items() if not k.startswith("PARE_")} | {f"PARE_CONTRACT_{k}": str(v) for k, v in {"OUT": where / "out", "FUNCTION": 1, "LOCS": 1, "ACYCLIC": 400, **census.EXTRACT}.items()}
    (where / "out").mkdir()
    subprocess.run(["rustc", "--edition=2021", "--crate-type=rlib", *FLAGS, f"-Zllvm-plugins={census.plugin()}", str(where / "idioms.rs"), "-o", str(where / "libidioms.rlib")], env=env, check=True)
    some = [c for c in schema.load(where / "out")[0] if c["contract_complete"]]
    near = {c["metadata"]["region_id"]: c for c in some}

    def below(c, seen=()):
        for name in _runs(c):
            if name in near and name not in seen:
                seen = below(near[name], (*seen, name))
        return seen
    return [(c, {k: near[k] for k in below(c)}) for c in some]


def main(argv):
    """canonical_cache.py book OUT.json          proves everything in IDIOMS and writes the claims down for others
       canonical_cache.py seed STORE BOOK.json   gives them to a store"""
    from pare_contract import census
    if argv[:1] == ["seed"] and len(argv) == 3:
        print(Store(argv[1]).seed(json.loads(Path(argv[2]).read_text())), "regions")
        return
    if argv[:1] != ["book"] or len(argv) != 2:
        sys.exit(main.__doc__)
    census.BUDGET, out = 20, Path(argv[1])
    with tempfile.TemporaryDirectory(prefix="book-", dir=out.parent) as d:
        store, how, start = Store(Path(d) / "book.sqlite"), collections.Counter(), time.process_time()
        for c, near in sorted(idioms(Path(d) / "crate"), key=lambda x: len(x[1])):
            how[discover(c, near, store)[1]] += 1
        book = store.book()
    out.write_text(_json(book))
    print(f"{dict(how)}: {len(book['regions'])} regions with claims, {out.stat().st_size} bytes, {time.process_time() - start:.0f} s")


if __name__ == "__main__":
    main(sys.argv[1:])

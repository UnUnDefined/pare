"""Cut points: sums with a product of two unknown numbers become symbols before a block is asked about.

A turn of a filter says a b + c d + ..; the machine code adds the same products up in another order, and what both do with the sum afterwards is the same. To see that, no
solver has to know what a product is. Bitwuzla sees it anyway, and Z3 works out both sums bit by bit and does not come back: `pvrtc`, 512 bytes, each with 21 products.

  sum      A largest part of a query that is made of +, -, * and shifts by a constant, below 64 bits. As a polynomial over what is not made of these it has one form: the
           coefficients of its products, modulo 2^w. Sums of another width are other sums. Z3 says which parts are the same one written in two ways, like four bytes that
           are put together in another order, and which are numbers, like 64 made from a register full of ones and two shifts.
  lemma    sum != that form, with a symbol of its own for each of the parts. So it is about all values, and all lanes ask the same question. And part != part for two that
           are taken for the same one.
  reduced  The query with a symbol for each form, the same one wherever a sum has this form, and with nothing said about it.

Why that is enough: take values for which the original query holds, and give each symbol the value of its form. The lemmas say that this is the value of every sum that
it stands for, from the innermost to the outermost. So the reduced query holds as well. If both solvers say `unsat` to all lemmas and to the reduced query, there are no such
values. That needs symbols that occur nowhere else: `fresh`. How the form is found needs no trust, since a wrong one is a lemma that fails.

The other way round it says nothing: a symbol may have values that the sum never has. So nothing is refuted here. If a lemma is not proved, by either solver, or the reduced
queries are not, the original ones are asked, and what is said then is the answer."""
import hashlib
import time
from dataclasses import replace

import z3 as z

from pare_x86_core import solver
from pare_x86_core.solver import bv

BELOW = 64  # bits of a sum. Addresses have 64, and `strided_proofs.Sums` is about those
TERMS = 64  # products in a form. What has more is left as it is
LEMMA_MS = 5000
RING = frozenset((z.Z3_OP_BADD, z.Z3_OP_BSUB, z.Z3_OP_BNEG, z.Z3_OP_BMUL))


def fresh(names):
    """What none of these names begins with"""
    out = "cut"
    while any(n.startswith(out) for n in names):
        out += "_"
    return out


class Cuts:
    """`queries`: the reduced ones, under the same names. `lemmas`: what has to be true for them to count. Without a sum of this kind there are no lemmas, and nothing has changed."""

    def __init__(self, queries):
        self.parts, self.forms, self.symbols, self.asked = [], {}, {}, {}
        nodes, self.inner = solver.subterms(z.And(*[bad for _, bad in queries])), {}
        self.queries, self.lemmas = list(queries), []
        if not any(self.unknown(kind, args) for _, kind, args in nodes):
            return
        self.prefix = fresh({x.decl().name() for x, kind, _ in nodes if kind == z.Z3_OP_UNINTERPRETED})
        ring = {x.get_id() for x, kind, args in nodes if self.ring(x, kind, args)}
        seen, added = ({a.get_id() for x, _, args in nodes if (x.get_id() in ring) == inside for a in args} for inside in (False, True))
        new, number = {}, {}
        for x, kind, args in nodes:
            at = x.get_id()
            now = x.update(*[self.inner.get(a.get_id(), new.get(a.get_id())) if at in ring else new[a.get_id()] for a in args]) if args else x
            if at in ring:
                self.inner[at], self.forms[at] = now, self.form(x.size(), kind, [self.forms[a.get_id()] for a in args])
                if at in seen:
                    new[at] = self.cut(now, self.forms[at])
                continue
            new[at] = now
            if at in added:
                known = z.simplify(now)
                if z.is_bv_value(known):  # the lemma has what stood there, so both solvers work it out as well
                    self.forms[at] = {(): known.as_long()} if known.as_long() else {}
                    continue
                i, _ = number.setdefault(known.get_id(), (len(self.parts), known))
                self.forms[at] = {(i,): 1}
                if i == len(self.parts):
                    self.parts.append(now)
                elif not now.eq(self.parts[i]):
                    self.inner[at] = self.parts[i]  # in sums only
                    self.ask(now != self.parts[i])
        self.queries = [(name, new[bad.get_id()]) for name, bad in queries]
        self.lemmas = [(f"sum {i}", bad) for i, bad in enumerate(self.asked.values())]

    @staticmethod
    def unknown(kind, args):
        return kind == z.Z3_OP_BMUL and sum(not z.is_bv_value(a) for a in args) > 1

    @staticmethod
    def ring(x, kind, args):
        return (kind in RING or kind == z.Z3_OP_BSHL and z.is_bv_value(args[1])) and x.size() < BELOW

    @staticmethod
    def form(w, kind, args):
        """{the numbers of its parts, in order: how often} for each product, or None if there are too many"""
        if None in args:
            return None
        out = dict(args[0])
        if kind == z.Z3_OP_BNEG:
            out = {m: -k for m, k in out.items()}
        elif kind == z.Z3_OP_BSHL:
            by = args[1].get((), 0)
            out = {m: k << by for m, k in out.items()} if by < w else {}
        for y in args[1:] if kind != z.Z3_OP_BSHL else ():
            if kind == z.Z3_OP_BMUL:
                if len(out) * len(y) > TERMS * TERMS:
                    return None
                x, out = out, {}
                for m, k in x.items():
                    for n, j in y.items():
                        out[both] = out.get(both := tuple(sorted(m + n)), 0) + k * j
            else:
                for m, k in y.items():
                    out[m] = out.get(m, 0) + (k if kind == z.Z3_OP_BADD else -k)
        out = {m: k % (1 << w) for m, k in out.items() if k % (1 << w)}
        return out if len(out) <= TERMS else None

    def spelled(self, w, form):
        """The form as a term. What is taken away comes last."""
        out = None
        for m, k in sorted(form.items(), key=lambda x: x[1] >> w - 1):
            less, x = k >> w - 1, None
            k = (1 << w) - k if less and out is not None else k
            for i in m:
                x = self.parts[i] if x is None else x * self.parts[i]
            x = bv(k, w) if x is None else x if k == 1 else x * bv(k, w)
            out = x if out is None else out - x if less else out + x
        return out

    def ask(self, bad, parts=None):
        """A lemma, about any numbers in the place of these parts, or of all its symbols"""
        parts = [x for x, kind, args in solver.subterms(bad) if kind == z.Z3_OP_UNINTERPRETED and not args and z.is_bv(x)] if parts is None else parts
        bad = z.substitute(bad, *[(p, z.BitVec(f"{self.prefix} part {i}", p.size())) for i, p in enumerate(parts)])
        self.asked.setdefault(bad.get_id(), bad)

    def cut(self, x, form):
        """The symbol for this sum, if there is a product of unknown numbers left in it"""
        if form is None or all(len(m) < 2 for m in form):
            return x
        w = x.size()
        if (key := (w, frozenset(form.items()))) not in self.symbols:
            self.symbols[key] = z.BitVec(f"{self.prefix} {len(self.symbols)}", w), self.spelled(w, form)
        symbol, same = self.symbols[key]
        self.ask(x != same, [self.parts[i] for i in dict.fromkeys(i for m in form for i in m)])
        return symbol


def conclude(property_name, queries, details=None, *, budget_ms):
    """`solver.conclude`, with cuts where there is something to cut"""
    began, details = time.perf_counter(), dict(details or {})
    ask = lambda what, ms=budget_ms: solver.conclude(property_name, lambda: what, details, budget_ms=ms)  # noqa: E731
    try:
        whole = list(queries())
    except solver.Reject as why:
        details["error"] = str(why)
        return solver.DualSmtResult(property_name, "error", "error", False, (time.perf_counter() - began) * 1000, details)
    cuts, out = Cuts(whole), None
    if cuts.lemmas and (lemmas := ask(cuts.lemmas, min(budget_ms, LEMMA_MS))).verified:
        out = ask(cuts.queries)
        if out.verified:
            transcript = hashlib.sha256((lemmas.details["transcript_sha256"] + out.details["transcript_sha256"]).encode()).hexdigest()
            out.details.update(queries=lemmas.details["queries"] + out.details["queries"], transcript_sha256=transcript, cuts=len(cuts.symbols), lemmas=len(cuts.lemmas))
        else:  # that is no answer yet. The original of what failed is asked first: if it fails as well, the others don't matter
            again = [q for q in whole if q[0] in out.details.get("failed", ())]
            out = ask(again) if again else None
            out = None if out is None or out.verified else out
    out = out or ask(whole)
    return replace(out, elapsed_ms=(time.perf_counter() - began) * 1000)

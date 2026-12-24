"""Proofs for loops whose streams have gaps: fields of records, columns of matrices, steps larger than what a turn touches.

`proofs.py` allows a block to use everything between the first and the last byte of a stream, and refuses gaps between written bytes. Here
both solvers are asked about single bytes. The counterexample queries, all of which have to be `unsat` in Bitwuzla and in Z3:

  block     The machine code of a block does W turns.
              reads       every byte that any instruction loads from a stream is one that a turn loads
              writes      every byte that any instruction stores to a stream is one that a turn stores
              stream ..   every stored byte is what the turns, one after the other, store there
              gaps        any byte at all that no turn stores holds in the end what it held before
  entrance  as in `proofs.py`, for the smaller number of turns that the plugin allows when steps are large
  order     In 64 bits, with wrapping: no two turns store the same byte, no turn loads what an earlier one stored, and none loads what a
            later one stores. The last of these is more than a block needs, since it loads before it stores. It is asked to be on the
            safe side: then the turns do not see each other at all.

What a turn loads and stores is read from the turn itself, never from the block or from what the plugin says about its strategy. One thing is
allowed on top: a block may load bytes between two that the turns load, if fewer than 16 of them lie in between and the step is at most 16.
Such a byte is in a page that the loop uses, and `stream` proves that it changes nothing. `loaded` says for which streams.

To be folded into `proofs.py` when the tracks are merged.
"""
import hashlib
from pathlib import Path

import z3 as z

from pare_opt_x86_ext import machine, proofs, strided_isa, turns
from pare_opt_x86_ext.machine import I
from pare_x86_core import solver
from pare_x86_core.solver import bv, conj, disj, extract, require

NEAR, FAR = proofs.MOST, 1 << 50  # turns: `turnsOf` in the plugin
FAR_STEP = 64  # with a larger step it is FAR
LONGEST_STEP = 4096  # `kLongestStep` in the plugin
FRAME = 16  # the largest step whose gaps a block may load
STACK = 4088  # bytes that a block may use there
AROUND = 4096  # so far outside of a stream the executor lets the code go, for the solvers to say no
HERE = (*proofs.HERE, Path(strided_isa.__file__), Path(__file__))


# -- which bytes --------------------------------------------------------------------------------------------------------

def joined(parts, gap=0):
    """[(from, to)] in order, with those together that touch, or that have at most `gap` bytes in between"""
    out = []
    for lo, hi in sorted(parts):
        if out and lo <= out[-1][1] + gap:
            out[-1][1] = max(out[-1][1], hi)
        else:
            out.append([lo, hi])
    return [tuple(x) for x in out]


def stored(turn, k):
    """[(from, to)]: the bytes of stream k that turn 0 stores, for each element that it stores"""
    return [(off, off + turn.nodes[n]["w"] // 8) for out in turn.d["outs"] if out["stream"] == k for off, n in out["elements"]]


def fetched(turn, k):
    """The same for what it loads"""
    out = set()
    for j, n in enumerate(turn.nodes):
        if n["op"] == "load":
            place = turn.place(j)
            if place[:2] == ("stream", k):
                out.add((place[2], place[2] + n["w"] // 8))
    return sorted(out)


def together(parts, step, lanes):
    return joined((lo + lane * step, hi + lane * step) for lane in range(lanes) for lo, hi in parts)


def loaded(turn, k, lanes):
    """[(from, to)]: what so many turns load from stream k, and the short gaps between if the step is short"""
    step = turn.streams[k]["stride"]
    return joined(together(fetched(turn, k), step, lanes), FRAME - 1 if 0 < step <= FRAME else 0)


def sparse(turn):
    """Does this turn need the proofs of this module? It does if a block loads or stores elements one by one: `classifyAccess` in the plugin.
    Elements as large as the step follow each other, and short steps forward are done in frames, unless that would store into a gap."""
    for k, x in enumerate(turn.streams):
        step = x["stride"]
        for parts, frames in ((fetched(turn, k), True), (stored(turn, k), [hi - lo for lo, hi in joined(stored(turn, k))] == [abs(step)])):
            if any(hi - lo != abs(step) for lo, hi in parts) and not (frames and 0 < step <= FRAME):
                return True
    return False


def most(turn):
    """How many turns the fast loop does at most: with this number no step times turn reaches 2^63."""
    return FAR if any(abs(s["stride"]) > FAR_STEP for s in turn.streams) else NEAR


def one_of(offset, parts):
    """Is this offset in one of the intervals? With wrapping, so an offset in front of the stream is a large number."""
    return disj(*[z.ULT(offset - bv(lo), bv(hi - lo)) for lo, hi in parts]) if parts else z.BoolVal(False)


# -- a block ------------------------------------------------------------------------------------------------------------

class _Watched(I.RegionEnv):
    """Memory that writes down every access to a stream: (stream, offset, bytes, does it store). The offset is the difference between the
    address and the start of the stream. That it is this constant is one of the queries too, see `Obligations.constant`."""

    def fork(self):
        other = super().fork()
        other.__class__, other.seen = _Watched, self.seen
        return other

    def _check(self, st, r, delta, n, align, ip, write):
        super()._check(st, r, delta, n, align, ip, write)
        if r.name.startswith("stream"):
            self.seen.append((int(r.name[6:]), delta, n, write))


def _questions(turn, lanes, seen, env):
    """The queries about single bytes."""
    o, g, before = z.BitVec("offset", 64), z.BitVec("gap", 64), z.BitVec("before", 8)
    for k, s in enumerate(turn.streams):
        reads, writes = loaded(turn, k, lanes), together(stored(turn, k), s["stride"], lanes)
        if turn.d["stop"] and k == turn.d["paged"][0]:
            reads = seen.paged  # what lies in the page is asked by `page`
        for what, allowed, wanted in (("reads", reads, False), ("writes", writes, True)):
            touched = sorted({(delta, delta + n) for j, delta, n, write in seen if (j, write) == (k, wanted)})
            if touched:
                yield f"{what} of stream {k}", conj(one_of(o, touched), z.Not(one_of(o, allowed)))
        # Every byte that is stored where a turn stores may be anything here: `stream ..` says what it is, and it does not matter.
        after, links, own = before, [], {at for lo, hi in writes for at in range(lo, hi)}
        for (name, at), (value, i) in sorted((x for x in env.written.items() if x[0][0] == f"stream{k}"), key=lambda x: x[0][1]):
            if at in own:
                after = z.If(g == bv(at), z.BitVec(f"stored{at & 0xFFFFFFFFFFFFFFFF:x}", 8), after)
            else:
                after = z.If(g == bv(at), extract(8 * i + 7, 8 * i, value), after)
                links.append(z.Implies(g == bv(at), before == env.initial(name, at, 1)))
        yield f"gaps of stream {k}", conj(z.Not(one_of(g, writes)), *links, after != before)


class _Seen(list):
    paged = ()


_SUM = (z.Z3_OP_BADD, z.Z3_OP_BSUB, z.Z3_OP_BNEG, z.Z3_OP_BMUL)


class Sums:
    """(a - b) * 5793 is a * 5793 - b * 5793. Compilers write one, turns the other, and no solver finds that out below a shift. So where a
    query multiplies by a constant, its sums get one form on both sides: a constant for each part, the parts in one order. x << 13 is a product
    too, and (x << 13) | 1024 a sum. That each sum is the same number as before is a query of its own, for any parts: `asked`."""

    def __init__(self):
        self.asked, self.numbers, self.used, self.done, self.forms, self.texts, self.kept = {}, {}, {}, {}, {}, {}, []

    @staticmethod
    def factor(x):
        """(the other operand, the constant) of a product with a constant"""
        a, b = x.children() if x.num_args() == 2 else (None, None)
        return (a, b) if a is not None and z.is_bv_value(b) else (b, a) if a is not None and z.is_bv_value(a) else None

    @staticmethod
    def shifted(x):
        """(the operand, the bits) of a shift to the left by a constant"""
        if x.decl().kind() == z.Z3_OP_BSHL and z.is_bv_value(x.arg(1)) and x.arg(1).as_long() < x.size():
            return x.arg(0), x.arg(1).as_long()

    def filled(self, x):
        """(y, c) if x is y | c, as one term or piece by piece, where y is a product with 2^k or a multiple of it, and c is less than 2^k"""
        kind = x.decl().kind()
        if kind not in (z.Z3_OP_BOR, z.Z3_OP_CONCAT):
            return None
        whole, at, c = None, x.size(), 0
        pieces = [x]
        while pieces[0].decl().kind() == z.Z3_OP_CONCAT:
            pieces[:1] = pieces[0].children()
        for piece in pieces:
            at -= piece.size()
            if piece.decl().kind() == z.Z3_OP_BOR:
                a, b = piece.children() if piece.num_args() == 2 else (None, None)
                if a is None or z.is_bv_value(a) == z.is_bv_value(b):
                    return None
                piece, more = (b, a) if z.is_bv_value(a) else (a, b)
                c |= more.as_long() << at
            if kind == z.Z3_OP_CONCAT:
                if piece.decl().kind() != z.Z3_OP_EXTRACT or piece.decl().params() != [at + piece.size() - 1, at]:
                    return None
                piece = piece.arg(0)
            if whole is not None and not whole.eq(piece):
                return None
            whole = piece
        if whole.size() != x.size():
            return None
        by = self.shifted(whole)
        by = 1 << by[1] if by else self.factor(whole)[1].as_long() if whole.decl().kind() == z.Z3_OP_BMUL and self.factor(whole) else 1
        return (whole, c) if c < by & -by else None

    def linear(self, x):
        kind = x.decl().kind()
        return kind in _SUM[:3] or kind == z.Z3_OP_BMUL and self.factor(x) is not None or self.shifted(x) is not None or self.filled(x) is not None

    def goal(self, x):
        """The same goal, or one with the sums in one form"""
        if any(kind == z.Z3_OP_BMUL for _, kind, _ in proofs.parts_of([x])):
            x = self.folded(x)
            if any(kind == z.Z3_OP_BMUL and self.factor(y) is not None for y, kind, _ in proofs.parts_of([x])):
                self.used = self.bits(x)
                return self.same(x)
        return x

    @staticmethod
    def bits(x):
        """{number of a term: how many of its low bits the terms around it look at}. It only decides which form a sum gets."""
        used = {}
        for y, kind, args in reversed(proofs.parts_of([x])):
            for at, a in enumerate(args):
                if z.is_bv(a):
                    n, whole = used.get(y.get_id(), 0), a.size()
                    if kind == z.Z3_OP_EXTRACT:
                        n = y.decl().params()[0] + 1
                    elif kind in (z.Z3_OP_BLSHR, z.Z3_OP_BASHR) and at == 0 and z.is_bv_value(args[1]):
                        n += args[1].as_long()
                    elif kind not in _SUM and not (kind == z.Z3_OP_ITE and at):
                        n = whole
                    used[a.get_id()] = max(used.get(a.get_id(), 0), min(n, whole))
        return used

    def folded(self, x):
        """Numbers in the place of terms without symbols, such as the constant of a product that is extended first"""
        number = lambda v: z.is_bv_value(v) or z.is_true(v) or z.is_false(v)  # noqa: E731
        for y, kind, args in proofs.parts_of([x]):
            if y.get_id() in self.numbers:
                continue
            self.kept.append(y)
            now = [self.numbers[a.get_id()] for a in args]
            new = y if all(a.eq(b) for a, b in zip(args, now)) else z.Concat(*now) if kind == z.Z3_OP_CONCAT else y.decl()(*now)
            if now and all(map(number, now)):
                least = z.simplify(new)
                if number(least):
                    self.ask(new, least)
                    new = least
            self.kept.append(new)
            self.numbers[y.get_id()] = new
        return self.numbers[x.get_id()]

    def form(self, x):
        """(constant, {number of a part: (part, factor)})"""
        if x.get_id() not in self.forms:
            kind, args, top = x.decl().kind(), x.children(), (1 << x.size()) - 1
            if z.is_bv_value(x):
                out = x.as_long(), {}
            elif not self.linear(x):
                y = self.same(x)
                out = 0, {y.get_id(): (y, 1)}
            else:
                scale = [1, -1] if kind == z.Z3_OP_BSUB else [-1] if kind == z.Z3_OP_BNEG else [1] * len(args)
                if kind == z.Z3_OP_BMUL:
                    (y, c) = self.factor(x)
                    args, scale = [y], [c.as_long()]
                elif kind == z.Z3_OP_BSHL:
                    (y, k) = self.shifted(x)
                    args, scale = [y], [1 << k]
                c, parts = 0, {}
                if self.filled(x):
                    (y, c) = self.filled(x)
                    args, scale = [y], [1]
                for y, f in zip(args, scale):
                    d, more = self.form(y)
                    c += d * f
                    for i, (part, g) in more.items():
                        parts[i] = part, parts.get(i, (part, 0))[1] + f * g & top
                out = c & top, {i: v for i, v in parts.items() if v[1]}
            self.forms[x.get_id()] = out
            self.kept.append(x)  # so that the number stays its own
        return self.forms[x.get_id()]

    def key(self, x):
        return x.get_id(), self.used.get(x.get_id())

    def same(self, x):
        """The same term with its sums in one form"""
        for y, kind, args in proofs.parts_of([x]):
            if self.key(y) in self.done:
                continue
            self.kept.append(y)
            if self.linear(y):
                new = self.rebuilt(y)
            else:
                now = [self.done[self.key(a)] for a in args]
                new = y if all(a.eq(b) for a, b in zip(args, now)) else z.Concat(*now) if kind == z.Z3_OP_CONCAT else y.decl()(*now)
                if kind == z.Z3_OP_SIGN_EXT and new.arg(0).decl().kind() == z.Z3_OP_EXTRACT:
                    new = self.extended(new)
            self.done[self.key(y)] = new
        return self.done[self.key(x)]

    def extended(self, x):
        """A number that is extended, cut to what it was, and extended again"""
        cut = x.arg(0)
        inner = cut.arg(0)
        if inner.decl().kind() != z.Z3_OP_SIGN_EXT or cut.decl().params() != [inner.arg(0).size() - 1, 0]:
            return x
        n, least = z.BitVec("part0", inner.arg(0).size()), inner.arg(0)
        self.ask(z.substitute(x, (least, n)), z.SignExt(x.size() - n.size(), n))
        return z.SignExt(x.size() - n.size(), least)

    def rebuilt(self, x):
        w = x.size()
        c, parts = self.form(x)
        low, terms = self.used.get(x.get_id(), w), {i: y for i, (y, _) in parts.items()}
        full = self.sorted(w, c, parts)
        names = {i: z.BitVec(f"part{n}", w) for n, i in enumerate(parts)}
        self.ask(self.over(x, dict(names), {}), self.spelled(w, *full, names))  # its own additions and products, not those of `spelled`
        new = self.spelled(w, *full, terms)
        if low < w:
            # Compilers leave out the high bits of constants where nobody looks at them. So the low bits get a sum of their own: they are
            # what the same additions and products make of the low bits of the parts, and that has one form in so many bits too.
            cut = lambda y: extract(low - 1, 0, y)  # noqa: E731
            a, b = z.BitVecs("a b", w)
            self.ask(z.Extract(low - 1, 0, a + b), cut(a) + cut(b))
            self.ask(z.Extract(low - 1, 0, a - b), cut(a) - cut(b))
            for _, k in full[1]:
                self.ask(z.Extract(low - 1, 0, a * bv(abs(k), w)), cut(a) * bv(abs(k) % (1 << low), low))
            names, least = {i: z.BitVec(f"low{n}", low) for n, i in enumerate(parts)}, self.sorted(low, c, parts)
            self.ask(self.spelled(low, *full, names), self.spelled(low, *least, names))
            new = z.Concat(z.Extract(w - 1, low, new), self.spelled(low, *least, {i: cut(y) for i, y in terms.items()}))
        return new

    def text(self, x):
        if x.get_id() not in self.texts:
            self.texts[x.get_id()] = z.simplify(x).sexpr()
            self.kept.append(x)
        return self.texts[x.get_id()]

    def sorted(self, w, c, parts):
        """(c, [(number of a part, factor)]) in w bits. What is added comes first."""
        some = [(i, turns.signed(k % (1 << w), w)) for i, (_, k) in parts.items()]
        return c % (1 << w), sorted((v for v in some if v[1]), key=lambda v: (v[1] < 0, abs(v[1]), self.text(parts[v[0]][0])))

    @staticmethod
    def spelled(w, c, some, terms):
        """This sum of these terms, which have w bits. Constants with more bits are cut."""
        out = bv(c % (1 << w), w) if c or not some or some[0][1] < 0 else None
        for i, k in some:
            y = terms[i] * bv(abs(k) % (1 << w), w) if abs(k) != 1 else terms[i]
            out = y if out is None else out + y if k > 0 else out - y
        return out

    def over(self, x, names, memo):
        if x.get_id() not in memo:
            if z.is_bv_value(x):
                memo[x.get_id()] = x
            elif self.filled(x):
                y, _ = self.filled(x)
                memo[x.get_id()] = z.substitute(x, (y, self.over(y, names, memo)))
            elif self.linear(x):
                memo[x.get_id()] = x.decl()(*[self.over(y, names, memo) for y in x.children()])
            else:  # a part whose factors add up to nothing has no name yet
                y = self.same(x)
                memo[x.get_id()] = names.setdefault(y.get_id(), z.BitVec(f"part{len(names)}", x.size()))
        return memo[x.get_id()]

    def ask(self, before, after):
        if not before.eq(after):
            self.asked.setdefault((before != after).sexpr(), before != after)


def _instrumented(turn, lanes):
    """What `proofs.block_queries` takes for `inductive`: the same, but the code may go everywhere around the streams, and at the end the
    solvers are asked where it has been."""
    seen, sums = _Seen(), Sums()

    class Bounded(I.Bounded):
        def __init__(self, *args, **more):
            super().__init__(*args, **more)
            env = _Watched(self, list(self.start.env.regions.values()))
            env.seen, self.start.env = seen, env

        def paths(self):
            for st in super().paths():
                self.ended = st
                yield st

        def claim(self, what, st, goal):
            super().claim(what, st, sums.goal(goal))

        def queries(self):
            require(not self.ended.pc, "a block with a branch")
            return [*super().queries(), *((f"sums {i}", bad) for i, bad in enumerate(sums.asked.values())), *_questions(turn, lanes, seen, self.ended.env)]

    class Exact:
        Program = I.Program

        @staticmethod
        def Region(name, base, size, **more):
            if name.startswith("stream"):
                if turn.d["stop"] and int(name[6:]) == turn.d["paged"][0]:
                    seen.paged = more["reads"]
                s = turn.streams[int(name[6:])]
                lo, hi = proofs.extent(s, lanes)
                around = ((lo - AROUND, hi + AROUND),)
                more.update(writable=True, reads=around, writes=around)
            elif name == "stack":  # a block for many turns keeps more there. Below a page nobody has to touch the stack step by step
                base, size = base + bv(size) - bv(STACK), STACK
            return I.Region(name, base, size, **more)
    Exact.Bounded = Bounded
    return Exact


_private = machine.binary_check.private("pare_opt_x86_ext.proofs")  # with memory that is watched
_far = machine.binary_check.private("pare_opt_x86_ext.proofs")  # with fewer turns
_far.MOST = FAR


def block_queries(turn, spec, code):
    _private.I = _instrumented(turn, spec["lanes"])
    try:
        return _private.block_queries(turn, spec, code)
    finally:
        _private.I = I


def block(text, spec, code):
    about = {"code": hashlib.sha256(code).hexdigest(), "lanes": spec["lanes"]}
    return proofs.remembered(f"strided block {spec['name']}", [text, spec, about["code"]],
                             lambda: solver.conclude(spec["name"], lambda: block_queries(turns.Turn(text), spec, code), about, budget_ms=proofs.BUDGET_MS), HERE)


# -- the conditions in front --------------------------------------------------------------------------------------------

def entrance_queries(turn, spec, body, lanes=True):
    """`inside k` says that the first and the last turn bound what a stream touches: byte o of turn t is not in front of the first of these two
    turns nor behind the last. It is asked in another way than in `proofs`, where the solvers run out of time for steps like -24 and 2000:
    now = far t and rest = far (count - 1 - t) are symbols, and what is said about them is asked on its own."""
    require(lanes, "the copy kernel has no gaps")
    for name, bad in (_far if most(turn) == FAR else proofs).entrance_queries(turn, spec, body, True):
        if not name.startswith("inside "):
            yield name, bad
    limit = most(turn)
    t, count, x, o, now, rest = z.BitVecs("t count x o now rest", 64)
    yield "inside: turns", conj(z.UGE(count, bv(1)), z.ULE(count, bv(limit)), z.ULT(t, count), z.Not(conj(z.ULT(t, bv(limit)), z.ULT(count - bv(1), bv(limit)), z.ULT(count - bv(1) - t, bv(limit)))))
    for k, a in enumerate(turn.streams):
        step, far, last = a["stride"], abs(a["stride"]), now + rest
        yield f"inside {k}: share", (count - bv(1)) * bv(far) != t * bv(far) + (count - bv(1) - t) * bv(far)
        yield f"inside {k}: no wrap", conj(z.ULT(x, bv(limit)), z.Not(conj(z.ULT(x * bv(far), bv(1 << 63)), z.ULE(x * bv(far), bv(limit * far)))))
        if step < 0:
            yield f"inside {k}: sign", t * bv(step) != -(t * bv(far))
        moved, up, down = (now, last, bv(0)) if step > 0 else (-now, bv(0), last)
        yield f"inside {k}", conj(z.ULT(now, bv(1 << 63)), z.ULT(rest, bv(1 << 63)), z.ULE(last, bv(limit * far)), o >= bv(a["lo"]), o < bv(a["hi"]),
                                  z.Not(conj(o + moved >= bv(a["lo"]) - down, o + moved < bv(a["hi"]) + up)))


def entrance(text, spec, body, lanes=True):
    turn = turns.Turn(text)
    return proofs.remembered(f"strided entrance {spec['name']}", [text, spec, body, most(turn)],
                             lambda: solver.conclude(spec["name"], lambda: list(entrance_queries(turn, spec, body, lanes)), {}, budget_ms=proofs.BUDGET_MS), HERE)


# -- turns together -----------------------------------------------------------------------------------------------------

def order_queries(turn):
    """Turn s < t. The address of a byte is the start of the stream, plus the step times the turn, plus an offset, modulo 2^64. The start is the
    same on both sides of each question and left out.

    s step + o = t step + p says that o - p is step (t - s). `apart` says so, with symbols for both products; `share` that their difference is the
    product of a difference; `later` that t - s is one of 1, 2 .. and how large it may be; `far` what that makes of the size of the product.
    The queries about bytes come last and have a symbol, `far`, in its place: no solver has to multiply."""
    s, t, o, p, d, far, x, y = z.BitVecs("s t o p d far x y", 64)
    limit = most(turn)
    final = turn.below([x["now"] for x in turn.slots + turn.d["kept"]])
    require({out["stream"] for out in turn.d["outs"]} == {k for k, a in enumerate(turn.streams) if a["writes"]}, "a written stream without elements, or the other way round")
    yield "later", conj(z.ULT(s, t), z.ULT(t, bv(limit)), z.Not(conj(z.UGE(t - s, bv(1)), z.ULT(t - s, bv(limit)))))
    for k, stream in enumerate(turn.streams):
        step, puts, gets = stream["stride"], stored(turn, k), fetched(turn, k)
        if not puts:
            continue
        for i, (a, b) in enumerate(sorted(puts)):  # and within a turn
            require(all(b <= c or e <= a for c, e in sorted(puts)[i + 1:]), "a turn stores a byte twice")
        wide = abs(step)
        require(wide > 0, "a stream that stands still")
        reach = max(hi for _, hi in puts + gets) - min(lo for lo, _ in puts + gets)
        count = min(reach // wide + 1, 64)
        facts = conj(disj(*[far == bv(i * wide) for i in range(1, count)], z.UGE(far, bv(count * wide))), z.ULT(far, bv(1 << 63)))
        moved = far if step > 0 else -far
        yield f"share {k}", t * bv(step) - s * bv(step) != (t - s) * bv(step)
        yield f"apart {k}", conj(x + o == y + p, y - x == moved, o - p != moved)
        yield f"far {k}", conj(z.UGE(d, bv(1)), z.ULT(d, bv(limit)), z.Not(z.substitute(facts, (far, d * bv(wide)))))
        if step < 0:
            yield f"sign {k}", d * bv(step) != -(d * bv(wide))
        yield f"own bytes {k}", conj(facts, one_of(o, joined(puts)), one_of(p, joined(puts)), o - p == moved)
        if gets:
            yield f"loads of later turns {k}", conj(facts, one_of(o, joined(puts)), one_of(p, joined(gets)), o - p == moved)
            yield f"loads of earlier turns {k}", conj(facts, one_of(o, joined(gets)), one_of(p, joined(puts)), o - p == moved)
        for j in final:
            if turn.nodes[j]["op"] == "load":
                require(turn.place(j)[:2] != ("stream", k), "what the loop carries on was read from what it writes")


def order(text):
    return proofs.remembered("strided order", text, lambda: solver.conclude("order", lambda: list(order_queries(turns.Turn(text)))), HERE)


page = proofs.page  # a block that goes back reads only streams that nobody writes, as before

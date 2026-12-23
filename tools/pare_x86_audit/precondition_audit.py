#!/usr/bin/env python3
"""May a hand-written kernel stand in for this loop? Every precondition of the kernel against the contract of the loop.

    python3 -B tools/pare_x86_audit/precondition_audit.py [build ...]     (after `binary_check.py build`)

A theorem about a kernel starts with hypotheses. They have to come from somewhere. For each region that
`recognize.py` proves to be of one of four families, each hypothesis gets one of these answers:

  proved       both solvers derive it from the contract, or the rewriting of verify.py does
  LLVM         LLVM's alias analysis said so and the contract passes it on. Nobody checked it again
  form         read off the contract, whose form `check_self` and `recognize` have proved
  guard        not known, but one test at run time decides it. The test is given, in terms of the values before the loop
  missing      not known, and nothing the contract has could decide it
  impossible   the solvers prove the opposite

The kernels:
  adx_add_carry    250 bytes with a theorem in AnTT, `AdxAddCarryFull.antt`. Its hypotheses are the list below
  avx2_search      `loopsynth.synth_avx2_ascii_mask`, mode find_first_mismatch. Proved by solvers, no theorem in AnTT
  crc_fold         `math_synth.synth_pclmul_crc32_reflected`, 128 bytes a turn. The same
  lz77_copy        `codec_opt.synth_lz77_copy_avx2(dst, dist, len)`. The same. It takes care of overlapping by itself

Hypotheses that no loop can say anything about are not counted for each region, but listed in GIVEN.
"""
import collections
import ctypes
import dataclasses
import hashlib
import json
import mmap
import os
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import z3  # noqa: E402
from pare_contract import census, recognize, schema, verify  # noqa: E402
from pare_x86_audit import binary_check  # noqa: E402

PROVED, LLVM, FORM, GUARD, MISSING, NEVER = "proved", "LLVM", "form", "guard", "missing", "impossible"
TOP = (1 << 47) - 4096  # Linux maps no page of a program at or above this address (4-level paging)

GIVEN = {  # hypothesis of adx_add_carry_full_correct: where it comes from
    "Flat64 r0": "64-bit mode, no LA57, no LASS, no address tagging, no shadow stack: the operating system. LA57 is a real restriction: with 5-level paging the theorem says nothing",
    "base + 250 < 2^47, rip = base": "the loader and the call instruction",
    "rdi, rsi, rdx, rcx hold dst, src, len, carryIn": "the System V calling convention, that is the compiler that emits the call",
    "ValidQwordAddr sp, Readable8 w sp": "rsp is 8 modulo 16 after a call, and the call has just written there",
    "SlotApart dst len sp": "a return address is not inside memory that Rust code may write to. Follows from the safety of the program, not from the loop",
    "read64 mem0 sp = retAddr, ValidCodeAddr retAddr": "the call instruction",
}


@dataclasses.dataclass
class Need:
    name: str
    status: str
    why: str = ""
    guard: str = ""  # the test, for people
    term: object = None  # the test, for the solvers


@dataclasses.dataclass
class Audit:
    kernel: str
    computes: str  # "" if the kernel computes what the loop computes, else the reason why not
    needs: list
    queries: int = 0  # goals that both solvers closed
    rewritten: int = 0
    elements: object = None  # number of elements, as a term
    where: dict = dataclasses.field(default_factory=dict)  # name -> term: the arguments of the kernel
    site: object = None

    def fits(self):
        """Usable, if the guards hold when the program runs."""
        return not self.computes and all(n.status not in (MISSING, NEVER) for n in self.needs)

    def guards(self):
        return [n for n in self.needs if n.status == GUARD]


class Site:
    """A loop and what is known when it is entered."""

    def __init__(self, contract):
        self.c, self.v = contract, recognize.View(contract)
        self.b, self.loop = self.v.b, self.v.loop
        self.stats, self.entry = verify.Stats(), self.loop.entry_hypotheses()
        self.k = self.b.sym("K", 64)
        self.names = {}
        for i, x in enumerate(contract["live_ins"]):
            t = self.loop.value(x["node"], {})
            self.names[t.id] = x.get("name") or f"{x['kind']}{i}"
        for g in contract["globals"]:
            self.names[self.b.sym("global:" + (g["name"] or ""), 64).id] = g["name"]
        self._count()

    def _count(self):
        """How many turns reach the memory accesses, if the loop leaves through its normal exit."""
        b, exits = self.b, self.c["exits"]
        counted, self.counts, self.needs_first = self.c["trip"]["counted_exits"], {}, []
        for i, x in enumerate(exits):
            for y in counted:
                if y["block"] == x["from_block"] and sum(z["from_block"] == x["from_block"] for z in exits) == 1:
                    t = self.loop.value(y["count"], {})
                    if t.w <= 64:
                        self.counts[i] = b.zext(t, 64)
                        if y["requires"] is not None:
                            self.needs_first.append(self.loop.value(y["requires"], {}))
        self.panics = [i for i, x in enumerate(exits) if x["target_kind"] == "noreturn_panic"]
        normal = [i for i in range(len(exits)) if i not in self.panics]
        self.uncounted = [i for i in normal if i not in self.counts]
        self.normal = [i for i in normal if i in self.counts]
        self.turns = self.elements = None
        if self.normal:
            self.turns = self.counts[self.normal[0]]
            for i in self.normal[1:]:
                self.turns = b.ite(b.ult(self.counts[i], self.turns), self.counts[i], self.turns)
            mine = {a.effect for a in self.v.loads + self.v.stores}
            before = [mine <= set(exits[i]["effects_before"]) for i in self.normal]
            if all(before) or not any(before):
                self.elements = b.add(self.turns, b.const(64, 1)) if before[0] else self.turns
                self.first = before[0]  # the first turn is complete

    def proves(self, goal, *more):
        return verify.prove(self.b, self.entry + list(more), goal, self.stats)

    def decide(self, name, goal, why, *more, guard=None):
        """Proved, impossible, or one test."""
        if self.proves(goal, *more):
            return Need(name, PROVED, why)
        if self.proves(self.b.inv(goal), *more):
            return Need(name, NEVER, f"the opposite is proved: {self.show(self.b.inv(goal))}")
        return Need(name, GUARD, why, guard or self.show(goal), goal)

    # what a term says, in the names of the LLVM values
    def show(self, t):
        b, s = self.b, self.show
        if t.id in self.names:
            return self.names[t.id]
        if t.op == "const":
            v = verify.signed(t.val, t.w)
            return str(v if -4096 < v < 0 else t.val)
        if t.op == "sym":
            return str(t.val)
        if t.op == "lin":
            c, out = verify.signed(t.val[0], t.w), []
            for x, k in zip(t.args, t.val[1]):
                k = verify.signed(k, t.w)
                out.append(("- " if k < 0 else "+ ") + (f"{abs(k)}*" if abs(k) != 1 else "") + s(x))
            text = " ".join(sorted(out, key=lambda x: x[0] == "-") + ([f"{'-' if c < 0 else '+'} {abs(c)}"] if c else []))
            return "(" + (text[2:] if text[0] == "+" else text) + ")"
        if t.op == "eq0":
            d = t.args[0]
            c, atoms = b._parts(d)
            plus = {x: k for x, k in atoms.items() if verify.signed(k, d.w) > 0}
            minus = {x: -k for x, k in atoms.items() if verify.signed(k, d.w) < 0}
            return f"{s(b._lin(d.w, c, plus))} == {s(b._lin(d.w, 0, minus))}"
        if t.op == "xor" and t.w == 1 and t.val == 1 and len(t.args) == 1:
            x = t.args[0]
            if x.op == "ult":
                return f"{s(x.args[0])} >= {s(x.args[1])}"
            return f"!({s(x)})" if x.op != "eq0" else s(x).replace(" == ", " != ")
        signs = {"ult": "<", "slt": "<s", "and": "&&" if t.w == 1 else "&", "or": "||" if t.w == 1 else "|", "xor": "^", "mul": "*"}
        if t.op in signs:
            return "(" + f" {signs[t.op]} ".join(s(x) for x in t.args) + ")"
        if t.op == "ite":
            c, x, y = t.args
            if c.op == "ult" and {c.args[0].id, c.args[1].id} == {x.id, y.id}:
                return f"{'min' if c.args[0] is x else 'max'}({s(x)}, {s(y)})"
            return f"(if {s(c)} {{ {s(x)} }} else {{ {s(y)} }})"
        if t.op in ("zext", "sext"):
            return s(t.args[0])
        if t.op == "ext":
            return f"({s(t.args[0])} >> {t.val})" if t.val else f"({s(t.args[0])} as u{t.w})"
        return f"{t.op}({', '.join(s(x) for x in t.args)})"


# -- the hypotheses, one function for each ---------------------------------------------------------------

def nothing_else(site):
    """The loop does nothing that the kernel would leave out."""
    odd = [e for e in site.c["effects"] if e["kind"] not in ("load", "store") or e["volatile"] or e["atomic"]]
    return Need("no other side effect", NEVER if odd else FORM, "volatile, atomic or a call" if odd else "only plain loads and stores, all of them part of what the kernel does")


def runs_through(site):
    """The kernel works on all elements. So must the loop: no panic and no early way out on the way."""
    b, exits = site.b, site.c["exits"]
    if site.uncounted:
        yield Need("no early exit", MISSING, f"exit {site.uncounted[0]} depends on the data, or the contract has no count for it")
    if site.elements is None:
        yield Need("the length is known before the loop", MISSING, "the contract has no count for the normal exit")
        return
    yield Need("the length is known before the loop", FORM, f"elements = {site.show(site.elements)}")
    for t in site.needs_first:
        yield site.decide("the count is right", t, "LLVM's count holds under a condition")
    for i in site.panics:
        name = exits[i]["noreturn_callee"]
        what = "no panic: " + (name.split("panicking")[-1][2:] if "panicking" in name else name[-30:] or "unreachable")
        if not name:
            yield Need(what, FORM, "an `unreachable` instruction, the source promises that it is not reached")
        elif i in site.counts:
            first = min(exits[j]["ord"] for j in site.normal)
            goal = b.ult(site.turns, site.counts[i]) if exits[i]["ord"] < first else b.ule(site.turns, site.counts[i])
            some = b.inv(b.eq(site.elements, b.const(64, 0)))
            enough = not site.proves(goal) and site.proves(goal, some)  # then nothing longer is needed
            yield site.decide(what, some if enough else goal, "the check fails first in a turn that is not reached")
        else:
            yield Need(what, MISSING, "whether it panics depends on the data, or the contract has no count for this exit")


def some_element(site):
    """Without an element there is no access that could tell anything about the pointers."""
    if site.elements is None:
        return
    goal = site.b.inv(site.b.eq(site.elements, site.b.const(64, 0)))
    if site.first:
        yield Need("at least one element", FORM, "the first turn always reaches the accesses")
    else:
        yield site.decide("at least one element", goal, "the loop may have nothing to do")


_wrap = {}


def no_wrap(stride, width):
    """Every element of start, start + stride, ... is accessed, so it is mapped, so it lies below TOP. Then the end of the
    block does not wrap around either. By induction over the elements, both solvers, once for each stride."""
    if (stride, width) not in _wrap:
        b, stats = verify.Builder(), verify.Stats()
        start, k = b.sym("start", 64), b.sym("k", 64)
        exact = lambda i: b.add(b.zext(start, 192), b.mul(b.zext(i, 192), b.const(192, stride)))  # noqa: E731
        real = lambda i: b.add(start, b.mul(i, b.const(64, stride)))  # noqa: E731
        mapped = lambda i: b.ule(real(i), b.const(64, TOP - width))  # noqa: E731
        low = lambda i: b.ule(exact(i), b.const(192, TOP - width))  # noqa: E731
        after = b.add(k, b.const(64, 1))
        base = verify.prove(b, [mapped(b.const(64, 0))], low(b.const(64, 0)), stats)
        turn = verify.prove(b, [low(k), mapped(after), b.ult(k, after)], low(after), stats)
        end = verify.prove(b, [low(k)], b.ule(b.add(exact(k), b.const(192, stride)), b.const(192, TOP + stride - width)), stats)
        _wrap[stride, width] = (base and turn and end, stats.queries)
    return _wrap[stride, width][0]


def below(site, what, accesses):
    ok = site.elements is not None and all(a.stride and a.stride > 0 and no_wrap(a.stride, a.bytes) for a in accesses)
    return Need(f"{what} + size < 2^47, no wrapping", PROVED if ok else MISSING,
                "the loop touches every element up to the last one, and Linux maps nothing above 2^47 - 4096" if ok else "not shown, the loop runs downwards or has no count")


def bounded(site, accesses):
    """What `below` gives, as hypotheses for later goals."""
    b = site.b
    out = []
    for a in accesses:
        out += [b.ule(a.start, b.const(64, TOP)), b.ule(site.elements, b.const(64, TOP // a.stride)), b.ule(b.add(a.start, b.scale(site.elements, a.stride)), b.const(64, TOP))]
    return out


def covered(site, what, accesses, how):
    """Every byte of the block that the kernel touches is touched by the loop. A byte is element i, place r in it."""
    b, i, r = site.b, site.b.sym("element", 64), site.b.sym("place", 64)
    first = min(accesses, key=lambda a: a.order) if len(accesses) == 1 else recognize.consecutive(b, accesses)[0]
    x = b.add(b.add(first.start, b.scale(i, first.stride)), r)
    goal = b.any(b.ult(b.sub(x, b.add(a.start, b.scale(i, a.stride))), b.const(64, a.bytes)) for a in accesses)
    ok = site.elements is not None and site.proves(goal, b.ult(i, site.elements), b.ult(r, b.const(64, first.stride)))
    return Need(f"{what} is {how}", PROVED if ok else MISSING, "the loop itself touches every byte of it" if ok else "the loop does not touch all of it")


def aligned(site, what, access, to):
    """An access that LLVM calls aligned is undefined behaviour at another address."""
    b, says = site.b, site.c["effects"][access.effect]["align"]
    bits = lambda n: b.eq(b.ext(access.start, 0, n), b.const(n, 0)) if n else b.const(1, 1)  # noqa: E731
    return site.decide(f"{what} is {to}-aligned", bits(to.bit_length() - 1), f"the load or store in the source is `align {says}`", bits(says.bit_length() - 1),
                       guard=f"{site.show(access.start)} % {to} == 0")


_short = {}


def one_compare(stride):
    """`dst <= src || src + size <= dst` is the same as one unsigned comparison, `dst - src - 1 >= size - 1`, for blocks below
    TOP that are not empty. Both directions, both solvers."""
    if stride not in _short:
        b, stats = verify.Builder(), verify.Stats()
        dst, src, n, one, top = b.sym("dst", 64), b.sym("src", 64), b.sym("n", 64), b.const(64, 1), b.const(64, TOP)
        size = b.scale(n, stride)
        two = b.or_(b.ule(dst, src), b.ule(b.add(src, size), dst))
        single = b.ule(b.sub(size, one), b.sub(b.sub(dst, src), one))
        known = [b.ule(dst, top), b.ule(src, top), b.ule(n, b.const(64, TOP // stride)), b.inv(b.eq(n, b.const(64, 0)))]
        _short[stride] = verify.prove(b, known + [single], two, stats) and verify.prove(b, known + [two], single, stats)
    return _short[stride]


def relation(site, store, load):
    for d in site.c["footprint"]["dependences"]:
        if store.effect in d["stores"] and load.effect in d["others"]:
            return d["relation"]
    return None


def scoped(site, store, load):
    """LLVM's IR has `!noalias` on both accesses, which the contract mentions and does not use."""
    return all(site.c["effects"][a.effect].get("per_iteration_noalias_metadata") for a in (store, load))


def no_clobber(site, dst, src):
    """Hypothesis NoClobber: dst <= src, or dst at or above the end of src."""
    b, n, name = site.b, site.elements, "dst <= src or src + 8 * len <= dst"
    if relation(site, dst, src) == "no_alias":
        return Need(name, LLVM, "the two buffers are different objects")
    if n is None:
        return Need(name, MISSING, "the length is not known")
    if not one_compare(src.stride):
        raise AssertionError("the short form of the overlap test is not equivalent")
    goal = b.or_(b.ule(dst.start, src.start), b.ule(b.add(src.start, b.scale(n, src.stride)), dst.start))
    known = bounded(site, [dst, src]) + [b.inv(b.eq(n, b.const(64, 0)))]
    text = f"(dst - src - 1) as usize >= {src.stride} * len - 1, where dst = {site.show(dst.start)}, src = {site.show(src.start)}, len = {site.show(n)}"
    why = "the contract says " + ("same object" if relation(site, dst, src) == "same_object" else "may alias")
    if scoped(site, dst, src):
        why += "; LLVM's IR has !noalias here, the contract does not use it"
    return site.decide(name, goal, why, *known, guard=text)


def far_enough(site, dist, size, step):
    """What `lz77_copy` needs of dist = dst - src. It copies byte by byte, or as if. A loop that loads `step` bytes before
    it stores them does the same only if none of them is one that it is about to write."""
    b, one = site.b, site.b.const(64, 1)
    text = site.show(dist)
    known = bounded(site, site.v.stores + site.v.loads)
    yield site.decide("dist + len does not wrap", b.ule(size, b.inv(dist)), "it wraps if src is above dst and closer than len", *known,
                      guard=f"(dst - src) <= usize::MAX - len, where dst - src = {text}, len = {site.show(size)}")
    if step == 1:
        yield Need("the loop copies as if byte by byte", FORM, "it does copy byte by byte")
    elif all(relation(site, s, a) == "no_alias" for s in site.v.stores for a in site.v.loads):
        yield Need("the loop copies as if byte by byte", LLVM, "the two buffers are different objects")
    else:
        yield site.decide("the loop copies as if byte by byte", b.ule(b.const(64, step - 1), b.sub(dist, one)), f"it loads {step} bytes before it stores them", *known,
                          guard=f"(dst - src - 1) as usize >= {step - 1}, where dst - src = {text}")


def step_of(stores, loads):
    """How many bytes, from the start of a store, the loop has already loaded when it stores."""
    at, places = 0, []
    for s, a in zip(stores, loads):  # both sorted by address, and the same sizes
        places.append((at, s, a))
        at += s.bytes
    return max(max(there + a.bytes for there, _, a in places if a.order < s.order) - here for here, s, _ in places)


def carry_in(site):
    b, first = site.b, site.loop.value(site.loop.phis[site.v.state[0]]["init"], {})
    return site.decide("the incoming carry is 0 or 1", b.ule(first, b.const(first.w, 1)), "its value before the loop")


def feature(site, *names):
    on = set(site.c["metadata"]["target"]["enabled"])
    lacks = [n for n in names if n not in on]
    return Need("the processor has " + ", ".join(names), GUARD if lacks else FORM, "the crate was compiled for x86-64 without it" if lacks else "enabled for the whole crate",
                " && ".join(f'is_x86_feature_detected!("{dict(bmi="bmi1").get(n, n)}")' for n in lacks))


def results(site):
    return Need("nothing else is used after the loop", FORM, "`recognize` proved it: counters, values from before the loop and the result of the kernel")


# -- the kernels ------------------------------------------------------------------------------------------

def adx_add_carry(site, m):
    v, store = site.v, site.v.stores[0]
    same = [a for a in v.loads if a.start is store.start or site.proves(site.b.eq(a.start, store.start))]
    others = [a for a in v.loads if a not in same]
    wrong = "" if m.detail["operation"] == "x + y + carry" else f"it computes {m.detail['operation']}"
    if m.detail["limb_bits"] != 64 or store.stride != 8:
        wrong = wrong or f"limbs of {m.detail['limb_bits']} bits, {store.stride} bytes apart"
    if not wrong and (not same or len(others) != 1):
        wrong = "the sum goes to a third buffer, the kernel adds in place"
    needs = [nothing_else(site), *runs_through(site), *some_element(site), carry_in(site), results(site), feature(site, "adx")]
    blocks = [("dst", [store], "writable"), *[(n, [a], "readable") for n, a in zip(("src", "src2"), others or v.loads)]]
    for name, accesses, how in blocks:
        needs += [aligned(site, name, accesses[0], 8), below(site, name, accesses), covered(site, name, accesses, how)]
    needs += [no_clobber(site, store, a) for a in others]
    first = site.loop.value(site.loop.phis[v.state[0]]["init"], {})
    return wrong, needs, {"dst": store.start, "src": (others or same)[0].start, "carry": first}


def avx2_search(site, m):
    v, b = site.v, site.b
    load = v.loads[0]
    wrong = "" if m.detail["direction"] == "forward" and load.stride == 1 else "it searches backwards"
    if not wrong and stop_set(m) is None:
        wrong = "the byte is only known at run time, the kernel has a constant set"
    if not wrong:
        try:
            _search_kernel(stop_set(m))
        except ValueError:
            wrong = "the kernel has no tables for this set of bytes"
    needs = [nothing_else(site)]
    if site.elements is None:
        needs.append(Need("the length is known before the loop", MISSING, "only a byte that is found ends the loop"))
        length = None
    else:
        needs.append(Need("the length is known before the loop", FORM, f"len = {site.show(site.elements)}"))
        needs += [site.decide("the count is right", t, "LLVM's count holds under a condition") for t in site.needs_first]
        length = site.elements
    # The loop stops at the byte. The kernel looks at up to 31 bytes more, so somebody has to say that they are there.
    sizes = [o.get("dereferenceable", 0) for i, o in enumerate(site.c["objects"]) if i == site.c["effects"][load.effect]["object"]]
    fact = "the loop only shows the bytes up to the one it finds. The contract has no size for the slice"
    whole = length is not None and sizes and sizes[0] and site.proves(b.eq(load.start, load.base)) and site.proves(b.ule(length, b.const(64, sizes[0])))
    needs.append(Need("[ptr, ptr + len) is readable", PROVED if whole else MISSING, "the object is large enough" if whole else fact))
    needs.append(Need("ptr + len does not wrap", PROVED if whole or length is not None and site.proves(b.ule(load.start, b.add(load.start, length))) else MISSING,
                      "" if whole else "follows if the slice is one object, which the contract does not say"))
    needs += [results(site), feature(site, "avx2", "bmi")]
    return wrong, needs, {"ptr": load.start}


def crc_fold(site, m):
    v, d = site.v, m.detail
    block = recognize.consecutive(site.b, v.loads)
    wrong = "" if d["width"] == 32 and d["bit_order"] == "lsb_first" else f"width {d['width']}, {d['bit_order']}"
    needs = [nothing_else(site), *runs_through(site), *some_element(site), Need("the polynomial is a constant", FORM, f"{d['polynomial']}, the folding constants follow from it"),
             below(site, "ptr", v.loads), covered(site, "ptr", v.loads, "readable"),
             Need("nothing writes to the message", FORM, "the loop has no store"), results(site), feature(site, "avx2", "vpclmulqdq", "sse4.1")]
    return wrong, needs, {"ptr": block[0].start, "carry": site.loop.value(site.loop.phis[v.state[0]]["init"], {})}


def lz77_copy(site, m):
    v, b = site.v, site.b
    stores, loads = recognize.consecutive(b, v.stores), recognize.consecutive(b, v.loads)
    needs = [nothing_else(site), *runs_through(site), *some_element(site), results(site), feature(site, "avx2")]
    for name, accesses, how in (("dst", v.stores, "writable"), ("src", v.loads, "readable")):
        needs += [below(site, name, accesses), covered(site, name, accesses, how)]
    dist = b.sub(stores[0].start, loads[0].start)
    if site.elements is None:
        needs.append(Need("dist + len does not wrap", MISSING, "the length is not known"))
    else:
        needs += far_enough(site, dist, b.scale(site.elements, stores[0].stride), step_of(stores, loads))
    return "", needs, {"dst": stores[0].start, "src": loads[0].start}


KERNELS = {"limbs": adx_add_carry, "scan": avx2_search, "crc": crc_fold, "copy": lz77_copy}


def audit(contract, match=None):
    """Audit of the kernel for the family of this loop, or None if `recognize` finds no family with a kernel."""
    match = match or recognize.recognize(contract)
    if match is None or match.family not in KERNELS:
        return None
    site, check = Site(contract), KERNELS[match.family]
    if not verify.satisfiable(site.b, site.entry):
        return None
    wrong, needs, where = check(site, match)
    out = Audit(check.__name__, wrong, needs, elements=site.elements, where=where, site=site)
    for g in [g for g in out.guards() if g.term is not None][::-1]:  # the first ones are about panics, which are tested anyway
        if site.proves(g.term, *(o.term for o in out.guards() if o.term is not None and o is not g)):
            g.status, g.guard, g.why = PROVED, "", g.why + ", follows from the other guards"
    if out.fits() and not verify.satisfiable(site.b, site.entry + [g.term for g in out.guards() if g.term is not None]):
        out.needs.append(Need("the guards can hold together", NEVER, "no input passes all of them"))
    out.queries, out.rewritten = site.stats.queries, site.stats.rewritten
    return out


# -- the kernel's own bytes against the contract ------------------------------------------------------------

class Bytes(dict):
    """Memory that makes itself up, and remembers what was there."""

    def __init__(self, rng, likely=()):
        super().__init__()
        self.rng, self.likely, self.before = rng, likely, {}

    def __missing__(self, at):
        v = self.rng.choice(self.likely) if self.likely and self.rng.random() < 0.97 else self.rng.choice((0, 255, self.rng.randrange(256)))
        self.before[at] = v
        super().__setitem__(at, v)
        return v

    def __setitem__(self, at, v):
        self[at]
        super().__setitem__(at, v)


def _callable(code, result, *arguments):
    page = mmap.mmap(-1, len(code) + 4095 & -4096, prot=7)
    page.write(code)
    fn = ctypes.CFUNCTYPE(result, *arguments)(ctypes.addressof(ctypes.c_char.from_buffer(page)))
    fn.page = page  # as long as the function lives
    return fn


def _machine(a, m):
    """A function (addresses, elements, carry) -> result that calls the kernel."""
    if a.kernel == "adx_add_carry":
        from pare_x86_loopsynth import bench, synth
        kernel = bench.ExecutableKernel(synth.synth_adx_add_carry())
        return lambda w, n: kernel.fn(w["dst"], w["src"], n, w["carry"]) or 0
    if a.kernel == "crc_fold":
        from pare_x86_math_synth import synth
        fn = _callable(synth.synth_pclmul_crc32_reflected(int(m.detail["polynomial"], 16), use_vpclmul=True).code_bytes, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_size_t)
        size = sum(x.bytes for x in a.site.v.loads)
        return lambda w, n: fn(w["carry"], w["ptr"], n * size)
    if a.kernel == "lz77_copy":
        from pare_x86_codec_opt import lz77_synth
        fn = _callable(lz77_synth.synth_lz77_copy_avx2().code_bytes, None, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64)
        size = sum(x.bytes for x in a.site.v.stores)
        return lambda w, n: fn(w["dst"], w["dst"] - w["src"] & verify.mask(64), n * size)
    if a.kernel == "avx2_search":
        from pare_x86_loopsynth import bench
        kernel = bench.ExecutableKernel(_search_kernel(stop_set(m)))
        return lambda w, n: kernel.fn(w["ptr"], n)
    raise ValueError(f"{a.kernel} cannot be called")


def _search_kernel(stops):
    from pare_x86_loopsynth import detector, synth
    return synth.synth_avx2_ascii_mask(detector.AsciiPredicate.from_callable(lambda x: x not in stops, "find_first_mismatch"))


def stop_set(m):
    """The bytes that end a search, or None if one of them is only known when the program runs."""
    out = set()
    for text in m.detail["stops_at"]:
        if "invariant" in text:
            return None
        for x in text.split():
            lo, _, hi = x.partition("-")
            out |= set(range(int(lo, 16), int(hi or lo, 16) + 1))
    return out


def faults_past_the_end(a, m):
    """What the missing fact is about: the byte that ends the search is the last one of a page, and the next page is not
    mapped. The loop never leaves the page. Returns the signal that ends the kernel, 0 if it survives."""
    run, stops = _machine(a, m), stop_set(m)
    libc = ctypes.CDLL(None)
    libc.mprotect.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    pages = mmap.mmap(-1, 8192)
    pages.write(bytes([min(set(range(128)) - stops)]) * 4095 + bytes([min(stops)]))
    at = ctypes.addressof(ctypes.c_char.from_buffer(pages))
    child = os.fork()
    if not child:
        census.isolate()
        libc.mprotect(at + 4096, 4096, 0)
        os._exit(0 if run({"ptr": at + 4086}, 100) == 9 else 1)
    return os.WTERMSIG(os.waitpid(child, 0)[1])


OVERLAP = ("dst <= src or src + 8 * len <= dst", "the loop copies as if byte by byte", "dist + len does not wrap")


def _inputs(limits, wishes, rng, trials):
    """Values for the unknowns that meet all limits, by symbol. As many of the random wishes as possible are met too, one
    after the other, so that the inputs differ from each other."""
    solver = z3.SolverFor("QF_BV")
    solver.from_string(verify.smtlib([t for t in limits if t.op != "const" or not t.val], False))
    symbols = [t for t in verify._closure(limits) if t.op == "sym"]
    constant = {t.id: z3.BitVec(f"t{t.id}", t.w) for t in symbols}
    solver.set("timeout", 5000)
    until = time.monotonic() + 4
    if solver.check() != z3.sat:
        return
    first = solver.model()
    solver.set("timeout", 100)  # a wish that takes longer is not granted
    for _ in range(trials):
        solver.push()
        model = first
        for t, choose in [*wishes, *((t, lambda t=t: rng.choice((0, 1, rng.randrange(64), rng.getrandbits(t.w)))) for t in symbols)]:
            solver.push()
            solver.add(constant[t.id] == choose() % (1 << t.w))
            if solver.check() == z3.sat:
                model = solver.model()
            else:
                solver.pop()
        yield {t.id: model.eval(constant[t.id], model_completion=True).as_long() for t in symbols}
        while solver.num_scopes():
            solver.pop()
        if time.monotonic() > until:
            return


def rehearse(contract, match, a, trials=40, seed=0, obey=True):
    """Run the bytes of the kernel and the contract on the same inputs. With `obey` the inputs pass the guards, otherwise
    they break the one about overlapping. Returns (inputs compared, inputs with another result)."""
    site, rng = a.site, random.Random(f"{seed}:{obey}")
    b, run = site.b, _machine(a, match)
    guards = {g.name: g.term for g in a.guards() if g.term is not None}
    overlap = next((name for name in OVERLAP if name in guards), None)
    base, const = 0x10000000, lambda v: b.const(64, v)
    live = [site.loop.value(x["node"], {}) for x in contract["live_ins"]]
    named = {k: b.sym(f"place of {k}", 64) for k in a.where if k != "carry"}  # names for terms, so that wishes can be made
    count = b.sym("number of elements", 64)
    limits = [*site.entry, *(t for name, t in guards.items() if obey or name != overlap), b.eq(count, a.elements), b.ult(b.sub(count, const(1)), const(64))]
    limits += [b.eq(t, a.where[k]) for k, t in named.items()] + [b.ult(b.sub(t, const(base)), const(0x4000)) for t in named.values()]
    if not obey:
        limits.append(b.inv(guards[overlap]))
    if a.kernel == "adx_add_carry":
        limits.append(b.ule(a.where["carry"], b.const(a.where["carry"].w, 1)))
    wishes = [(count, lambda: rng.randrange(1, 65))] + [(t, lambda: base + 8 * rng.randrange(64)) for t in named.values()]
    terms, compared, differ = [*a.where.values(), a.elements, *live], 0, 0
    arena, likely = ctypes.create_string_buffer(1 << 16), sorted(set(range(256)) - stop_set(match)) if a.kernel == "avx2_search" else ()
    for values in _inputs(limits, wishes, rng, trials):
        got = verify.run_terms([*limits, *terms], lambda s: values.get(s.id, 0), None)
        if not all(got[:len(limits)]):  # a model that Z3 was still working on when its time ran out can be wrong
            continue
        got = got[len(limits):]
        where, n, now = dict(zip(a.where, got)), got[len(a.where)], dict(enumerate(got[len(a.where) + 1:]))
        memory = Bytes(rng, likely)

        def prepare(region):
            region.live = {i: region.b.const(region.nodes[region.c["live_ins"][i]["node"]]["w"], v) for i, v in now.items()}
            return region
        _, last = verify._run_loop(contract, prepare, memory, 1 << 12)
        if a.kernel == "avx2_search":  # the place of the byte that ended it, or the length
            want = b.const(64, n if verify._way_out(contract, last) in site.normal else max(memory.before) - where["ptr"])
        else:
            want = last.next[site.v.state[0]] if site.v.state else None
        ctypes.memset(arena, 0, len(arena))
        for at, x in memory.before.items():
            if not 0 <= at - base + 4096 < len(arena):
                raise ValueError(f"the loop touches {at:#x}, away from its buffers: {where}, {n} elements, live-ins {now}")
            arena[at - base + 4096] = x
        here = ctypes.addressof(arena) - base + 4096
        got = run({k: x if k == "carry" else x + here for k, x in where.items()}, n)
        same = (want is None or want.op == "const" and got == want.val) and all(arena[at - base + 4096][0] == x for at, x in memory.items())
        compared, differ = compared + 1, differ + (not same)
    return compared, differ


# -- all regions of the builds --------------------------------------------------------------------------------

def regions(names):
    """(build, contract) for every distinct complete loop that could belong to a family."""
    seen = set()
    for name in names:
        for c in schema.load(binary_check.OUT / name / "contracts", check=False).contracts:
            if c["kind"] != "loop" or not schema.full(c) or not recognize.plausible(c):
                continue
            key = hashlib.sha256(json.dumps({k: v for k, v in c.items() if k != "metadata"}, sort_keys=True).encode()).hexdigest()
            if key not in seen:
                seen.add(key)
                yield name, c


def one(contract, seconds=100):
    """The audit of one contract as plain data, or the reason why there is none. Running the kernel has a time limit of its
    own, so that it cannot take the audit with it."""
    def go():
        m = recognize.recognize(contract)
        return m, m and audit(contract, m)
    r, late = census.limited(go, seconds)
    if late:
        return {"late": True}
    m, a = r
    if not a:
        return None
    row = dict(kernel=a.kernel, computes=a.computes, detail=m.detail, queries=a.queries, rewritten=a.rewritten, fits=a.fits(),
               needs=[dict(name=n.name, status=n.status, why=n.why, guard=n.guard) for n in a.needs])
    if a.fits():
        for key, obey in (("rehearsal", True), ("overlapping", False)):
            if obey or any(g.name in OVERLAP for g in a.guards()):
                row[key] = census.limited(lambda: rehearse(contract, m, a, obey=obey), seconds)[0] or (0, 0)
    return row


def summary(rows):
    out = []
    for kernel in ("adx_add_carry", "avx2_search", "crc_fold", "lz77_copy"):
        mine = [r for r in rows if r["kernel"] == kernel]
        if not mine:
            continue
        right = [r for r in mine if not r["computes"]]
        out.append(f"\n{kernel}: {len(mine)} regions, {len(right)} compute what the kernel computes, {sum(r['fits'] for r in right)} may use it "
                   f"({sum(r['fits'] and all(n['status'] != GUARD or n['name'].startswith('the processor') for n in r['needs']) for r in right)} of them without a guard, apart from the processor check)")
        for why, n in collections.Counter(r["computes"] for r in mine if r["computes"]).most_common():
            out.append(f"  not this kernel, {n}: {why}")
        order = list(dict.fromkeys(n["name"] for r in mine for n in r["needs"]))
        table = collections.defaultdict(collections.Counter)
        for r in mine:
            for n in r["needs"]:
                table[n["name"]][n["status"]] += 1
        for name in order:
            out.append(f"  {name:48} " + ", ".join(f"{s} {table[name][s]}" for s in (PROVED, LLVM, FORM, GUARD, MISSING, NEVER) if table[name][s]))
    for title, some in (("all", rows), ("the kernel computes the same", [r for r in rows if not r["computes"]])):
        total = collections.Counter("processor check" if n["name"].startswith("the processor") and n["status"] == GUARD else n["status"] for r in some for n in r["needs"])
        out.append(f"\n{title}: {total.total()} preconditions of {len(some)} regions: " + ", ".join(f"{s} {total[s]}" for s in (PROVED, LLVM, FORM, GUARD, "processor check", MISSING, NEVER)))
    out.append(f"goals: {sum(r['queries'] for r in rows)} by both solvers, {sum(r['rewritten'] for r in rows)} by rewriting")
    tried = [r["rehearsal"] for r in rows if "rehearsal" in r]
    out.append(f"kernel bytes against the contract, guards respected: {sum(x[0] for x in tried)} inputs in {sum(x[0] > 0 for x in tried)} of {len(tried)} regions, {sum(x[1] for x in tried)} differ")
    for kernel in dict.fromkeys(r["kernel"] for r in rows if "overlapping" in r):
        broken = [r["overlapping"] for r in rows if "overlapping" in r and r["kernel"] == kernel]
        out.append(f"{kernel} on inputs that break the guard about overlapping: {sum(x[0] for x in broken)} inputs in {sum(x[0] > 0 for x in broken)} of {len(broken)} regions, {sum(x[1] for x in broken)} differ")
    return out


def main(argv):
    census.isolate()
    names = argv or ["workloads", *binary_check.LIBRARIES]
    todo, rows, late, crashed = list(regions(names)), [], 0, 0
    print(f"{len(todo)} distinct loops could belong to a family", flush=True)
    for stride in (1, 2, 4, 8, 16):  # shared by the workers
        no_wrap(stride, stride)
    one_compare(8)
    for i, r in binary_check.in_children(lambda i: one(todo[i][1]), list(range(len(todo)))):
        if r and "late" in r:
            late += 1
            print("no answer in time:", todo[i][0], todo[i][1]["metadata"]["demangled"], flush=True)
        elif r == binary_check.CRASHED:
            crashed += 1
            print("the process died twice:", todo[i][0], todo[i][1]["metadata"]["demangled"], flush=True)
        elif r:
            m = todo[i][1]["metadata"]
            rows.append(dict(r, crate=todo[i][0], function=m["demangled"], region=m["region_id"], source=m.get("source", "")))
    print("\n".join(summary(rows)))
    print(f"no family: {len(todo) - len(rows) - late - crashed}, no answer in time: {late}, crashed: {crashed}")
    (binary_check.OUT / f"preconditions_{'all' if not argv else '_'.join(names)[:80]}.json").write_text(json.dumps(rows, indent=1))
    return any(r.get("rehearsal", (0, 0))[1] for r in rows)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

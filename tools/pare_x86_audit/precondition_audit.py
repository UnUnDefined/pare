#!/usr/bin/env python3
"""May a kernel of the plugin stand in for this loop? Every precondition of the kernel against the contract of the loop.

    python3 -B tools/pare_x86_audit/precondition_audit.py [build ...]     (after `binary_check.py build`)

A theorem about a kernel starts with hypotheses. They have to come from somewhere. For each region that
`recognize.py` proves to be of one of four families, each hypothesis gets one of these answers:

  proved       both solvers derive it from the contract, or the rewriting of verify.py does
  LLVM         LLVM's alias analysis said so and the contract passes it on. Nobody checked it again
  form         read off the contract, whose form `check_self` and `recognize` have proved
  guard        not known, but one test at run time decides it. The test is given, in terms of the values before the loop
  missing      not known, and nothing the contract has could decide it
  impossible   the solvers prove the opposite

The kernels, all of them shipped. Both solvers prove them for every length:
  mul_acc      `kMulAcc`, y += x * m + carry in 64-bit limbs (pare_opt_x86/limbs.py). y and x are the same or apart
  scan         `kScan` with the class of a set of bytes (pare_opt_x86/proofs.py). It reads no page that the loop does not read
  crc_fold     the fold for the polynomial of the loop, 64 bytes a turn (pare_opt_x86/proofs.py)
  lz77_copy    `kCopy`(dst, dist, len) (pare_x86_core/lz77_copy.py). It takes care of overlapping by itself

What no loop can say anything about is not counted: that LLVM hands the values over in the registers that the inline
assembly asks for, and that the registers it declares as changed are free.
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
from pare_opt_x86 import kernels  # noqa: E402
from pare_x86_audit import binary_check  # noqa: E402
from pare_x86_core import elf  # noqa: E402

PROVED, LLVM, FORM, GUARD, MISSING, NEVER = "proved", "LLVM", "form", "guard", "missing", "impossible"
TOP = (1 << 47) - 4096  # Linux maps no page of a program at or above this address (4-level paging)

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


def relation(site, store, load):
    for d in site.c["footprint"]["dependences"]:
        if store.effect in d["stores"] and load.effect in d["others"]:
            return d["relation"]
    return None


def scoped(site, store, load):
    """LLVM's IR has `!noalias` on both accesses, which the contract mentions and does not use."""
    return all(site.c["effects"][a.effect].get("per_iteration_noalias_metadata") for a in (store, load))


def same_or_apart(site, dst, src):
    """The two cases that the proof of `mul_acc` has."""
    b, n, name = site.b, site.elements, "dst == src or the two are apart"
    if relation(site, dst, src) == "no_alias":
        return Need(name, LLVM, "the two buffers are different objects")
    if n is None:
        return Need(name, MISSING, "the length is not known")
    size = b.scale(n, src.stride)
    goal = b.any([b.eq(dst.start, src.start), b.ule(b.add(src.start, size), dst.start), b.ule(b.add(dst.start, size), src.start)])
    known = bounded(site, [dst, src]) + [b.inv(b.eq(n, b.const(64, 0)))]
    text = f"dst == src || src + {src.stride} * len <= dst || dst + {src.stride} * len <= src, where dst = {site.show(dst.start)}, src = {site.show(src.start)}, len = {site.show(n)}"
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


def feature(site, *names):
    on = set(site.c["metadata"]["target"]["enabled"])
    lacks = [n for n in names if n not in on]
    return Need("the processor has " + ", ".join(names), GUARD if lacks else FORM, "the crate was compiled for x86-64 without it" if lacks else "enabled for the whole crate",
                " && ".join(f'is_x86_feature_detected!("{dict(bmi="bmi1").get(n, n)}")' for n in lacks))


def results(site):
    return Need("nothing else is used after the loop", FORM, "`recognize` proved it: counters, values from before the loop and the result of the kernel")


# -- the kernels ------------------------------------------------------------------------------------------

def mul_acc(site, m):
    v, b, store = site.v, site.b, site.v.stores[0]
    same = [a for a in v.loads if a.start is store.start or site.proves(b.eq(a.start, store.start))]
    others = [a for a in v.loads if a not in same]
    wrong = "" if m.detail["operation"] in ("y + x * m + carry", "x + y * m + carry") else f"it computes {m.detail['operation']}"
    if m.detail["limb_bits"] != 64 or store.stride != 8:
        wrong = wrong or f"limbs of {m.detail['limb_bits']} bits, {store.stride} bytes apart"
    if not wrong and (not same or len(others) != 1 or others[0] is not v.loads[0 if m.detail["operation"].startswith("y") else 1]):
        wrong = "the kernel adds in place, and multiplies the other number"
    # the factor that does not come from the loop, 64 bits made wider
    factors = {a.id: a for t in verify._closure([store.value, v.step.next[v.state[0]]]) if t.op == "mul" and t.w == 128 for a in t.args if not v.uses(a)}
    if not wrong and len(factors) != 1:
        wrong = "not one factor for all limbs"
    needs = [nothing_else(site), *runs_through(site), *some_element(site), results(site), feature(site, "adx", "bmi2")]
    blocks = [("dst", [store], "writable"), *[(n, [a], "readable") for n, a in zip(("src", "src2"), others or v.loads)]]
    for name, accesses, how in blocks:
        needs += [below(site, name, accesses), covered(site, name, accesses, how)]
    needs += [same_or_apart(site, store, a) for a in others]
    first = site.loop.value(site.loop.phis[v.state[0]]["init"], {})
    return wrong, needs, {"dst": store.start, "src": (others or same)[0].start, "carry": first, **{"factor": f for f in factors.values() if len(factors) == 1}}


def scan(site, m):
    v = site.v
    load = v.loads[0]
    wrong = "" if m.detail["direction"] == "forward" and load.stride == 1 else "it searches backwards"
    if not wrong and stop_set(m) is None:
        wrong = "the byte is only known at run time, the audit takes a constant set"
    if not wrong and len(stop_set(m)) in (0, 256):
        wrong = "there is nothing to look for"
    needs = [nothing_else(site)]
    if site.elements is None:
        needs.append(Need("the length is known before the loop", MISSING, "only a byte that is found ends the loop"))
    else:
        needs.append(Need("the length is known before the loop", FORM, f"len = {site.show(site.elements)}"))
        needs += [site.decide("the count is right", t, "LLVM's count holds under a condition") for t in site.needs_first]
    return wrong, [*needs, results(site), feature(site, "avx2", "bmi", "bmi2")], {"ptr": load.start}


def crc_fold(site, m):
    v, d = site.v, m.detail
    block = recognize.consecutive(site.b, v.loads)
    wrong = "" if 64 % d["bytes_per_iteration"] == 0 else f"{d['bytes_per_iteration']} bytes a turn do not add up to 64"
    needs = [nothing_else(site), *runs_through(site), *some_element(site), Need("the polynomial is a constant", FORM, f"{d['polynomial']}, the folding constants follow from it"),
             below(site, "ptr", v.loads), covered(site, "ptr", v.loads, "readable"),
             Need("nothing writes to the message", FORM, "the loop has no store"), results(site), feature(site, "pclmulqdq", "ssse3")]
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


KERNELS = {"limbs": mul_acc, "scan": scan, "crc": crc_fold, "copy": lz77_copy}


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


def _scanner(stops):
    """The scan for this set of bytes as a function (ptr, n) -> place. In a program its tables are operands."""
    name, rows = kernels.tables(set(range(256)) - stops)
    tables = "".join(f"    vbroadcasti128 ymm{3 + i}, xmmword ptr [rip + .Lrow{i}]\n" for i in range(len(rows)))
    data = "".join(f".Lrow{i}:\n    .byte {', '.join(map(str, row))}\n" for i, row in enumerate(rows))
    code, _ = elf.assemble("scan", f"{tables}{kernels.scan_text(name)}\n    vzeroupper\n    ret\n    .p2align 4\n{data}")
    return _callable(code, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t)


def _folder(width, order, poly):
    """The three parts of the fold as a function (checksum, message) -> checksum. What is left after the last 64 bytes goes bit by bit, in a program that is the loop's work."""
    from pare_opt_x86 import proofs
    spec, size = (width, order, poly), width // 8
    code = proofs.compiled(spec)
    start, block, end = (_callable(code[f"pare_crc_{part}_256_{proofs.spelled(spec, '_')}"], None, ctypes.c_char_p, ctypes.c_char_p) for part in proofs.PARTS)

    def run(crc, message):
        whole, out = len(message) & -64, ctypes.create_string_buffer(64)
        if whole:
            start(message[:64] + crc.to_bytes(size, "little"), out)
            for at in range(64, whole, 64):
                block(out.raw + message[at:at + 64], out)
            end(out.raw, out)
            crc = int.from_bytes(out.raw[:size], "little")
        for x in message[whole:]:
            crc ^= x if order == "lsb" else x << width - 8
            for _ in range(8):
                if order == "lsb":
                    crc = crc >> 1 ^ (poly if crc & 1 else 0)
                else:
                    crc = (crc << 1 ^ (poly if crc >> width - 1 else 0)) % (1 << width)
        return crc
    return run


def _machine(a, m):
    """A function (addresses, elements, carry) -> result that calls the kernel."""
    if a.kernel == "mul_acc":
        from pare_opt_x86 import limbs
        fn = _callable(limbs.synth_adx_mul_acc().code_bytes, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t, ctypes.c_uint64)
        return lambda w, n: fn(w["dst"], w["src"], w["factor"], n, w["carry"])
    if a.kernel == "crc_fold":
        fold = _folder(m.detail["width"], {"lsb_first": "lsb", "msb_first": "msb"}[m.detail["bit_order"]], int(m.detail["polynomial"], 16))
        size = sum(x.bytes for x in a.site.v.loads)
        return lambda w, n: fold(w["carry"], ctypes.string_at(w["ptr"], n * size))
    if a.kernel == "lz77_copy":
        from pare_x86_core import lz77_copy as copy
        fn = _callable(copy.synth_lz77_copy_avx2().code_bytes, None, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64)
        size = sum(x.bytes for x in a.site.v.stores)
        return lambda w, n: fn(w["dst"], w["dst"] - w["src"] & verify.mask(64), n * size)
    if a.kernel == "scan":
        fn = _scanner(stop_set(m))
        return lambda w, n: fn(w["ptr"], n)
    raise ValueError(f"{a.kernel} cannot be called")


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
    """The byte that ends the search is the last one of a page, and the next page is not mapped. The loop never leaves the page, and
    no contract says how far one may read. Returns 0 if the kernel finds the byte and survives, the number of the signal that ends it, or -1 if it gives another place."""
    run, stops = _machine(a, m), stop_set(m)
    libc = ctypes.CDLL(None)
    libc.mprotect.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    pages = mmap.mmap(-1, 8192)
    pages.write(bytes([min(set(range(128)) - stops)]) * 4095 + bytes([min(stops)]))
    at = ctypes.addressof(ctypes.c_char.from_buffer(pages))
    child = os.fork()
    if not child:
        fine = False
        try:
            census.isolate()
            if libc.mprotect(at + 4096, 4096, 0) == 0:
                fine = run({"ptr": at + 4086}, 100) == 9
        finally:  # an exception must not go on in a copy of the caller
            os._exit(0 if fine else 1)
    how = os.waitstatus_to_exitcode(os.waitpid(child, 0)[1])
    return -how if how <= 0 else -1


VALUES = ("carry", "factor")  # these arguments are numbers, all others are addresses
OVERLAP = ("dst == src or the two are apart", "the loop copies as if byte by byte", "dist + len does not wrap")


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
    named = {k: b.sym(f"place of {k}", 64) for k in a.where if k not in VALUES}  # names for terms, so that wishes can be made
    count = b.sym("number of elements", 64)
    limits = [*site.entry, *(t for name, t in guards.items() if obey or name != overlap), b.eq(count, a.elements), b.ult(b.sub(count, const(1)), const(64))]
    limits += [b.eq(t, a.where[k]) for k, t in named.items()] + [b.ult(b.sub(t, const(base)), const(0x4000)) for t in named.values()]
    if not obey:
        limits.append(b.inv(guards[overlap]))
    wishes = [(count, lambda: rng.randrange(1, 65))] + [(t, lambda: base + 8 * rng.randrange(64)) for t in named.values()]
    terms, compared, differ = [*a.where.values(), a.elements, *live], 0, 0
    arena, likely = ctypes.create_string_buffer(1 << 16), sorted(set(range(256)) - stop_set(match)) if a.kernel == "scan" else ()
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
        if a.kernel == "scan":  # the place of the byte that ended it, or the length
            want = b.const(64, n if verify._way_out(contract, last) in site.normal else max(memory.before) - where["ptr"])
        else:
            want = last.next[site.v.state[0]] if site.v.state else None
        ctypes.memset(arena, 0, len(arena))
        for at, x in memory.before.items():
            if not 0 <= at - base + 4096 < len(arena):
                raise ValueError(f"the loop touches {at:#x}, away from its buffers: {where}, {n} elements, live-ins {now}")
            arena[at - base + 4096] = x
        here = ctypes.addressof(arena) - base + 4096
        got = run({k: x if k in VALUES else x + here for k, x in where.items()}, n)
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
    for kernel in ("mul_acc", "scan", "crc_fold", "lz77_copy"):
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
    if problem := binary_check.not_ready(names):
        print(problem, file=sys.stderr)
        return 2
    todo, rows, late, crashed = list(regions(names)), [], 0, 0
    if not todo:
        print("no loops to audit", file=sys.stderr)
        return 2
    print(f"{len(todo)} distinct loops could belong to a family", flush=True)
    for stride in (1, 2, 4, 8, 16):  # shared by the workers
        no_wrap(stride, stride)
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
    binary_check.save(binary_check.OUT / f"preconditions_{'all' if not argv else '_'.join(names)[:80]}.json", json.dumps(rows, indent=1))
    return bool(crashed) or any(r.get("rehearsal", (0, 0))[1] for r in rows)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

"""Proofs about a region that use what was proved about the regions it runs.

`verify.Region` takes a call or a nested loop for a black box: its results are any values, and if it may write, all of memory is gone. This is
always right and often too little. `SummaryRegion` is the same region with up to three things more, each under conditions of its own:

  Mode 1  a pure function that is proved to compute a formula is that formula. Its results are terms over what was passed
  Mode 2  memory that the call cannot reach stays: loads through an object that LLVM says is apart from everything the call writes
  Mode 3  bounds of the results, and that they are initialized

Whatever is missing for one of them, the call stays the black box it was. All of it rests on `vouch`, which believes no word of a RegionSummary:

  - the digest is that of the contract at hand, and neither the region nor anything below it can come back to itself
  - what the summary says about effects, panics and termination is worked out again from the contract, and has to agree
  - the contracts of the region and of all that it runs pass `RegionContract.check`
  - the claim goes through `noundef_gate.gate`, so through both solvers, and must require nothing: neither that something is initialized nor
    that a flag of LLVM holds which the proof leans on
  - bounds are proved again, by both solvers, for one turn that leaves the region. There has to be such a turn, and a number within the bounds

Whoever goes on behind a call knows that it came back. So nothing is said about the results of one that may panic or run forever.

At the call, whatever the callee takes for granted (`entry_hypotheses`: ranges, not null, facts on entry) is proved from what the caller knows
on entry and the guard of the call. For Mode 2 nothing has to be proved there, but `no_alias` is LLVM's word, as everywhere in this layer: the
contract has to say it for this object and every single one that is written.

Nobody uses this unless asked: `SummaryRegion(contract, builder, region=r)` for one region, or

    with summary_verify.wired(), summary_verify.about(region):
        verify.check_self(summary_verify.strengthened(region).region.contract)

for the checkers of pare_contract as they are. `hacks.gate` does this by itself for a region that has summaries. `wired` puts `call` and `step`
in the place of the methods of `verify.Region`. RegionContract.deep then says which summaries were in force, so no cache mixes the two.
"""
import contextlib
import copy
import functools
import hashlib
import json
from pathlib import Path
from typing import NamedTuple

from pare_alive2 import noundef_gate
from pare_contract import schema, verify

from . import summaries
from .blackboard import build_blackboard
from .types import Interval, RegionSummary

FORMULAS = ("SameAs", "Law", "FloatLaw")  # claims after which the results of a function are known as terms
_PLAIN_CALL, _PLAIN_STEP = verify.Region._call, verify.Region.step


class Used(NamedTuple):
    """One fact about a callee that went into a region."""
    mode: int
    effect: int  # number of the call
    child: str
    proof_id: str  # what it rests on, see `proof_id`


class Vouched(NamedTuple):
    """What is certain about a region that another one runs."""
    child: object  # RegionContract
    summary: RegionSummary
    proof_id: str
    formula: dict  # a contract that returns the results and does nothing else, or None
    noundef: tuple  # by output
    intervals: tuple  # by output: Interval, or None if nothing is proved


class Strengthened(NamedTuple):
    region: object  # RegionContract, in which calls say of their results that they are initialized
    used: tuple  # what that rests on


# -- memory that remembers across a call ---------------------------------------------------------------------------------

class Except(tuple):
    """The entry of a `forget` in a log of verify.Memory, which spares the objects in `keeps`: {(Turn, number of the object)}. Whoever does not
    know about that takes it for one that spares nothing."""
    keeps = frozenset()


class Scoped(verify.Memory):
    """The memory of one step of one region. It is told in advance in which order the effects come, so it knows through which object each load
    goes, and never has to guess that from an address."""

    def __init__(self, b, name, log, turn):
        super().__init__(b, name, log)
        self.turn = turn

    def _then(self, entry):
        guard = entry[0]
        return self if guard.op == "const" and not guard.val else Scoped(self.b, self.name, self.log + (entry,), self.turn)

    def forget_except(self, guard, name, keeps):
        """As `forget`, but a load through one of these objects still sees what was there before. Any other address reads as after `forget`."""
        entry = Except((guard, name))
        entry.keeps = frozenset(keeps)
        return self._then(entry)

    def seen_through(self, key):
        """The memory as the accesses through one object see it. None: through any address."""
        log = self.log if key is None else [e for e in self.log if not (isinstance(e, Except) and key in e.keeps)]
        return verify.Memory(self.b, self.name, log)

    def read(self, guard, addr, n):
        return self.seen_through(self.turn.next("load")).read(guard, addr, n)

    def write(self, guard, addr, value):
        self.turn.next("store")
        return super().write(guard, addr, value)

    # What looks at several addresses at once sees the memory as one that knows no object.
    def fill(self, guard, addr, value, n):
        self.turn.next("bulk_fill")
        return super().fill(guard, addr, value, n)

    def copy(self, guard, dst, src, n):
        self.turn.next(*schema.COPIES)
        old = self.seen_through(None)
        return self._then((guard, dst, n, lambda d: old.byte(self.b.add(src, d)), f"copy {src.id} {self.key()}"))

    def compare(self, *args):
        self.turn.next("mem_compare")
        return super().compare(*args)

    def find(self, *args):
        self.turn.next("mem_find")
        return super().find(*args)


class Turn:
    """The accesses of one step in the order in which verify.Region.step makes them. It is also what tells the objects of one step from those of
    another: a pointer that is loaded or moves can be somewhere else in the next turn, and `no_alias` is said about one turn."""

    def __init__(self, region):
        c = region.c
        self.rest = [(e["kind"], (self, e["object"]) if e["kind"] == "load" and e["object"] >= 0 else None)
                     for _, i in sorted((e["ord"], i) for i, e in enumerate(c["effects"]))
                     for e, r in [(c["effects"][i], c["footprint"]["ranges"][i])] if e["kind"] not in schema.CALLS and r["kind"] != "lut"]
        self.rest.reverse()

    def next(self, *kinds):
        kind, key = self.rest.pop()
        if kind not in kinds:
            raise AssertionError(f"a {kinds[0]} where the contract has a {kind}")
        return key


# -- what is certain about a callee -------------------------------------------------------------------------------------

def proof_id(child, words):
    """What a fact about a region rests on: its contract with all below it, and the claim that is proved about it."""
    return hashlib.sha256(json.dumps(["summary", child.deep(), words], sort_keys=True).encode()).hexdigest()


_vouched = {}  # (deep digest, fingerprint of the summary, limits) -> Vouched or None


def vouch(region, child_id):
    """Vouched for the region `child_id` that `region` runs, or None if there is no summary or one word of it is not true."""
    summary, child = region.child_summaries.get(child_id), region.regions.get(child_id)
    if summary is None or child is None or not child.complete or child.id != child_id:
        return None
    key = child.deep(), summaries.fingerprint({child_id: summary}), verify.TIMEOUT_MS, verify.STRICT_SMT
    if key not in _vouched:
        _vouched[key] = None  # should it be asked for again on the way
        from pare_contract import hacks
        with verify.aside(), hacks.here(None):
            _vouched[key] = _vouch(child, summary)
    return _vouched[key]


def _vouch(child, s):
    below = child.below()
    if s.region_id != child.id or s.digest != child.digest or any(child.id == r.id for r in below):
        return None
    if any(name not in child.regions for r in (child, *below) for name in summaries.runs(r.contract)):
        return None
    c = child.contract
    if (s.pure, s.bounded, s.can_panic, s.reads_args, s.writes_args) != summaries.behaviour(c) or not all(r.complete and r.check().ok for r in (child, *below)):
        return None
    again = summaries.build_region_summary(c, build_blackboard(c))
    if s.output_nodes != again.output_nodes or not len(s.noundef_outputs) == len(s.output_intervals) == len(again.noundef_outputs):
        return None
    sound = s.bounded and not s.can_panic and noundef_gate.judge(c).ok  # else nobody asks for its results
    return Vouched(child, s, proof_id(child, s.proved_claim_json), _formula(child, s),
                   tuple(sound and x is True and y for x, y in zip(s.noundef_outputs, again.noundef_outputs)),
                   tuple(x if sound and _bounds_hold(child, j, x) else None for j, x in enumerate(s.output_intervals)))


def _formula(child, s):
    """The contract whose results can stand in place of the call (Mode 1), or None."""
    from pare_contract import hacks
    if not s.pure or s.can_panic or not s.bounded or s.proved_claim_kind not in FORMULAS:
        return None
    try:
        claim = hacks.from_words(s.proved_claim_json)
    except (KeyError, TypeError):
        return None
    if type(claim).__name__ != s.proved_claim_kind:
        return None
    c = claim.contract if s.proved_claim_kind == "SameAs" else child.contract  # a law is about these very terms, and says that there is nothing else
    p = noundef_gate.gate(child, hacks.Candidate("summary", claim))
    if not p.proved or p.requires:  # tier `shape` will do: a formula that is too long to explain anything is still the formula
        return None
    return c if _only_computes(c) else None


def _only_computes(c):
    """No loop, no call, no memory but constant tables, no way out but to return, and no value that is left open."""
    return c["kind"] == "acyclic_function" and schema.full(c) and all(r["kind"] == "lut" for r in c["footprint"]["ranges"]) and \
        not any(e["kind"] in schema.CALLS for e in c["effects"]) and sorted(c["returns"]) == list(range(len(c["exits"]))) and \
        not any(n["op"] in ("undef", "opaque", "oload") for n in c["body"]["nodes"])


def _within(b, t, x):
    """The bounds as one condition. Those that say nothing are true at once."""
    n = lambda v: b.const(t.w, v & verify.mask(t.w))  # noqa: E731
    top = 1 << t.w - 1
    return b.all([b.ule(n(x.umin), t) if x.umin else b.const(1, 1), b.ule(t, n(x.umax)) if x.umax < verify.mask(t.w) else b.const(1, 1),
                  b.inv(b.slt(t, n(x.smin))) if x.smin > -top else b.const(1, 1), b.inv(b.slt(n(x.smax), t)) if x.smax < top - 1 else b.const(1, 1)])


def _possible(x):
    """Is there a number of x.w bits within all four bounds? If not, "it is within them" is a contradiction, and everything would follow from it."""
    if type(x) is not Interval or not all(type(v) is int for v in (x.w, x.umin, x.umax, x.smin, x.smax)) or x.w < 1:
        return False
    top = 1 << x.w - 1
    if not (0 <= x.umin <= x.umax < 2 * top and -top <= x.smin <= x.smax < top):
        return False
    signed = [(max(x.smin, 0), x.smax), (x.smin + 2 * top, min(x.smax, -1) + 2 * top)]  # the same numbers without a sign: those from 0 on, and those below 0
    return any(max(lo, x.umin) <= min(hi, x.umax) for lo, hi in signed)


def _bounds_hold(child, j, x):
    """Is output j inside these bounds whenever the region is left, proved by both solvers? In a loop this is about any turn, with nothing known
    about carried values but what `check` proves. A region that is never left has no output: then any bounds would do, and none are believed."""
    from pare_contract import laws
    c = child.contract
    if not _possible(x):
        return False
    try:
        m = laws.Model(c)
        if c["kind"] == "loop":
            pairs = [(m.b.any(m.step.exits), m.value(summaries._outputs(c)[j][0]))]
        else:
            pairs = [(m.step.exits[i], m.value(c["exits"][i]["values"][j])) for i in c["returns"]]
        if m.holds(m.b.inv(m.b.any([leaves for leaves, _ in pairs]))):
            return False
        return all(t.w == x.w and m.holds(m.b.implies(leaves, _within(m.b, t, x))) for leaves, t in pairs)
    except (laws.Refused, verify.Unsupported, KeyError, IndexError):
        return False


# -- at the call ----------------------------------------------------------------------------------------------------------

def _own(self):
    """The RegionContract this verify.Region is about, if it has one."""
    if not hasattr(self, "of"):
        self.of = _about.get(_digest(self.c)) if _about else None
    return self.of


def _met(self, x, i, e, guard, args, k):
    """Does the caller guarantee what the callee takes for granted? Known are the facts on entry of the caller, and that the call happens."""
    b, c = self.b, x.child.contract
    inner = verify.Region(c, b, _tag(self, i, k), dict(self.args) if e["kind"] == "loop_call" else dict(enumerate(args)))
    if e["kind"] == "loop_call":
        inner.live = dict(enumerate(args))
    try:
        goals = inner.entry_hypotheses()
    except (KeyError, verify.Unsupported):
        return False
    hyps = self.entry_hypotheses() + [guard]
    return all(verify.prove(b, hyps, g, self.asked) for g in goals)


def _tag(self, i, k):
    return f"{self.tag}in{i}@{k.id if k is not None else 0}."


def _results(self, i, e, guard, args, k, x):
    """The results of the call as terms (Mode 1), or None."""
    b = self.b
    inner = verify.Region(x.formula, b, _tag(self, i, k), dict(enumerate(args)))
    done = _PLAIN_STEP(inner, [], k, verify.Unknowns(b))
    values = verify._returns(inner, done)[1]
    return values if [v.w for v in values] == [self.nodes[n]["w"] for n in e["returns"]] else None


def kept(region, i, child):
    """Objects of the region that the call i leaves alone (Mode 2): the contract says of each that it is apart from everything that is written.
    `child`: the summary of what is called, which has to know all it writes by argument."""
    c, e = region.contract, region.contract["effects"][i]
    if child is None or -1 in child.writes_args or -1 in e["writes"]:
        return frozenset()
    written = {region.passed(e, a) for a in child.writes_args}
    if -1 in written or not written <= set(e["writes"]):
        return frozenset()
    said = {}
    for d in c["footprint"]["dependences"]:
        said.setdefault((d["store_object"], d["other_object"]), set()).add(d["relation"])
    return frozenset(o for o in range(len(c["objects"])) if all(said.get((w, o)) == {"no_alias"} for w in e["writes"]))


def call(self, i, e, guard, args, calls, k, memory):
    """verify.Region._call, and more where a summary allows it."""
    after = _PLAIN_CALL(self, i, e, guard, args, calls, k, memory)
    region = _own(self) if self.child is None else None  # a run on numbers asks for the real thing
    if region is None or guard.op == "const" and not guard.val:
        return after
    x = vouch(region, e["child" if e["kind"] == "loop_call" else "callee"])
    if x is None:
        return after
    if not hasattr(self, "used"):
        self.used, self.learned, self.asked = [], [], verify.Stats()
    note = lambda mode: self.used.append(Used(mode, i, x.child.id, x.proof_id))  # noqa: E731
    s, c = x.summary, x.child.contract
    if s.bounded and not s.can_panic and _met(self, x, i, e, guard, args, k):
        if e["kind"] == "fn_call" and len(e["returns"]) == len(s.output_intervals):
            outs = list(zip(e["returns"], range(len(e["returns"]))))
            values = _results(self, i, e, guard, args, k, x) if x.formula is not None and not e["writes"] else None
            if values is not None:
                for n, v in zip(e["returns"], values):
                    calls[self.nodes[n]["op"], self.nodes[n]["x"]] = v
                note(1)
        else:
            where = {n: j for j, n in enumerate(s.output_nodes)}
            outs = [(here, where[there]) for here, there in e["outs"] if there in where] if e["kind"] == "loop_call" and c["kind"] == "loop" else []
        bounds = [self.b.implies(guard, _within(self.b, calls[self.nodes[n]["op"], self.nodes[n]["x"]], x.intervals[j])) for n, j in outs if x.intervals[j] is not None]
        bounds = [f for f in bounds if f.op != "const"]
        if bounds or e["kind"] == "fn_call" and outs and all(x.noundef):
            self.learned += bounds
            self.initialized = getattr(self, "initialized", set()) | ({i} if e["kind"] == "fn_call" and outs and all(x.noundef) else set())
            note(3)
    if e["writes"] and isinstance(after, Scoped) and after is not memory:
        keeps = kept(region, i, s)
        if keeps:
            note(2)
            return memory.forget_except(*after.log[-1], {(after.turn, o) for o in keeps})
    return after


def step(self, phis, k, memory):
    """verify.Region.step, with a memory that knows its objects, and the bounds of results among the facts."""
    if self.child is not None or _own(self) is None:
        return _PLAIN_STEP(self, phis, k, memory)
    self.used, self.learned, self.asked, self.initialized = [], [], verify.Stats(), set()
    if type(memory) in (verify.Memory, Scoped):
        memory = Scoped(self.b, memory.name, memory.log, Turn(self))
    done = _PLAIN_STEP(self, phis, k, memory)
    done.facts += self.learned
    return done


class SummaryRegion(verify.Region):
    """A region whose calls are known as far as `region.child_summaries` can be vouched for. After a `step`, `used` says what went in."""
    used = ()

    def __init__(self, contract, b, tag="", args=None, region=None):
        super().__init__(contract, b, tag, args)
        if region is not None:
            if _digest(region.contract) != _digest(contract):
                raise ValueError("the summaries belong to another contract")
            self.of = region

    _call, step = call, step


# -- for the checkers as they are ---------------------------------------------------------------------------------------

_about = {}  # digest of a contract -> the RegionContract with its summaries
_wired = False


@functools.lru_cache(4096)
def _digest_of(text):
    return hashlib.sha256(text.encode()).hexdigest()


def _digest(c):
    from pare_contract import region
    return _digest_of(region.without_names(c))


@contextlib.contextmanager
def about(region):
    """Until the end of this, contracts equal to that of the region, or of one below it, are known with their summaries."""
    global _about
    old, _about = _about, {**_about, **{r.digest: r for r in (*region.below(), region)}}
    try:
        yield region
    finally:
        _about = old


@contextlib.contextmanager
def forgotten():
    """Until the end of this, no region is known with its summaries, whatever `about` said."""
    global _about
    old, _about = _about, {}
    try:
        yield
    finally:
        _about = old


def also(region, weaker):
    """The same region with fewer claims about it."""
    if _about.get(region.digest) is region:
        _about[weaker.digest] = weaker


def in_force(region):
    """What the digest of a region has to mention: None if proofs about it cannot have used summaries."""
    if not _wired or _about.get(region.digest) is None:
        return None
    return f"{_code()} {summaries.fingerprint({name: region.child_summaries.get(name) for name in summaries.runs(region.contract)})}"


def in_force_at(contract):
    """The same for whoever has only the contract."""
    region = _about.get(_digest(contract)) if _wired and _about else None
    return None if region is None else in_force(region)


@functools.lru_cache(None)
def _code():
    """The code of this package, as part of the question: a cache of proofs sees that of pare_contract only."""
    return hashlib.sha256(b"".join(f.read_bytes() for f in sorted(Path(__file__).parent.glob("*.py")))).hexdigest()


@contextlib.contextmanager
def wired():
    """Until the end of this, every verify.Region of a contract that `about` knows is a SummaryRegion, whoever makes it."""
    global _wired
    old, _wired = (verify.Region._call, verify.Region.step, _wired), True
    verify.Region._call, verify.Region.step = call, step
    try:
        yield
    finally:
        verify.Region._call, verify.Region.step, _wired = old


def strengthened(region):
    """The region with `noundef` at the calls whose results are certainly initialized (Mode 3), for noundef_gate to read as it reads what LLVM says.
    It has one such mark per call, so all results have to be, and there is no place for one at a nested loop."""
    c = region.contract
    if not schema.full(c) or not any(e["kind"] == "fn_call" for e in c["effects"]):
        return Strengthened(region, ())
    with verify.aside():
        b = verify.builder()
        r = SummaryRegion(c, b, region=region)
        r.step(r.symbols(), b.sym("K", 64) if c["kind"] == "loop" else None, verify.Unknowns(b))
    sure = {i for i in r.initialized if c["effects"][i].get("noundef") is not True}
    if not sure:
        return Strengthened(region, ())
    c = copy.deepcopy(c)
    for i in sure:
        c["effects"][i]["noundef"] = True
    from pare_contract.region import RegionContract
    out = RegionContract(c, region.post_opt, region.regions, region.child_summaries)
    out.scan = region.scan
    also(region, out)
    return Strengthened(out, tuple(u for u in r.used if u.mode == 3 and u.effect in sure))

"""Plug-ins that say what a region computes, and the one gate that decides whether they are right.

    python3 -B tools/pare_contract/hacks.py [--use-scan | --no-scan] <file or directory of contracts> ...

A plug-in subclasses `RegionHack` and answers two questions: is this region of my kind (`accepts`), and
what does it compute (`propose`). The answer is a `Candidate`, plain data that nobody believes yet. The
answer is judged by `gate`, the same for every plug-in and not theirs to change:

  1. the region's JSON is valid and complete                       schema.validate
  2. everything the region claims about itself is proved           verify.check_self
  3. the candidate is proved, for every input and every memory     Bitwuzla and Z3 must both agree

What a candidate can claim. `SameAs` hands over a contract, usually a much simpler one, and says it can
take the region's place (functions without loops). `Named` says a loop belongs to one of the families
of recognize.py. `Law`, `Cover` and `DeadGuard` are defined and proved in laws.py: everything one turn of
a loop does, an expression that is one machine instruction, a condition that never changes. `PiecewiseLaw` and
`CompositionalLaw` are in cases.py. The claims of claims.py (`MixerLaw`, `VarlenLaw`, `FloatLaw` and what goes with it) have
checkers of their own, and `gate` hands them over: `claims.gate` says to whom. A new kind of claim needs a new branch there or
in `_judge`, reviewed like the rest of the checker. A plug-in cannot add one.

A guarded region is only the fast path of a loop or function. Claims about single turns, expressions and
conditions hold there too, and every proof says in `requires` that they are about the fast path. Claims
about the region as a whole, `SameAs` and `Named`, are refused.

A region can carry what pare-scan saw (scan.py). Plug-ins then do not ask about guards and pieces that a run refuted. The gate
does not know about it.

`prove` stops at the first proof. `discover` asks every plug-in, algebra.py, isa_cover.py and
acyclic_hacks.py included, and returns everything that got through the gate. `Search` does the same with a budget for each plug-in,
and what it finds depends on nothing but the region: not on time, and not on what was asked before.
"""
import abc
import contextlib
import dataclasses
import functools
import json
import os
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evis_contract import blackboard, router, summaries  # noqa: E402
from pare_alive2 import noundef_gate  # noqa: E402
from pare_contract import cases, claims, laws, proof_cache, recognize, region as regions, schema, verify  # noqa: E402
from pare_contract.solvers import CLOCK, COUNTED, Hung  # noqa: E402

# These lie outside of this package and have a say in answers: the lemmas about floating point, the blackboard that decides which of them may be
# used, and the rules about undef. No cache may take one version of them for another. In order: a digest is made of them in the order in which they are there.
for _f in (*sorted(Path(blackboard.__file__).resolve().parent.glob("*.py")), Path(noundef_gate.__file__).resolve()):
    proof_cache.OUTSIDE.setdefault(_f, (proof_cache._stamp(_f), _f.read_bytes()))
for _f in (proof_cache.outside, proof_cache._everything, proof_cache._code):
    _f.cache_clear()

laws.time = CLOCK  # its limit is on the counted clock as well. That module takes the time from nowhere else
laws.DEAD_MS = 1000  # of 85 conditions that were proved never to change, four took longer than 700, and as many again were never proved
BUDGET = 90  # seconds on that clock for each plug-in of a `Search`

FAST_PATH = "stays on fast path (no fallback call)"
FLOAT = "computes with floating point, which the checker takes for any value: nothing can be said about the region as a whole"


@dataclass(frozen=True)
class SameAs:
    """This acyclic contract computes the same results, writes, reads and panics as the region."""
    contract: dict


@dataclass(frozen=True)
class Named:
    """The loop belongs to this family of recognize.py, with exactly these parameters."""
    family: str
    detail: dict


WHOLE = (Named, laws.Law, cases.PiecewiseLaw, cases.CompositionalLaw, *claims.WHOLE)  # claims about everything a region does


@dataclass(frozen=True)
class Candidate:
    hack: str
    claim: object  # SameAs, Named, or one of laws.py
    note: dict = field(default_factory=dict)  # for people. Not checked by anyone.


@dataclass(frozen=True)
class ProofResult:
    proved: bool
    reason: str
    region: str  # region id
    digest: str  # of the contract the proof is about
    candidate: Candidate
    requires: tuple = ()  # what the claim takes for granted, in words
    queries: int = 0  # goals closed by Bitwuzla and Z3, both unsat
    rewritten: int = 0  # goals closed by the term rewriter in verify.py
    summary: dict = field(default_factory=dict)  # what was proved, in the checker's own words (laws.py)


def in_words(claim):
    """A claim as plain JSON values that say exactly what it is, claims inside it included."""
    if dataclasses.is_dataclass(claim):
        return {"claim": type(claim).__name__, **{f.name: in_words(getattr(claim, f.name)) for f in dataclasses.fields(claim)}}
    return [in_words(x) for x in claim] if isinstance(claim, (list, tuple)) else claim


CLAIMS = {c.__name__: c for c in (SameAs, Named, laws.Law, laws.Cover, laws.DeadGuard, cases.PiecewiseLaw, cases.CompositionalLaw, *claims.ALL)}


def from_words(x):
    """The claim that `in_words` was given. Only as good as its words: the gate has to judge it like any other."""
    if isinstance(x, dict) and "claim" in x:
        return CLAIMS[x["claim"]](**{k: from_words(v) for k, v in x.items() if k != "claim"})
    return tuple(from_words(y) for y in x) if isinstance(x, list) else x


def gate(region, candidate):
    """The only way to a ProofResult with proved=True. With a proof cache, a claim that went through before, word for word
    and about the same contracts, is not proved again. The JSON of the region is checked every time.

    During a `Search`, what is claimed about its region is always proved, since a refuted claim leaves an input behind that the plug-ins
    learn from. What is claimed about any other region is proved on the side, which leaves nothing behind.

    If there are summaries of what the region runs, they are used as far as evis_contract.summary_verify can vouch for them, but only for what cannot
    be proved without. To know more about a call can also be in the way: "this value is what the call returned" is no short formula any more if the
    formula of the callee stands there. The answer is about the region that was asked about."""
    if not _summarized(region):
        return _gate(region, candidate)
    from evis_contract import summary_verify  # which needs verify.py, and few regions need it
    with _without_summaries(), summary_verify.forgotten():
        plain = _gate(region, candidate)
    if plain.proved and not plain.requires:
        return plain
    with summary_verify.wired(), summary_verify.about(region):
        try:
            known = summary_verify.strengthened(region).region
        except (KeyError, IndexError, ValueError, verify.Unsupported):  # a call that cannot be followed. The gate says so itself
            known = region
        with _also_here(region, known):
            p = _gate(known, candidate)
    if plain.proved and not (p.proved and len(p.requires) < len(plain.requires)):
        return plain
    return dataclasses.replace(p, region=region.id, digest=region.digest)


def _summarized(region):
    """Is there a summary of anything that this region runs, or that is run below it, and may it be used?"""
    said = region.child_summaries
    return bool(said) and not _alone and any(said.get(name) is not None for r in (region, *region.below()) for name in summaries.runs(r.contract))


_alone = False


@contextlib.contextmanager
def _without_summaries():
    """Until the end of this, `gate` uses none, for parts of a claim neither. So what is remembered under a question without them was proved without them."""
    global _alone
    old, _alone = _alone, True
    try:
        yield
    finally:
        _alone = old


def _gate(region, candidate):
    try:
        with verify.deep():
            return _decide(region, candidate)
    except RecursionError:  # not an answer about the claim, so nobody remembers it
        return ProofResult(False, verify.TOO_DEEP, region.id, region.digest, candidate)


def _decide(region, candidate):
    try:
        schema.validate(region.contract)
        words = in_words(candidate.claim)
        question = ("gate", region.deep(), json.dumps(words, sort_keys=True), verify.TIMEOUT_MS, verify.STRICT_SMT)
    except (schema.SchemaError, KeyError, TypeError, IndexError, ValueError, AttributeError):
        return _judge(region, candidate)  # which says what is wrong with it
    ruling = noundef_gate.judge(region.contract, candidate.claim)
    if not ruling.ok:
        return ProofResult(False, "undef and poison: " + "; ".join(ruling.refused[:3]), region.id, region.digest, candidate)
    # Once each: `mixers.decide` has asked the same question, for those who go to it directly.
    attach = lambda p: dataclasses.replace(p, requires=tuple(dict.fromkeys((*p.requires, *(n.text for n in ruling.requires))))) if p.proved and ruling.requires else p  # noqa: E731
    write = lambda p: [p.proved, p.reason, p.requires, p.queries, p.rewritten, p.summary]  # noqa: E731
    read = lambda x: ProofResult(x[0], x[1], region.id, region.digest, candidate, tuple(x[2]), *x[3:])  # noqa: E731
    keep = lambda p: verify.TOO_DEEP not in p.reason  # noqa: E731  how deep is too deep depends on who asks
    if not _here:
        return attach(proof_cache.answer(lambda: _judge(region, candidate), *question, write=write, read=read, keep=keep))
    if region.digest in _here:
        p, cache = _judge(region, candidate), proof_cache.current()
        if cache is not None and keep(p):
            cache.put({"is": write(p)}, *question)
        return attach(p)
    try:
        with verify.aside(BUDGET), here(None):
            return attach(proof_cache.answer(lambda: _judge(region, candidate), *question, write=write, read=read, keep=keep))
    except Hung:
        raise
    except TimeoutError:
        return ProofResult(False, "takes too long to prove", region.id, region.digest, candidate)


def _judge(region, candidate):
    theirs = claims.gate(type(candidate.claim))
    if theirs is not None:
        return theirs(region, candidate)
    c, stats = region.contract, []

    def result(proved, reason, requires=(), summary=None):
        requires = (*requires, *([FAST_PATH] if schema.guarded(c) else ()))
        return ProofResult(proved, reason, region.id, region.digest, candidate, tuple(requires),
                           sum(s.queries for s in stats), sum(s.rewritten for s in stats), summary or {})

    def problem(contract, checked, what):
        try:
            schema.validate(contract)
        except (schema.SchemaError, KeyError, TypeError, IndexError, ValueError) as e:
            return f"{what} is not valid: {e!r}"
        if not contract["contract_complete"]:
            return f"{what} is not complete"
        try:
            r = checked()
        except (KeyError, IndexError, ValueError, verify.Unsupported) as e:
            return f"{what} cannot be evaluated: {e!r}"
        stats.append(r.stats)
        return None if r.ok else f"{what} makes claims that are not proved: {'; '.join(r.problems[:3])}"

    why = problem(c, region.check, "the region")
    if why:
        return result(False, why)
    claim = candidate.claim
    if schema.has_float(c) and type(claim) in (SameAs, *WHOLE):
        return result(False, FLOAT)
    if schema.guarded(c) and type(claim) in (SameAs, Named):
        return result(False, "only the fast path is described, so nothing is known about the region as a whole")
    if type(claim) is SameAs:
        why = problem(claim.contract, lambda: verify.check_self(claim.contract), "the candidate")
        if why:
            return result(False, why)
        v = verify.replaces(c, claim.contract)
        stats.append(v.stats)
        return result(v.equivalent, v.reason)
    if type(claim) is Named:
        m = recognize.recognize(c, blackboard.attached(region))
        if m is None or (m.family, m.detail) != (claim.family, claim.detail):
            return result(False, "the loop is not proved to be that" + (f", it is {m.family} {m.detail}" if m else ""))
        stats.append(verify.Stats(queries=m.queries, rewritten=m.rewritten))
        return result(True, "proved", m.requires)
    known, requires = [], []
    for i, inner in claim.parts if type(claim) is cases.CompositionalLaw else ():
        child = dict(zip((j for j, e in enumerate(c["effects"]) if e["kind"] in schema.CALLS), region.children)).get(i)
        if child is None:
            return result(False, f"effect {i} runs no region with a contract")
        p = gate(child.settled(), Candidate(candidate.hack, inner))
        what = p.summary.get("property") or getattr(inner, "family", None)
        if not p.proved or p.summary.get("tier") == "shape" or type(inner) not in WHOLE:
            return result(False, f"effect {i}: {'not known in full' if p.proved else p.reason}")
        stats.append(verify.Stats(queries=p.queries, rewritten=p.rewritten))
        known.append({"effect": i, "region": child.id, "digest": p.digest, "says": type(inner).__name__, "tier": p.summary.get("tier", "identified"), "property": what})
        requires += [f"{child.id}: {x}" for x in p.requires]
    if type(claim) in laws.CHECKS:
        p = laws.check(c, claim)
        stats.append(p.stats)
        return result(p.ok, p.reason, (*p.requires, *requires), {**p.summary, "composed_of": known} if known else p.summary)
    return result(False, "unknown kind of claim")


class RegionHack(abc.ABC):
    name = ""
    one = False  # True: the first proof says it all, later candidates are only a second try
    whole = False  # True: what it says is about everything the region does
    last = False  # True: only asked if nobody before it could say everything
    purse = None  # ms for goals that stay open, see `Search.turn`. None: what a proof gets anyway
    floats = False  # True: has something to say about the integers of a region that also computes with floating point

    def __init_subclass__(cls, **options):
        super().__init_subclass__(**options)
        if "verify" in cls.__dict__:
            raise TypeError(f"{cls.__name__}: verify is the shared gate, a plug-in cannot replace it")

    @abc.abstractmethod
    def accepts(self, region):
        """Quick look at the shape. True does not promise anything."""

    @abc.abstractmethod
    def propose(self, region):
        """A Candidate, or None. May be wrong."""

    def propose_all(self, region):
        """All candidates, for a plug-in that can say more than one thing about a region."""
        candidate = self.propose(region)
        return [] if candidate is None else [candidate]

    def verify(self, region, candidate):
        return gate(region, candidate)


def prove(region, hacks=None):
    """First proof any plug-in gets through the gate, or None. Calls the gate itself, not the plug-in's
    `verify`, so a plug-in that found a way around the rule above gains nothing."""
    for h in hacks if hacks is not None else HACKS:
        candidate = h.propose(region) if region.usable and (h.floats or not region.has_float) and h.accepts(region) else None
        result = gate(region, candidate) if candidate is not None else None
        if result is not None and result.proved:
            return result
    return None


def ask(h, region, proofs, refused):
    """Everything one plug-in has to say about a region, through the gate and into the two lists. An error inside
    the plug-in ends its turn and is returned as text: it costs what it would have found, nothing else."""
    if region.has_float and not h.floats:
        return None
    if h.last and any(type(p.candidate.claim) in WHOLE and p.summary.get("tier") != "shape" for p in proofs):
        return None
    try:
        for candidate in h.propose_all(region) if h.accepts(region) else ():
            result = gate(region, candidate)
            (proofs if result.proved else refused).append(result)
            if result.proved and h.one:
                break
    except TimeoutError:  # the caller's clock
        raise
    except Exception as e:
        return f"{h.name}: {e!r}"
    return None


@contextlib.contextmanager
def _also_here(region, same):
    """If a search is about `region`, it is until the end of this about `same` as well: the same region, with what is known about its calls."""
    global _here
    old = _here
    if region.digest in old:
        _here = {*old, same.digest}
    try:
        yield
    finally:
        _here = old


LARGE_FLOAT = 1000  # nodes. In a larger region nothing was ever found out about floating point. The largest one that was explained has 640
_here = set()  # digests of the region that a `Search` is about, as it is and with fewer claims


@contextlib.contextmanager
def here(region):
    """Until the end of this, a search is about this region, or about none."""
    global _here
    old, _here = _here, set() if region is None else {region.digest}
    try:
        yield
    finally:
        _here = old


MODES = ("census", "compile")


def mode_of(mode=None):
    """"census": every plug-in is asked about every region. "compile": only what can end in faster code, as evis_contract.router sees it. If nobody
    says which, $EVIS_DISCOVERY_MODE does, and without that it is the census."""
    mode = mode or os.environ.get("EVIS_DISCOVERY_MODE") or "census"
    if mode not in MODES:
        raise ValueError(f"no such mode: {mode}")
    return mode


def useful(h, route):
    """Is a plug-in asked on this route? One that the router has never heard of always is."""
    wanted = None if route is None else router.wanted_hacks(route)
    return wanted is None or h.name in wanted or h.name not in router.ALL_LAYER1_PLUGINS


class Search:
    """All that the plug-ins have to say about one region. Each has BUDGET seconds of the counted clock (solvers.CLOCK) to itself.
    To be used with a fresh builder and inside `here(region)`. `mode` as in `mode_of`. In compile mode `route` says what is asked and why the rest
    is not, and `skipped_by_router` that no solver was asked anything, not even whether the contract is true."""

    def __init__(self, region, mode=None):
        self.asked, self.region, self.sound = region, None, False  # `region`: with the claims that are proved, see `settled`
        self.proofs, self.refused, self.over, self.errors = [], [], [], []
        self.mode, self.route, self.skipped_by_router = mode_of(mode), None, False
        self.apart = frozenset()  # `or disjoint` that hold anyway, see verify.Region

    def turn(self, name, fn, purse=None):
        """fn(), or None and True if that takes too long. `purse`: ms for goals that stay open, see `verify.prove`."""
        verify.builder().wasted = 0 if purse is None else max(0, verify.PURSE * verify.TIMEOUT_MS - purse)
        try:
            with CLOCK.within(BUDGET):
                return fn(), False
        except Hung:
            raise
        except TimeoutError:
            return None, True

    def settle(self, region):
        """`region.settled()`, worked out with the builder in use: what is proved on the way is needed again and again."""
        _here.add(region.digest)
        verify.settle(region.contract, check=functools.partial(verify.check_here, discharged_disjoint=self.apart) if self.apart else verify.check_here)
        out = region.settled()
        _here.add(out.digest)
        return out

    def begin(self):
        """A loop whose own check does not finish is tried once more without trip counts: that contract says less, and what is proved
        about it is true all the same."""
        r = self.asked
        if self.mode == "compile":
            bb = blackboard.attach_blackboard(r)
            self.route = router.route(bb, mode="compile")
            if not self.route.run_smt:
                self.region, self.skipped_by_router = r, True
                return False
            self.apart = bb.noundef.disjoint_or_discharged if bb.usable else frozenset()
        self.region, late = self.turn("check", lambda: self.settle(r))
        if late and r.is_loop:
            counts = [("count", i) for i in range(len(r.contract["trip"]["counted_exits"]))]
            self.region, _ = self.turn("check without counts", lambda: self.settle(r.weaker(verify._without(r.contract, counts))))
        self.sound = self.region is not None and self.region.check().ok
        if self.sound and self.route is not None:
            blackboard.attach_blackboard(self.region)  # claims that were not proved are gone from it, so it is another one
        return self.sound

    def ask(self, hacks, enough=lambda proofs: False):
        for h in hacks:
            if h.name == "float_laws" and len(self.region.contract["body"]["nodes"]) > LARGE_FLOAT or not useful(h, self.route):
                continue
            purse = h.purse if h.whole else laws.DEAD_MS  # if one condition cannot be settled in that time, hardly any after it can
            error, late = self.turn(h.name, lambda: ask(h, self.region, self.proofs, self.refused), purse)
            self.over += [h.name] if late else []
            self.errors += [error] if error else []
            if enough(self.proofs):
                return


def discover(region, hacks=None, mode=None):
    """Every proof every plug-in gets through the gate, about the region without the claims LLVM made and
    nobody could prove (`settled`). Returns (region the proofs are about, proofs). `mode` as in `mode_of`: in compile mode only plug-ins that the
    router has a use for, and nothing at all, not even the check, for a region that it skips."""
    if not region.usable:
        return region, []
    route = router.route(blackboard.attach_blackboard(region), mode="compile") if mode_of(mode) == "compile" else None
    if route is not None and not route.run_smt:
        return region, []
    region, proofs = region.settled(), []
    if region.check().ok:
        if route is not None:
            blackboard.attach_blackboard(region)
        for h in hacks if hacks is not None else everything():
            if not useful(h, route):
                continue
            error = ask(h, region, proofs, [])
            if error:
                print(f"{region.id}: error in plug-in {error}", file=sys.stderr)
    return region, proofs


# -- writing a contract by hand ------------------------------------------------------------------

class Sketch:
    """An acyclic contract with the signature of `region`, built from terms: the other side of SameAs.
    Covers arithmetic, constant tables, results and panics. It has no access to memory."""

    def __init__(self, region):
        self.args, self.id = region.contract["args"], region.id + ":sketch"
        self.nodes, self.seen, self.effects, self.ranges, self.globals = [], {}, [], [], []

    def node(self, op, w, *a, **more):
        key = (op, w, a, tuple(more.items()))
        if key not in self.seen:
            self.seen[key] = len(self.nodes)
            self.nodes.append({"op": op, "w": w, **({"a": list(a)} if a else {}), **more})
        return self.seen[key]

    def const(self, w, v):
        return self.node("const", w, v=str(v))

    def arg(self, i):
        return self.node("arg", self.args[i]["w"], x=i)

    def table(self, name, values, w, index):
        """values[index] as a term of w bits; `index` is a node narrow enough never to miss."""
        n, i = (w + 7) // 8, len(self.effects)
        data, g = b"".join(v.to_bytes(n, "little") for v in values), len(self.globals)
        self.globals.append({"name": f"{self.id}:{name}", "size": len(data), "align": 1, "bytes": data.hex(), "immutable": True, "definitive_initializer": True,
                             "global_mutable": False, "interposable": False, "externally_initialized": False, "thread_local": False})
        offset = self.node("mul", 64, self.node("zext", 64, index), self.const(64, n))
        address = self.node("add", 64, self.node("global", 64, x=g), offset)
        value = self.node("load", 8 * n, x=i)
        self.effects.append({"kind": "load", "ord": i, "block": 0, "inst": i, "guard": self.const(1, 1), "volatile": False, "atomic": False, "addr": address,
                             "value": value, "bytes": n, "align": 1, "object": -1, "object_offset": offset, "global": g})
        self.ranges.append({"kind": "lut", "is_affine": False, "extent_proved": True, "offset_lo": 0, "offset_hi": len(data)})
        return value if w == 8 * n else self.node("trunc", w, value)

    def contract(self, values, panics=None):
        """Returns `values`, or panics when the node `panics` is 1."""
        n = len(self.effects)
        done = list(range(n))
        always = self.const(1, 1)
        exits = [{"from_block": 0, "to_block": None, "target_kind": "return", "ord": n, "effects_before": done, "values": list(values),
                  "cond": always if panics is None else self.node("not", 1, panics)}]
        if panics is not None:
            exits.append({"from_block": 0, "to_block": 1, "target_kind": "noreturn_panic", "noreturn_callee": "panic", "effects_on_the_way": False,
                          "cond": panics, "ord": n + 1, "effects_before": done, "live_outs": []})
        roles = [["load", "load", e["value"]] for e in self.effects] + [["ret", "return"]]
        return {"schema": schema.REGION, "kind": "acyclic_function", "contract_complete": True, "unaccounted": [],
                "metadata": {"region_id": self.id, "function": self.id, "demangled": self.id, "module": "", "header": "#0", "instructions": n + 1, "inlined_inner_loops": []},
                "args": self.args, "effects": self.effects, "footprint": {"ranges": self.ranges, "dependences": []}, "exits": exits, "returns": [0],
                "accounting": {"instructions": n + 1, "roles": roles}, "objects": [], "globals": self.globals,
                "body": {"nodes": self.nodes, "no_poison_facts": [], "assumes": [], "entry_conditions": [], "opaque": []}}


# -- plug-ins ------------------------------------------------------------------------------------

class SmallTable(RegionHack):
    """A function without loops that never touches memory and whose arguments have at most 10 bits in all
    is a table. Runs it on every input, then has the table proved. Hex digits, character classes, case
    conversion, small state machines: whatever branches and bit tricks the source uses, this is what
    they compute."""
    name = "small_table"
    BITS = 10

    def accepts(self, region):
        if region.is_loop or region.guarded or any(r["kind"] != "lut" for _, r in region.effects):
            return False
        return all(a["w"] and not a["ptr"] for a in region.args) and 0 < sum(a["w"] for a in region.args) <= self.BITS

    def propose(self, region):
        widths = [a["w"] for a in region.args]
        rows = []
        for i in range(1 << sum(widths)):
            args = []
            for w in widths:
                args.append(i & verify.mask(w))
                i >>= w
            try:
                rows.append(region.run(args, {}))
            except (verify.Unsupported, KeyError):
                return None
        shapes = [region.contract["body"]["nodes"][n]["w"] for n in region.contract["exits"][region.contract["returns"][0]]["values"]]
        if not shapes or max(shapes) > 128 or all(r is None for r in rows):
            return None
        s = Sketch(region)
        index = s.arg(0)
        for i in range(1, len(widths)):
            wide = sum(widths[:i + 1])
            index = s.node("or", wide, s.node("zext", wide, index), s.node("shl", wide, s.node("zext", wide, s.arg(i)), s.const(wide, sum(widths[:i]))))
        # An undefined result (the payload of None) shows up as None and may become anything, say 0.
        columns = [[r[j] or 0 if r is not None else 0 for r in rows] for j in range(len(shapes))]
        out = [s.const(w, col[0]) if len(set(col)) == 1 else s.table(f"column{j}", col, w, index) for j, (w, col) in enumerate(zip(shapes, columns))]
        panics = [int(r is None) for r in rows]
        stop = s.table("panics", panics, 1, index) if any(panics) else None
        note = {"results": [recognize.show_set(col) if w == 1 else f"{len(set(col))} values" for w, col in zip(shapes, columns)], "panics_on": recognize.show_set(panics)}
        return Candidate(self.name, SameAs(s.contract(out, stop)), note)


class Families(RegionHack):
    """The loop families of recognize.py: CRC, limb arithmetic, byte scan, count and map, copy."""
    name = "loop_family"
    whole = True

    def accepts(self, region):
        return region.is_loop and region.complete and recognize.plausible(region.contract)

    def propose(self, region):
        for _, _, m in recognize.guess(region.contract, blackboard.attached(region)):
            return Candidate(self.name, Named(m.family, m.detail))
        return None


HACKS = (SmallTable(), Families())


def about_all():
    """The plug-ins that explain a region as a whole, from those that say most and take least time to those that say least and take most.
    Those marked `last` are not asked any more once somebody has explained it."""
    from pare_contract import acyclic_hacks, algebra, branches, float_laws, mixers, varlen
    vars(float_laws).update(COUNTED)  # it has limits of its own, see solvers.py
    return (*HACKS, algebra.LoopAlgebra(), acyclic_hacks.StraightLine(), *mixers.PLUGINS, *float_laws.PLUGINS, branches.Branches(), branches.Composed(), *varlen.PLUGINS)


def about_parts():
    """The plug-ins that say something about single expressions and conditions. They are always asked."""
    from pare_contract import acyclic_hacks, isa_cover
    return acyclic_hacks.BranchlessCodec(), isa_cover.ISACover(), acyclic_hacks.DeadGuardElim()


def everything():
    return (*about_all(), *about_parts())


def main(argv):
    from pare_contract import scan
    use = scan.wanted(True if "--use-scan" in argv else False if "--no-scan" in argv else None)
    for path in (a for a in argv if a not in ("--use-scan", "--no-scan")):
        with tempfile.TemporaryDirectory(prefix="pare-scan-") as d:
            seen = scan.scan([path], f"{d}/scan_results.jsonl", sure="--use-scan" in argv) if use else {}
        for r in regions.load(path):
            r.scan = seen.get(r.digest)
            for p in discover(r)[1]:
                what = p.candidate.claim.detail if type(p.candidate.claim) is Named else p.summary or p.candidate.note
                print(r.name, r.metadata.get("source", r.metadata["header"]), p.candidate.hack, what, *p.requires, f"solver goals {p.queries}, rewritten {p.rewritten}")


if __name__ == "__main__":
    main(sys.argv[1:])

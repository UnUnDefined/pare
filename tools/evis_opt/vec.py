"""Candidates of the vector engine: loops as vectors and the copy kernel, formulas of pixels, guards of C loops.

    vec.candidates(contracts, survey, workers) -> [OptCandidate]

    <survey>/vec/*.json, *.ll       tools/pare_opt_x86_ext/planner.py    vec_lanes, vec_copy
                                    .../strided_planner.py               vec_lanes, for turns with gaps
    <survey>/reduce/*.json, *.ll    .../reduce_planner.py                vec_lanes with "reductions"
    <survey>/vec/coldexit/*.json    .../coldexit_planner.py              vec_lanes with "cold"
    <survey>/vec/dynout/*.json      .../dynout_planner.py                vec_lanes with "dynout"
    <survey>/pixel.jsonl            tools/pare_opt_pixel/planner.py      vec_pixel
    <survey>/clang_guard/*.json     tools/pare_clang/apart_guard.py      apart_guard

A turn of <survey>/vec may have a function in it, in place of the call. Then the contract of the loop has its instructions, or `inside` follows the call
into the contract of the function. Either way the evidence names it, under `callees`.

The planners prove, `adapters` puts what they say into the words of the arbiter, and nothing is proved here. What is missing in the survey is
left out. If a survey belongs to another plugin, its planner raises SystemExit, and that goes on to whoever called.
"""
import contextlib
import dataclasses
import functools
import hashlib
import importlib
import json
import signal
import tempfile
from pathlib import Path

from evis_contract import summaries
from evis_opt import _context, adapters
from evis_opt.types import CostVector, LoopFacts, OptCandidate


def candidates(contracts, survey, workers=1):
    ctx, survey, workers = _context.load(contracts), Path(survey), max(1, workers)
    with tempfile.TemporaryDirectory(prefix="evis-vec-") as d:
        return [*later(ctx, survey, [*lanes(ctx, survey, Path(d), workers), *reductions(ctx, survey, workers)], workers), *pixels(ctx, survey, Path(d), workers), *guards(ctx, survey, Path(d), workers)]


def lanes(ctx, survey, out, workers):
    """A turn whose elements lie apart is for `strided_planner`, any other for `planner`. Both would take some of them, and no loop is lowered twice."""
    from pare_opt_x86_ext import strided_proofs, turns
    where, names, hooks, gaps, texts = survey / "vec", [], {}, set(), {}
    for f in _context.files(where):
        m = json.loads(f.read_text(encoding="utf-8"))
        hook = m.get("hook") or _context.EARLY
        apart = {k for k, t in m.get("turns", {}).items() if t.get("text") and not t.get("copy") and strided_proofs.sparse(turns.Turn(t["text"]))}
        for x in m.get("loops", ()):
            at = x["function"], hook, x["header"]
            hooks.setdefault((x["function"], m["functions"].get(x["function"]), x["header"]), set()).add(hook)
            has_blocks = "turn" in x and any(isinstance(b, dict) for b in (m.get("turns", {}).get(x["turn"]) or {}).get("blocks", ()))
            if "turn" in x and (has_blocks or ctx.permits("vec", *at)):
                names.append(at)
                if x["turn"] in apart:
                    gaps.add((x["function"], x["header"], x["turn"]))
                texts.setdefault((x["function"], x["header"]), set()).add((m["turns"].get(x["turn"]) or {}).get("text"))
    if not names:
        return []

    def work(missing):
        from pare_opt_x86_ext import planner, proofs, strided_planner
        proofs.JOBS = workers
        left, once, evidence = {(function, header) for function, _, header in missing}, {}, {}
        for one, sparse in ((strided_planner, True), (planner, False)) if gaps else ((planner, False),):
            wanted = lambda x, sparse=sparse: (x["function"], x["header"]) in left and ((x["function"], x["header"], x.get("turn")) in gaps) == sparse  # noqa: E731
            there = {at for at in left if (at in {g[:2] for g in gaps}) == sparse}
            for entries, proofs_ in with_functions(ctx, one, where, workers, there, texts, wanted):
                evidence.update(proofs_)
                for e in hooked(entries, hooks):
                    once.setdefault((e["function"], e["hook"], e["header"]), e)
        return _context.by_loop(once.values(), evidence)

    from pare_opt_x86_ext import kernels
    entries, evidence = _context.together(_context.remembered("evis-opt-vec", lambda: _context.depends(ctx, where), names, work, cache_missing=True))
    kernels.write_plan(out / "vec.json", entries)
    (out / "vec.proofs.json").write_text(json.dumps({"entries": evidence, "loops": []}))
    return adapters.from_x86_ext(out / "vec.json", ctx.loops)


def hooked(entries, hooks):
    """The entries, each with the place in the pipeline where its loop was seen. `hooks`: (function, fingerprint, header) -> those places. A planner
    that does not say it has looked at the fingerprint, and the same one at two places is the same code twice."""
    return [{**e, "hook": h} for e in entries for h in ([e["hook"]] if e.get("hook") else sorted(hooks.get((e["function"], e["ir"], e["header"]), {_context.EARLY})))]


# -- turns that run a function -------------------------------------------------------------------------------------------------

NARROWER = 8, 4  # turns at once, where the best number is not proved


def packs(turn):
    """Does a turn store results of arithmetic next to each other, sixteen bytes of them or more? In a function that does this LLVM makes vectors out of a
    single turn (its SLP pass, which runs long after the survey), and the steps of the turn say too much about how long that takes."""
    from pare_opt_x86_ext import strided_proofs, turns
    parts = [[(off, off + turn.nodes[n]["w"] // 8) for off, n in out["elements"] if turn.nodes[n]["op"] in turns.ARITHMETIC] for out in turn.d["outs"]]
    return any(hi - lo >= 16 for some in parts for lo, hi in strided_proofs.joined(some))


def with_functions(ctx, one, where, workers, there, texts, only):
    """[(entries, evidence)] of `one.make`, for `planner` or `strided_planner`. `there`: {(function, header)} of the loops that it is asked about, and `texts`
    has the texts of their turns. What is proved of a loop that runs functions is proved here the same way, except for four things:

      a call                is followed into the contract of the function, see `inside`
      fewer turns at once   are tried if the best number is not proved. A turn with a whole function in it needs many registers, and a wide block then more
                            stack than its proof knows
      numbers               may be compared as numbers in a block with gaps as well, see `one_proof`
      what pays             is what pays for `planner.width`, but if `packs` holds for the turn the block must need a third of its steps. Timed on two loops:
                            the inverse of a 2x2 matrix (13 for 20) was slower than the call, 0.8x to 0.9x, and that of a 4x4 matrix (56 for 178) 1.1x"""
    from pare_opt_x86_ext import turns
    at, calling = lambda x: (x["function"], x["header"]), {}  # noqa: E731
    for c in ctx.regions:
        k = c["metadata"].get("function"), c["metadata"].get("header_block")
        if c["kind"] == "loop" and k in there and c["contract_complete"] and (c["metadata"].get("inlined_calls") or any(e["kind"] == "fn_call" for e in c["effects"])):
            calling[k] = c  # of two with one name none is used: the planners want a single one

    def run(some, force=None):
        entries, evidence, rows = one.make(ctx.contracts, where, workers=workers, only=lambda x: at(x) in some and only(x), force=force, **_context.knowing(one.make, ctx))
        return entries, evidence, {at(r): r for r in rows}

    def pays(r):
        return (3 if at(r) in packed else 2 if r["forks"] else 1.5) * r["cost"] <= r["steps"] and r["steps"] - r["cost"] >= 4

    out = []
    if rest := there - set(calling):
        out.append(run(rest)[:2])
    if not calling:
        return out
    packed = {k for k in calling if any(t and packs(turns.Turn(t)) for t in texts.get(k, ()))}
    with following(ctx, calling.values()):
        some, left = set(calling), {}
        for force in (None, *NARROWER):
            if force is not None and not (some := {k for k, n in left.items() if n > force}):
                continue
            entries, evidence, rows = run(some, force)
            good = {k for k, r in rows.items() if not r["why"] and pays(r)}
            out.append(named([e for e in entries if at(e) in good], evidence, calling))
            left = {k: n for k, n in left.items() if k not in good} | ({k: r["lanes"] for k, r in rows.items() if r["why"].startswith("not proved")} if force is None else {})
    return out


def named(entries, evidence, calling):
    """The same, and the evidence says which functions are in the turns: `callees`, each with the digest of the contract that has its instructions"""
    out, said = [], {}
    for e in entries:
        x, c = evidence[e["proof"]], calling.get((e["function"], e["header"]))
        if c is not None:
            some = [{"function": y["callee"], "digest": x["turn_proof"]["contract"], "in": "the contract of the loop"} for y in c["metadata"].get("inlined_calls", ())]
            some = list({y["function"]: y for y in [*x["turn_proof"].get("callees", ()), *some]}.values())
            if some:
                x = {**x, "callees": some}
                e = {**e, "proof": hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()}
        out.append(e)
        said[e["proof"]] = x
    return out, said


@contextlib.contextmanager
def instead(module, **values):
    """Other values for names of a module, for a while"""
    before = {k: getattr(module, k) for k in values}
    try:
        for k, v in values.items():
            setattr(module, k, v)
        yield
    finally:
        for k, v in before.items():
            setattr(module, k, v)


def whole(contract):
    return hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()


@contextlib.contextmanager
def following(ctx, contracts):
    """Until the end of this, the planners check turns of these loops with `inside`, wherever something is called, and blocks with gaps with `one_proof`"""
    from pare_opt_x86_ext import planner, strided_planner
    known = {whole(c): ctx.region(c) for c in contracts if any(e["kind"] == "fn_call" for e in c["effects"])}
    with instead(planner, one_turn=functools.partial(one_turn, known)), instead(strided_planner, one_proof=one_proof):
        yield


def one_proof(job):
    """`strided_planner.one_proof`. A block that is not what the turns are bit for bit may still be the same numbers, with another NaN for a NaN. `proofs.block`
    asks for that first if nobody looks at the bits, and `strided_proofs.block` never does. All its other questions, about gaps and about what is read and
    written, are asked again along with it. Runs in a process of its own.

    The lemma that x * y is y * x needs an order of the operands. `turns.OnZ3` takes the smaller number first, which is a choice for the solver, and in the
    inverse of a matrix a dozen of these are inside of each other. Here it is the order of the terms. By the same lemma that is as good, and two sides that
    do the same then are the same term. Where the solvers cannot see that two operands are equal, less is proved and never more."""
    import z3
    from pare_opt_x86_ext import machine, proofs, strided_planner, strided_proofs, turns
    said, (kind, args) = strided_planner.one_proof(job), job
    if kind != "block" or said["proved"]:
        return said
    text, spec, code = args
    turn = turns.Turn(text)
    if not any(n["op"] in turns.ARITHMETIC for n in turn.nodes) or turns.turn_observes_nan_payload(turn):
        return said
    fp = {"nan": "any NaN for a NaN", "lemmas": []}
    about, on, alive = {"code": hashlib.sha256(code).hexdigest(), "lanes": spec["lanes"], "fp": fp}, machine.Z3, []

    def call(name, w, args, product=False):
        if not on.loose or name not in turns.COMMUTE:
            return turns.OnZ3.call(on, name, w, args, product)
        x, y, *rest = map(z3.simplify, args)
        alive.append((x, y))  # the number of a term is given away again once nobody has the term
        if not x.eq(y):
            on.lemmas.add(turns.COMMUTES[name])
        if x.get_id() > y.get_id():
            x, y = y, x
        on.loose = False  # then it leaves the order alone
        try:
            return turns.OnZ3.call(on, name, w, [x, y, *rest], product)
        finally:
            on.loose = True

    def queries():
        mine = strided_proofs._private
        mine.I, on.call = strided_proofs._instrumented(turn, spec["lanes"]), call
        try:
            with on.being(True):
                out = mine._block_queries(turn, spec, code)
                fp["lemmas"] = sorted(on.lemmas)
                return out
        finally:
            mine.I = strided_proofs.I
            del on.call
    try:
        again = proofs.remembered(f"strided block of numbers {spec['name']}", [text, spec, about["code"]],
                                  lambda: proofs.solver.conclude(spec["name"], queries, about, budget_ms=proofs.BUDGET_MS), (*strided_proofs.HERE, Path(machine.__file__), Path(__file__)))
    except (proofs.solver.Reject, ValueError, KeyError, IndexError):
        return said
    return again if again["proved"] else said


def one_turn(known, job):
    """`planner.one_turn`, for a loop that may be one of `known`: {`whole` of a contract: RegionContract}. Runs in a process of its own."""
    from pare_opt_x86_ext import machine, planner, proofs
    region = known.get(whole(job[0]))
    if region is None:
        return planner.one_turn(job)
    about = [_context._hashed([*planner.files(), Path(__file__)]), job, region.deep(), summaries.fingerprint({f"{r.id}\0{n}": s for r in (region, *region.below()) for n, s in r.child_summaries.items()})]
    path = machine.OUT / "proofs" / f"turn-{hashlib.sha256(json.dumps(about, sort_keys=True).encode()).hexdigest()[:32]}"
    if (said := proofs.reread(path)) is not None:
        return said, None
    facts, why = inside(region, *job)
    if facts:
        proofs.publish(path, json.dumps(facts))
    return facts, why


def why_not(region, name):
    """Why the turn may not go on in this function, or None. `summary_verify.vouch` believes no word of a summary: the digest, what the function writes,
    that it comes back and does not panic, and that its contract and all below hold, is worked out again. A result that is not initialized is refused."""
    from evis_contract import summary_verify
    from pare_alive2 import noundef_gate
    x = summary_verify.vouch(region, name)
    if x is None:
        return "a function that nobody can vouch for"
    c, s = x.child.contract, x.summary
    if c["kind"] != "acyclic_function" or any(e["kind"] in ("fn_call", "loop_call") for e in c["effects"]):
        return "a function that runs something itself"
    if s.can_panic or not s.bounded or sorted(c["returns"]) != list(range(len(c["exits"]))):
        return "a function that may not come back"
    if -1 in s.writes_args:
        return "a function that writes to memory it was not given"
    return None if noundef_gate.judge(c).ok else "a function whose result may be undefined"


def inside(region, contract, about, text):
    """(evidence, None) or (None, why not), as `planner.check`. The contract of a function runs where it is called, on the memory of the turn and on what
    the caller passes, and both solvers are asked about the whole turn. So nothing has to be summed up. What the function takes for granted on entry
    is not used. Operations on numbers stay in their order, because the blackboard of the loop does not see whether the function looks at bits of a NaN."""
    from evis_contract import summary_verify
    from pare_contract import schema, verify
    from pare_opt_x86_ext import machine, planner
    as_memory = lambda c: dict(c, footprint=dict(c["footprint"], ranges=[dict(r, kind="opaque_addr") if r["kind"] == "lut" else r for r in c["footprint"]["ranges"]]))  # noqa: E731

    class Under:
        """The memory of a function that is called if `guard` holds"""

        def __init__(self, b, memory, guard):
            self.b, self.memory, self.guard = b, memory, guard

        def __getattr__(self, name):
            def run(*a):
                at = 2 if name == "compare" else 0  # that is where the guard stands
                got = getattr(self.memory, name)(*a[:at], self.b.and_(self.guard, a[at]), *a[at + 1:])
                return self if got is self.memory else got
            return run

    class Following(planner.Loop):
        def _call(self, i, e, guard, args, calls, k, memory):
            if e["kind"] != "fn_call" or e["callee"] not in functions:
                return super()._call(i, e, guard, args, calls, k, memory)
            b, when = self.b, f"{i}@{k.id}"
            f = planner.Loop(as_memory(functions[e["callee"]].contract), b, self.on)
            f.tag, f.args = f"in{when}.", dict(enumerate(args))
            done = f.step([], k, Under(b, memory, guard))
            self.learned += [b.implies(guard, x) for x in done.facts]
            for n in schema.results(e):
                calls[self.nodes[n]["op"], self.nodes[n]["x"]] = b.sym(f"{self.nodes[n]['op']}{self.nodes[n]['x']}:{when}", self.nodes[n]["w"])
            for n, v in zip(e["returns"], verify._returns(f, done)[1], strict=True):
                at = self.nodes[n]["op"], self.nodes[n]["x"]
                calls[at] = b.ite(guard, v, calls[at])
            return memory

        def step(self, phis, k, memory):
            self.learned, short, self.c = [], self.c, self.all
            try:
                done = super().step(phis, k, memory)
            finally:
                self.c = short
            done.facts += self.learned
            return done

    class Check(planner.Check):
        def __init__(self, *a):
            super().__init__(*a)
            loop = self.loop
            loop.__class__, loop.all = Following, loop.c  # `run` refuses every call that it finds in the contract, and `step` still sees them all
            loop.c = dict(loop.c, effects=[e for e in loop.c["effects"] if e["kind"] != "fn_call" or e["callee"] not in functions])

    machine.quiet()
    signal.signal(signal.SIGALRM, planner._late)
    signal.setitimer(signal.ITIMER_REAL, planner.SECONDS)
    try:
        if region.contract != contract or not region.usable:
            raise planner.No("the contract is not complete")
        functions = {}
        for name in dict.fromkeys(e["callee"] for e in contract["effects"] if e["kind"] == "fn_call"):
            if why := why_not(region, name):
                raise planner.No(f"a turn calls {why}")
            functions[name] = summary_verify.vouch(region, name).child
        with verify.one_builder(), instead(planner, numbers_only=lambda *_: False):
            facts = Check(contract, about, text).run()
        r = region.settled()
        if problems := r.check().problems:
            raise planner.No("the contract does not hold: " + "; ".join(problems[:2]))
        return {**facts, "region": r.id, "contract": r.digest, "callees": [{"function": f.contract["metadata"]["function"], "digest": f.deep(), "in": "its own contract"} for f in functions.values()]}, None
    except planner.No as e:
        return None, str(e)
    except TimeoutError:
        return None, f"not decided in {planner.SECONDS} s"
    except (verify.Unsupported, KeyError, ValueError, IndexError) as e:
        return None, f"error {e!r}"
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


# -- the other planners ----------------------------------------------------------------------------------------------------------

def reductions(ctx, survey, workers):
    where, names = survey / "reduce", []
    for f in _context.files(where):
        m = json.loads(f.read_text(encoding="utf-8"))
        hook = m.get("hook") or _context.EARLY
        for x in m.get("loops", ()):
            if "turn" not in x or not x.get("reductions"):
                continue
            at = x["function"], hook, x["header"]
            if any(isinstance(b, dict) for b in m["turns"][x.get("samples", x["turn"])]["blocks"]) or ctx.permits("vec", *at):
                names.append(at)
    if not names:
        return []

    def work(missing):
        from pare_opt_x86_ext import proofs, reduce_planner
        proofs.JOBS = workers
        left, found = {(function, header) for function, _, header in missing}, {}
        for c in reduce_planner.make(ctx.contracts, survey, workers=workers, only=lambda x: (x["function"], x["header"]) in left, **_context.knowing(reduce_planner.make, ctx))[0]:
            found.setdefault((c.function, c.plan_hook, c.header_block), []).append(dataclasses.asdict(c))
        return found

    found = _context.remembered("evis-opt-reduce", lambda: _context.depends(ctx, where), names, work, cache_missing=True)
    return [candidate(x) for at in sorted(found) for x in found[at]]


def later(ctx, survey, others, workers):
    """The candidates so far, and those of Wave G: turns that leave through a cold exit, and what is stored at a place that the data moves"""
    cold = surveyed_by(ctx, survey, "coldexit", "pare_opt_x86_ext.coldexit_planner", workers)
    moved = surveyed_by(ctx, survey, "dynout", "pare_opt_x86_ext.dynout_planner", workers)
    if cold:
        from pare_opt_x86_ext import coldexit_planner
        others = coldexit_planner.merged(others, cold)
    return [*others, *moved]


def surveyed_by(ctx, survey, family, planner, workers):
    """What one of these planners finds. Each has a folder of its own, which only a plugin with that pass writes: under the one of the engine, as the
    reports of WG-2 and WG-3 have it, or next to that, where `reduce` is."""
    where, names = next((d for d in (survey / "vec" / family, survey / family) if d.is_dir()), survey / family), []
    for f in _context.files(where):
        m = json.loads(f.read_text(encoding="utf-8"))
        hook = m.get("hook") or _context.EARLY
        names += [at for x in m.get("loops", ()) if "turn" in x and ctx.permits(family, *(at := (x["function"], hook, x["header"])))]
    if not names:
        return []

    def work(missing):
        from pare_opt_x86_ext import proofs
        make = importlib.import_module(planner).make
        proofs.JOBS = workers
        left, found = {(function, header) for function, _, header in missing}, {}
        for c in make(ctx.contracts, where.parent, workers=workers, only=lambda x: (x["function"], x["header"]) in left, **_context.knowing(make, ctx))[0]:
            found.setdefault((c.function, c.plan_hook, c.header_block), []).append(dataclasses.asdict(c))
        return found

    found = _context.remembered(f"evis-opt-{family}", lambda: _context.depends(ctx, where), names, work, cache_missing=True)
    return getattr(adapters, f"from_{family}")([candidate(x) for at in sorted(found) for x in found[at]], ctx.loops)


def candidate(x):
    """The OptCandidate that `dataclasses.asdict` was given, from JSON"""
    loop = x["loop"] and LoopFacts(**{**x["loop"], "parents": tuple(x["loop"]["parents"])})
    return OptCandidate(**{**x, "cost": x["cost"] and CostVector(**x["cost"]), "loop": loop})


def pixels(ctx, survey, out, workers):
    rows = [r for r in _context.rows(survey / "pixel.jsonl") if r.get("formula")]
    if not rows:
        return []
    prints, kept = _context.fp_index(survey), []
    for r in rows:
        if isinstance(r.get("header"), int):
            hook = r.get("hook") or _context.EARLY
            if not ctx.permits("pixel", r["function"], hook, r["header"]):
                continue
            r = {**r, "hook": hook, "ir": r.get("ir") or prints.get((r["function"], hook))}
            if not r["ir"] or "module" not in r:  # then the kernel is found by its formula, wherever that is
                r.pop("header")
        kept.append(r)
    if not kept:
        return []
    from pare_opt_pixel import planner
    with _context.environment(EVIS_WORKERS=workers):  # it asks for them there. It also keeps its own proofs
        planner.make([r["formula"] for r in kept], out / "pixel.json")
    (out / "pixel.jsonl").write_text("".join(json.dumps(r) + "\n" for r in kept))
    return adapters.from_pixel(out / "pixel.json", survey=out / "pixel.jsonl", loops=ctx.loops, measured=False)


def guards(ctx, survey, out, workers):
    """Only C has these, and the router is not asked: it takes every region for one of Rust, which needs no guard."""
    found = []
    for draft in _context.files(survey / "clang_guard"):
        d = json.loads(draft.read_text(encoding="utf-8"))
        if not d.get("loops"):
            continue

        def work(missing, d=d):
            from pare_clang import apart_guard
            some = out / "some.draft.json"
            some.write_text(json.dumps({**d, "loops": [x for x in d["loops"] if (x["id"],) in missing]}))
            good, _ = apart_guard.make(some, ctx.contracts, out / "some.json")
            return {(x["id"],): [x, good[x["id"]]] for x in json.loads((out / "some.json").read_text())["loops"]}

        known = _context.remembered("evis-opt-guard", lambda draft=draft: _context.depends(ctx, draft), [(x["id"],) for x in d["loops"]], work)
        if known:
            from pare_clang import apart_guard
            plan = out / f"guard{len(found)}.json"
            apart_guard.write_plan(plan, d["module"], [x for x, _ in known.values()])
            found += [dataclasses.replace(c, evidence=known[(c.params["id"],)][1]) for c in adapters.from_clang_guard(plan, draft)]
    return found

"""Candidates of the vector engine: loops as vectors and the copy kernel, formulas of pixels, guards of C loops.

    vec.candidates(contracts, survey, workers) -> [OptCandidate]

    <survey>/vec/*.json, *.ll       tools/pare_opt_x86_ext/planner.py    vec_lanes, vec_copy
                                    .../strided_planner.py               vec_lanes, for turns with gaps
    <survey>/reduce/*.json, *.ll    .../reduce_planner.py                vec_lanes with "reductions"
    <survey>/pixel.jsonl            tools/pare_opt_pixel/planner.py      vec_pixel
    <survey>/clang_guard/*.json     tools/pare_clang/apart_guard.py      apart_guard

The planners prove, `adapters` puts what they say into the words of the arbiter, and nothing is proved here. What is missing in the survey is
left out. If a survey belongs to another plugin, its planner raises SystemExit, and that goes on to whoever called.
"""
import dataclasses
import json
import tempfile
from pathlib import Path

from evis_opt import _context, adapters
from evis_opt.types import CostVector, LoopFacts, OptCandidate


def candidates(contracts, survey, workers=1):
    ctx, survey, workers = _context.load(contracts), Path(survey), max(1, workers)
    with tempfile.TemporaryDirectory(prefix="evis-vec-") as d:
        return [*lanes(ctx, survey, Path(d), workers), *reductions(ctx, survey, workers), *pixels(ctx, survey, Path(d), workers), *guards(ctx, survey, Path(d), workers)]


def lanes(ctx, survey, out, workers):
    """A turn whose elements lie apart is for `strided_planner`, any other for `planner`. Both would take some of them, and no loop is lowered twice."""
    from pare_opt_x86_ext import strided_proofs, turns
    where, names, hooks, gaps = survey / "vec", [], {}, set()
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
    if not names:
        return []

    def work(missing):
        from pare_opt_x86_ext import planner, proofs, strided_planner
        proofs.JOBS = workers
        left, once, evidence = {(function, header) for function, _, header in missing}, {}, {}
        for one, sparse in ((strided_planner, True), (planner, False)) if gaps else ((planner, False),):
            wanted = lambda x, sparse=sparse: (x["function"], x["header"]) in left and ((x["function"], x["header"], x.get("turn")) in gaps) == sparse  # noqa: E731
            entries, proofs_, _ = one.make(ctx.contracts, where, workers=workers, only=wanted)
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
        for c in reduce_planner.make(ctx.contracts, survey, workers=workers, only=lambda x: (x["function"], x["header"]) in left)[0]:
            found.setdefault((c.function, c.plan_hook, c.header_block), []).append(dataclasses.asdict(c))
        return found

    found = _context.remembered("evis-opt-reduce", lambda: _context.depends(ctx, where), names, work, cache_missing=True)
    return [candidate(x) for at in sorted(found) for x in found[at]]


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

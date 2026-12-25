"""Candidates of the sequential engine: scans, big numbers, hex, Adler, CRC, runs of parsers, and pushes without the call that makes room.

    seq.candidates(contracts, survey, workers) -> [OptCandidate]

    <survey>/seq/*.json             tools/pare_opt_x86/planner.py        seq_scan, seq_limbs, seq_hex_*, seq_adler4, seq_crc*
    <survey>/parsers/*.json         tools/pare_opt_parsers/plan.py       seq_parser_run
    <survey>/seq/*.json             .../varint_planner.py                seq_varint_decode, from the part "varint" that a plugin with that pass writes
    <survey>/subset_scan.jsonl      tools/pare_opt_parsers/subset_scan.py  seq_subset_scan
    <survey>/bitbuf.jsonl           tools/pare_opt_x86/bitbuf_planner.py seq_bitbuf_refill
    <survey>/vec_prefix.jsonl       tools/pare_opt_vec/proofs.py         seq_vec_prefix

Proofs of IR kernels check machine code emitted by the selected libevis.so.
"""
import concurrent.futures
import dataclasses
import hashlib
import json
import tempfile
from pathlib import Path

from evis_opt import _context, adapters, arbiter
from evis_opt.types import PLACES, CostVector, OptCandidate
from evis_opt.vec import candidate, hooked, refusal_stage

PLACES.setdefault(("evis_seq", "bitbuf_refill"), ("stage2_lowering", "seq", "seq_bitbuf_refill"))  # until types.py has this line itself
# A single JSONL survey enables Depends.of, including contract and callee
# digests, IR renumbering and the target-reader safety check. Bitbuf keeps
# complete candidates and validates the same plugin kernels as seq.
_context.READS["bitbuf.jsonl"] = ("seq",)
_context.LOADS_PLUGIN.add("bitbuf.jsonl")
_context.CHECKS_DIGEST.add("bitbuf.jsonl")
_context.MAKES_COSTS.add("bitbuf.jsonl")
_context.READS["bitclosed.jsonl"] = ("seq",)
_context.LOADS_PLUGIN.add("bitclosed.jsonl")
_context.CHECKS_DIGEST.add("bitclosed.jsonl")
_context.MAKES_COSTS.add("bitclosed.jsonl")

TURNS = 16  # fewer pushes than this do not go through the vector copy


def candidates(contracts, survey, workers=1):
    ctx, survey, workers = _context.load(contracts), Path(survey), max(1, workers)
    with tempfile.TemporaryDirectory(prefix="evis-seq-") as d:
        return [*kernels(ctx, survey, Path(d), workers), *parsers(ctx, survey, Path(d), workers), *varints(ctx, survey, workers), *subsets(ctx, survey, workers), *bitbufs(ctx, survey, workers),
                *bitcloseds(ctx, survey, workers), *prefixes(ctx, survey, workers)]


def loops_of(ctx, family, where):
    """(loops that are worth a question, (function, fingerprint, header) -> hooks) for a folder of surveys"""
    seen, listed, hooks = set(), None, {}
    for f in _context.files(where):
        m = _context.read(f)
        hook = m.get("hook") or _context.EARLY
        for name, x in m["functions"].items():
            seen.add((name, hook))
            if isinstance(x, dict):  # this survey says which loops it could take
                listed = listed or set()
                listed |= {(name, hook, y["header"]) for y in x["loops"]}
                for y in x["loops"]:
                    hooks.setdefault((name, x["ir"], y["header"]), set()).add(hook)
    slots = {_context.slot_of(c) for c in ctx.regions if c["kind"] == "loop"}
    return [s for s in sorted(slots) if s[:2] in seen and (listed is None or s in listed) and ctx.permits(family, *s)], hooks


def unrolled_slots(where):
    """{(function, hook, header or block): (module, rows)} for the unrolled rows of big numbers in a survey. A block that is in no loop stands for itself: the
    router knows only loops, and so does everybody who asks for contracts of loops. These rows are asked for because the plugin has seen them."""
    out = {}
    for f in _context.files(where):
        m = _context.read(f)
        hook = m.get("hook") or _context.EARLY
        for name, rows in (m.get("unrolled_limbs") or {}).items():
            for x in rows:
                out.setdefault((name, hook, x["header"] if x["header"] >= 0 else x["block"]), (m.get("module", ""), []))[1].append(x)
    return out


def refusal(at, module, why, family, width, source="", origin="planner"):
    """A line of `planner_refusals` in the record of the arbiter, with the keys that vec.py writes"""
    return dict(family=family, hook=at[1], module=module, function=at[0], header=at[2], source=source, width=width, stage=refusal_stage({"why": why}), reason=why, origin=origin)


def kernels(ctx, survey, out, workers):
    where = survey / "seq"
    names, _ = loops_of(ctx, "seq", where)
    unrolled, refused = unrolled_slots(where), {}
    names = [*names, *(at for at in sorted(unrolled) if at not in set(names))]
    if not names:
        return []

    def work(missing):
        from pare_opt_x86 import planner, proofs
        proofs.JOBS, left, log = workers, set(missing), []
        entries, evidence, _ = planner.make(ctx.contracts, where, workers=workers, only=lambda c: _context.slot_of(c) in left, log=log, **_context.knowing(planner.make, ctx))
        made = _context.by_loop(entries, evidence)
        for x in log:
            at = x["function"], x["hook"] or _context.EARLY, x["header"]
            refused.setdefault(at, []).append(refusal(at, x["module"], x["why"], x["family"], x["width"], x["source"]))
        for at in [at for at, some in made.items() if any(x.get("by_shape") for _, x in some)]:
            del made[at]
            refused[at] = [refusal(at, unrolled[at][0], "the contract does not say where values were made, so the rows are proved only by their shape", "limbs_unrolled", None)]
        for at in left & unrolled.keys() - made.keys() - refused.keys():  # nobody took these rows, and nobody said a word: that is how dead wiring looks
            refused[at] = [refusal(at, unrolled[at][0], "the planner has not looked at rows that the plugin found", "limbs_unrolled", None)]
        return made

    from pare_opt_x86 import kernels as texts
    entries, evidence = _context.together(_context.remembered("evis-opt-seq", lambda: _context.depends(ctx, where), names, work, cache_missing=True, refusals=refused))
    texts.write_plan(out / "seq.json", entries)
    (out / "seq.proofs.json").write_text(json.dumps(evidence))
    made = adapters.from_x86(out / "seq.json", ctx.loops)
    say([x for at in names for x in refused.get(at, ())] + [x for c in made if c.kind == "limbs" for x in dear(c, unrolled)])
    return made


def dear(c, unrolled):
    """What the arbiter will have against the price of a kernel for big numbers, in the words of its gates. It writes that down for each decision, but `planner_refusals` is where
    people look for what became of a loop."""
    bad = [g for g in arbiter.gates(c) if not g.passed]
    if bad:
        module = c.module or unrolled.get((c.function, c.plan_hook, c.header_block), ("",))[0]
        yield {**refusal((c.function, c.plan_hook, c.header_block), module, "; ".join(f"{g.name}: {g.says}" for g in bad), "limbs_unrolled" if c.params.get("unrolled") else "limbs",
                         c.params.get("limbs") or None, c.evidence.get("source", "")), "stage": "price_rejected"}


def say(rows):
    """Hands lines over to the record of the arbiter. The engine for vectors, which is asked before this one, has made a new log. If it was not asked, there may be none."""
    if rows:
        log = arbiter.pending_log.get()
        if log is None:
            arbiter.pending_log.set(log := arbiter.PlannerLog())
        log.refusals.extend(rows)


def parsers(ctx, survey, out, workers):
    where = survey / "parsers"
    names, hooks = loops_of(ctx, "parsers", where)
    if not names:
        return []
    # EVIS_PARSER_BITS=1 (else 0): also 64 turns at a time for loops with a few bits of state, `seq_parser_bits`. 11 to 17 times as fast on whole buffers, but the real
    # parsers of the corpus call such loops for short texts and got slower: docs/wave_d04_parser_skip_report.md
    bits = _context.switch("EVIS_PARSER_BITS", False)

    def work(missing):
        from pare_opt_parsers import plan, proofs
        proofs.JOBS, left = workers, set(missing)
        entries, evidence, _ = plan.make(ctx.contracts, where, workers=workers, only=lambda c: _context.slot_of(c) in left, blocks=bits, **_context.knowing(plan.make, ctx))
        return _context.by_loop(hooked(entries, hooks), evidence)

    from pare_opt_parsers import kernels as texts
    entries, evidence = _context.together(_context.remembered("evis-opt-parsers" + "-bits" * bits, lambda: _context.depends(ctx, where), names, work, cache_missing=True))
    texts.write_plan(out / "parsers.json", entries)
    (out / "parsers.proofs.json").write_text(json.dumps(evidence))
    return adapters.from_parsers(out / "parsers.json", ctx.loops)


# -- Wave G ---------------------------------------------------------------------------------------------------------------------

def varints(ctx, survey, workers):
    """Numbers of seven bits per byte. Where they are read by a loop inside of another one, the survey names the outer one, and so does the router."""
    names = []
    for f in _context.files(survey / "seq"):
        m = _context.read(f)
        hook = m.get("hook") or _context.EARLY
        names += [at for name, some in m.get("varint", {}).items() for x in some if not x.get("why") and ctx.permits("varint", *(at := (name, hook, x["header"])))]

    def make(left):
        from pare_opt_x86 import proofs, varint_planner
        proofs.JOBS, functions = workers, {f for f, *_ in left}
        found = varint_planner.make(ctx.contracts, survey / "seq", workers=workers, only=lambda f: f in functions, **_context.knowing(varint_planner.make, ctx))[0]
        return [c for c in found if (c.function, c.plan_hook, c.header_block) in left]
    return wave_g(ctx, "varint", "varint_decode", names, make, survey / "seq")


def subsets(ctx, survey, workers):
    """Runs of bytes that a turn only counts, or counts and copies. A row has no hook, so a loop is asked for if it is worth it at any of them."""
    names = [at for r in _context.rows(survey / "subset_scan.jsonl") for at in ctx.routes if (at[0], at[2]) == (r["function"], r["header"]) and ctx.permits("subset_scan", *at)]

    def make(left):
        from pare_opt_parsers import subset_scan
        return subset_scan.make(ctx.contracts, survey, workers=workers, only=lambda c: _context.slot_of(c) in left, **_context.knowing(subset_scan.make, ctx))[0]
    return wave_g(ctx, "subset_scan", "subset_scan", names, make, survey / "subset_scan.jsonl")


def bitbufs(ctx, survey, workers):
    """Buffers of 64 bits that a loop fills up byte by byte. The router does not know this family, so it is not asked, except whether a proof is possible at all."""
    if not any(not r.get("why") for r in _context.rows(survey / "bitbuf.jsonl")):
        return []
    from pare_opt_x86 import bitbuf_planner, proofs

    # Join only the module/function/IR -> hook binding that the planner
    # consumes. This also validates the kernel digest on a warm hit.
    rows = bitbuf_planner.surveyed(survey)
    prints = _context.fp_index(survey) if rows else {}
    names = [(name, hook, r["header"]) for hook, _, name, ir, r in rows
             if not r.get("why") and prints.get((name, hook)) == ir and not ctx.refused(name, hook, r["header"])]
    if not names:
        return []

    def make(left):
        proofs.JOBS, functions = workers, {f for f, *_ in left}
        found = bitbuf_planner.make(ctx.contracts, survey, workers=workers, only=lambda f: f in functions)[0]
        return [c for c in found if (c.function, c.plan_hook, c.header_block) in left]

    # A row has no hook of its own. Keep the resolved hooks in the key so
    # swapping two modules' bindings cannot reuse the wrong loop.
    with tempfile.TemporaryDirectory(prefix="evis-bitbuf-") as d:
        inputs = Path(d) / "bitbuf.jsonl"
        inputs.write_text("".join(json.dumps({**r, "hook": hook}, sort_keys=True) + "\n" for hook, _, _, _, r in rows))
        return wave_g(ctx, "bitbuf", "bitbuf_refill", names, make, inputs,
                      ready=lambda made, loops: adapters._ready(made, "evis_seq", "bitbuf_refill", ("loads", "form", "goal", "offset", "kernel", "min"), loops))


def bitcloseds(ctx, survey, workers):
    """Closed-form bit-manipulation loops (`pdep`/`tzcnt` select and `lzcnt`/`tzcnt` unary prefix)."""
    if not any(not r.get("why") for r in _context.rows(survey / "bitclosed.jsonl")):
        return []
    from pare_opt_x86 import bitclosed_planner, proofs

    rows = bitclosed_planner.surveyed(survey)
    prints = _context.fp_index(survey) if rows else {}
    names = [(name, hook, r["header"]) for hook, _, name, ir, r in rows
             if not r.get("why") and prints.get((name, hook)) == ir and not ctx.refused(name, hook, r["header"])]
    if not names:
        return []

    def make(left):
        proofs.JOBS, functions = workers, {f for f, *_ in left}
        found = bitclosed_planner.make(ctx.contracts, survey, workers=workers, only=lambda f: f in functions)[0]
        return [c for c in found if (c.function, c.plan_hook, c.header_block) in left]

    with tempfile.TemporaryDirectory(prefix="evis-bitclosed-") as d:
        inputs = Path(d) / "bitclosed.jsonl"
        inputs.write_text("".join(json.dumps({**r, "hook": hook}, sort_keys=True) + "\n" for hook, _, _, _, r in rows))
        return wave_g(ctx, "bitclosed", "bitclosed", names, make, inputs,
                      ready=lambda made, loops: adapters._ready(made, "evis_seq", "bitclosed", ("form", "width", "kernel"), loops))


def wave_g(ctx, family, kind, names, make, *seen, ready=None):
    """The candidates of one planner, from the cache if it was asked before. `ready`: makes them into what the arbiter wants, if adapters.py has no function for it"""
    if not names:
        return []
    if ("evis_seq", kind) not in PLACES:  # all those proofs, and nowhere to write them down
        _context.note(f"seq_{kind}: evis.plan.v1 has no place for it, {len(set(names))} loops are left out")
        return []

    def work(missing):
        found = {}
        for c in make(set(missing)):
            found.setdefault((c.function, c.plan_hook, c.header_block), []).append(dataclasses.asdict(c))
        return found
    found = _context.remembered(f"evis-opt-{family}", lambda: _context.depends(ctx, *(p for p in seen if p.exists())), names, work, cache_missing=True)
    return (ready or getattr(adapters, f"from_{family}"))([candidate(x) for at in sorted(found) for x in found[at]], ctx.loops)


# -- pushes ---------------------------------------------------------------------------------------------------------------------

def _wrong(part):
    """What is wrong with every n-th claim of tools/pare_opt_vec/proofs.py. Runs in a process of its own."""
    from pare_opt_vec import proofs
    i, n = part
    return [why for q in (proofs.claims() + proofs.spoiled())[i::n] if (why := proofs.check(q))]


def lemmas(workers):
    """The claims behind seq_vec_prefix, for all numbers. They take a minute, and once they are proved nobody asks again. Raises if one fails."""
    def about():
        from evis_cache import config
        from pare_opt_vec import proofs
        return hashlib.sha256(Path(proofs.__file__).read_bytes() + config.solver_fingerprint().encode()).hexdigest()

    def work(_):
        parts = [(i, workers) for i in range(workers)]
        if workers == 1:
            bad = _wrong(parts[0])
        else:
            with concurrent.futures.ProcessPoolExecutor(workers) as pool:
                bad = [x for xs in pool.map(_wrong, parts) for x in xs]
        if bad:
            raise SystemExit("seq_vec_prefix is not proved: " + "; ".join(bad)[:2000])
        return {("all",): about()}
    return _context.remembered("evis-opt-prefix-lemmas", about, [("all",)], work)[("all",)]


def prefixes(ctx, survey, workers):
    rows = [r for r in _context.rows(survey / "vec_prefix.jsonl") if r.get("vector") and not r.get("why")]
    rows = [r for r in rows if (ctx.permits("vec_prefix", r["function"], r["hook"], r["header"]) if r.get("hook") else ctx.anywhere("vec_prefix", r["function"], r["header"]))]
    if not rows:
        return []
    prints, out, lost, proved = _context.fp_index(survey), [], 0, None
    from pare_opt_vec import proofs
    for r in rows:
        hooks = [r["hook"]] if r.get("hook") else [h for f, h in prints if f == r["function"]]
        ir = r.get("ir") or (prints.get((r["function"], hooks[0])) if len(hooks) == 1 else None)
        if not ir or not hooks:  # seen at both places of the pipeline, and the row does not say which one it means
            lost += 1
            continue
        if any(not proofs.covers(f) for f in r["forms"]) or any(not _range(proofs, x) for x in r["ranges"]):
            _context.note(f"seq_vec_prefix: a test in {r['function']} is not among the claims that are proved")
            continue
        proved = proved or lemmas(workers)  # once, and only if a loop needs them
        out.append(_prefix(ctx, r, hooks[0], ir, proved))
    if lost:
        _context.note(f"seq_vec_prefix: {lost} loops are left out, no survey has the fingerprint of their functions")
    return out


def _range(proofs, x):
    return x["way"] in ("up", "down") and 0 <= x["stride"] <= proofs.MAX_STRIDE and 0 < x["span"] <= 1 << 22  # as in `from_log` there


def _prefix(ctx, r, hook, ir, proved):
    """`bits`: the widest vector in the copy that LLVM made. `size`: instructions of a turn. How many turns fit into one vector follows from the
    longest step through memory. These numbers rank, they were not measured."""
    at = r["function"], hook, r["header"]
    lanes = max(1, r["bits"] // 8 // max([1, *(x["stride"] for x in r["ranges"])]))
    entry = adapters.GUARD + 10 + 3 * r["checks"] + 2 * r["slots"]  # a division for the room, the overlap tests, the header of the buffer
    cost = CostVector(ctx.loops.scalar(*at, max(3, r["size"] / 2)), r["size"] / lanes, entry, 0, adapters._enough(TURNS, entry), adapters.BYTES_PER_INSTRUCTION * (r["size"] + entry), False)
    contract = ctx.loops.contract(*at)
    evidence = {k: r[k] for k in ("growth", "bits", "size", "slots", "checks", "outputs", "convention", "forms", "ranges", "calls") if k in r} | {"lemmas": proved, "module": r["module"]}
    proof = hashlib.sha256(json.dumps([*at, ir, evidence], sort_keys=True).encode()).hexdigest()
    region = contract["metadata"]["region_id"] if contract else f"{r['function']}#L{r['header']}"
    return OptCandidate("evis_seq", "vec_prefix", r["module"], r["function"], adapters._HOOK[hook], ir, r["header"], region, "", {"min": cost.min_turns}, cost, proof, evidence, ctx.loops.facts(*at, data_exit=False))

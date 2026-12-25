"""Candidates of the vector engine: loops as vectors and the copy kernel, formulas of pixels, guards of C loops.

    vec.candidates(contracts, survey, workers) -> [OptCandidate]

    <survey>/vec/*.json, *.ll       tools/pare_opt_x86_ext/planner.py    vec_lanes, vec_copy
                                    .../strided_planner.py               vec_lanes, for turns with gaps
    <survey>/reduce/*.json, *.ll    .../reduce_planner.py                vec_lanes with "reductions"
    <survey>/vec/coldexit/*.json    .../coldexit_planner.py              vec_lanes with "cold"
    <survey>/vec/dynout/*.json      .../dynout_planner.py                vec_lanes with "dynout", see `moving` for what is on
    <survey>/vec/walker/*.json      .../walker_planner.py                vec_lanes with "walker", for loops that none of these takes, see `walked`
    <survey>/pixel.jsonl            tools/pare_opt_pixel/planner.py      vec_pixel
    <survey>/clang_guard/*.json     tools/pare_clang/apart_guard.py      apart_guard

A turn of <survey>/vec may have a function in it, in place of the call. Then the contract of the loop has its instructions, or `inside` follows the call
into the contract of the function. Either way the evidence names it, under `callees`.

The planners prove, `adapters` puts what they say into the words of the arbiter, and nothing is proved here. What is missing in the survey is
left out. If a survey belongs to another plugin, its planner raises SystemExit, and that goes on to whoever called.
"""
import collections
import dataclasses
import functools
import hashlib
import importlib
import json
import re
import signal
import tempfile
from pathlib import Path

from evis_contract import summaries
from evis_opt import _context, adapters, arbiter
from evis_opt.types import CostVector, LoopFacts, OptCandidate


def candidates(contracts, survey, workers=1):
    arbiter.pending_log.set(None)
    ctx = dataclasses.replace(_context.load(contracts), diagnostics=arbiter.PlannerLog())
    survey, workers = Path(survey), max(1, workers)
    with tempfile.TemporaryDirectory(prefix="evis-vec-") as d:
        found = [*later(ctx, survey, [*lanes(ctx, survey, Path(d), workers), *reductions(ctx, survey, workers)], workers), *pixels(ctx, survey, Path(d), workers), *guards(ctx, survey, Path(d), workers)]
    arbiter.pending_log.set(ctx.diagnostics)
    return found


_SAT_TOKEN = re.compile(r"(?<![a-z0-9_.-])sat(?![a-z0-9_-]|\.[a-z0-9_])")
_REFUTED_WORD = re.compile(r"(?<!\bnot\s)\brefuted\b|(?<!\bno\s)(?<!\bwithout\s)\bcounterexample\b")
_UNKNOWN_VERDICT = re.compile(
    r"(?:bitwuzla|z3)\s*[:=]\s*['\"]?unknown['\"]?"
    r"|\(\s*['\"]?(?:unknown|unsat)['\"]?\s*,\s*['\"]?unknown['\"]?\s*\)"
    r"|\(\s*['\"]?unknown['\"]?\s*,\s*['\"]?(?:unknown|unsat)['\"]?\s*\)"
)
_SOLVER_FIELDS = (
    "bitwuzla", "z3", "bitwuzla_status", "z3_status", "bz_res", "z3_res",
    "status", "statuses", "solver_status", "solver_statuses", "answers", "verdicts", "solvers", "failed",
)


def _verdict_has(value, target):
    """True if a structured solver verdict field contains `target` ('sat' or 'unknown')."""
    if isinstance(value, str):
        return value.strip().lower() == target
    if isinstance(value, dict):
        return any(_verdict_has(v, target) for v in value.values())
    if isinstance(value, (list, tuple, set)):
        return any(_verdict_has(v, target) for v in value)
    return False


def _solver_records(row, failed):
    out = [row]
    if isinstance(row.get("details"), dict):
        out.append(row["details"])
    if isinstance(row.get("turn_proof"), dict):
        out.append(row["turn_proof"])
    for p in failed:
        out.append(p)
        if isinstance(p.get("details"), dict):
            out.append(p["details"])
    return out


def _has_sat(records, texts):
    """True whenever ANY solver returned `sat` (counterexample found), taking precedence over timeout/unknown."""
    for d in records:
        if d.get("sat") is True or d.get("refuted") is True or bool(d.get("counterexample")):
            return True
        if any(k in d and _verdict_has(d[k], "sat") for k in _SOLVER_FIELDS):
            return True
    return any(_SAT_TOKEN.search(text) or _REFUTED_WORD.search(text) for text in texts)


def _has_timeout(records, texts):
    """True strictly for genuine solver budget expiry / `unknown` (called only when zero `sat` was seen)."""
    if any(d.get("timeout") for d in records):
        return True
    if any(k in d and _verdict_has(d[k], "unknown") for d in records for k in _SOLVER_FIELDS):
        return True
    return any(
        any(s in text for s in ("timeout", "timed out", "not decided in", "proof exceeded", "budget exceeded", "budget exhausted"))
        or bool(_UNKNOWN_VERDICT.search(text))
        for text in texts
    )


def refusal_stage(row):
    """Classify the planner's first failure. Keep its wording separately, including details of the obligation."""
    why = row["why"].lower()
    failed = [p for p in row.get("proofs", ()) if isinstance(p, dict) and not p.get("proved")]
    records = _solver_records(row, failed)
    texts = [why, *(str(p.get("why", "")).lower() for p in failed)]
    if _has_sat(records, texts):
        return "refuted"
    if _has_timeout(records, texts):
        return "timeout"
    if any(s in why for s in ("wd-01", "wd01", "undef or poison", "undef and poison", "may be undefined", "noundef")):
        return "wd01_vetoed"
    if "llvm vectoriz" in why or "llvm_vectorized" in why:
        return "llvm_vectorized"
    # Only the ordinary planner uses "not cheaper: <lowering errors>" for a turn with no blocks.
    if why.startswith(("no block", "missing block", "unlowered", "not cheaper:", "the survey has lost", "the survey has no list of blocks", "the survey has no text", "the survey has a malformed block")):
        return "no_block"
    if why.startswith(("not cheaper", "only moves or fills", "margin", "steady", "price", "cost model")):
        return "price_rejected"
    if why == "no single contract":
        return "no_contract"
    if "only with " in why:
        return "disabled"
    if why.startswith("the plugin:"):
        return "plugin_refused"
    if "turn_proof" in row or failed or why.startswith(("not proved", "proof failed", "the turn is not proved")) or "obligation" in why or "equivalence" in why:
        return "proof_failed"
    return "planner_refused"


class _Refusals:
    """Join planner rows to their survey sites without changing the planner's (function, header) selection."""

    def __init__(self):
        self.sites = collections.defaultdict(list)
        self.rows = {}
        self.skipped = []

    def site(self, m, x):
        at = x["function"], m.get("hook") or _context.EARLY, x["header"]
        self.sites[x["function"], x["header"]].append((at, m.get("module", ""), x.get("turn"), x.get("source", "")))
        return at

    def veto(self, family, m, x, why):
        self.skipped.append(dict(family=family, hook=m.get("hook") or _context.EARLY, module=m.get("module", ""),
                                 function=x["function"], header=x["header"], source=x.get("source", ""), width=None,
                                 stage=refusal_stage({"why": why}), reason=why, origin="router"))

    def capture(self, family, missing, rows, force=None):
        # kernels.survey and _context.files both visit modules in filename order. Count successes too:
        # two modules can have identical turns but different verdicts. Start over for each forced width.
        seen = collections.Counter()
        for r in rows:
            key = r["function"], r["header"]
            sites = self.sites[key]
            if len(sites) > 1:
                sites = [s for s in sites if ("turn" not in r or s[2] == r["turn"]) and (not r.get("source") or s[3] == r["source"])
                         and (not r.get("hook") or s[0][1] == r["hook"]) and (not r.get("module") or s[1] == r["module"])]
            if not sites:
                continue
            match = (*key, r.get("turn"), str(r.get("source")), r.get("hook"), r.get("module"))
            at, module, _, source = sites[seen[match] % len(sites)]
            seen[match] += 1
            if r.get("why") and at in missing:
                self.rows.setdefault(at, []).append(dict(family=family, hook=at[1], module=r.get("module") or module,
                                                         function=at[0], header=at[2], source=r.get("source") or source,
                                                         width=r.get("lanes", r.get("width", force)), stage=refusal_stage(r),
                                                         reason=r["why"], origin="planner"))

    def all_rows(self):
        return self.skipped + [r for at in sorted(self.rows) for r in self.rows[at]]

    def remembered(self, ctx, kind, where, names, work):
        found = _context.remembered(kind, lambda: _context.depends(ctx, where), names, work, cache_missing=True, refusals=self.rows) if names else {}
        if ctx.diagnostics is not None:
            ctx.diagnostics.refusals.extend(self.all_rows())
        return found


def lanes(ctx, survey, out, workers):
    """A turn whose elements lie apart is for `strided_planner`, any other for `planner`. Both would take some of them, and no loop is lowered twice."""
    from pare_opt_x86_ext import strided_proofs, turns
    where, names, hooks, gaps, texts = survey / "vec", [], {}, set(), {}
    log = _Refusals()
    for f in _context.files(where):
        m = json.loads(f.read_text(encoding="utf-8"))
        hook = m.get("hook") or _context.EARLY
        apart = {k for k, t in m.get("turns", {}).items() if t.get("text") and not t.get("copy") and strided_proofs.sparse(turns.Turn(t["text"]))}
        for x in m.get("loops", ()):
            at = log.site(m, x)
            ir = m["functions"].get(x["function"])
            hooks.setdefault((x["function"], ir, x["header"]), set()).add(hook)
            has_blocks = "turn" in x and any(isinstance(b, dict) for b in (m.get("turns", {}).get(x["turn"]) or {}).get("blocks", ()))
            if "turn" in x and (has_blocks and not ctx.refused(*at) or ctx.permits("vec", *at)):
                names.append(at)
                if ctx.diagnostics is not None:
                    ctx.diagnostics.modules.setdefault((at, ir, x["turn"]), m.get("module", ""))
                if x["turn"] in apart:
                    gaps.add((x["function"], x["header"], x["turn"]))
                texts.setdefault((x["function"], x["header"]), set()).add((m["turns"].get(x["turn"]) or {}).get("text"))
            elif "turn" in x and ctx.refused(*at):
                log.veto("strided" if x["turn"] in apart else "ordinary", m, x, "a promise about a value that may be undefined")

    def work(missing):
        from pare_opt_x86_ext import planner, proofs, strided_planner
        proofs.JOBS = workers
        left, once, evidence = {(function, header) for function, _, header in missing}, {}, {}
        for one, sparse in ((strided_planner, True), (planner, False)) if gaps else ((planner, False),):
            wanted = lambda x, sparse=sparse: (x["function"], x["header"]) in left and ((x["function"], x["header"], x.get("turn")) in gaps) == sparse  # noqa: E731
            there = {at for at in left if (at in {g[:2] for g in gaps}) == sparse}
            capture = functools.partial(log.capture, "strided" if sparse else "ordinary", set(missing))
            for entries, proofs_ in with_functions(ctx, one, where, workers, there, texts, wanted, capture):
                evidence.update(proofs_)
                for e in hooked(entries, hooks):
                    once.setdefault((e["function"], e["hook"], e["header"]), e)
        return _context.by_loop(once.values(), evidence)

    found = log.remembered(ctx, "evis-opt-vec", where, names, work)
    if not names:
        return []
    from pare_opt_x86_ext import kernels
    entries, evidence = _context.together(found)
    kernels.write_plan(out / "vec.json", entries)
    (out / "vec.proofs.json").write_text(json.dumps({"entries": evidence, "loops": log.all_rows()}))
    return adapters.from_x86_ext(out / "vec.json", ctx.loops)


def hooked(entries, hooks):
    """The entries, each with the place in the pipeline where its loop was seen. `hooks`: (function, fingerprint, header) -> those places. A planner
    that does not say it has looked at the fingerprint, and the same one at two places is the same code twice."""
    return [{**e, "hook": h} for e in entries for h in ([e["hook"]] if e.get("hook") else sorted(hooks.get((e["function"], e["ir"], e["header"]), {_context.EARLY})))]


# -- turns that run a function -------------------------------------------------------------------------------------------------

NARROWER = 8, 4  # turns at once, where the best number is not proved


PACK = 2  # uops that bring the operands of a vector together: a broadcast, a shuffle
FREE = {"const", "sym", "turn", "phi", "ext", "zext"}  # nodes of a turn that are no instruction, or a part of another one


def packs(turn):
    """The vectors that LLVM makes out of a single turn, each as a list of the nodes that it stores: results of arithmetic next to each other, 32 bytes of them
    or else 16. Its SLP pass does that, long after the survey, and mostly in functions that are nothing but such a turn."""
    from pare_opt_x86_ext import turns
    out = []
    for some in turn.d["outs"]:
        runs = []  # elements of one width that touch
        for off, n in sorted(some["elements"]):
            x = turn.nodes[n]
            if x["op"] in turns.ARITHMETIC:
                if not runs or runs[-1][:2] != [off, x["w"]]:
                    runs.append([off, x["w"], []])
                runs[-1][0] += x["w"] // 8
                runs[-1][2].append(n)
        for _, w, run in runs:
            for lanes in (256 // w, 128 // w):
                while lanes > 1 and len(run) >= lanes:
                    out.append(run[:lanes])
                    run = run[lanes:]
    return out


def after_slp(turn, others=()):
    """Uops of a turn once LLVM has made `packs` of it, or None if there are none. Counted are loads, stores and what is done with the numbers, and two for the loop. Addresses are a
    part of the instruction that uses them. In a pack all lanes cost as much as the longest one, and `PACK` besides. What several lanes need stays as it is.

    `others`: nodes that a turn does something else with than to store them, as those of the walker do: it asks, adds up or moves a cursor. LLVM makes no vectors of that, so each costs
    what it is made of and one uop more.

    With this and `adapters.SPILL` the ratio of `adapters.block_cost` is 1.4 times what was timed, for the three functions that were (WG-5, 16 to 1000 turns at a time):

      inverse of a 2x2 matrix, f64    16 uops against 13.6   1.18 / 1.4 = 0.84x   timed 0.78 to 0.92
      inverse of a 4x4 matrix, f64   102 uops against 65.7   1.55 / 1.4 = 1.11x   timed 1.07 to 1.15
      product of 4x4 matrices, f32    48 uops against 102    0.47 / 1.4 = 0.34x   timed 0.21 to 0.45

    So a block that needs two thirds of the uops, which is what `planner.width` asks for, is just about faster. Two numbers were fitted to three functions, and that is not much."""
    from pare_opt_x86_ext import turns
    nodes, vectors = turn.nodes, packs(turn)
    if not vectors:
        return None

    def made_of(n):
        """The nodes of a value, down to what is loaded"""
        seen, todo = set(), [n]
        while todo:
            if (i := todo.pop()) not in seen:
                seen.add(i)
                todo += () if nodes[i]["op"] == "load" else nodes[i]["a"]
        return seen
    stored = [n for some in turn.d["outs"] for _, n in some["elements"]]
    trees = [made_of(n) for n in (*stored, *others)]
    everything = {i for t in trees for i in t if nodes[i]["op"] not in FREE}
    users = collections.Counter(i for t in trees for i in t if nodes[i]["op"] in turns.ARITHMETIC)
    total = len(everything) + len(trees) + 2
    for some in vectors:
        own = [1 + sum(users[i] == 1 for i in made_of(n)) for n in some]  # and its store
        total += max(own) + PACK - sum(own)
    return total


def stack_ops(code):
    """Instructions of a block that read or write the stack. Registers that it saves for its caller do not count: that is gone once it stands in the loop"""
    import iced_x86 as iced
    from pare_opt_x86_ext import machine
    full, info = iced.RegisterExt.full_register, machine._INFO
    return sum(any(full(m.base) == iced.Register.RSP for m in info.info(i).used_memory()) for i in machine.decode(code) if i.mnemonic not in (machine.M.PUSH, machine.M.POP))


def runs_functions(contract):
    """Does the contract of this loop say anything about a function? For these loops, and no others, a block has to be worth it by `besides` and `worth`"""
    return bool(contract["metadata"].get("inlined_calls") or any(e["kind"] == "fn_call" for e in contract.get("effects", ())))


def besides(contract, callees, spill, slp):
    """What there is to know about the costs of such a loop besides steps and instructions, as fields of `CostVector` and arguments of `adapters.block_cost`: what a block keeps on the
    stack (`stack_ops`), and what LLVM makes of the function by itself (`after_slp`). The latter only where the block really has a function in it, one that the contract has inlined
    or one of `callees`. A call that no turn makes is not in there, and says nothing about the loop."""
    inside = contract["metadata"].get("inlined_calls") or callees
    return {**({"spill_ops": spill} if spill else {}), **({"slp_uops": slp} if slp is not None and inside else {})}


def worth(scalar, kernel, forks=0):
    """The bar of `planner.width`, for the two numbers of `adapters.block_cost`"""
    return scalar >= (2 if forks else 1.5) * kernel and scalar - kernel >= 4


def with_functions(ctx, one, where, workers, there, texts, only, capture=None):
    """[(entries, evidence)] of `one.make`, for `planner` or `strided_planner`. `there`: {(function, header)} of the loops that it is asked about, and `texts`
    has the texts of their turns. What is proved of a loop that runs functions is proved here the same way, except for three things:

      a call                is followed into the contract of the function, see `inside`
      fewer turns at once   are tried if the best number is not proved. A turn with a whole function in it needs many registers, and a wide block then more
                            stack than its proof knows
      what pays             is what pays for `planner.width`, but with the numbers of `adapters.block_cost`: the stack counts, and so does what LLVM makes of the function by
                            itself, see `besides`. `walker_planner.width` asks for the same"""
    from pare_opt_x86_ext import turns
    at, calling = lambda x: (x["function"], x["header"]), {}  # noqa: E731
    for c in ctx.regions:
        k = c["metadata"].get("function"), c["metadata"].get("header_block")
        if c["kind"] == "loop" and k in there and c["contract_complete"] and runs_functions(c):
            calling[k] = c  # of two with one name none is used: the planners want a single one

    def run(some, force=None, **more):
        return one.make(ctx.contracts, where, workers=workers, only=lambda x: at(x) in some and only(x), force=force, **more, **_context.knowing(one.make, ctx))

    def numbers(r):
        """What the evidence says besides, for `adapters.from_x86_ext`"""
        return besides(calling[at(r)], r["turn_proof"].get("callees"), spills.get((*at(r), r["lanes"]), 0), packed.get(at(r)))

    def pays(r):
        return worth(*adapters.block_cost(r["steps"], r["cost"], r["lanes"], **numbers(r)), r["forks"])

    out = []
    if rest := there - set(calling):
        entries, evidence, rows = run(rest)
        if capture:
            capture(rows)
        out.append((entries, evidence))
    if not calling:
        return out
    packed = {k: min(some) for k in calling if (some := [n for t in texts.get(k, ()) if t and (n := after_slp(turns.Turn(t))) is not None])}
    spills = stacks(where, calling)
    follow = functools.partial(one_turn, {whole(c): ctx.region(c) for c in calling.values() if any(e["kind"] == "fn_call" for e in c["effects"])})
    some, left = set(calling), {}
    for force in (None, *NARROWER):
        if force is not None and not (some := {k for k, n in left.items() if n > force}):
            continue
        entries, evidence, attempts = run(some, force, turn_of=follow)
        rows = {at(r): r for r in attempts}
        good = {k for k, r in rows.items() if not r["why"] and pays(r)}
        if capture:
            # Only the last row per key was priced. Never annotate the planner's evidence in place.
            declined = {id(r) for k, r in rows.items() if not r["why"] and k not in good}
            capture(({**r, "why": "not cheaper after accounting for calls, spills and SLP"} if id(r) in declined else r for r in attempts), force)
        out.append(named([e for e in entries if at(e) in good], evidence, calling, {k: numbers(rows[k]) for k in good}))
        left = {k: n for k, n in left.items() if k not in good} | ({k: r["lanes"] for k, r in rows.items() if r["why"].startswith("not proved")} if force is None else {})
    return out


def stacks(where, loops):
    """{(function, header, turns at once): `stack_ops` of that block}, for these loops. Of two modules with the same loop the larger number"""
    from pare_opt_x86_ext import kernels, machine
    out = {}
    for m in kernels.survey(where) if where else ():
        some = {(x["function"], x["header"]): m["turns"][x["turn"]] for x in m["loops"] if "turn" in x and (x["function"], x["header"]) in loops}
        blocks = [(*k, b["lanes"], b["name"]) for k, t in some.items() for b in t["blocks"] if isinstance(b, dict)]
        codes = machine.compiled(m["blocks"], [name for *_, name in blocks]) if blocks else {}
        for *k, name in blocks:
            try:
                out[tuple(k)] = max(stack_ops(codes[name]), out.get(tuple(k), 0))
            except ValueError:  # a block with a branch or a call, which the planner does not take either
                continue
    return out


def named(entries, evidence, calling, numbers=None):
    """The same, and the evidence says which functions are in the turns: `callees`, each with the digest of the contract that has its instructions. `numbers`: what it says
    besides about these loops"""
    out, said = [], {}
    for e in entries:
        x, c = evidence[e["proof"]], calling.get((e["function"], e["header"]))
        if c is not None:
            some = [{"function": y["callee"], "digest": x["turn_proof"]["contract"], "in": "the contract of the loop"} for y in c["metadata"].get("inlined_calls", ())]
            some = list({y["function"]: y for y in [*x["turn_proof"].get("callees", ()), *some]}.values())
            more = (numbers or {}).get((e["function"], e["header"]))
            if some or more:
                x = {**x, **({"callees": some} if some else {}), **(more or {})}
                e = {**e, "proof": hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()}
        out.append(e)
        said[e["proof"]] = x
    return out, said


def whole(contract):
    return hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()


def one_turn(known, job, checker=None):
    """`planner.one_turn`, for a loop that may be one of `known`: {`whole` of a contract: RegionContract}. Runs in a process of its own. Where a turn calls
    something, `inside` checks it. `checker`: the name of a module that has another `Check` and `turn`, as `walker_proofs` does."""
    from evis_cache import config
    from pare_opt_x86_ext import planner
    region = known.get(whole(job[0]))
    of = checker and importlib.import_module(checker)
    if region is None:
        return of.turn(*job) if of else planner.one_turn(job)
    about = [checker, _context._hashed([*planner.files(), Path(__file__)]), planner.settings(), config.solver_fingerprint(), job, region.deep(), summaries.fingerprint({f"{r.id}\0{n}": s for r in (region, *region.below()) for n, s in r.child_summaries.items()})]
    return planner.recalled(about, lambda: inside(region, *job, checker=of))


def follower(contracts, said, checker=None):
    """`one_turn` for the loops among these contracts that call a function. `said`: {(module, region): summary}. A contract that layer 1 gave up on has no effects"""
    ctx = _context.PlanContext(Path(), adapters.Loops(), regions=tuple(contracts), summaries=said)
    return functools.partial(one_turn, {whole(c): ctx.region(c) for c in contracts if c["kind"] == "loop" and any(e["kind"] == "fn_call" for e in c.get("effects", ()))}, checker=checker)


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
    return None if noundef_gate.judge(c).ok else "a function with a promise about a value that may be undefined"


def inside(region, contract, about, text, checker=None):
    """(evidence, None) or (None, why not), as `planner.check`. The contract of a function runs where it is called, on the memory of the turn and on what
    the caller passes, and both solvers are asked about the whole turn. So nothing has to be summed up. What the function takes for granted on entry
    is not used. Operations on numbers stay in their order, because the blackboard of the loop does not see whether the function looks at bits of a NaN.

    A function that `why_not` has something against is not followed. Its call stays an effect of the loop, and then `run` wants a proof that no turn makes it, as
    `planner.check` does for every call. Loops over iterators have such calls, on a way out that is never taken. If all calls are of that sort, no function is
    in the turn, and what is asked is what `planner.check` asks.

    `checker`: a module with a `Check` of its own for another kind of turn. `unknown_callees` there says whether the plugin went through a function that is not in the proof."""
    from evis_contract import summary_verify
    from pare_contract import schema, verify
    from pare_opt_x86_ext import machine, planner as shared
    planner = checker or shared
    refusals = (shared.No, planner.No, *([planner.planner.No] if checker else ()))  # some checkers have a copy of `planner` with a `No` of its own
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
            super().__init__(*a, **({} if checker else {"numbers": False}))
            loop = self.loop
            loop.__class__, loop.all = Following, loop.c  # `run` refuses every call that it finds in the contract, and `step` still sees them all
            loop.c = dict(loop.c, effects=[e for e in loop.c["effects"] if e["kind"] != "fn_call" or e["callee"] not in functions])

    machine.quiet()
    signal.signal(signal.SIGALRM, planner._late)
    signal.setitimer(signal.ITIMER_REAL, planner.SECONDS)
    try:
        if region.contract != contract or not region.usable:
            raise planner.No("the contract is not complete")
        planner.defined(contract)
        functions, nodes = {}, contract["body"]["nodes"]
        for name in dict.fromkeys(e["callee"] for e in contract["effects"] if e["kind"] == "fn_call"):
            if (why := why_not(region, name)) is None:
                functions[name] = summary_verify.vouch(region, name).child
            elif any(nodes[e["guard"]].get("v") == "1" for e in contract["effects"] if e["kind"] == "fn_call" and e["callee"] == name):
                raise planner.No(f"a turn calls {why}")  # each of them does, and no solver has to be asked
        with verify.one_builder():
            facts = (Check if functions else planner.Check)(contract, about, text).run()
        if checker and (missing := checker.unknown_callees(text, [*facts["runs"], *(f.contract["metadata"]["function"] for f in functions.values())])):
            raise planner.No(missing)
        r = region.settled()
        # As in `planner.check`: what is wrong with the contract of something that no turn runs does not matter. What is followed has to be right.
        followed = tuple(f"effect {i}: " for i, e in enumerate(r.contract["effects"]) if e["kind"] == "fn_call" and e["callee"] in functions)
        unused = {p for p in r._child_problems() if not p.startswith(followed)}
        if problems := [p for p in r.check().problems if p not in unused]:
            raise planner.No("the contract does not hold: " + "; ".join(problems[:2]))
        return {**facts, "region": r.id, "contract": r.digest, "callees": [{"function": f.contract["metadata"]["function"], "digest": f.deep(), "in": "its own contract"} for f in functions.values()]}, None
    except refusals as e:
        return None, str(e)
    except TimeoutError:
        return None, f"not decided in {planner.SECONDS} s"
    except (verify.Unsupported, KeyError, ValueError, IndexError) as e:
        return None, f"error {e!r}"
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


# -- the other planners ----------------------------------------------------------------------------------------------------------

def reductions(ctx, survey, workers):
    where, names, log = survey / "reduce", [], _Refusals()
    for f in _context.files(where):
        m = json.loads(f.read_text(encoding="utf-8"))
        for x in m.get("loops", ()):
            if "turn" not in x or not x.get("reductions"):
                continue
            at = log.site(m, x)
            if any(isinstance(b, dict) for b in m["turns"][x.get("samples", x["turn"])]["blocks"]) and not ctx.refused(*at) or ctx.permits("vec", *at):
                names.append(at)
            elif ctx.refused(*at):
                log.veto("reduction", m, x, "a promise about a value that may be undefined")

    def work(missing):
        from pare_opt_x86_ext import proofs, reduce_planner
        proofs.JOBS = workers
        left, found = {(function, header) for function, _, header in missing}, {}
        made, _, rows = reduce_planner.make(ctx.contracts, survey, workers=workers, only=lambda x: (x["function"], x["header"]) in left, **_context.knowing(reduce_planner.make, ctx))
        log.capture("reduction", set(missing), rows)
        for c in made:
            found.setdefault((c.function, c.plan_hook, c.header_block), []).append(dataclasses.asdict(c))
        return found

    found = log.remembered(ctx, "evis-opt-reduce", where, names, work)
    return [ctx.loops.again(candidate(x)) for at in sorted(found) for x in found[at]]


def later(ctx, survey, others, workers):
    """The candidates so far, and those of Wave G: turns that leave through a cold exit, and what is stored at a place that the data moves"""
    cold = surveyed_by(ctx, survey, "coldexit", "pare_opt_x86_ext.coldexit_planner", workers)
    some, free = moving(), _context.switch("EVIS_DYNOUT_COMPACT", True)
    moved = surveyed_by(ctx, survey, "dynout", "pare_opt_x86_ext.dynout_planner", workers, lambda x: free if branch_free(x) else x.get("mode") in some, copies=True) if some or free else []
    moved = [steadied(c) for c in moved if c.params["dynout"]["mode"] in some or c.evidence.get("steady")]
    if cold:
        from pare_opt_x86_ext import coldexit_planner
        others = coldexit_planner.merged(others, cold)
    return walked(ctx, survey, [*others, *moved], workers)


def walked(ctx, survey, others, workers):
    """The candidates so far, and those of evis_vec_walker.cpp for loops that none of the other passes takes: one that asks and stores what is kept, or adds up besides. If
    another one takes the loop, that one keeps it, as before. A filter that the arbiter refuses in any case (`arbiter.blind`) does not take it: the walker's own keeps count.

      EVIS_WALKER           (1)  0 leaves all of them out. Without a folder <survey>/vec/walker, which only a plugin with that pass writes, there are none anyway"""
    for family, name in (("walker", "EVIS_WALKER"), ("fission", "EVIS_FISSION")):
        if _context.switch(name, True) and survey and _context.files(survey / "vec" / family):
            taken = {(c.function, c.plan_hook, c.header_block) for c in others if c.plan_kind == "vec_lanes" and not arbiter.blind(c)}
            others = [*others, *surveyed_by(ctx, survey, family, f"pare_opt_x86_ext.{family}_planner", workers, taken=taken)]
    return others


def allowed(ctx, family, at, turn):
    """May this loop be planned? The router does not know the walker, and no pass that it knows takes a sum behind a cold way out. So here it is as in `lanes`: if the plugin has made
    blocks for the turn that is enough, as long as the contract does not break the rules about undef."""
    if family == "fission":
        return bool((turn or {}).get("samples")) and not ctx.refused(*at)
    if family != "walker":
        return ctx.permits(family, *at)
    return any(isinstance(b, dict) for b in (turn or {}).get("blocks", ())) and not ctx.refused(*at)


STEADY_LEAST = 64  # turns of a filter without a branch from which its kernel is no loss. LLVM makes one turn of such a loop take one cycle. Measured for 8 and 32 bits: 0.86x and
# 0.78x for 16 turns, 1.02x and 1.23x for 64, 1.18x and 1.57x for 1024, and the same whatever data keeps


def branch_free(x):
    """May this loop of the survey be one that puts what it keeps side by side without a branch (`*out = x; out += keep`)? Then it takes the same time whether data keeps one element in
    twenty or all of them, and so does the kernel. `arbiter.blind` protects loops with an `if`, which are fast if data keeps little, when the kernel is not. Two kinds: offsets of one
    byte that go to a buffer on the stack, which the plugin takes for a partition with one output, and loops that store in every turn. Of these the planner looks at the contract, and
    only a loop of a single block is `steady` for it."""
    about = x.get("about") or {}
    return x.get("mode") == "partition" and bool(about.get("own")) or x.get("mode") == "compact" and about.get("scribbles") is True


def steadied(c):
    """What the arbiter is told of a kernel for a loop without a branch. There is nothing to notice while it runs, and the only word that the arbiter has for that is `has_runtime_backoff`"""
    if not c.evidence.get("steady"):
        return c
    return dataclasses.replace(c, cost=dataclasses.replace(c.cost, has_runtime_backoff=True, min_turns=max(c.cost.min_turns, STEADY_LEAST)))


def moving():
    """The kinds of loops with a cursor that are planned. Set to 0 or 1:

      EVIS_DYNOUT_COMPACT   (0)  elements that are kept go next to each other. 13 times as fast if data keeps half of them, and 0.76 to 0.86 times if it keeps one in
                                 twenty, which nobody knows beforehand. So the arbiter takes only a kernel that finds out by itself (`has_runtime_backoff`), and
                                 the planner has none yet: the switch alone changes no plan. `walked` still offers its own kernel for such a loop.
                                 Loops without a branch (`branch_free`) are no gamble, so `later` plans those unless this is 0. They are not in this list
      EVIS_DYNOUT_COPIES    (0)  copies of areas that may overlap, and texts in which some elements become several (escapes). The last ones lose about 10% if every
                                 tenth element is unusual, and keep count of that
      EVIS_DYNOUT_BLOCKS    (0)  blocks that a loop copies with memcpy or memmove, 16 to 31 bytes in place. Any other length pays for the question and then for the call
      EVIS_DYNOUT_PARTITION (1)  branch-free masked-store partitions (1.5x to 2.2x across all key distributions, zero extra bytes written)

    The data-dependent modes stay off unless somebody asks for them. What they gain depends on the data, and each can cost its function the hints, see `arbiter.keeps_kernels`.
    Decompressors have lost more by that than the short copies gave them."""
    specs = (("COMPACT", ("compact",), False), ("COPIES", ("expand", "copy"), False), ("BLOCKS", ("blocks",), False), ("PARTITION", ("partition",), True))
    return {mode for name, modes, default in specs if _context.switch(f"EVIS_DYNOUT_{name}", default) for mode in modes}


def surveyed_by(ctx, survey, family, planner, workers, wanted=lambda x: True, taken=frozenset(), **more):
    """What one of these planners finds in <survey>/vec/<family>, a folder that only a plugin with that pass writes. `wanted`: which loops of the survey count.
    `taken`: (function, hook, header) of loops that nobody has to look at. `more` goes to the planner."""
    where, names, log = survey / "vec" / family, [], _Refusals()
    for f in _context.files(where):
        m = json.loads(f.read_text(encoding="utf-8"))
        for x in m.get("loops", ()):
            if "turn" not in x or not wanted(x):
                continue
            at = log.site(m, x)
            if at in taken:
                continue
            if allowed(ctx, family, at, m["turns"].get(x["turn"])):
                names.append(at)
            elif ctx.refused(*at):
                log.veto(family, m, x, "a promise about a value that may be undefined")
            elif family == "walker":
                log.veto(family, m, x, "no block for the walker")

    def work(missing):
        from pare_opt_x86_ext import proofs
        make = importlib.import_module(planner).make
        proofs.JOBS = workers
        left, found = {(function, header) for function, _, header in missing}, {}
        made, _, rows = make(ctx.contracts, where.parent, workers=workers, only=lambda x: (x["function"], x["header"]) in left, **more, **_context.knowing(make, ctx))
        log.capture(family, set(missing), rows)
        for c in made:
            found.setdefault((c.function, c.plan_hook, c.header_block), []).append(dataclasses.asdict(c))
        return found

    found = log.remembered(ctx, f"evis-opt-{family}", where, names, work)
    if not names:
        return []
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

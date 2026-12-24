"""What vec.py, seq.py and hints.py all need to know about one compilation, worked out once.

    ctx = _context.load(contracts)                       the facts of every loop, and what the router says about it
    ctx.permits("seq", function, hook, header)           is that loop worth a solver's time?
    prints = _context.fp_index(survey)                   {(function, hook): fingerprint}
    _context.remembered(kind, depends, names, work)      results of planners in evis_cache.artifact_cache

The router is about time and never about truth. What it does not know, a loop without a contract, is always permitted.
"""
import contextlib
import functools
import hashlib
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

from evis_contract import router, summaries  # noqa: E402
from evis_opt import adapters  # noqa: E402
from pare_contract import schema  # noqa: E402

EARLY = "optimizer_early"
# family -> (engine of the router, or None, passes of the router). One of them is enough. The copy kernel is planned with the loops as vectors and
# belongs to evis_seq in the router.
FAMILIES = {
    "vec": ("evis_vec", ("seq.overlap_copy",)),
    "pixel": (None, ("vec.pixel",)),
    "seq": ("evis_seq", ()),
    "parsers": (None, ("seq.parser_skip",)),
    "vec_prefix": (None, ("vec.vec_prefix",)),
    "hints": ("evis_hints", ()),
}


# -- contracts ----------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class PlanContext:
    contracts: Path
    loops: adapters.Loops
    routes: dict = field(default_factory=dict)  # (function, hook, header) -> [RoutePlan], one for each module that has the function
    regions: tuple = ()  # every contract, as the plugin wrote it

    def permits(self, family, function, hook, header):
        """False only if the router has seen this region and has a reason against it in every module."""
        engine, passes = FAMILIES[family]
        plans = self.routes.get((function, hook, header))
        return plans is None or any(engine in p.engines or any(x in p.sub_passes for x in passes) for p in plans)

    def anywhere(self, family, function, header):
        """The same where a survey does not say at which hook it was made."""
        hooks = {k[1] for k in self.routes if k[0] == function and k[2] == header}
        return not hooks or any(self.permits(family, function, h, header) for h in hooks)

    def functions(self, family):
        """Names of the functions in which some region is permitted"""
        return {f for f, hook, header in self.routes if self.permits(family, f, hook, header)}


def slot_of(contract):
    m = contract["metadata"]
    return m.get("function"), m.get("hook") or EARLY, m.get("header_block", -1)


def _stamp(folder):
    """Changes with every file that is written, removed or replaced."""
    files = sorted(Path(folder).glob("*.jsonl")) if Path(folder).is_dir() else ()
    return tuple((f.name, s.st_mtime_ns, s.st_size) for f, s in ((f, f.stat()) for f in files))


@functools.lru_cache(4)
def _loaded(folder, stamp):
    if not stamp:
        return PlanContext(Path(folder), adapters.Loops())
    found = schema.load(folder, check=False)
    after = {(p.get("module", ""), p["function"]): p for p in found.post_opt if "function" in p}
    routes = {}
    for c, bb, _ in summaries.bottom_up(found.contracts, after):
        if schema.guarded(c) and not c["contract_complete"]:
            continue  # the parsers take a fast path too, and the blackboard has nothing to say about this one
        routes.setdefault(slot_of(c), []).append(router.route(bb, mode="compile"))
    return PlanContext(Path(folder), adapters.Loops(folder), routes, tuple(found.contracts))


def load(contracts):
    """The context of a folder of contracts. The engines ask one after the other, and only the first one waits."""
    folder = str(Path(contracts).resolve())
    return _loaded(folder, _stamp(folder))


# -- surveys ------------------------------------------------------------------------------------------------------------------

def files(folder, pattern="*.json"):
    return sorted(Path(folder).glob(pattern)) if Path(folder).is_dir() else []


def rows(path):
    """The lines of a .jsonl file, or nothing if it is not there."""
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()] if Path(path).is_file() else []


def fp_index(survey):
    """{(function, hook): fingerprint} from the surveys of the kernels. A function that has two different ones at one place in the pipeline, as
    in two modules, is left out: nobody could say which of them a plan is about."""
    seen = {}
    for part in ("seq", "vec", "parsers"):
        for f in files(Path(survey) / part):
            m = json.loads(f.read_text(encoding="utf-8"))
            for name, x in m.get("functions", {}).items():
                ir = x.get("ir") if isinstance(x, dict) else x  # the parsers write more than the fingerprint
                if ir:
                    seen.setdefault((name, m.get("hook") or EARLY), set()).add(ir)
    return {k: next(iter(v)) for k, v in seen.items() if len(v) == 1}


# -- while a planner works ----------------------------------------------------------------------------------------------------

@contextlib.contextmanager
def environment(**values):
    """Sets variables for a while. None takes one away."""
    before = {k: os.environ.get(k) for k in values}
    try:
        for k, v in values.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, str(v))
        yield
    finally:
        for k, v in before.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)


def plugin():
    """libevis.so, or None if it is not built"""
    from evis_cli import driver
    so = driver.plugin_path()
    return so if so.is_file() else None


# -- results that are kept ----------------------------------------------------------------------------------------------------

def _hashed(paths, root=None):
    h = hashlib.sha256()
    for p in paths:
        h.update(f"{p.relative_to(root) if root else p.name}\0".encode() + hashlib.sha256(p.read_bytes()).digest())
    return h.hexdigest()


@functools.lru_cache(None)
def code():
    """Everything that is written down in this checkout and has a say in what a planner answers: provers, planners and the sources of the plugins.
    The benchmarks have none, and the blind ones among them are not to be opened."""
    tools, native = ROOT / "tools", ROOT / "llvm-plugin"
    some = [f for d in sorted(tools.glob("pare_*")) if d.name != "pare_bench" for f in (d.rglob("*.py") if d.is_dir() else (d,)) if f.suffix == ".py" and not f.name.startswith("test_")]
    post_only = {"arbiter.py", "adapters.py", "plan.py", "types.py"}
    some += [f for d in ("evis_opt", "evis_contract", "evis_cache") for f in (tools / d).glob("*.py") if not (d == "evis_opt" and f.name in post_only)]
    some += [f for f in native.rglob("*") if f.suffix in (".cpp", ".h", ".inc", ".sh")]
    return _hashed(sorted(some), ROOT)


def depends(ctx, *survey, **more):
    """One digest over all that decides what a planner says about a compilation: the code above, both solvers, libevis.so, the contracts, and
    these files or folders of the survey. An old answer is found for the very same input and for no other."""
    from evis_cache import config
    so = plugin()
    inside = [f for p in map(Path, survey) for f in (sorted(x for x in p.rglob("*") if x.is_file()) if p.is_dir() else [p])]
    # The names of these files have the number of a process in them, so only what is in them counts.
    data = sorted(hashlib.sha256(f.read_bytes()).hexdigest() for f in (*inside, *files(ctx.contracts, "*.jsonl")))
    return hashlib.sha256(json.dumps([code(), config.solver_fingerprint(), so and _hashed([so]), data, more], sort_keys=True).encode()).hexdigest()


def remembered(kind, about, names, work, whole=lambda: True, cache_missing=False):
    """{name: what `work` found for it}. `names`: lists of strings and numbers as tuples. `work(missing)` returns such a dict for those that nobody
    has asked about yet. `about()` gives the digest from `depends`, and is not called if there is no cache.

    When cache_missing=False (default), only found entries are kept. When cache_missing=True and whole() is True, clean negative planner verdicts
    are cached as {"__evis_none__": True} so warm iterations do not re-solve hundreds of non-matching loops."""
    from evis_cache import artifact_cache, config
    names = list(dict.fromkeys(names))
    if not names:
        return {}
    kept, known = config.enabled(), {}
    if kept:
        what = about()
        known = {n: x for n in names if (x := artifact_cache.get(kind, [what, list(n)])) is not None}
    missing = [n for n in names if n not in known]
    if missing:
        found = json.loads(json.dumps(list(work(missing).items())))  # as it would come out of the cache
        found_keys = set()
        is_whole = kept and whole()
        for n, x in found:
            tn = tuple(n)
            found_keys.add(tn)
            known[tn] = x
            if is_whole:
                artifact_cache.put(kind, [what, n], x)
        if cache_missing and is_whole:
            for n in missing:
                if n not in found_keys:
                    known[n] = {"__evis_none__": True}
                    artifact_cache.put(kind, [what, list(n)], {"__evis_none__": True})
    return {n: known[n] for n in names if n in known and known[n] != {"__evis_none__": True}}


def by_loop(entries, evidence, hook=EARLY):
    """The answer of a planner in pieces: {(function, hook, header): [[entry, its evidence], ...]}"""
    out = {}
    for e in entries:
        out.setdefault((e["function"], e.get("hook") or hook, e["header"]), []).append([e, evidence.get(e["proof"], {})])
    return out


def together(found):
    """And back: (entries, {proof: evidence})"""
    pairs = [p for n in sorted(found) for p in found[n]]
    return [e for e, _ in pairs], {e["proof"]: x for e, x in pairs}


def note(text):
    print(f"evis: {text}", file=sys.stderr)

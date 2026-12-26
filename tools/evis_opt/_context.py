"""What vec.py, seq.py and hints.py all need to know about one compilation, worked out once.

    ctx = _context.load(contracts)                       the facts of every loop, and what the router says about it
    ctx.permits("seq", function, hook, header)           is that loop worth a solver's time?
    ctx.region(contract)                                 the RegionContract, with what is known about all that it runs
    planner.make(..., **_context.knowing(make, ctx))     the same facts for a planner that takes them
    prints = _context.fp_index(survey)                   {(function, hook): fingerprint}
    _context.after_link(contracts, survey, folder)       both folders without what fat LTO made out of date
    _context.remembered(kind, depends, names, work)      results of planners in evis_cache.artifact_cache

The router is about time and never about truth. What it does not know, a loop without a contract, is always permitted.
"""
import ast
import contextlib
import functools
import hashlib
import inspect
import json
import os
import re
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

from evis_contract import blackboard, router, summaries  # noqa: E402
from evis_opt import adapters, arbiter  # noqa: E402
from pare_contract import schema  # noqa: E402
from pare_contract.region import RegionContract  # noqa: E402

EARLY = "optimizer_early"
LINKED = "vectorizer_start"  # only while a program is linked with fat LTO
# The passes of Wave G have planners of their own, which take loops that the older ones cannot. family -> the pass of the router
LATER = {"subset_scan": "seq.subset_scan", "varint": "seq.varint", "coldexit": "vec.coldexit", "dynout": "vec.dynout"}
_older = lambda engine: tuple(p for p in router.ENGINES[engine] if p not in LATER.values())  # noqa: E731
# family -> (engine of the router, or None, passes of the router). One of them is enough. The copy kernel is planned with the loops as vectors and
# belongs to evis_seq in the router.
FAMILIES = {
    "vec": (None, (*_older("evis_vec"), "seq.overlap_copy")),
    "pixel": (None, ("vec.pixel",)),
    "seq": (None, _older("evis_seq")),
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
    blackboards: dict = field(default_factory=dict)  # (module, region) -> FactBlackboard. Where a region is there twice, that of the first one
    summaries: dict = field(default_factory=dict)  # (module, region) -> RegionSummary. A region that can come back to itself has none
    summaries_by_fn: dict = field(default_factory=dict)  # function without loops that writes nothing but through its arguments -> RegionSummary
    finished: tuple = ()  # what LLVM made of each function in the end
    memo: dict = field(default_factory=dict, compare=False, repr=False)  # for `Depends`, which asks the same thing for every loop of a function
    undefined: frozenset = frozenset()  # (function, hook, header) of loops with a promise about a value that may be undefined, see `refused`

    # Only set on a per-call copy in vec.candidates, never on the memoized context.
    diagnostics: arbiter.PlannerLog | None = field(default=None, compare=False, repr=False)

    def blackboard(self, contract):
        """The one of this very contract, or None"""
        bb = self.blackboards.get(summaries.region_key(contract))
        return bb if bb is not None and bb.digest == blackboard.digest_of(contract) else None

    def region(self, contract):
        """The contract as a RegionContract that has `child_summaries` for everything it runs, directly or not. `summary_verify` starts from there."""
        module, same = contract["metadata"].get("module", ""), {}
        for c in (*self.regions, contract):
            m = c["metadata"]
            if m.get("module", "") == module and (c is contract or m["region_id"] != contract["metadata"]["region_id"]):
                same.setdefault(m["region_id"], c)
        known, todo = {}, [contract["metadata"]["region_id"]]
        while todo:
            name = todo.pop()
            if name in known or name not in same:
                continue
            below = summaries.runs(same[name])
            known[name] = RegionContract(same[name], regions=known, child_summaries={n: s for n in below if (s := self.summaries.get((module, n))) is not None})
            todo += below
        return known[contract["metadata"]["region_id"]]

    def said(self):
        """One digest over all summaries"""
        return summaries.fingerprint({"\0".join(k): s for k, s in self.summaries.items()})

    def permits(self, family, function, hook, header):
        """False only if the router has seen this region and has a reason against it in every module."""
        engine, passes = FAMILIES[family] if family in FAMILIES else (None, (LATER[family],))
        plans = self.routes.get((function, hook, header))
        return plans is None or any(engine in p.engines or any(x in p.sub_passes for x in passes) for p in plans)

    def refused(self, function, hook, header):
        """Does the contract of this loop, in some module, break the rules of `noundef_gate`? Then nothing can be proved with it, whatever blocks there are."""
        return (function, hook, header) in self.undefined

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
    files = files and [*files, *sorted(Path(folder).glob(adapters.PROFILE_FILES))]
    return tuple((f.name, s.st_mtime_ns, s.st_size) for f, s in ((f, f.stat()) for f in files))


@functools.lru_cache(4)
def _loaded(folder, stamp):
    if not stamp:
        return PlanContext(Path(folder), adapters.Loops())
    found = schema.load(folder, check=False)
    after = {(p.get("module", ""), p["function"]): p for p in found.post_opt if "function" in p}
    routes, boards, said, functions, undefined = {}, {}, {}, {}, set()
    for c, bb, summary in summaries.bottom_up(found.contracts, after):
        key = summaries.region_key(c)
        # What an inner loop reads makes the shape of the outer one, and a summary has no word for that. Inner loops come first.
        bb = blackboard.nested(bb, [boards[k] for name in bb.cfg.inner_loop_ids if (k := (key[0], name)) in boards])
        if bb.noundef.refused:
            undefined.add(slot_of(c))
        if key not in boards:  # the one that a name means, as in `region_graph`
            boards[key] = bb
            if summary is not None:
                said[key] = summary
            if c["kind"] == "acyclic_function":
                functions.setdefault(c["metadata"].get("function"), []).append(summary)
        if schema.guarded(c) and not c["contract_complete"]:
            continue  # the parsers take a fast path too, and the blackboard has nothing to say about this one
        routes.setdefault(slot_of(c), []).append(router.route(bb, mode="compile"))
    alone = {f: xs[0] for f, xs in functions.items() if xs[0] is not None and all(x is not None and x.digest == xs[0].digest for x in xs)}  # the same in every module
    return PlanContext(Path(folder), adapters.Loops(folder, output=found), routes, tuple(found.contracts), boards, said, {f: s for f, s in alone.items() if s.pure or -1 not in s.writes_args}, finished=tuple(after.values()), undefined=frozenset(undefined))


def load(contracts):
    """The context of a folder of contracts. The engines ask one after the other, and only the first one waits."""
    folder = str(Path(contracts).resolve())
    return _loaded(folder, _stamp(folder))


def knowing(make, ctx):
    """{"summaries": ..., "blackboards": ...}, as far as `make` has parameters of these names. A planner that has none loads the contracts itself and
    goes on as before. Whoever wants the facts where no parameter leads finds them in `ctx.region(contract).child_summaries`."""
    try:
        names = inspect.signature(make).parameters
    except (TypeError, ValueError):
        return {}
    return {k: getattr(ctx, k) for k in ("summaries", "blackboards") if k in names}


# -- surveys ------------------------------------------------------------------------------------------------------------------

def files(folder, pattern="*.json"):
    return sorted(Path(folder).glob(pattern)) if Path(folder).is_dir() else []


def parsed(text, path, line=None):
    """The value of a JSON text. What is wrong with it is said with the name of the file: a compiler that was stopped leaves half a line."""
    try:
        return json.loads(text)
    except json.JSONDecodeError as why:
        raise json.JSONDecodeError(f"{path}{f', line {line}' if line else ''} is damaged, or not complete: {why.msg}", why.doc, why.pos) from None


def read(path):
    """The value in a .json file"""
    return parsed(Path(path).read_text(encoding="utf-8"), path)


def rows(path):
    """The lines of a .jsonl file, or nothing if it is not there."""
    return [parsed(x, path, i) for i, x in enumerate(Path(path).read_text(encoding="utf-8").split("\n"), 1) if x.strip()] if Path(path).is_file() else []


def publish(path, data):
    """Write a file in one step. A link that has this name is replaced, and the file behind it stays as it is. Who is stopped in the middle leaves nothing under this name."""
    fd, part = tempfile.mkstemp(dir=Path(path).parent, prefix=f".{Path(path).name}.")
    try:
        with open(fd, "wb") as f:
            f.write(data)
        os.replace(part, path)
    except BaseException:
        os.unlink(part)
        raise


def fp_index(survey):
    """{(function, hook): fingerprint} from the surveys of the kernels. A function that has two different ones at one place in the pipeline, as
    in two modules, is left out: nobody could say which of them a plan is about."""
    seen = {}
    for part in ("seq", "vec", "parsers"):
        for f in files(Path(survey) / part):
            m = read(f)
            for name, x in m.get("functions", {}).items():
                ir = x.get("ir") if isinstance(x, dict) else x  # the parsers write more than the fingerprint
                if ir:
                    seen.setdefault((name, m.get("hook") or EARLY), set()).add(ir)
    return {k: next(iter(v)) for k, v in seen.items() if len(v) == 1}


def _hook_of(row):
    """The hook of a line in a .jsonl file, or None if it does not say. What LLVM made of a function in the end, and the last line of a file, are about no hook."""
    about = row.get("metadata", row)
    return None if row.get("schema") in (schema.POST_OPT, schema.SUMMARY) else about.get("hook") or (EARLY if about is not row else None)


def after_link(contracts, survey, out):
    """(contracts, survey) for the planners. With fat LTO a function can be described twice: in its own module before the link, where the plugin rewrites nothing, and in
    the merged one, where its blocks have other numbers and it sees callees from other crates. A planner that finds both says "no single contract", or takes the
    old one. So a function that has rows at LINKED loses those at EARLY. The folders that come back lie in `out`, with links to all files that stay as they
    are. `out` must not have them yet: files from another build would count as part of this one. If no function has both, as in every build without fat LTO, `contracts` and `survey` come back themselves.

    Two surveys have rows that do not name a hook. Their fingerprint says where they are from, or else their module. If neither does, the row goes: a loop that
    stays as it is costs less than a plan for another block."""
    arbiter.pending_log.set(None)  # a new compilation, possibly without the vector engine
    folders = {"contracts": Path(contracts), "survey": Path(survey)}
    where = {f: Path(name) / f.relative_to(d) for name, d in folders.items() for f in files(d, "**/*") if f.is_file()}
    texts = {f: f.read_bytes() for f, to in where.items() if f.suffix in (".json", ".jsonl") and "clang_guard" not in to.parts}
    if not all(any(f'"{hook}"'.encode() in x for x in texts.values()) for hook in (EARLY, LINKED)):
        return contracts, survey
    functions, modules, prints = ({hook: set() for hook in (EARLY, LINKED)} for _ in range(3))

    def seen(hook, module, function, ir=None):
        if hook in functions and function:
            functions[hook].add(function), modules[hook].add(module), prints[hook].add((function, ir))
    told = {f: parsed(x, f) if f.suffix == ".json" else [(line, parsed(line, f, i)) for i, line in enumerate(x.splitlines(keepends=True), 1) if line.strip()] for f, x in texts.items()}
    for x in told.values():
        if isinstance(x, dict):
            for name, y in x.get("functions", {}).items():
                seen(x.get("hook") or EARLY, x.get("module"), name, y.get("ir") if isinstance(y, dict) else y)
        else:
            for _, row in x:
                about = row.get("metadata", row)
                seen(_hook_of(row), about.get("module"), about.get("function"), row.get("fingerprint") or row.get("ir"))
    old = functions[EARLY] & functions[LINKED]
    if not old:
        return contracts, survey

    def stays(row):
        about, hook = row.get("metadata", row), _hook_of(row)
        if about.get("function") not in old or hook == LINKED or row.get("schema") in (schema.POST_OPT, schema.SUMMARY):
            return True
        if hook:
            return False
        if row.get("ir"):
            return (row["function"], row["ir"]) in prints[LINKED]
        return row.get("module") in modules[LINKED] - modules[EARLY]
    if there := [str(Path(out) / name) for name in folders if (Path(out) / name).exists()]:
        raise FileExistsError(f"{', '.join(there)}: there already, from another build")
    for f, to in where.items():
        x, to = told.get(f), Path(out) / to
        to.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(x, list) and not all(stays(row) for _, row in x):
            publish(to, b"".join(line for line, row in x if stays(row)))
        elif isinstance(x, dict) and (x.get("hook") or EARLY) == EARLY and not old.isdisjoint(x.get("functions", {})):
            less = {k: {n: y for n, y in x[k].items() if n not in old} for k in ("functions", "varint") if k in x}
            less |= {k: [y for y in x[k] if y.get("function") not in old] for k in ("loops", "refused") if k in x}
            publish(to, json.dumps({**x, **less}).encode())  # its turns, tables and holes may have other users
        else:
            to.symlink_to(f.resolve())
    for name in folders:
        (Path(out) / name).mkdir(exist_ok=True)
    return Path(out) / "contracts", Path(out) / "survey"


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


def switch(name, default):
    """A choice that somebody makes in the environment, 0 or 1. Anything else ends the run: a typing mistake must not look like a measurement."""
    value = os.environ.get(name) or "01"[default]
    if value not in ("0", "1"):
        raise SystemExit(f"{name}={value}: 0 or 1")
    return value == "1"


def plugin():
    """libevis.so, or None if it is not built"""
    from evis_cli import driver
    so = driver.plugin_path()
    return so if so.is_file() else None


# -- results that are kept ----------------------------------------------------------------------------------------------------

# What only reads answers that are there already. An edit of these leaves every proof as it was, and the plan is put together anew each time.
AFTERWARDS = ("evis_cli/driver.py", "evis_opt/adapters.py", "evis_opt/arbiter.py", "evis_opt/plan.py", "evis_opt/types.py")
# Variables about where, how fast and how loudly a planner works, as in evis_bench/dev84_cache.py. All others may change what it finds.
NEUTRAL = re.compile(
    r"(EVIS|PARE)_("
    r"WORKERS|JOBS|BUILD_JOBS|MAX_CPU_SLOTS|SLOT_\w+|TEST_\w+|DEV84_\w+"
    r"|DEV_CACHE|NO_DEV_CACHE|PROOF_CACHE|NO_PROOF_CACHE|CACHE_KEY"
    r"|CONTRACT_CACHE|CONTRACT_CACHE_KEY|CPP_CACHE|CLANG_CACHE|LLVM_CACHE"
    r"|TRAIN_CC_CACHE|VAL_FRESH_CACHE|GLOBAL_ANTT_CACHE|NAMES_DISK_CACHE"
    r"|PLUGIN|PYTHON|PYTHON_SET|CC_NAME|CLANG|VERBOSE|KEEP|KEEP_Z3|LOG"
    r"|STRICT|BACKEND|SINGLE_FRONTEND|CRATES|ACCEL_OUT|NO_ACCEL|RUST_SYMEX"
    r"|SOLVER_SERIAL|WORKER_MAX_RSS_MB|WERROR|ASAN|CHECKPOINT_SAVE|CHECKPOINT_LOAD"
    r"|PARE_BV_SAT|YICES_BIN|LEE_SAT|SECOND_SOLVER|BZ_SAT_SOLVER|YICES_DELEGATE"
    r"|ACKERMANN_LEE|ACKERMANN_VERIFY|ACKERMANN_ORDER"
    r")"
)
# Folder of a survey -> what its planner takes from the plugins (`native`). One that is not listed here depends on everything.
READS = {"vec": ("copy", "x86_ext"), "reduce": ("copy", "x86_ext"), "seq": ("seq",), "parsers": ("seq", "parsers"), "subset_scan.jsonl": ("seq", "parsers"), "hints": (), "clang_guard": ()}
LOADS_PLUGIN = {"seq", "parsers", "subset_scan.jsonl", "vec"}  # `compiled` / `bitops_proofs` let libevis.so write kernels: opt -load-pass-plugin
CHECKS_DIGEST = {"vec", "reduce", "seq", "parsers", "subset_scan.jsonl"}  # refuse a survey that was not made with these kernels
MAKES_COSTS = {"reduce", "subset_scan.jsonl"}  # their answers are whole candidates, with costs and facts from adapters.py and types.py
# So are these, though it does not show from their folder: that one is also read for answers without a cost. The names are those that `remembered` is given.
KEEPS_COSTS = {"evis-opt-coldexit", "evis-opt-dynout", "evis-opt-walker", "evis-opt-fission", "evis-opt-varint"}


def _hashed(paths, root=None):
    h = hashlib.sha256()
    for p in paths:
        h.update(f"{p.relative_to(root) if root else p.name}\0".encode() + hashlib.sha256(p.read_bytes()).digest())
    return h.hexdigest()


_TARGET_RE = re.compile(rb"""\[\s*["']target["']\s*\]|\.get\(\s*["']target["']|["']features_attribute["']""")
_NAMES_CACHE_VERSION = 2
_NAMES_MEM = {}  # (str(tools), layout_hash) -> {rel_posix: (mtime_ns, size, ctime_ns, ino, rel_deps_tuple, has_target_ref)}
_SCAN_SKIP_DIRS = frozenset(("pare_bench", "__pycache__", ".git", "target", "node_modules"))
_SCAN_SKIP_SUBSTRS = ("val3", "val4", "val_fresh_v4", "sealed_test")


def _scan_tools(tools):
    """Single fast `os.scandir` pass over `tools` -> `(layout_hash, py_stats)` where
    `py_stats` maps `rel_posix -> (mtime_ns, size, ctime_ns, ino)` for all `.py` files."""
    dirs, py_stats = [], {}
    stack = [("", str(tools))]
    while stack:
        rel_dir, cur_dir = stack.pop()
        try:
            it = os.scandir(cur_dir)
        except OSError:
            continue
        with it:
            for entry in it:
                name = entry.name
                if name in _SCAN_SKIP_DIRS or any(s in name for s in _SCAN_SKIP_SUBSTRS):
                    continue
                rel = f"{rel_dir}/{name}" if rel_dir else name
                try:
                    if entry.is_dir(follow_symlinks=False):
                        dirs.append(rel)
                        stack.append((rel, entry.path))
                    elif name.endswith(".py") and entry.is_file(follow_symlinks=True):
                        st = entry.stat(follow_symlinks=True)
                        py_stats[rel] = (st.st_mtime_ns, st.st_size, st.st_ctime_ns, st.st_ino)
                except OSError:
                    continue
    dirs.sort()
    layout_hash = hashlib.sha256(json.dumps([dirs, sorted(py_stats)], separators=(",", ":")).encode()).hexdigest()
    return layout_hash, py_stats


def _names_disk_cache_path(tools):
    """Path to the persistent `_names` AST cache for `tools`, or None when disabled."""
    flag = (os.environ.get("EVIS_NAMES_DISK_CACHE") or "").strip().lower()
    if flag in ("0", "off", "false", "no"):
        return None
    if os.environ.get("EVIS_NO_PROOF_CACHE") == "1":
        return None
    proof_cache = os.environ.get("EVIS_PROOF_CACHE")
    if proof_cache is not None and proof_cache.strip().lower() in ("", "0", "off", "none"):
        return None
    if proof_cache and proof_cache.strip().lower() not in ("1", "on"):
        base = Path(proof_cache).expanduser().absolute() / "names"
    elif xdg := (os.environ.get("XDG_CACHE_HOME") or "").strip():
        base = Path(xdg).expanduser().absolute() / "evis-proof-cache" / "names"
    else:
        base = Path.home() / ".cache" / "evis-proof-cache" / "names"
    tag = hashlib.sha256(str(tools.resolve()).encode()).hexdigest()[:16]
    return base / f"names-v{_NAMES_CACHE_VERSION}-{tag}.json"


def _parse_names_and_target(path, tools):
    """Parse `path` once to compute `(sorted_rel_deps_tuple, has_target_ref)`."""
    raw = path.read_bytes()
    out, package = set(), path.relative_to(tools).parts[:-1]

    def module(name):
        at = tools
        for x in name.split("."):
            if (at / x).is_dir():
                at = at / x
                if (at / "__init__.py").is_file():
                    out.add(at / "__init__.py")
            else:
                if (at / f"{x}.py").is_file():
                    out.add(at / f"{x}.py")
                return
    for n in ast.walk(ast.parse(raw)):
        if isinstance(n, ast.Import):
            for a in n.names:
                module(a.name)
        elif isinstance(n, ast.ImportFrom):
            base = ".".join((*(package[:len(package) - n.level + 1] if n.level else ()), *([n.module] if n.module else ())))
            for a in n.names:
                module(f"{base}.{a.name}" if base else a.name)
        elif isinstance(n, ast.Constant) and isinstance(n.value, str) and len(n.value) < 200:
            if re.fullmatch(r"[A-Za-z_]\w*(\.[A-Za-z_]\w*)+", n.value):
                module(n.value)
            elif re.fullmatch(r"[\w./-]+\.py", n.value):
                out |= {f.resolve() for f in (tools.parent / n.value, tools / n.value, path.parent / n.value) if f.is_file() and f.resolve().is_relative_to(tools)}
    return tuple(sorted(f.relative_to(tools).as_posix() for f in out)), bool(_TARGET_RE.search(raw))


class _NamesSession:
    """Per-walk lookup for `_names` backed by an in-memory map + optional atomic disk cache."""

    def __init__(self, tools):
        self.tools = tools
        self.layout, self.py_stats = _scan_tools(tools)
        self.key = (str(tools), self.layout)
        self.disk_path = _names_disk_cache_path(tools)
        self.mem = _NAMES_MEM.setdefault(self.key, {}) if self.disk_path is not None else None
        self.dirty = False
        if self.disk_path is not None:
            if not self.mem:
                self._load_disk()
            if not self.disk_path.is_file():
                self.dirty = True
            if len(_NAMES_MEM) > 8:
                for old in list(_NAMES_MEM)[:-8]:
                    if old != self.key:
                        _NAMES_MEM.pop(old, None)

    def _load_disk(self):
        try:
            data = json.loads(self.disk_path.read_bytes())
            if (
                isinstance(data, dict)
                and data.get("version") == _NAMES_CACHE_VERSION
                and data.get("python") == list(sys.version_info[:2])
                and data.get("layout") == self.layout
                and isinstance(data.get("files"), dict)
            ):
                for rel, rec in data["files"].items():
                    if isinstance(rec, list) and len(rec) == 6 and isinstance(rec[4], list) and isinstance(rec[5], bool):
                        self.mem[rel] = (rec[0], rec[1], rec[2], rec[3], tuple(rec[4]), rec[5])
        except (OSError, ValueError, TypeError):
            pass

    def deps(self, path):
        rel = path.relative_to(self.tools).as_posix()
        st = self.py_stats.get(rel)
        if st is None:
            s = path.stat()
            st = (s.st_mtime_ns, s.st_size, s.st_ctime_ns, s.st_ino)
        if self.mem is None:
            return _names(path, self.tools, *st, self.layout)
        hit = self.mem.get(rel)
        if hit is not None and hit[:4] == st:
            return [self.tools / r for r in hit[4]]
        rel_deps, has_target = _parse_names_and_target(path, self.tools)
        self.mem[rel] = (*st, rel_deps, has_target)
        self.dirty = True
        return [self.tools / r for r in rel_deps]

    def save(self):
        if not self.dirty or self.disk_path is None or self.mem is None:
            return
        try:
            self.disk_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "version": _NAMES_CACHE_VERSION,
                "python": list(sys.version_info[:2]),
                "layout": self.layout,
                "files": {
                    rel: [rec[0], rec[1], rec[2], rec[3], list(rec[4]), rec[5]]
                    for rel, rec in sorted(self.mem.items())
                    if rel in self.py_stats and rec[:4] == self.py_stats[rel]
                },
            }
            publish(self.disk_path, json.dumps(payload, separators=(",", ":")).encode())
        except OSError:
            pass


def _named_in(path, tools):
    s = path.stat()
    return _names(path, tools, s.st_mtime_ns, s.st_size)


@functools.lru_cache(None)
def _names(path, tools, *_):
    """The files below `tools` that a Python file may load: whatever it imports, at the top or inside a function, and every text in it that is the name of
    a module or the path of a Python file, for those that are loaded by name."""
    rel_deps, _ = _parse_names_and_target(path, tools)
    return {tools / r for r in rel_deps}


def _sources_with_session(root=None):
    tools, seen = Path(root or ROOT).resolve() / "tools", set()
    sess = _NamesSession(tools)
    todo = [f for f in sorted((tools / "evis_opt").glob("*.py")) if not f.name.startswith("test_")]
    while todo:
        f = todo.pop()
        inside = f.relative_to(tools).parts
        if f in seen or inside[0] == "pare_bench" or f.name.startswith("test_"):
            continue
        seen.add(f)
        todo += sess.deps(f)
    sess.save()
    if any(f.relative_to(tools).parts[0] == "evis_accel" for f in seen):
        seen |= {f for f in (tools / "evis_accel").rglob("*") if f.suffix in (".rs", ".sh", ".toml", ".lock") and f.is_file()}
    return sorted(seen), sess


def sources(root=None):
    """Every file that planning runs: the engines in evis_opt and all that they load, however indirectly. Nobody keeps a list, so a planner that is used
    from now on counts from now on, and one that nobody loads does not. The library in Rust that rewrites formulas comes with its sources. Nothing
    here runs a benchmark, and the blind ones are not to be opened."""
    return _sources_with_session(root)[0]


_SUBFAMILIES = frozenset(("coldexit", "dynout", "walker", "fission"))
# Shared infrastructure every planner depends on (without walking `_context.py`'s cross-family `native()`/`_built()` imports).
_SHARED_SEEDS = (
    "evis_opt/__init__.py",
    "evis_contract/blackboard.py", "evis_contract/router.py", "evis_contract/summaries.py",
    "evis_cache/config.py", "evis_cache/artifact_cache.py",
    "pare_contract/schema.py", "pare_contract/region.py",
)
# Family / sub-family -> (direct files added without walking their cross-family imports, entry files walked via AST closure, skipped files during walk).
_FAMILY_GRAPH = {
    "hints": (
        ("evis_opt/_context.py",),
        ("evis_opt/hints.py", "pare_opt_hints/planner.py"),
        (),
    ),
    "vec": (
        ("evis_opt/_context.py",),
        ("evis_opt/vec.py", "pare_opt_x86_ext/planner.py", "pare_opt_x86_ext/strided_planner.py"),
        ("pare_opt_pixel/planner.py", "pare_clang/apart_guard.py", "pare_opt_x86_ext/coldexit_planner.py", "pare_opt_x86_ext/dynout_planner.py", "pare_opt_x86_ext/walker_planner.py", "pare_opt_x86_ext/fission_planner.py", "pare_opt_x86_ext/reduce_planner.py"),
    ),
    "reduce": (
        ("evis_opt/_context.py", "evis_opt/vec.py"),
        ("pare_opt_x86_ext/reduce_planner.py",),
        (),
    ),
    "coldexit": (
        ("evis_opt/_context.py", "evis_opt/vec.py"),
        ("pare_opt_x86_ext/coldexit_planner.py",),
        (),
    ),
    "dynout": (
        ("evis_opt/_context.py", "evis_opt/vec.py"),
        ("pare_opt_x86_ext/dynout_planner.py",),
        (),
    ),
    "walker": (
        ("evis_opt/_context.py", "evis_opt/vec.py"),
        ("pare_opt_x86_ext/walker_planner.py", "evis_contract/summary_verify.py", "pare_alive2/noundef_gate.py"),
        (),
    ),
    "fission": (
        ("evis_opt/_context.py", "evis_opt/vec.py"),
        ("pare_opt_x86_ext/fission_planner.py",),
        (),
    ),
    "clang_guard": (
        ("evis_opt/_context.py", "evis_opt/vec.py"),
        ("pare_clang/apart_guard.py",),
        (),
    ),
    "seq": (
        ("evis_opt/_context.py", "evis_opt/vec.py"),
        ("evis_opt/seq.py", "pare_opt_x86/planner.py", "pare_opt_x86/varint_planner.py"),
        ("pare_opt_parsers/plan.py", "pare_opt_parsers/subset_scan.py", "pare_opt_vec/proofs.py", "pare_opt_x86/bitbuf_planner.py", "pare_opt_x86/bitclosed_planner.py"),
    ),
    "parsers": (
        ("evis_opt/_context.py", "evis_opt/seq.py", "evis_opt/vec.py"),
        ("pare_opt_parsers/plan.py",),
        (),
    ),
    "subset_scan.jsonl": (
        ("evis_opt/_context.py", "evis_opt/seq.py", "evis_opt/vec.py"),
        ("pare_opt_parsers/subset_scan.py",),
        (),
    ),
}


def family_sources(family, root=None):
    """Per-family AST dependency closure under `tools`, excluding AFTERWARDS and unrelated sibling families.
    `family` may be a family name or an iterable of family names. Unknown families fall back to `_planning()`."""
    fams = (family,) if isinstance(family, str) else tuple(sorted(family))
    if not fams or not all(f in _FAMILY_GRAPH for f in fams):
        return _planning(root)
    tools = Path(root or ROOT).resolve() / "tools"
    after = {tools / x for x in AFTERWARDS}
    direct, seeds, skip = set(), list(tools / x for x in _SHARED_SEEDS), set(after)
    for fam in fams:
        d, s, sk = _FAMILY_GRAPH[fam]
        direct |= {tools / x for x in d}
        seeds += [tools / x for x in s]
        skip |= {tools / x for x in sk}
    # If a file is explicitly seeded by one of the requested families, do not skip it.
    skip -= set(seeds)
    # Never traverse direct-only bridge files (e.g. `_context.py`, sibling engine modules); hash them directly.
    skip |= direct - set(seeds)
    sess = _NamesSession(tools)
    seen, todo = set(), [f for f in seeds if f.is_file()]
    while todo:
        f = todo.pop()
        inside = f.relative_to(tools).parts
        if f in seen or f in skip or inside[0] == "pare_bench" or f.name.startswith("test_"):
            continue
        seen.add(f)
        todo += sess.deps(f)
    sess.save()
    seen |= {f for f in direct if f.is_file()}
    for f in list(seen):
        cur = f.parent
        while cur != tools and cur.is_relative_to(tools):
            if (cur / "__init__.py").is_file():
                seen.add(cur / "__init__.py")
            cur = cur.parent
    seen -= after
    if any(f.relative_to(tools).parts[0] == "evis_accel" for f in seen):
        seen |= {f for f in (tools / "evis_accel").rglob("*") if f.suffix in (".rs", ".sh", ".toml", ".lock") and f.is_file()}
    return sorted(seen)


@functools.lru_cache(None)
def code(family=None):
    """The provers and planners of this checkout, everything that has a say in what one of them answers (`sources`). What they read from the sources of the
    plugins is in `native`. With `family`, only the AST dependency closure of that family (or frozenset of families)."""
    if family is None:
        return _hashed(_planning(), ROOT)
    return _hashed(family_sources(family, ROOT), ROOT)


_CODE = code


def _planning(root=None):
    """`sources` without the files in AFTERWARDS themselves. What these load does count, even if nobody else loads it."""
    base = Path(root or ROOT).resolve()
    after = {base / "tools" / x for x in AFTERWARDS}
    return [f for f in sources(base) if f not in after]


@functools.lru_cache(None)
def native():
    """{name: digest} of what planners read from the sources of the plugins. Mostly it is a few lines in a long file, and then only these lines count."""
    from pare_opt_parsers import kernels as parsers
    from pare_opt_x86 import kernels as seq
    from pare_opt_x86_ext import kernels as vec

    def ask(what):
        try:
            return what()
        except (SystemExit, OSError, AttributeError, KeyError) as e:  # the planner will say the same, but then it has to be asked again after a repair
            return f"{type(e).__name__}: {e}"
    return {"seq": ask(seq.evis_digest) or ask(seq.digest),  # evis_seq_kernels.inc, and the one line SEQ_IR= of build_evis.sh
            "parsers": ask(parsers.digest),                  # the version of the class "nib" in evis_seq.cpp
            "copy": ask(vec.copy_text),                      # the text of kCopy, which has to be the same in pare_x86_ext.cpp and in evis_vec_symbolic.cpp
            "x86_ext": ask(vec.digest)}                      # all of pare_x86_ext.cpp: surveys of that plugin are accepted too


def _built():
    """The digests of the kernels in the libevis.so that is in use, and what the planner for vectors compares a survey with. A build that only changes a
    hint or a word in a log leaves them alone."""
    from evis_cli import driver
    from pare_opt_x86_ext import kernels
    try:
        return [driver.Libevis().digests(), kernels.evis_digest()]
    except (driver.Unavailable, driver.Failed):
        return [None, kernels.evis_digest()]


def _family(path):
    return path.name if path.name in READS else path.parent.name


def _subfamily(path):
    if path.name in _SUBFAMILIES and path.parent.name == "vec":
        return path.name
    return _family(path)


def depends(ctx, *survey, **more):
    """One digest over all that decides what a planner says about a compilation: the code above, both solvers, what the planner takes from the plugin, the
    contracts, what their summaries say, and these files or folders of the survey, without the folders in them: <survey>/vec/coldexit is for another planner
    than <survey>/vec. `more`: settings that change the answer. An old answer is found for the very same input and for no other.

    Only the planners in LOADS_PLUGIN run libevis.so, and only for them its bytes count. The result also knows what one loop alone depends on, see `Depends`."""
    from evis_cache import config
    survey = [Path(p) for p in survey]
    families = {_family(p) for p in survey} or {None}
    subfamilies = {_subfamily(p) for p in survey} or {None}
    known = families <= set(READS)
    known_sub = known and subfamilies <= set(_FAMILY_GRAPH)
    so = plugin() if not known or families & LOADS_PLUGIN else None
    steer = sorted((k, v) for k, v in os.environ.items() if k.startswith(("EVIS_", "PARE_")) and not NEUTRAL.fullmatch(k))
    said = native() if not known or any(READS[f] for f in families) else {}
    code_digest = code(frozenset(subfamilies)) if code is _CODE and known_sub else code()
    base = [code_digest, config.solver_fingerprint(), so and _hashed([so]), _built() if not known or families & CHECKS_DIGEST else None,
            {k: x for k, x in said.items() if not known or any(k in READS[f] for f in families)},
            _hashed([ROOT / "tools" / x for x in AFTERWARDS], ROOT) if not known or families & MAKES_COSTS else None, steer, more]
    inside = [f for p in survey for f in (files(p, "*") if p.is_dir() else [p]) if f.is_file()]
    # The names of these files have the number of a process in them, so only what is in them counts.
    cfiles = files(ctx.contracts, "*.jsonl")
    cstamp = tuple((f.name, s.st_mtime_ns, s.st_ctime_ns, s.st_size, s.st_ino) for f, s in ((f, f.stat()) for f in cfiles))
    ckey = ("contract_hashes", cstamp)
    chashes = ctx.memo.get(ckey)
    if chashes is None:
        chashes = [hashlib.sha256(f.read_bytes()).hexdigest() for f in cfiles]
        ctx.memo[ckey] = chashes
    data = sorted([*(hashlib.sha256(f.read_bytes()).hexdigest() for f in inside), *chashes])
    out = Depends(_digest([base, data, ctx.said()]))
    if known and len(survey) == 1 and (survey[0].is_dir() or survey[0].suffix == ".jsonl"):
        out.base, out.ctx, out.folder, out.family, out.subfamily = _digest(base), ctx, survey[0], next(iter(families)), next(iter(subfamilies))
    return out


def _digest(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()


@functools.lru_cache(None)
def _target_readers():
    """Files in `_planning()` that inspect a contract's target/features metadata."""
    here = Path(__file__).resolve()
    base = ROOT.resolve()
    tools = base / "tools"
    after = {tools / x for x in AFTERWARDS}
    all_src, sess = _sources_with_session(base)
    planned = [f for f in all_src if f not in after]
    out = set()
    for f in planned:
        if f == here:
            continue
        if sess.mem is not None and f.suffix == ".py":
            rel = f.relative_to(tools).as_posix()
            st = sess.py_stats.get(rel)
            hit = sess.mem.get(rel)
            if hit is not None and st is not None and hit[:4] == st:
                if hit[5]:
                    out.add(rel)
                continue
        if _TARGET_RE.search(f.read_bytes()):
            out.add(f.relative_to(tools).as_posix())
    return frozenset(out)


def blind_to_target():
    """Do the active planners ignore the processor features that a contract names?
    `pare_opt_parsers/prefix_xor.py` checks `pclmulqdq` only when EVIS_PARSER_BITS=1 (handled per-family below).
    Any other reader disables cross-feature sharing everywhere automatically."""
    return not (_target_readers() - {"pare_opt_parsers/prefix_xor.py"})


def _blind_for(family):
    if not blind_to_target():
        return False
    return not (family == "parsers" and os.environ.get("EVIS_PARSER_BITS", "0") == "1" and "pare_opt_parsers/prefix_xor.py" in _target_readers())


_COMPILED_SUBFAMILIES = frozenset(("vec", "reduce", "coldexit", "dynout", "walker"))


def _needed_block_artifacts(used, subfamily):
    """(compiled_names, ir_fn_names, frozen_text_names) referenced in `.ll` by the turns in `used`."""
    need_code, need_ir, need_text = set(), set(), set()
    for t in used.values():
        if not isinstance(t, dict):
            continue
        for k in ("lanes", "copy"):
            if isinstance(t.get(k), dict) and isinstance(t[k].get("name"), str):
                need_ir.add(t[k]["name"])
        for b in t.get("blocks", ()):
            if not isinstance(b, dict):
                continue
            if isinstance(b.get("name"), str):
                need_code.add(b["name"])
                if subfamily == "walker":
                    need_text.add(b["name"])
            if isinstance(b.get("fold"), str) and b["fold"]:
                need_code.add(b["fold"])
            for k in ("units", "slack"):
                for u in b.get(k, ()):
                    if isinstance(u, str) and u:
                        need_code.add(u)
            for k in ("enter", "page", "entrance", "entrance_slack"):
                if isinstance(b.get(k), dict) and isinstance(b[k].get("name"), str):
                    need_ir.add(b[k]["name"])
            for x in b.get("done", ()):
                if isinstance(x, dict) and isinstance(x.get("name"), str):
                    need_ir.add(x["name"])
    return tuple(sorted(need_code)), tuple(sorted(need_ir)), tuple(sorted(need_text))


def _frozen_text_hash(text):
    """Digest over the exact inputs inspected by `walker_proofs.unfrozen` (parameter names + IR body), ignoring target-feature attributes."""
    head, *lines = text.splitlines()
    params = re.findall(r"%[\w.]+", head[head.index("("):]) if "(" in head else [head]
    return _digest([params, lines])


def _compiled_blocks_bundle(ctx, blocks, subfamily, all_need_code):
    """Lazily compile & extract `.ll` artifacts once per `(subfamily, blocks)` file, returning `(codes, ir_bodies, texts)` or None on fallback."""
    key = ("compiled_blocks", subfamily, str(blocks))
    if key in ctx.memo:
        return ctx.memo[key]
    if subfamily not in _COMPILED_SUBFAMILIES:
        ctx.memo[key] = None
        return None
    try:
        if subfamily == "vec":
            from pare_opt_x86_ext import machine, proofs
            codes = machine.compiled(blocks, all_need_code) if all_need_code else {}
            ir_bodies, texts = proofs.functions(blocks), {}
        elif subfamily == "reduce":
            from pare_opt_x86_ext import proofs, reduce_proofs
            codes = reduce_proofs.compiled(blocks, all_need_code) if all_need_code else {}
            ir_bodies, texts = proofs.functions(blocks), {}
        elif subfamily == "coldexit":
            from pare_opt_x86_ext import coldexit_proofs
            codes = coldexit_proofs.compiled(blocks, all_need_code) if all_need_code else {}
            ir_bodies, texts = coldexit_proofs.functions(blocks), {}
        elif subfamily == "dynout":
            from pare_opt_x86_ext import dynout_proofs, proofs
            codes = dynout_proofs.compiled(blocks, all_need_code) if all_need_code else {}
            ir_bodies, texts = proofs.functions(blocks), {}
        else:  # walker
            from pare_opt_x86_ext import walker_proofs
            codes = walker_proofs.compiled(blocks, all_need_code) if all_need_code else {}
            ir_bodies, texts = walker_proofs.functions(blocks), walker_proofs.texts(blocks)
        bundle = (codes, ir_bodies, texts)
    except (SystemExit, OSError, ValueError, RuntimeError):
        bundle = None
    ctx.memo[key] = bundle
    return bundle


def _block_key(ctx, blocks, used, subfamily, all_need_code, raw_hash):
    """Second-pass cache key for compiled blocks: hashes post-stripping x86-64 bytes + IR entrance/page/done bodies
    for ONLY the blocks referenced by `used`. Falls back conservatively to raw `.ll` bytes (`raw_hash`) on any miss or error."""
    need_code, need_ir, need_text = _needed_block_artifacts(used, subfamily)
    if not need_code and not need_ir and not need_text:
        return None
    bundle = _compiled_blocks_bundle(ctx, blocks, subfamily, all_need_code)
    if bundle is None:
        return raw_hash
    codes, ir_bodies, texts = bundle
    if not (all(n in codes for n in need_code) and all(n in ir_bodies for n in need_ir) and all(n in texts for n in need_text)):
        return raw_hash
    return _digest([
        "compiled_blocks_v1",
        {n: hashlib.sha256(codes[n]).hexdigest() for n in need_code},
        {n: hashlib.sha256(ir_bodies[n].encode()).hexdigest() for n in need_ir},
        {n: _frozen_text_hash(texts[n]) for n in need_text},
    ])


class Depends(str):
    """The digest of `depends`, and `of(name)`: what the answer about one loop depends on. A planner looks at a loop with the contracts of its function and of
    all that it calls, and with the rows of the survey about this function in all modules. Another function of the program has no say.

    Two builds for processors with other features have the same loops and another fingerprint for every function, since the features are in it. So the
    fingerprints are numbered here and `remembered` puts in those that this survey has: the answer is what the planner would say, about these very
    functions. For compiled vector blocks, the second-pass key hashes the actual compiled (and `.rodata`-stripped) machine code and entrance IR bodies
    referenced by that function's turns, sharing cached verdicts whenever LLVM emits identical machine code across target feature sets."""
    ctx = folder = family = subfamily = base = None

    def of(self, name):
        """(digest, the fingerprints that stand for <ir 0>, <ir 1>, ...). Without a function that is known here it is the digest over everything."""
        function = name[1] if self.family == "hints" and len(name) > 1 else name[0]
        if self.ctx is None or function not in (rows := self._rows()):
            return str(self), ()
        memo = self.ctx.memo.setdefault(("of", str(self)), {})
        if function not in memo:
            resolved = []
            for module, hook, base_text, mine, blk_info in rows[function]:
                blk_digest = _block_key(self.ctx, *blk_info) if blk_info is not None else None
                text = json.dumps([base_text, blk_digest], sort_keys=True) if blk_digest is not None else base_text
                resolved.append((module, hook, text, mine))
            prints, texts = [], []
            for *_, text, mine in sorted(resolved):
                prints += [x for x in mine if x not in prints]
                texts.append(text)
            for i, x in enumerate(prints):
                texts = [t.replace(x, f"<ir {i}>") for t in texts]
            memo[function] = _digest([self.base, _contracts_of(self.ctx, function, self.family), texts, self.ctx.memo["tables", str(self)]]), tuple(prints)
        return memo[function]

    def prints(self):
        """The fingerprints of all functions of the survey"""
        return frozenset() if self.ctx is None else frozenset(p for rows_ in self._rows().values() for _, _, _, mine, _ in rows_ for p in mine)

    def _rows(self):
        """{function: [(module, hook, text, fingerprints, block_info_or_None)]}"""
        memo = self.ctx.memo
        if ("rows", str(self)) in memo:
            return memo["rows", str(self)]
        out, tables = {}, set()
        targets = [self.folder] if self.folder.is_file() else sorted(x for x in files(self.folder, "*") if x.is_file() and x.suffix in (".json", ".jsonl"))
        seen_hooks = {}
        if self.folder.is_file() and self.family == "subset_scan.jsonl":
            for (fn, hk), ir in fp_index(self.folder.parent).items():
                seen_hooks.setdefault((fn, ir), []).append(hk)
        for f in targets:
            if f.suffix == ".jsonl":
                for r in rows(f):
                    fn, ir = r.get("function"), r.get("ir")
                    if not fn:  # nobody knows whom it is about, so it is about all of them
                        tables.add(json.dumps(r, sort_keys=True))
                        continue
                    extra = sorted(seen_hooks.get((fn, ir), ())) if self.family == "subset_scan.jsonl" else None
                    payload = json.dumps([r, extra], sort_keys=True) if extra is not None else json.dumps(r, sort_keys=True)
                    out.setdefault(fn, []).append((r.get("module", ""), r.get("hook") or EARLY, payload, tuple(x for x in (r.get("fingerprint"), ir) if x), None))
                continue
            m = read(f)
            loops, turns, blocks = {}, m.get("turns") or {}, f.with_suffix(".ll")
            for x in m.get("loops", ()):
                if x.get("function"):
                    loops.setdefault(x["function"], []).append(x)
                else:
                    tables.add(json.dumps(x, sort_keys=True))
            has_blocks = blocks.is_file()
            raw_hash = hashlib.sha256(blocks.read_bytes()).hexdigest() if has_blocks else None
            all_need_code = _needed_block_artifacts(turns, self.subfamily)[0] if has_blocks else ()
            tables.add(json.dumps(m.get("tables"), sort_keys=True))  # planners look for a table by its name, in whatever module it is
            shared = {k: x for k, x in m.items() if k not in ("functions", "loops", "turns", "tables")}
            for name in m.get("functions", {}).keys() | loops.keys():
                x, mine = m.get("functions", {}).get(name), loops.get(name, [])
                used = {y[k]: turns.get(y[k]) for y in mine for k in ("turn", "samples") if y.get(k)}
                compiled = any(isinstance(b, dict) for t in used.values() for b in (t or {}).get("blocks", ()))
                has_ir = any(isinstance((t or {}).get(k), dict) for t in used.values() for k in ("copy", "lanes"))
                blk_info = (blocks, used, self.subfamily, all_need_code, raw_hash) if has_blocks and (compiled or has_ir) else None
                ir = x.get("ir") if isinstance(x, dict) else x
                out.setdefault(name, []).append((m.get("module", ""), m.get("hook") or EARLY, json.dumps([shared, x, mine, used], sort_keys=True), (ir,) if ir else (), blk_info))
        memo["rows", str(self)], memo["tables", str(self)] = out, sorted(tables)
        return out


def _contracts_of(ctx, function, family=None):
    """One digest over the contracts of a function and of everything it runs, however deep, and what LLVM made of it in the end"""
    memo = ctx.memo
    if "calls" not in memo:
        graph, own, calls = summaries.region_graph(ctx.regions), {}, {}
        name = [c["metadata"].get("function") for c in ctx.regions]
        for i, below in enumerate(graph.below):
            own.setdefault(name[i], []).append(i)
            calls.setdefault(name[i], set()).update(name[k] for k in below)
        ends = {}
        for p in ctx.finished:
            ends.setdefault(p["function"], []).append(p)
        memo.update(calls=calls, own=own, ends=ends, texts={})
    calls, own, ends, texts = (memo[k] for k in ("calls", "own", "ends", "texts"))

    hide = _blind_for(family)

    def text(f):
        key = (hide, f)
        if key not in texts:
            plain = [{**c, "metadata": {k: x for k, x in c["metadata"].items() if k != "target" or not hide}} for c in (ctx.regions[i] for i in own.get(f, ()))]
            texts[key] = _digest(sorted(json.dumps(c, sort_keys=True) for c in plain))
        return texts[key]
    seen, todo = {function}, [function]
    while todo:
        new = calls.get(todo.pop(), set()) - seen
        seen |= new
        todo += new
    said = summaries.fingerprint({"\0".join(k): s for f in seen for i in own.get(f, ()) if (k := summaries.region_key(ctx.regions[i])) in ctx.summaries and (s := ctx.summaries[k]) is not None})
    return _digest([text(function), sorted(text(f) for f in seen - {function}), said, sorted(json.dumps(p, sort_keys=True) for p in ends.get(function, ()))])


def _numbered(x, prints, others=frozenset()):
    """An answer without the fingerprints of this build. None if that could not be undone, or if it still names one of `others`: then it is also about a
    function that its key says nothing about."""
    text = json.dumps(x)
    if "<ir " in text:
        return None
    for i, p in enumerate(prints):
        text = text.replace(p, f"<ir {i}>")
    return json.loads(text) if others.isdisjoint(re.findall(r"[0-9a-f]{64}", text)) else None


def _filled(x, prints):
    """And back, with the fingerprints of another build. None if it names one that this build does not have."""
    text = json.dumps(x)
    for i, p in enumerate(prints):
        text = text.replace(f"<ir {i}>", p)
    return None if "<ir " in text else json.loads(text)


# Kinds with an answer from `_unfinished` in this process. The plan then lacks what the planner that ran out of time did not get to, and has to say so.
LATE = set()


def _unfinished():
    """The cache for answers of planners that ran out of time, or None. dev84.py plans the two builds of a split one after the other and names a folder for just
    these two, which it removes afterwards. So nobody waits twice for the same loop in one run, both plans lack the same, and the next run asks again."""
    from evis_cache import artifact_cache, config
    folder = os.environ.get("EVIS_DEV84_CHAIN")
    return artifact_cache.ArtifactCache(folder, config.hmac_key()) if folder and Path(folder).is_dir() else None


def remembered(kind, about, names, work, whole=lambda: True, cache_missing=False, late=None, refusals=None):
    """{name: what `work` found for it}. `names`: lists of strings and numbers as tuples. `work(missing)` returns such a dict for those that nobody
    has asked about yet. `about()` gives the digest from `depends`, and is not called if there is no cache. If that one knows what a single name
    depends on, an answer stays as long as nothing changes for this name, and is good for every build in which that is the same.

    When cache_missing=False (default), only found entries are kept. When cache_missing=True, clean negative planner verdicts
    are cached as {"__evis_none__": True} so warm iterations do not re-solve hundreds of non-matching loops.
    Optional refusals[name] holds diagnostic rows supplied by work or restored on a hit. A successful
    retry can have rows too. These belong to the cached answer, never the question or the plan.

    If whole() is False, the planner ran out of time. `late()` says for which names, and is also asked after `work`: what was found for these, or not found,
    is kept for the other build of the same run only (`_unfinished`), and everything else for good. Without `late`, or if it has none of `names` to
    say, it may have been any of them, and nothing is kept for good."""
    from evis_cache import artifact_cache, config
    names = list(dict.fromkeys(names))
    if not names:
        return {}
    kept, known, places, others = config.enabled(), {}, {}, frozenset()
    unfinished = _unfinished() if kept else None
    if kept:
        what = about()
        costs = [_hashed([ROOT / "tools" / x for x in AFTERWARDS], ROOT)] if kind in KEEPS_COSTS else []
        others = what.prints() if isinstance(what, Depends) else others
        for n in names:
            digest, prints = what.of(n) if isinstance(what, Depends) else (what, ())
            places[n] = [digest, list(n), *costs], prints
            if (x := artifact_cache.get(kind, places[n][0])) is not None and (x := _filled(x, prints)) is not None:
                known[n] = x
            elif unfinished and (x := unfinished.get(kind, places[n][0])) is not None and (x := _filled(x, prints)) is not None:
                known[n] = x
                LATE.add(kind)
    missing = [n for n in names if n not in known]

    def negative(x):
        return isinstance(x, dict) and x.get("__evis_none__") is True

    def keep(n, x):
        question, prints = places[n]
        store = unfinished if n in cut else artifact_cache
        if store is None or (answer := _numbered(x, prints, others)) is None:
            return
        if refusals is not None and (rows := refusals.get(n)):
            # A diagnostic mentioning another function's IR must not make a cacheable plan uncacheable.
            if (rows := _numbered(rows, prints, others)) is not None:
                payload = answer if negative(answer) else {"__evis_found__": answer}
                answer = {**payload, "refusals": rows}
        store.put(kind, question, answer)
    if missing:
        found = json.loads(json.dumps(list(work(missing).items())))  # as it would come out of the cache
        found_keys = set()
        cut = frozenset(map(tuple, late() if late else ())) & frozenset(names)
        if not cut and not whole():
            cut = frozenset(names)
        for n, x in found:
            tn = tuple(n)
            found_keys.add(tn)
            known[tn] = x
            if tn in places:
                keep(tn, x)
        if cache_missing and kept:
            for n in missing:
                if n not in found_keys:
                    known[n] = {"__evis_none__": True}
                    keep(n, known[n])
    out = {}
    for n in names:
        if n not in known:
            continue
        x = known[n]
        if negative(x):
            if refusals is not None and x.get("refusals"):
                refusals[n] = x["refusals"]
            continue  # including legacy sentinels without rows
        if isinstance(x, dict) and "__evis_found__" in x and "refusals" in x:
            if refusals is not None:
                refusals[n] = x["refusals"]
            x = x["__evis_found__"]
        out[n] = x
    return out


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

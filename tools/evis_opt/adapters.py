"""The plans of the six older planners as `OptCandidate`s, and from there as one evis.plan.v1.

    from_x86          pare_opt_x86         scans, limbs, hex, Adler, CRC
    from_x86_ext      pare_opt_x86_ext     loops as vectors, copies
    from_pixel        pare_opt_pixel       16-bit pixel formulas
    from_parsers      pare_opt_parsers     runs over idle bytes, states as bits
    from_hints        pare_opt_hints       closed edges, known bits, tables, second versions of loops
    from_clang_guard  pare_clang           guards against overlapping buffers
    from_callee_vec   pare_opt_x86_ext     loops as vectors in which a function was put in place of its call

Each reads a plan file as its planner wrote it and checks the digests in it first. The planners of Wave G have no format of their own. They make
candidates, and `from_subset_scan`, `from_coldexit`, `from_dynout`, `from_walker` and `from_varint` take those: they look at what the plugin cannot do without, and
add what only shows from here: which bytes stay in the function, and that a function without calls has to align its stack for one. Proofs are taken over by
their ids, and the evidence goes along. Nothing is proved here and nothing is made up: what a plan does not say about its loop comes from the contracts
(`Loops`), and where there are none, from the assumption written down in `Loops.facts`.

The older plans have no costs. The numbers in `KERNELS` are counts of the instructions in the kernels that the older plugins emit (Wave D,
`tools/pare_opt_x86/proofs.py: compiled`, and the assembly texts). What the scalar loop costs is an estimate: half of its LLVM instructions,
since phis and branches are free or fused, and never less than what such a loop needs at the least. They rank candidates and feed the gates.
They are no measurement.
"""
import argparse
import collections
import dataclasses
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

from evis_opt import arbiter, plan_schema  # noqa: E402
from evis_opt.types import CostVector, LoopFacts, OptCandidate  # noqa: E402
from pare_contract import schema  # noqa: E402
from pare_opt_x86 import byte_class  # noqa: E402

EARLY, LATE = "OptimizerEarly", "VectorizerStart"
_HOOK = {"optimizer_early": EARLY, "vectorizer_start": LATE}


class AdapterError(ValueError):
    """The older plan is damaged, or it says something that has no place in the new one."""


@dataclasses.dataclass(frozen=True)
class Kernel:
    """Counted in the code of the older plugins: instructions in one round, the turns that a round does, instructions to get in and out,
    bytes of the whole. `scalar`: what a turn of the original loop needs at the least."""
    round: float
    turns: int
    entry: float
    size: int
    scalar: float
    outlined: bool = False

    @property
    def per_turn(self):
        return self.round / self.turns


GUARD = 4  # count the turns that are left, compare, branch, vzeroupper
KERNELS = {
    "limbs": Kernel(46, 8, GUARD + 24, 327, 10.5, outlined=True),       # 8 limbs a round. A call, five registers saved and restored
    "hex_decode": Kernel(22, 16, GUARD + 8, 122, 12),
    "hex_encode": Kernel(10, 16, GUARD + 5, 46, 7),
    "adler4": Kernel(16, 8, GUARD + 14, 85, 12),
    "crc32c": Kernel(4, 8, GUARD + 2, 12, 5),
    "crc32c_step": Kernel(1, 1, GUARD + 2, 12, 5),                      # one `crc32` instruction for each turn, whatever its width
    "crc_fold": Kernel(20, 64, GUARD + 17 + 24, 295, 5),                # `turns` are bytes here, 64 a round
    "copy": Kernel(4, 32, GUARD + 18, 1100, 5, outlined=True),
    "bits": Kernel(45, 32, GUARD + 20, 420, 9),                         # by hand from the source, the kernel is built in IR
}
# Unrolled rows of big numbers. They stand where the old code stood: no loop is entered, no turns are counted, nothing is peeled. So a "turn" is all rows of the
# region, once. What LLVM needs for one limb is measured: the instructions of a function as it is, less those of the same function with its rows in, plus those of the rows.
# Fitted over 84 functions, 48 of them from bls12_381, with a mean error of 11%, and set a little below the fit. `test_evis_w3_unrolled_limbs.py: Price` looks at it again.
ROW_LIMB = {("mac", "constant"): 4.8, ("mac", "loads"): 5.7, ("mac", "slots"): 5.7, ("sub", "i128"): 4.2, ("sub", "carry64"): 5.3,
            ("sub", "overflow"): 1.0}  # LLVM makes `sbb` of llvm.usub.with.overflow by itself, and there is nothing to win
ROW_CALL, ROW_GUARD = 5, 5  # a row in memory is a leaf function: call, three moves for what it gets, return. And the question whether two areas are apart
CLASS = {"low": (8, 208), "high": (8, 207), "full": (15, 285), "eq1": (3, 184), "eq2": (5, 192), "eq3": (7, 200), "range": (5, 193), "sign": (2, 180), "nib": (4, 189),
         "rows": (11, 285)}  # class of bytes -> (instructions for 32 bytes, bytes of kRun with it)
SCAN_SIZE = {"low": 208, "high": 205, "full": 247, "eq1": 132, "eq2": 156, "eq3": 180, "range": 159, "sign": 120}
SEARCH_LOOP, SEARCH_ENTRY = 7, 9  # kScan and kRun without their class of bytes
SEARCH_SCALAR, LANES_ENTRY, BYTES_PER_INSTRUCTION = 4, 9, 6


# -- what is known about the loops ------------------------------------------------------------------------------------------

PROFILE, PROFILE_FILES = "evis.loop_profile.v1", "*.evisprof"


class Loops:
    """The facts of the gates for every loop in a folder of contracts, as layer 1 wrote them. How often a loop runs stands in a file of its own next to them
    (loop_profile.evisprof). Contracts from before that file are as good as ever, and then nobody knows it."""

    def __init__(self, folder=None, *, output=None):
        self.of, vector = {}, set()
        if output is None and folder and Path(folder).is_dir():
            try:
                output = schema.load(folder, check=False)
            except (schema.SchemaError, ValueError):
                output = None
        if output is not None:
            for x in output.contracts:
                if x.get("kind") == "loop":
                    m = x["metadata"]
                    self.of.setdefault((m["function"], m["hook"], m["header_block"]), x)
                elif x.get("loops") and "vectorized_loops" in x:
                    vector |= {(x["function"], y["source"]) for y in x["loops"] if y["kind"] == "vector" and y.get("source")}
            for x in output.post_opt:
                if x.get("loops") and "vectorized_loops" in x:
                    vector |= {(x["function"], y["source"]) for y in x["loops"] if y["kind"] == "vector" and y.get("source")}
        else:
            for f in sorted(Path(folder).glob("*.jsonl")) if folder else ():
                for line in f.read_text(encoding="utf-8").splitlines():
                    x = json.loads(line)
                    if x.get("kind") == "loop":
                        m = x["metadata"]
                        self.of.setdefault((m["function"], m["hook"], m["header_block"]), x)
                    elif x.get("loops") and "vectorized_loops" in x:
                        vector |= {(x["function"], y["source"]) for y in x["loops"] if y["kind"] == "vector" and y.get("source")}
        self.vector = vector
        self.count = collections.Counter(k[:2] for k in self.of)
        self.profile = _profile(folder) if folder else {}

    @classmethod
    def from_output(cls, output, folder=None):
        """Build from an already-parsed `schema.Output` without re-reading contract JSONL files."""
        return cls(folder, output=output)

    def __bool__(self):
        return bool(self.of)

    def contract(self, function, hook, header):
        return self.of.get((function, hook, header))

    def parents(self, function, hook, header):
        out, c = [], self.contract(function, hook, header)
        while c and (up := c["metadata"].get("parent_header")) is not None and up not in out:
            out.append(up)
            c = self.contract(function, hook, up)
        return tuple(reversed(out))

    def facts(self, function, hook, header, data_exit, **more):
        """Without a contract: one loop around nothing, but in a function with others, which is the harder case for code size. The older
        planners have left out what LLVM vectorizes, if that was known."""
        c, more = self.contract(function, hook, header), {**self.seen(function, hook, header), **more}
        if c is None:
            return LoopFacts(data_dependent_exit=data_exit, depth=1, function_loops=2, llvm_vectorized=False, **more)
        m, most = c["metadata"], c.get("trip", {}).get("constant_max")
        most = int(most) if isinstance(most, int) or isinstance(most, str) and most.isdigit() else None
        return LoopFacts(data_dependent_exit=data_exit, depth=m.get("depth", 1), function_loops=max(1, self.count[function, hook]),
                         llvm_vectorized=bool(m.get("innermost")) and (function, m.get("source")) in self.vector, parents=self.parents(function, hook, header),
                         max_turns=None if most is None or most >= 1 << 40 else most + 1,  # it counts the ways back to the header
                         **{"tables": sum(r["kind"] == "lut" for r in c.get("footprint", {}).get("ranges", ())), **more})

    def scalar(self, function, hook, header, least):
        c = self.contract(function, hook, header)
        return max(least, c["metadata"].get("instructions", 0) / 2) if c else least

    def seen(self, function, hook, header):
        """What the profile says about a loop, as fields of `LoopFacts`"""
        return self.profile.get((function, hook, header), {})

    def again(self, c):
        """A candidate with the profile of this folder. Its planner may have been asked for other contracts of the same loop: a profile is in no key of a cache."""
        nobody = {"header_freq_milli": None, "backedge_ppm": None, "is_leaf": False, "has_pgo": False}
        return c if c.loop is None else dataclasses.replace(c, loop=dataclasses.replace(c.loop, **{**nobody, **self.seen(c.function, c.plan_hook, c.header_block)}))


def _profile(folder):
    """{(function, hook, header): fields of `LoopFacts`}. Speed is all that depends on it, so a line that cannot be read is no reason to stop. Of a function that is
    not the same in two modules nothing is known: a plan has one entry for both."""
    out, number = {}, lambda x: type(x) is int and x >= 0  # noqa: E731
    for f in sorted(Path(folder).glob(PROFILE_FILES)):
        for line in f.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                x = json.loads(line)
                if x["schema"] != PROFILE or not number(x["header_freq_milli"]) or not number(x["backedge_ppm"]) or x["backedge_ppm"] > 10**6:
                    continue
                at, said = (x["function"], x["hook"], x["header"]), {"header_freq_milli": x["header_freq_milli"], "backedge_ppm": x["backedge_ppm"], "is_leaf": x["is_leaf"] is True, "has_pgo": x["has_pgo"] is True}
                if out.setdefault(at, said) != said:
                    out[at] = {}
            except (ValueError, KeyError, TypeError):
                continue
    return out


NOTHING = Loops()


# -- reading the older plans --------------------------------------------------------------------------------------------------

def _sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def _sealed(path):
    """x86, x86_ext and parsers share one format: a digest over the lines `key=value` of an entry, and one over all of them."""
    d = json.loads(Path(path).read_text())
    if d.get("version") != 1 or not isinstance(d.get("entries"), list):
        raise AdapterError(f"{path}: not a plan of version 1")
    for e in d["entries"]:
        if _sha("".join(sorted(f"{k}={v}\n" for k, v in e.items() if k != "digest"))) != e.get("digest"):
            raise AdapterError(f"{path}: an entry was changed: {e.get('function')}")
    if _sha(d["kernels"] + "\n" + "".join(e["digest"] + "\n" for e in d["entries"])) != d.get("digest"):
        raise AdapterError(f"{path}: the list of entries was changed")
    return d


def _evidence(path, inside=None):
    f = Path(path).with_suffix(".proofs.json")
    d = json.loads(f.read_text()) if f.exists() else {}
    return d.get(inside, {}) if inside else d


def _list(text):
    return [x for x in str(text).split(",") if x]


def _enough(turns, entry):
    """An entry that costs a lot is only worth it from 32 turns on. That is a number that the planner may choose, and more turns are always safe."""
    return max(turns, arbiter.HEAVY_TURNS) if entry > arbiter.HEAVY_ENTRY else turns


def _outlined(facts):
    """Scans, runs of parsers and folds of a CRC become functions of their own where a function has more than one loop. In front of the only loop
    of its function the code stays in line."""
    return facts.function_loops > 1


LENGTH_TEST = 2  # uops of one test in front of a kernel: take one number from the other, then compare and jump, which the processor does as one
FORKS = 3  # uops more if data decides what a turn does: the kernel then keeps count of whether it pays, and asks that before it begins
APART = 4  # uops that ask whether two areas are apart
STUB = 24  # bytes that stay in the function if the way behind a gate is moved out: compare, branch, call, and the branch on what comes back
LONGEST = 96  # LLVM instructions of a turn that the plugin still copies (kLongest in evis_seq_parsers.cpp)
SPILL = 0.25  # uops for an instruction of a block that goes to the stack, on top of the one that it is anyway. Fitted, see `vec.after_slp`


def _copies(turns, scalar):
    """Bytes of the turns that are peeled. They are copies of the turn in front of the loop, also where the kernel behind them is a function of its own."""
    return round(turns * scalar * BYTES_PER_INSTRUCTION)


def _bytes(apart, kernel, copies=0):
    """What stays in the function and what goes into one of its own, as fields of `CostVector`"""
    return {"inline_bytes": (STUB if apart else kernel) + copies, "helper_bytes": kernel if apart else 0}


def _front(uops, facts, apart):
    """What a run pays that is too short, `uops` without the call. A function that calls nothing does not align its stack. With a kernel of its own it has to, and that
    stands at its beginning, where everybody comes by."""
    return uops + (arbiter.PUSH if apart and facts.is_leaf else 0)


BACKOFF = "first", "ask", "cap"  # of a kernel that notices when it does not pay: bytes until the first try, turns until the next one, and how far that number may grow


def _skipped(e):
    """How many of the 256 bytes a search runs over. The planner writes it down for people only (`idle` in the evidence), so it is read off the tables that the kernel gets:
    those are what was proved, and an older plan without evidence has them as well. None if they are not the tables of this class: then nobody knows, and the arbiter says no."""
    try:
        name, rows = e["class"], [bytes.fromhex(x) for x in _list(e["tables"])]
        if (name in ("eq1", "eq2", "eq3") and len(rows) != int(name[2])) or any(len(r) != 16 for r in rows):
            return None
        return len(byte_class.skipped(name, rows))
    except (ValueError, IndexError):
        return None


def _backoff(e, where):
    """Those of the three numbers that an entry has. They go into the plan as they are. Without them the plugin does what it always did"""
    out = {k: e[k] for k in BACKOFF if e.get(k) is not None}
    if bad := [k for k, x in out.items() if type(x) is not int or x < 0]:
        raise AdapterError(f"{where}: {bad[0]} is not a number: {out[bad[0]]!r}")
    return out


def _backs_off(c):
    """Does this kernel stop trying where it does not pay? Those over bytes say so with their numbers. One for vectors says `backoff`, or it writes several elements for some:
    those that the plugin makes always keep count (`Credit` in evis_vec_dynout.cpp)."""
    moved = c.params.get("dynout")
    moved = moved if isinstance(moved, dict) else {}
    return bool(_backoff(c.params, c.label)) or any(x.get("backoff") for x in (c.params, moved, c.evidence)) or moved.get("mode") == "expand" and bool(c.evidence.get("forks"))


def block_cost(steps, cost, lanes, spill_ops=0, slp_uops=None):
    """(what a turn costs without a block of vectors, what it costs in it). `cost`: instructions of the block for each turn. A block with more values than registers keeps
    the rest on the stack, and where LLVM makes vectors out of a single turn by itself the steps of that turn say too much."""
    return steps if slp_uops is None else slp_uops, cost + SPILL * spill_ops / lanes


def _hook(path, e):
    """The place in the pipeline that an entry was proved for. Planners that know of only one do not say it."""
    hook = e.get("hook") or "optimizer_early"
    if hook not in _HOOK:
        raise AdapterError(f"{path}: no such hook: {hook}")
    return hook


def _candidate(e, engine, kind, hook, params, cost, loop, evidence):
    return OptCandidate(engine, kind, evidence.get("module", ""), e["function"], hook, e["ir"], e["header"], e["region"], str(evidence.get("contract", "")), params, cost, e["proof"], evidence, loop)


def row_cost(rows):
    """What unrolled rows cost as they are and as kernels, from the lines that the planner has proved (`rows` in its evidence). Nothing is paid once and for all: entry 0.
    The kernels take the place of the old code, so what grows is only the difference, and that is negative. A row in memory is a call each time."""
    before = after = helper = 0.0
    for r in rows:
        n, sub = r["limbs"], r["op"] == "sub"
        if r["mode"] == "memory":
            before += 6 * n - (0 if r["in"] else 4)
            after += 4 * n + 4 + ROW_CALL + (ROW_GUARD if r["guard"] else 0)
            helper = max(helper, 6 * (4 * n + 5))
            continue
        before += ROW_LIMB[r["op"], r["idiom"] if sub else r["source"]] * n + (r["in"] + r["out"] if r["idiom"] == "overflow" else 0)
        after += (n + r["in"] + r["out"] if sub else 3 * n + 2 + r["in"] + (n > 6)) + r["slots"]
    size = round(after * BYTES_PER_INSTRUCTION)
    return CostVector(before, after, 0, 0, 1, size, helper > 0, short_exit_uops=0, inline_bytes=max(0, round((after - before) * BYTES_PER_INSTRUCTION)), helper_bytes=round(helper))


def _rows(path, e, loops, evidence):
    """The candidate for an entry of `pare_opt_x86/limbs_unrolled.py`"""
    at, rows = (e["function"], e["hook"], e["header"]), evidence.get("rows")
    if not rows:
        raise AdapterError(f"{path}: no rows for {e['function']}: the .proofs.json is missing")
    if any(k not in r for r in rows for k in ("op", "limbs", "in", "out", "mode", "idiom", "source", "slots", "guard")):
        raise AdapterError(f"{path}: {e['function']}: a row without what it costs")
    if loops.contract(*at) is not None:  # inside of a turn, and how many turns there are makes no difference to it
        facts = dataclasses.replace(loops.facts(*at, data_exit=False), max_turns=None, data_dependent_exit=False)
    else:  # in no loop. The first block runs once in every call. How often another one does, nobody has said
        facts = LoopFacts(data_dependent_exit=False, depth=1, function_loops=loops.count[at[:2]], llvm_vectorized=False, **({"header_freq_milli": 1000, "backedge_ppm": 0} if e["header"] == 0 else {}))
    params = {"unrolled": True, "limbs": int(e["limbs"]), **({"mode": e["mode"]} if e.get("mode") else {}), "min": e["min"]}
    return _candidate(e, "evis_seq", "limbs", _HOOK[e["hook"]], params, row_cost(rows), facts, evidence)


def from_x86(path, loops=NOTHING):
    plan, proofs, out = _sealed(path), _evidence(path), []
    for e in plan["entries"]:
        at, kind = (e["function"], e["hook"], e["header"]), e["kind"]
        if kind == "scan":
            n, rows = CLASS[e["class"]][0], len(_list(e["tables"]))
            fold = e["peel"] == 0  # such a loop never leaves early, so nothing is peeled (planner.py: `folds`)
            facts = loops.facts(*at, data_exit=not fold, idle_bytes=_skipped(e))
            scalar, apart, more = loops.scalar(*at, SEARCH_SCALAR), _outlined(facts), _backoff(e, path)
            # In front of a fold stands one test of the length. In front of peeled turns there may be one too: `lowerScan` puts it there if the search begins
            # where its text begins. The plan does not say so, and here it is always counted.
            cost = CostVector(scalar, (SEARCH_LOOP + n) / 32, GUARD + SEARCH_ENTRY + n + rows, e["peel"], e["min"], (STUB if apart else SCAN_SIZE[e["class"]]) + _copies(e["peel"], scalar), apart,
                              short_exit_uops=_front(LENGTH_TEST, facts, apart), **_bytes(apart, SCAN_SIZE[e["class"]], _copies(e["peel"], scalar)), has_runtime_backoff=bool(more))
            params = {"loads": _list(e["loads"]), "class": e["class"], "tables": e["tables"], "every_turn": e["every_turn"], "peel": e["peel"], "min": e["min"], **more, **({"entry": e["entry"]} if "entry" in e else {})}
        elif kind == "limbs" and e.get("unrolled"):
            out.append(_rows(path, e, loops, proofs.get(e["proof"], {})))
            continue
        elif kind in KERNELS:
            k = KERNELS[kind]
            wide = len(_list(e["loads"])) if kind == "crc_fold" else 1  # bytes in a turn
            facts = loops.facts(*at, data_exit=False)  # a wrong hex digit is an error, not the usual end
            apart = k.outlined or (kind == "crc_fold" and _outlined(facts))
            cost = CostVector(loops.scalar(*at, k.scalar * wide), k.per_turn * wide, k.entry, 0, _enough(e["min"], k.entry), k.size, apart, short_exit_uops=_front(LENGTH_TEST, facts, apart), **_bytes(apart, k.size))
            params = {**({"loads": _list(e["loads"])} if "loads" in e else {}), **{k: e[k] for k in ("width", "order", "poly") if k in e}, "min": e["min"]}
        else:
            raise AdapterError(f"{path}: unknown kind {kind}")
        out.append(_candidate(e, "evis_seq", kind, _HOOK[e["hook"]], params, cost, facts, proofs.get(e["proof"], {})))
    return out


def from_x86_ext(path, loops=NOTHING):
    plan, proofs, out = _sealed(path), _evidence(path, "entries"), []
    for e in plan["entries"]:
        hook = _hook(path, e)
        at, x = (e["function"], hook, e["header"]), proofs.get(e["proof"], {})
        if e["kind"] == "copy":
            k = KERNELS["copy"]
            facts, params = loops.facts(*at, data_exit=False), {"lanes": 0, "turn_sha256": e["turn"]}
            cost = CostVector(loops.scalar(*at, k.scalar), k.per_turn, k.entry, 0, 16, k.size, k.outlined, short_exit_uops=_front(LENGTH_TEST, facts, k.outlined), **_bytes(k.outlined, k.size))
        else:
            if "cost" not in x:
                raise AdapterError(f"{path}: no cost for {e['function']}: the .proofs.json is missing")
            stops = any(p.get("name", "").startswith("page") or p.get("kind") == "page" for p in x.get("proofs", ()))
            facts, params = loops.facts(*at, data_exit=stops), {"lanes": e["lanes"], "turn_sha256": e["turn"]}
            apart, size = _outlined(facts), round(x["cost"] * e["lanes"] * BYTES_PER_INSTRUCTION)
            more = {k: x[k] for k in ("spill_ops", "slp_uops") if k in x}
            cost = CostVector(x["steps"], block_cost(x["steps"], x["cost"], e["lanes"], **more)[1], LANES_ENTRY, 0, e["lanes"], size, apart, short_exit_uops=_front(LENGTH_TEST, facts, apart), **_bytes(apart, size), **more)
        out.append(_candidate(e, "evis_vec", e["kind"], _HOOK[hook], params, cost, facts, {**x, "contract": (x.get("turn_proof") or {}).get("contract", "")}))
    return out


def from_callee_vec(path, loops=NOTHING):
    """The entries of a plan of pare_opt_x86_ext whose turns run functions. `callees` in the evidence says which, and what is known of each. The call and
    the return are gone from the kernel and are not counted in `steps`, so the gain is rather too low."""
    out = []
    for c in from_x86_ext(path, loops):
        some = c.evidence.get("callees")
        if not some:
            continue
        if any(not x.get("digest") or not x.get("function") for x in some):
            raise AdapterError(f"{path}: {c.function}: a function that nobody has looked at")
        if c.plan_kind != "vec_lanes":
            raise AdapterError(f"{path}: {c.function}: a call in a {c.plan_kind}")
        out.append(c)
    return out


def _split(cost):
    """`code_size_bytes` of these planners is what stays in the function if turns are peeled, else the kernel, wherever that is"""
    return {"inline_bytes": cost.code_size_bytes} if cost.outlined and cost.peel_turns else _bytes(cost.outlined, cost.code_size_bytes)


def _ready(made, engine, kind, asks, loops, front=lambda c: c.cost.short_exit_uops, pushes=lambda c: False, size=lambda c: _split(c.cost)):
    """Candidates of Wave G as the arbiter wants them. `asks`: parameters without which the plugin refuses the entry. `front`: uops of a run that is too short.
    `pushes`: whether the stack is among these. `size`: which bytes stay in the function, if the planner does not say it.
    Where a contract is at hand, what surrounds the loop is read from there; what data does to the loop only its planner knows."""
    out = []
    for c in made:
        if (c.engine, c.kind) != (engine, kind):
            raise AdapterError(f"{c.label}: not a candidate for {engine}:{kind}")
        if missing := [k for k in asks if k not in c.params]:
            raise AdapterError(f"{c.label}: nothing is said about {', '.join(missing)}")
        at, loop = (c.function, c.plan_hook, c.header_block), c.loop
        if loops.contract(*at) is not None:
            loop = loops.facts(*at, data_exit=loop.data_dependent_exit, idle_bytes=loop.idle_bytes, states_replaced=loop.states_replaced)
        short = front(c)
        short = None if short is None else _front(short, loop, c.cost.outlined and not pushes(c))
        cost = dataclasses.replace(c.cost, short_exit_uops=short, has_runtime_backoff=c.cost.has_runtime_backoff or _backs_off(c), **(size(c) if c.cost.inline_bytes is None else {}))
        out.append(dataclasses.replace(c, cost=cost, loop=loop))
    return out


def from_subset_scan(made, loops=NOTHING):
    """What a short text pays is what its planner has counted: nothing if turns are peeled, else one test of the length, and three uops more for every further counter
    that can end the loop. Its `code_size_bytes` are those in the function: the copies of a turn, and the way to the search."""
    return _ready(made, "evis_seq", "subset_scan", ("loads", "class", "tables", "set", "copy", "min"), loops,
                  size=lambda c: {"inline_bytes": c.cost.code_size_bytes, "helper_bytes": CLASS.get(c.params["class"], (0, 0))[1]})


def from_varint(made, loops=NOTHING):
    """What a short input pays is what the planner has counted: one limit in front, or two and the stack if numbers are stored"""
    return _ready(made, "evis_seq", "varint_decode", ("loads", "sink", "width", "kernel", "min"), loops, pushes=lambda c: str(c.params["sink"]).startswith("decode_"))


def from_coldexit(made, loops=NOTHING):
    return _ready(made, "evis_vec", "lanes", ("lanes", "turn_sha256", "min", "cold", "again"), loops)


def from_dynout(made, loops=NOTHING):
    """The plugin asks for the length before anything else, so a short input never gets to the question whether two areas are apart. If data decides what a turn does, it pays for
    `FORKS` besides. Blocks ask for the length first as well (`lengthFirst` in evis_vec_dynout.cpp). `apart_first`: areas that are asked about before that, should there ever be some."""
    def front(c):
        d, short = c.params["dynout"], c.cost.short_exit_uops
        more = APART * d.get("apart_first", 0) if d["mode"] == "blocks" else FORKS if d["mode"] in ("compact", "expand") and c.evidence.get("forks") and not c.evidence.get("steady") else 0
        return None if short is None else short + more
    return _ready(made, "evis_vec", "lanes", ("lanes", "turn_sha256", "min", "dynout"), loops, front)


def from_walker(made, loops=NOTHING):
    """One block for loops that need several passes at once. `walker` is the version of the text of the turn. The plugin takes no entry with `cold`, `dynout` or `reductions` besides"""
    for c in made:
        if more := sorted({"cold", "dynout", "reductions"} & set(c.params)):
            raise AdapterError(f"{c.label}: an entry for more than one pass: {', '.join(more)}")
    return _ready(made, "evis_vec", "lanes", ("lanes", "turn_sha256", "min", "walker"), loops)


def from_fission(made, loops=NOTHING):
    """A turn that is taken apart: what its lanes can do at once, and a chain that keeps its order"""
    return _ready(made, "evis_vec", "lanes", ("lanes", "turn_sha256", "min", "fission"), loops)


def from_parsers(path, loops=NOTHING):
    plan, proofs, out = _sealed(path), _evidence(path), []
    for e in plan["entries"]:
        hook = _hook(path, e)
        at, x = (e["function"], hook, e["header"]), proofs.get(e["proof"], {})
        more = _backoff(e, path)
        tuning = {**{k: e[k] for k in ("peel", "again", "long", "alone", "min") if k in e}, **more}
        # The turns in front of the gate are copies, with nothing added: who stops there pays nothing. Behind a run come `again` copies more.
        turn = (loops.contract(*at) or {"metadata": {}})["metadata"].get("instructions", 0)
        copied = e["peel"] + e.get("again", 0) if turn <= LONGEST else 0
        if e["kind"] == "run":
            n, size = CLASS[e["class"]]
            idle = bin(int(e["set"], 16)).count("1") if e["set"] else None
            facts = loops.facts(*at, data_exit=True, idle_bytes=idle)
            apart = bool(e.get("outline")) or _outlined(facts)
            scalar = loops.scalar(*at, 8)
            cost = CostVector(scalar, (SEARCH_LOOP + n) / 32, GUARD + SEARCH_ENTRY + n, e["peel"], e["min"], STUB if apart else size, apart,
                              short_exit_uops=_front(0, facts, apart), **_bytes(apart, size, _copies(copied, scalar)), has_runtime_backoff=bool(more))
            params = {"loads": _list(e["loads"]), "ways": e["ways"], "fold": e["fold"], "gate": "turn", "class": e["class"], "tables": e["tables"], "set": e["set"], **tuning, **({"outline": True} if apart else {})}
            out.append(_candidate(e, "evis_seq", "state_skip", _HOOK[hook], params, cost, facts, x))
        elif e["kind"] == "bits":
            k, states = KERNELS["bits"], e["states"].split(";")
            facts = loops.facts(*at, data_exit=True, idle_bytes=_least_idle(x), states_replaced=len(states))
            apart = bool(e.get("outline")) or _outlined(facts)
            scalar = loops.scalar(*at, k.scalar)
            cost = CostVector(scalar, k.per_turn, k.entry, e["peel"], _enough(e["min"], k.entry), STUB if apart else k.size, apart,
                              short_exit_uops=_front(0, facts, apart), **_bytes(apart, k.size, _copies(copied, scalar)), has_runtime_backoff=bool(more))
            params = {"loads": _list(e["loads"]), **{k: e[k] for k in ("phis", "layers", "codes", "states", "fold")}, **tuning, **({"outline": True} if apart else {})}
            out.append(_candidate(e, "evis_seq", "prefix_xor", _HOOK[hook], params, cost, facts, x))
        else:
            raise AdapterError(f"{path}: unknown kind {e['kind']}")
    return out


def _least_idle(evidence):
    """Bytes that are marked in no state. The evidence has the marked ones, as `recognize.show_set` writes them: "22 5b-5d"."""
    marks = evidence.get("marks")
    if not isinstance(marks, dict):
        return None
    seen = set()
    for word in " ".join(marks.values()).split():
        if word != "empty":
            a, _, z = word.partition("-")
            seen |= set(range(int(a, 16), int(z or a, 16) + 1))
    return 256 - len(seen)


def from_pixel(path, survey=None, loops=NOTHING, measured=False):
    """`survey`: rows of PARE_PIXEL_SURVEY. If a row says in which loop a formula was found ("header", which the older plugin does not write), the
    kernel competes for that loop. Otherwise it goes into the table of formulas, and the plugin finds the loop when it lowers.
    `measured`: the plan was made with a margin of 1.15x over LLVM. pare_opt_pixel/profit.py asks for 1.05x, so the default is no."""
    d, out = json.loads(Path(path).read_text()), []
    if d.get("version") != 1 or not isinstance(d.get("kernels"), list):
        raise AdapterError(f"{path}: not a plan of version 1")
    rows = collections.defaultdict(list)
    for r in [json.loads(x) for x in Path(survey).read_text().splitlines()] if survey else ():
        if r.get("formula") and isinstance(r.get("header"), int):
            rows[r["formula"]].append(r)
    for e in d["kernels"]:
        if _sha(f"{e['formula']}\n{e['asm']}\n{e['proof']}\n{e['min']}") != e.get("digest"):
            raise AdapterError(f"{path}: a kernel was changed: {e['formula'][:80]}")
        loop, whole = _asm_loop(e["asm"])
        terms = len(re.findall(r"\b[a-z]?\d+(?:\.\d+)?\b", e["formula"].partition(";")[2])) or 8
        cost = CostVector(terms, loop / 16, GUARD + max(0, whole - loop) + 6, 0, e["min"], 6 * whole, True, beats_llvm_vec_measured=measured, **_bytes(True, 6 * whole))
        params = {"formula": e["formula"], "asm": e["asm"], "min": e["min"]}
        for r in rows.get(e["formula"]) or [None]:
            where = (r["function"], r.get("hook", "optimizer_early"), r["header"]) if r else ("", "optimizer_early", -1)
            facts = loops.facts(*where, data_exit=False) if r else LoopFacts(False, 1, 1, False)
            out.append(OptCandidate("evis_vec", "pixel", r["module"] if r else "", where[0], _HOOK[where[1]], r["ir"] if r else "", where[2], f"{where[0]}#{where[2]}" if r else "", "", params, cost, e["proof"],
                                    {"formula": e["formula"]}, facts))
    return out


def _asm_loop(text):
    """(instructions in the last loop, instructions in all) of an assembly text"""
    lines, at, back = [x.split("#")[0].strip() for x in text.splitlines()], {}, None
    lines = [x for x in lines if x and not x.startswith((".p2align", ".byte", ".text"))]
    for i, x in enumerate(lines):
        if x.endswith(":"):
            at[x[:-1]] = i
        elif (m := re.match(r"j\w+\s+(\S+)$", x)) and m[1] in at:
            back = at[m[1]], i
    real = lambda xs: sum(not x.endswith(":") for x in xs)  # noqa: E731
    return (real(lines[back[0]:back[1] + 1]) if back else real(lines)), real(lines)


def from_hints(path, loops=NOTHING):
    text = Path(path).read_text()
    d = json.loads(text)
    if d.get("schema") != "pare.opt_hints.v1" or not isinstance(d.get("sha256"), str) or _sha(text.replace(d["sha256"], "0" * 64, 1)) != d["sha256"]:
        raise AdapterError(f"{path}: the manifest was changed after it was written")
    out = []
    for f in d["functions"]:
        hook = _hook(path, f)
        for h in f["hints"]:
            home = h["block"] if h["kind"] == "version" else h.get("loop", {}).get("header", -1) if isinstance(h.get("loop"), dict) else -1
            contract, claims = h.get("contract", ""), {k: h[k] for k in ("claims", "solver_goals", "rewritten") if k in h}
            params = {**{k: v for k, v in h.items() if k not in ("contract", "claims", "solver_goals", "rewritten", "region")}, "blocks": f["blocks"]}
            proof = _sha(json.dumps([f["fingerprint"], h["id"], contract, claims.get("claims")], sort_keys=True))
            facts = loops.facts(f["function"], hook, home, data_exit=False)
            out.append(OptCandidate("evis_hints", h["kind"], f["module"], f["function"], _HOOK[hook], f["fingerprint"], home, h.get("region", ""), contract, params, None, proof, claims, facts))
    return out


def from_clang_guard(path, draft):
    """`draft`: what the plugin wrote with PARE_GUARD_DRAFT. The plan itself does not say where its loops are."""
    d, where = json.loads(Path(path).read_text()), {x["id"]: x for x in json.loads(Path(draft).read_text())["loops"]}
    text = d["module"] + "\n" + "".join(" ".join([x["id"], x["digest"], x["proof"], *map(str, x["noalias"])]) + "\n" for x in d["loops"])
    if d.get("version") != 1 or _sha(text) != d.get("digest"):
        raise AdapterError(f"{path}: the plan was changed")
    out = []
    for x in d["loops"]:
        w = where.get(x["id"])
        if w is None or w["digest"] != x["digest"]:
            raise AdapterError(f"{path}: {x['id']} belongs to another draft")
        params = {"id": x["id"], "draft_sha256": x["digest"], "noalias": x["noalias"]}
        out.append(OptCandidate("evis_vec", "apart_guard", "", w["function"], EARLY, d["module"], w["header_block"], x["id"], "", params, None, x["proof"], {}, None))
    return out


# -- all of them ----------------------------------------------------------------------------------------------------------------

def kernel_digests(x86=None, x86_ext=None, parsers=None):
    """(vec_source, seq_kernels) of older plugins. libevis.so has its own digests and refuses a plan with these: what was proved about the text
    of one plugin says nothing about another one. To hand over older proofs, somebody has to know that the kernels are the same."""
    kernels = lambda p: json.loads(Path(p).read_text())["kernels"] if p else None  # noqa: E731
    a, b = kernels(x86), kernels(parsers)
    return kernels(x86_ext) or _sha("no kernels of pare_x86_ext"), (_sha(f"{a}\n{b}") if a and b else a or b or _sha("no kernels of pare_x86_lower or pare_x86_parsers"))


def collect(x86=None, x86_ext=None, pixel=None, parsers=None, hints=None, guard=None, draft=None, contracts=None, pixel_survey=None):
    loops = Loops(contracts)
    out = []
    for read, path in ((from_x86, x86), (from_x86_ext, x86_ext), (from_parsers, parsers), (from_hints, hints)):
        out += read(path, loops) if path else []
    out += from_pixel(pixel, pixel_survey, loops) if pixel else []
    out += from_clang_guard(guard, draft) if guard else []
    return out


def export(out, digests=None, key=None, **paths):
    """Older plans in, evis_plan.json and evis_plan.proofs.json out. Returns (plan, result)."""
    result = arbiter.arbitrate(collect(**paths))
    vec, seq = digests or kernel_digests(paths.get("x86"), paths.get("x86_ext"), paths.get("parsers"))
    return arbiter.write(out, result, vec, seq, key), result


def survivors(path, result):
    """The entries of an older x86, x86_ext or parsers plan that won, for the older plugin, with the turns that the arbiter asks for.
    `write_plan` of that planner seals them again."""
    won = {(d.candidate.proof_id, d.candidate.function, d.candidate.header_block, d.candidate.plan_hook): d for d in result.accepted}
    out = []
    for e in _sealed(path)["entries"]:
        d = won.get((e["proof"], e["function"], e["header"], e.get("hook", "optimizer_early")))
        if d:
            out.append({k: v for k, v in e.items() if k != "digest"} | ({"min": max(e["min"], d.min_turns)} if "min" in e else {}))
    return out


def main(argv):
    a = argparse.ArgumentParser(description="Older plans to one evis.plan.v1")
    for k in ("x86", "x86-ext", "pixel", "parsers", "hints", "guard", "draft", "contracts", "pixel-survey"):
        a.add_argument(f"--{k}", type=Path)
    a.add_argument("-o", dest="out", type=Path, required=True)
    a = vars(a.parse_args(argv))
    plan, result = export(a.pop("out"), key=plan_schema.read_key(), **a)
    print(f"{len(plan_schema.entries_of(plan))} entries, {result.count()}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

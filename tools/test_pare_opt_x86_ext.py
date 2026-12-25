#!/usr/bin/env python3
"""Tests of the kernel families of `llvm-plugin/evis/evis_vec_symbolic.cpp` and `tools/pare_opt_x86_ext`.

    python3 -B tools/test_pare_opt_x86_ext.py [--fast] [Class ...]

    Proofs     every loop of a small Rust library is planned with all its proofs; claims that were changed must be refused
    Exact      that library, lowered: the same bytes as rustc's own code. Every alignment up to 31, 0 to 256 turns, next to pages
               without access; source and destination in one piece of memory at every distance; copies at every distance up to 70
    Random     loops made up by a random generator, lowered without any proof: this tests what `lower` builds around the blocks
    Meaning    the formulas for all instructions in the blocks against this processor and against Anthropic's x86-model
    Refusals   loops that are nearly right, plans that were changed, entries that do not fit, old processors
    Nothing    without a plan the compiler gives the same file as without the plugin
    Sanitized  the plugin built with ASan and UBSan over both libraries

As many processes at a time as the CPU gate grants (EVIS_WORKERS, PARE_WORKERS), else two. Proofs are remembered on disk: the first run takes
several minutes (and the copy kernel, once, the better part of an hour in a single process), later ones about three.

EVIS_TEST_TIER=fast, or --fast: the inner loop, below 25 seconds once its proofs are remembered. Four loops, which between them need every kind of
proof, and the copy kernel are planned with all their proofs. Every loop is still compiled, lowered and compared, with fewer lengths, and there are
fewer random loops and changed plans. Left out: `Meaning`, and the two tests that ask solvers about claims and code that were spoiled. If the copy
proof is not remembered, the fast tier says so and does not start it. The default is `full`, and that is what counts before a merge.
"""
import concurrent.futures
import copy
import ctypes
import functools
import json
import os
import random
import re
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))

from pare_opt_x86_ext import bench_ext, kernels, machine, meaning, planner, proofs, turns  # noqa: E402
from pare_x86_core import model_check, solver  # noqa: E402

WORK = ROOT / "target/pare-opt-x86-ext-test"
HERE = TOOLS / "pare_opt_x86_ext"
JOBS = proofs.workers()
TIER = "fast" if "--fast" in sys.argv[1:] and __name__ == "__main__" else os.environ.get("EVIS_TEST_TIER") or "full"
if TIER not in ("fast", "full"):
    raise SystemExit(f"EVIS_TEST_TIER is fast or full, not {TIER}")
FAST = TIER == "fast"
PAGES = 3
U64, PTR = ctypes.c_uint64, ctypes.c_void_p
LIB = {"LD_LIBRARY_PATH": str(kernels.LLVM.parent / "lib")}


def pool():
    return concurrent.futures.ProcessPoolExecutor(JOBS, initializer=machine.quiet)


# name -> (bytes written per turn, and once more; bytes read per turn, and once more; kind of data; modes), see test_driver.rs
SHAPES = {
    "copy_back": (1, 0, 0, 0, 0, (2,)), "copy_window": (1, 0, 0, 0, 0, (2,)), "copy_back4": (4, 0, 0, 0, 0, (2,)), "copy_apart": (1, 0, 1, 0, 0, (0, 1)),
    "fill_pixels": (3, 0, 0, 0, 0, (0,)), "upper": (1, 0, 1, 0, 0, (0, 1)), "table256": (1, 0, 1, 0, 0, (0, 1)), "table64": (1, 0, 1, 0, 0, (0, 1)),
    "table32": (1, 0, 1, 0, 0, (0, 1)), "hex_digits": (2, 0, 1, 0, 0, (0, 1)), "hex_values": (1, 0, 2, 0, 3, (0, 1)), "five_bits": (8, 0, 5, 0, 0, (0, 1)),
    "xor_key": (1, 0, 0, 0, 0, (0,)), "swap16": (2, 0, 2, 0, 0, (0, 1)), "backward": (1, 0, 1, 0, 0, (0, 1)), "until_zero": (1, 0, 1, 0, 4, (0, 1)),
    "ycbcr": (3, 0, 3, 0, 0, (0, 1)), "gray": (1, 0, 3, 0, 0, (0, 1)), "blend": (1, 0, 1, 0, 0, (0, 1)), "bgr": (3, 0, 3, 0, 0, (0, 1)),
    "clamp16": (1, 0, 2, 0, 0, (0, 1)), "smooth": (2, 0, 1, 1, 0, (0, 1)), "mix32": (4, 0, 4, 0, 0, (0, 1)),
    **{f"{x}4": (4, 0, 4, 0, 1, (0, 1)) for x in ("axpy", "fused", "ratio", "negated", "smaller", "between")},
    **{f"{x}8": (8, 0, 8, 0, 2, (0, 1)) for x in ("axpy", "fused", "ratio", "root", "larger", "reversed")},
    "last_and_count": (1, 0, 1, 0, 0, (0, 1)),
}
COPIES = {x for x in SHAPES if x.startswith("copy_")}
# What gets all its proofs. In the fast tier: tables, floats, several bytes for one, and data that ends the loop (`page`); and the copies, which share one proof
PLANNED = COPIES | {"table256", "axpy4", "gray", "until_zero"} if FAST else set(SHAPES)
full_only = unittest.skipIf(FAST, "only in the full tier")
FLOATS = {x for x, s in SHAPES.items() if s[4] in (1, 2)}
BAD = {"bad_running_sum": (4, 0, 4, 0, 1, (0,)), "bad_prefix": (1, 0, 0, 0, 0, (0,)), "bad_pack": (1, 0, 1, 0, 0, (0,)), "bad_histogram": (0, 64, 1, 0, 0, (0,)),
       "bad_volatile": (1, 0, 1, 0, 0, (0,)), "bad_varint": (1, 0, 1, 1, 0, (0,)), "bad_hash": (1, 0, 1, 0, 0, (0,)),
       "bad_in_place": (1, 0, 0, 0, 4, (0,)),
       # libevis refuses these two loops because they construct a pointer from a number.
       "rows4": (4, 0, 4, 0, 1, (0, 1)), "rows8": (8, 0, 8, 0, 2, (0, 1))}


# -- loops made up at random ------------------------------------------------------------------------------------------------

INTS = {"u8": 8, "i8": 8, "u16": 16, "i16": 16, "u32": 32, "i32": 32, "u64": 64}


def expression(rng, t, leaves, depth):
    """Rust text of type t"""
    if not depth or rng.random() < 0.1:
        return f"({rng.choice(leaves)} as {t})" if rng.random() < 0.8 else f"({rng.randrange(-100, 128) if t[0] == 'i' else rng.randrange(256)} as {t})"
    x, y = (expression(rng, t, leaves, depth - 1) for _ in range(2))
    w = INTS[t]
    k = rng.randrange(1, w)
    forms = [f"{x}.wrapping_add({y})", f"{x}.wrapping_sub({y})", f"({x} & {y})", f"({x} | {y})", f"({x} ^ {y})", f"({x} >> {k})", f"({x} << {k})", f"{x}.min({y})", f"{x}.max({y})",
             f"(if {x} < {y} {{ {y} }} else {{ {x} }})", f"(if {x} == {y} {{ {k} as {t} }} else {{ {x} }})", f"!{x}", f"{x}.rotate_left({k})", f"(T256[({x} & 0x7f) as usize & 255] as {t})",
             f"(T64[({x} as usize & 63)] as {t})", f"(T16[({x} as usize >> 2 & 15)] as {t})"]
    if w < 64:
        forms += [f"{x}.wrapping_mul({y})", f"{x}.wrapping_mul({rng.randrange(3, 100)})", f"{x}.clamp(3, 100)"]
    return rng.choice(forms)


def real_expression(rng, t, leaves, depth):
    """The sign of a NaN that was calculated is open in Rust, and `copysign` would show it: it only gets signs that come from memory."""
    if not depth:
        return rng.choice(leaves)
    x, y, z = (real_expression(rng, t, leaves, depth - 1) for _ in range(3))
    return rng.choice([f"({x} + {y})", f"({x} - {y})", f"({x} * {y})", f"({x} / {y})", f"(-{x})", f"{x}.abs()", f"{x}.abs().sqrt()", f"{x}.mul_add({y}, {z})", f"(if {x} < {y} {{ {x} }} else {{ {y} }})",
                       f"(if {x} >= {y} {{ {z} }} else {{ {y} }})", f"{x}.copysign({rng.choice(leaves)})", f"({x} * 1.5)"])


def random_loop(rng, name):
    """(Rust source of a function, its shape)"""
    real, more = rng.random() < 0.25, 0
    if real:
        ti = to = t = rng.choice(["f32", "f64"])
        wi = wo = 4 if t == "f32" else 8
    else:
        ti, to, t = rng.choice(list(INTS)), rng.choice(list(INTS)), rng.choice(list(INTS))
        wi, wo = INTS[ti] // 8, INTS[to] // 8
    reads, writes, planes = rng.randrange(1, 4), rng.randrange(1, 4), rng.choice([1, 1, 1, 2])
    if real:
        reads, writes, planes = rng.randrange(1, 3), 1, rng.choice([1, 2])
    back, inside = rng.random() < 0.12, rng.random() < 0.3
    at = "(n - 1 - i)" if back else "i"
    lines, leaves = [], []
    for p in range(planes):
        for k in range(reads):
            lines.append(f"let x{p}{k} = get::<{ti}>(s.add({p} * {reads * wi} * n), {reads} * {at} + {k});")
            leaves.append(f"x{p}{k}")
    if inside:
        lines.append(f"let y = get::<{to}>(d, {writes} * i);")
        leaves.append("y")
    data = list(leaves)
    leaves.append(f"{t}::from_bits(a as _)" if real else "a")
    stops = not real and planes == 1 and rng.random() < 0.2
    if stops:
        lines.append(f"if ({rng.choice(data)} as u8) == {rng.randrange(256)} {{ break; }}" if rng.random() < 0.7 else f"if ({rng.choice(data)} as u8 & 0x7f) == 5 {{ break; }}")
    for k in range(writes):
        lines.append(f"put::<{to}>(d, {writes} * i + {k}, {real_expression(rng, t, leaves, rng.randrange(1, 3)) if real else expression(rng, t, leaves, rng.randrange(1, 4)) + f' as {to}'});")
    before, after, result = "", "", "i as u64"
    if rng.random() < 0.4 and not real:
        before, result = f"let mut last = 9 as {ti}; let mut sum = b;", "(i as u64) ^ (last as u64) << 20 ^ sum"
        after = f"last = {rng.choice([x for x in data if x != 'y'])}; sum = sum.wrapping_sub(3 + a);"
    counter, step = rng.choice([("usize", "i += 1;"), ("usize", "i += 1;"), ("u32", "j += 1; i = j as usize;")]), None
    step = counter[1]
    if counter[0] == "u32":
        before += " let mut j = 0u32;"
    text = f"""#[no_mangle] pub unsafe extern "C" fn {name}(d: *mut u8, s: *const u8, n: usize, a: u64, b: u64) -> u64 {{
    let mut i = 0usize; {before}
    while i < n {{ {' '.join(lines)} {after} {step} }}
    let _ = b; {result}
}}"""
    return text, (writes * wo, more, planes * reads * wi, 0, {"f32": 1, "f64": 2}.get(t, 0) if real else 0, (0, 1))


def random_library(seed, count):
    rng, prelude = random.Random(seed), (HERE / "test_loops.rs").read_text().split("loops! {")[0]
    made = {f"r{i}": random_loop(rng, f"r{i}") for i in range(count)}
    return prelude + "\n".join(t for t, _ in made.values()), {k: s for k, (_, s) in made.items()}


# -- compiling ----------------------------------------------------------------------------------------------------------------

def run(cmd, env=None, ok=True, timeout=600):
    base = {k: v for k, v in os.environ.items() if not k.startswith("PARE_") and k != "RUSTFLAGS"}
    r = subprocess.run([str(x) for x in cmd], env={**base, **{k: str(v) for k, v in (env or {}).items()}}, capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL)
    if ok and r.returncode:
        raise AssertionError(f"{' '.join(map(str, cmd))[:300]}\n{r.stderr[-3000:]}")
    return r


RUSTC = ["rustc", "--edition=2021", "-Cpanic=abort", "-Ccodegen-units=1", "-Copt-level=3", "--cap-lints=allow"]


def rustc(source, out, *flags, env=None, cpu="native", plugins=()):
    out.mkdir(parents=True, exist_ok=True)
    so = out / f"lib{source.stem}.so"
    run([*RUSTC, f"-Ctarget-cpu={cpu}", *(f"-Zllvm-plugins={p}" for p in plugins), "--crate-type=cdylib", f"--crate-name={source.stem}", source, "-o", so, *flags], env)
    return so


def survey(source, out, cpu="native", contracts=True):
    """(contracts, survey) of a build"""
    for x in ("contracts", "survey"):
        (out / x).mkdir(parents=True)
    env = {"EVIS_SURVEY_ENGINES": "vec", "EVIS_SURVEY": out / "survey", **({"PARE_CONTRACT_OUT": out / "contracts", **bench_ext.MODES} if contracts else {})}
    rustc(source, out, cpu=cpu, env=env, plugins=[kernels.plugin()])
    return out / "contracts", out / "survey/vec"


def lowered(source, name, entries, cpu="native", raw=None):
    """(library, function -> [(action, why)]) with these entries, or with the plan file `raw`"""
    d = WORK / name
    d.mkdir(parents=True)
    plan = raw or d / "plan.json"
    if raw is None:
        kernels.write_evis_plan(plan, entries)
    so = rustc(source, d, cpu=cpu, env={"EVIS_PLAN": plan, "EVIS_LOG": d / "log"}, plugins=[kernels.plugin()])
    return so, said(d / "log")


def said(log):
    out = {}
    for x in log.read_text().splitlines() if log.exists() else []:
        x = json.loads(x)
        out.setdefault(x["function"], []).append((x["action"], x["why"]))
    return out


def unproved(folder, lanes, names=None):
    """An entry for every loop that has a block of this many turns (0: the copy kernel), without asking for any proof"""
    out = []
    for m in kernels.survey(folder):
        for x in m["loops"]:
            t = m["turns"].get(x.get("turn", ""))
            if t and (names is None or x["function"] in names) and (t["copy"] if not lanes else any(isinstance(b, dict) and b["lanes"] == lanes for b in t["blocks"])):
                out.append({"function": x["function"], "ir": m["functions"][x["function"]], "region": "none", "header": x["header"], "kind": "lanes" if lanes else "copy", "lanes": lanes,
                            "turn": x["turn"], "proof": "none, this is a test of the plugin"})
    return out


def text_of(so):
    """All code and constants of a library"""
    out = so.with_suffix(".bin")
    run(["objcopy", "-O", "binary", "-j", ".text", "-j", ".rodata", so, out])
    return out.read_bytes()


FIX = {}
WIDTHS = (4, 8, 16, 32)


def once(f):
    """Built when the first test asks for it: a run of one class does not pay for the others."""
    return functools.lru_cache(None)(f)


@once
def loops():
    return HERE / "test_loops.rs"


@once
def surveyed():
    return survey(loops(), WORK / "survey")


@once
def plain():
    return rustc(loops(), WORK / "plain")


@once
def driver():
    so = WORK / "driver/libtest_driver.so"
    so.parent.mkdir(parents=True, exist_ok=True)
    run([*RUSTC, "--crate-type=cdylib", HERE / "test_driver.rs", "-o", so])
    return so


def copies_are_proved():
    """The fast tier does not begin a proof that takes the better part of an hour."""
    return not FAST or len(proofs.copy_known()) == len(proofs.COPY)


NO_COPY = "the proof of the copy kernel is not remembered here. The full tier makes it"


@once
def planned():
    """(entries, evidence, rows) with every loop of PLANNED at its best number of turns, and the copies by the copy kernel"""
    names = lambda s: lambda x: x["function"] in s  # noqa: E731
    a = planner.make(*surveyed(), JOBS, names((PLANNED | set(BAD)) - COPIES), force="any")
    b = planner.make(*surveyed(), JOBS, names(COPIES if copies_are_proved() else ()), force=0)
    return a[0] + b[0], {**a[1], **b[1]}, a[2] + b[2]


@once
def fitting():
    """An entry that fits for every loop. In the fast tier those that are not planned have no proof, which a test of the plugin does not need."""
    out = {e["function"]: {k: v for k, v in e.items() if k != "digest"} for e in planned()[0]}
    for w in (0, *reversed(WIDTHS)) if FAST else ():
        for e in unproved(surveyed()[1], w, (COPIES if not w else set(SHAPES) - COPIES) - set(out)):
            out.setdefault(e["function"], e)
    return list(out.values())


# -- proofs ------------------------------------------------------------------------------------------------------------------

def changed_turns(text):
    """(what was changed, the text of a turn that says something else). Each of these is a lie that somebody has to notice."""
    d = json.loads(text)

    def edit(what, f):
        e = copy.deepcopy(d)
        if f(e) is not False:
            yield what, json.dumps(e)

    def constant(e):
        for i, n in enumerate(e["nodes"]):
            if n["op"] in ("sum", "const") and n["w"] <= 32 and n["c"] and i in used:
                n["c"][0] = str((int(n["c"][0]) + 1) % (1 << n["w"]))
                return
        return False
    used = turns.Turn(text).below([n for o in d["outs"] for _, n in o["elements"]])
    yield from edit("a number in a formula", constant)
    yield from edit("the stride of a stream", lambda e: e["streams"][0].update(stride=2 * e["streams"][0]["stride"]))
    yield from edit("where it writes", lambda e: e["outs"][0]["elements"][0].__setitem__(0, e["outs"][0]["elements"][0][0] + 1))
    yield from edit("no counting condition", lambda e: e["count"].clear() if e["count"] else False)
    yield from edit("nothing asked about overlaps", lambda e: e["apart"].clear() if e["apart"] else False)
    yield from edit("no way out for data", lambda e: (e["stop"].clear(), e.update(paged=None)) and None if e["stop"] else False)
    yield from edit("a carried value", lambda e: next((s.update(now=s["form"]) for s in e["slots"] if s["now"] != s["form"]), False))


def refuses(job):
    """Who refuses this turn? The contract is the real one, the code of the block too."""
    machine.quiet()
    what, contract, about, text, real, spec, code, enter = job
    d = json.loads(text)  # the same claim, with the places of all values
    nodes = [{**n, "of": of["of"]} if "of" in n else n for n, of in zip(d["nodes"], about["nodes"])]
    facts, _ = planner.check(contract, {**about, **{k: v for k, v in d.items() if k in about}, "nodes": nodes}, text)
    who = [] if facts else ["contract"]
    if what.startswith("ycbcr"):  # false claims about its block keep the solvers busy for minutes
        return what, who
    for name, ask in (("block", lambda: proofs.block_queries(turns.Turn(text), spec, code)), ("entrance", lambda: proofs.entrance_queries(turns.Turn(text), *enter, True)),
                      ("order", lambda: proofs.order_queries(turns.Turn(text))), ("page", lambda: proofs.page_queries(turns.Turn(text), spec) if json.loads(text)["stop"] else [])):
        try:
            some = list(ask())
            if some and not solver.conclude(name, lambda: some, {}, budget_ms=5000).verified:
                who.append(name)
        except (solver.Reject, KeyError, IndexError, ValueError, AssertionError, StopIteration):
            who.append(name)
    return what, who


def broken_code(job):
    """Is a block still proved after one of its instructions was changed?"""
    machine.quiet()
    text, spec, code, at, new = job
    bad = code[:at] + new + code[at + len(new):]
    try:
        return proofs.solver.conclude("broken", lambda: list(proofs.block_queries(turns.Turn(text), spec, bad)), {}, budget_ms=20000).verified
    except (solver.Reject, ValueError):  # ValueError: these bytes are no block
        return False


class Proofs(unittest.TestCase):
    def test_every_loop_is_planned_with_all_its_proofs(self):
        entries, evidence, rows = planned()
        self.assertEqual({e["function"] for e in entries}, PLANNED if copies_are_proved() else PLANNED - COPIES, [r for r in rows if r["why"]])
        for e in entries:
            x = evidence[e["proof"]]
            kinds = {p["name"].split()[0] for p in x["proofs"]}
            self.assertTrue(all(p["proved"] and p["queries"] for p in x["proofs"]))
            self.assertLessEqual({"copy", "elements", "entrance"} if e["kind"] == "copy" else {"block", "entrance", "order"} | ({"page"} if e["function"] in ("hex_values", "until_zero") else set()), kinds)
            self.assertGreater(x["turn_proof"]["goals"], 0)

    def test_copies_are_an_option(self):
        """The copy kernel is proved, but it made a decompressor slower. Nobody gets it without asking."""
        if not copies_are_proved():
            self.skipTest(NO_COPY)
        by = {copies: {r["function"]: r for r in planner.make(*surveyed(), JOBS, lambda x: x["function"] == "copy_window", copies=copies)[2]} for copies in (False, True)}
        self.assertIn("--copies", by[False]["copy_window"]["why"])
        self.assertEqual((by[True]["copy_window"]["why"], by[True]["copy_window"]["lanes"]), ("", 0))

    def test_no_byte_that_nobody_needs_spoils_others(self):
        source = WORK / "random_lint.rs"
        source.write_text(random_library(4, 40 if FAST else 160)[0])
        blocks = 0
        for folder in (surveyed()[1], survey(source, WORK / "random_lint", contracts=False)[1]):
            for m in kernels.survey(folder):
                text = run([kernels.LLVM / "opt", "-S", "-passes=verify", m["blocks"], "-o", "-"], LIB).stdout
                blocks += text.count("define i32 @pare_ext_")
                self.assertEqual(spoiled(text), [])
        self.assertGreater(blocks, 200 if FAST else 300)

    @full_only
    def test_changed_claims_are_refused(self):
        """A turn that is described wrongly must fail against the contract or in one of the proofs."""
        jobs = []
        for found, x, turn, codes, enter, _ in planner.gather(*surveyed(), lambda x: x["function"] in ("ycbcr", "hex_values", "axpy8", "table256", "last_and_count")):
            row = planner.width(turns.Turn(turn["text"]), turn["blocks"], codes, x["steps"], "any")
            spec = next(b for b in turn["blocks"] if isinstance(b, dict) and b["lanes"] == row[0])
            jobs += [(f"{x['function']}: {what}", found[0], x["about"], text, turn["text"], spec, codes[spec["name"]], (turn["lanes"], enter[turn["lanes"]["name"]])) for what, text in changed_turns(turn["text"])]
        self.assertGreater(len(jobs), 25)
        with pool() as p:
            got = dict(p.map(refuses, jobs))
        self.assertEqual([k for k, who in got.items() if "contract" not in who], [])
        # Wrong formulas, places and strides are noticed once more by those who look at the machine code or at the order of the turns.
        twice = {k for k, who in got.items() if len(who) > 1}
        self.assertGreaterEqual(len(twice), len([k for k in got if not k.startswith("ycbcr")]) // 2, got)
        self.assertLessEqual({"block", "order"}, set().union(*got.values()), got)

    def test_a_block_may_not_go_back_over_what_it_changed(self):
        """Data can end this loop, so its blocks may do some turns twice. In place that would be wrong, though all else is right."""
        (_, _, turn, _, _, _), = planner.gather(*surveyed(), lambda x: x["function"] == "until_zero")
        spec, d = next(b for b in turn["blocks"] if isinstance(b, dict)), json.loads(turn["text"])
        self.assertTrue(list(proofs.page_queries(turns.Turn(turn["text"]), spec)))
        to, = {o["stream"] for o in d["outs"]}
        for o in d["outs"]:
            o["stream"] = 1 - to  # now it writes where it reads
        with self.assertRaisesRegex(solver.Reject, "read what it wrote"):
            list(proofs.page_queries(turns.Turn(json.dumps(d)), spec))

    @full_only
    def test_broken_blocks_are_not_proved(self):
        """One instruction at a time, in several blocks, reads another register."""
        jobs, rng = [], random.Random(5)
        for found, x, turn, codes, enter, _ in planner.gather(*surveyed(), lambda x: x["function"] in ("gray", "bgr", "hex_digits", "ratio4", "until_zero", "table64")):
            lanes = planner.width(turns.Turn(turn["text"]), turn["blocks"], codes, x["steps"], "any")[0]
            spec = next(b for b in turn["blocks"] if isinstance(b, dict) and b["lanes"] == lanes)
            code = codes[spec["name"]]
            vector = [i for i in machine.decode(code) if code[i.ip] in (0xC4, 0xC5)]  # the VEX prefix with three bytes and with two
            for i in rng.sample(vector, min(5, len(vector))):
                raw = bytearray(code[i.ip:i.ip + i.len])
                raw[2 if raw[0] == 0xC4 else 1] ^= 0x08  # another register as the first source, or no instruction at all
                jobs.append((turn["text"], spec, code, i.ip, bytes(raw)))
        with pool() as p:
            still = sum(p.map(broken_code, jobs))
        # A register that holds the same number, or one that is not used in this place, may survive. Most must not.
        self.assertGreater(len(jobs), 15)
        self.assertLess(still, len(jobs) // 5, "changed instructions that nobody noticed")


def spoiled(text):
    """Places in the LLVM IR of blocks where bytes that may be poison become part of a larger number or go into a calculation. The proofs
    read the machine code of a block that was compiled alone. In a program LLVM knows more, and may use that such a number can be
    anything. Followed is each byte of a register from the shuffle that leaves it open to a `freeze`."""
    bad = []
    for name, body in re.findall(r"^define \S+ @(\w+)\(.*?\{\n(.*?)^\}", text, re.M | re.S):
        open_ = {}  # register -> for each of its elements: may it be poison?
        for line in body.splitlines():
            m = re.match(r"\s*(%\S+) = (.*)", line)
            to, what = m.groups() if m else ("", line.strip())
            used = [x for x in re.findall(r"%[\w.]+", what) if x in open_]
            if what.startswith("shufflevector"):
                n, x, y, mask = re.fullmatch(r"shufflevector <(\d+) x \w+> (.+?), <\d+ x \w+> (.+?), <\d+ x i32> (.*)", what).groups()
                lanes = [open_.get(v, [v == "poison"] * int(n)) for v in (x, y)]
                size = int(re.search(r"<(\d+) x i32>", what)[1])
                picks = [v.split()[-1] for v in mask.strip("<>").split(",")] if mask[0] == "<" else [re.search(r"i32 (\w+)", mask)[1] if "splat" in mask else "0"] * size
                got = [v == "poison" or (lanes[0] + lanes[1])[int(v)] for v in picks]
                if any(got):
                    open_[to] = got
            elif not used or what.startswith(("freeze", "store")):
                continue  # what is stored too much is written over; the exact tests look at that
            elif what.startswith("bitcast"):
                a, b = (int(x) for x in re.findall(r"<(\d+) x i\d+>", what))
                old = open_[used[0]]
                open_[to] = [any(old[k * a // b:(k + 1) * a // b]) for k in range(b)] if b < a else [old[k * a // b] for k in range(b)]
            elif what.startswith("extractelement") and not open_[used[0]][int(what.split()[-1])]:
                continue
            else:
                bad.append(f"{name}: {line.strip()}")
    return bad


# -- the same results ---------------------------------------------------------------------------------------------------------

class Shape(ctypes.Structure):
    _fields_ = [(x, ctypes.c_size_t) for x in ("out", "out_more", "inp", "inp_more")] + [("kind", ctypes.c_uint32), ("mode", ctypes.c_uint32)]


def compare(job):
    """(name, calls, NaNs that differ in their bits, calls where such a NaN was read again). A process of its own: a byte too many ends it."""
    a, b, drive, name, shape, mode, first, last, seed = job
    libs = ctypes.CDLL(str(a)), ctypes.CDLL(str(b))
    d, s, report = model_check.Arena(PAGES), model_check.Arena(PAGES), (U64 * 8)()
    f = ctypes.CDLL(str(drive)).drive
    f.restype, f.argtypes = U64, [PTR, PTR, PTR, PTR, PTR, PTR, PTR, ctypes.c_size_t, ctypes.c_size_t, U64, PTR]
    calls = f(*(ctypes.cast(getattr(x, name), PTR) for x in libs), ctypes.byref(Shape(*shape[:5], mode)), d.lo, d.hi, s.lo, s.hi, first, last, seed, report)
    if calls == 2**64 - 1:
        raise AssertionError(f"{name}, mode {mode}: dst at {report[0]}, src {report[1]:#x}, n {report[2]}, a {report[3]:#x}, b {report[4]:#x}: rustc returns {report[5]:#x}, lowered {report[6]:#x}, first byte that differs {report[7]}")
    return name, calls, report[0], report[1]


def exact(test, a, b, shapes, last=256, seed=1):
    jobs = [(a, b, driver(), n, s, mode, 0, last, seed) for n, s in shapes.items() for mode in s[5]]
    with pool() as p:
        rows = list(p.map(compare, jobs))
    test.assertTrue(all(calls > 0 for _, calls, *_ in rows))
    test.assertLess(sum(r[3] for r in rows), 1 + sum(r[1] for r in rows) // 2000, "differences behind a NaN are too many to be an accident")
    return sum(r[1] for r in rows), {r[0]: r[2] for r in rows if r[2]}


class Exact(unittest.TestCase):
    def test_the_proved_library(self):
        so, log = lowered(loops(), "proved", fitting())
        self.assertEqual({k: {a for a, _ in v} for k, v in log.items()}, dict.fromkeys(SHAPES, {"lowered"}), log)
        self.assertNotEqual(text_of(so), text_of(plain()))
        calls, nans = exact(self, plain(), so, {**SHAPES, **BAD}, last=70 if FAST else 256)
        self.assertGreater(calls, 200_000 if FAST else 1_000_000)
        self.assertLessEqual(set(nans), FLOATS)
        print(f"\n  {calls:,} calls in {len(SHAPES)} loops; NaNs with other bits: {nans or 'none'}")

    def test_every_number_of_turns_at_once(self):
        """The best number is what gets planned. The plugin can do the others too."""
        total = {}
        for w in WIDTHS:
            entries = unproved(surveyed()[1], w, SHAPES)
            so, log = lowered(loops(), f"w{w}", entries)
            self.assertEqual({a for v in log.values() for a, _ in v}, {"lowered"}, log)
            total[w] = len(entries), exact(self, plain(), so, {n: SHAPES[n] for n in log}, last=40 if FAST else 100, seed=w)[0]
        self.assertGreater(min(n for n, _ in total.values()), 15, total)
        print("\n  turns at once: (loops, calls)", total)


class Random(unittest.TestCase):
    SEEDS = (1,) if FAST else (1, 2)

    def test_random_loops(self):
        count, by, calls = 40 if FAST else 160, {}, 0
        for seed in self.SEEDS:
            text, shapes = random_library(seed, count)
            source = WORK / f"random{seed}.rs"
            source.write_text(text)
            a, (_, found) = rustc(source, WORK / f"random{seed}_plain"), survey(source, WORK / f"random{seed}_survey", contracts=False)
            for w in (0, *WIDTHS):
                entries = unproved(found, w)
                so, log = lowered(source, f"random{seed}_w{w}", entries)
                self.assertEqual({x for v in log.values() for x, _ in v} - {"lowered"}, set(), log)
                if log:
                    by[w] = by.get(w, 0) + len(log)
                    calls += exact(self, a, so, {n: shapes[n] for n in log}, last=40 if FAST else 80, seed=seed * 100 + w)[0]
        print(f"\n  {calls:,} calls; loops lowered by turns at once: {by}")
        self.assertGreater(sum(by.values()), 40 if FAST else 300)
        self.assertGreater(min(by[w] for w in WIDTHS), 5 if FAST else 40)


@full_only
class Meaning(unittest.TestCase):
    def test_instructions(self):
        """Those of the test library and those of the benchmark surveys that exist and belong to this version of the plugin."""
        folders = [surveyed()[1]]
        for x in sorted((ROOT / "target/pare-opt-x86-ext").glob("*/count/survey/vec")):
            some = next(iter(x.glob("*.json")), None)
            if some and json.loads(some.read_text())["kernels"] == kernels.digest():
                folders.append(x)
        self.assertEqual(meaning.main([str(x) for x in folders] + ["--trials", "30", "--workers", str(JOBS)]), 0)


class Refusals(unittest.TestCase):
    def test_loops_that_are_nearly_right(self):
        """The plugin does not understand them, the planner does not plan them, and an entry made by hand is skipped."""
        self.assertEqual({e["function"] for e in planned()[0]} & set(BAD), set())
        like, hashes = {e["function"]: e for e in fitting()}, {}
        for m in kernels.survey(surveyed()[1]):
            hashes.update(m["functions"])
            headers = {x["function"]: x["header"] for x in m["loops"] if x["function"] in BAD}
        some = {"bad_running_sum": "axpy4", "bad_prefix": "xor_key", "bad_pack": "upper", "bad_histogram": "table64", "bad_volatile": "copy_apart", "bad_varint": "until_zero", "bad_hash": "upper", "bad_in_place": "until_zero"}
        forged = [{**{k: v for k, v in like[g].items() if k != "digest"}, "function": f, "ir": hashes[f], "header": headers[f]} for f, g in some.items() if f in headers]
        self.assertGreater(len(forged), 4)
        so, log = lowered(loops(), "forged", forged)
        self.assertEqual({f: s[0][0] for f, s in log.items()}, {e["function"]: "skipped" for e in forged}, log)
        self.assertTrue(all(why for s in log.values() for _, why in s))
        self.assertEqual(text_of(so), text_of(plain()))

    def test_changed_plans_are_refused(self):
        """Every digest, and everything that the plugin looks up. Nothing at all may be lowered then."""
        d = WORK / "plans"
        d.mkdir()
        kernels.write_evis_plan(d / "good.json", fitting())
        plan = json.loads((d / "good.json").read_text())

        def edit(fn):
            p = copy.deepcopy(plan)
            fn(p)
            return p
        cases = {"lanes": edit(lambda p: p["stage2_lowering"][0]["params"].update(lanes=3)),
                 "dropped": edit(lambda p: p["stage2_lowering"].pop()), "kernels": edit(lambda p: p["digests"].update(vec_source="0" * 64)),
                 "version": edit(lambda p: p.update(version=2)), "top": edit(lambda p: p["digests"].update(plan_sha256="0" * 64)),
                 "unproved": edit(lambda p: p["stage2_lowering"][0].pop("proof")), "not_json": None}
        if FAST:
            cases = {k: cases[k] for k in ("lanes", "kernels", "top")}
        with concurrent.futures.ThreadPoolExecutor(JOBS) as threads:
            jobs = {}
            for name, p in cases.items():
                (d / f"{name}.json").write_text(json.dumps(p) if p else "{")
                jobs[name] = threads.submit(lowered, loops(), f"plan_{name}", None, raw=d / f"{name}.json")
            for name, j in jobs.items():
                so, log = j.result()
                self.assertEqual(log, {}, name)
                self.assertEqual(text_of(so), text_of(plain()), name)

    def test_entries_that_do_not_fit_are_skipped(self):
        """These plans are sealed correctly. What they say is wrong."""
        by = {e["function"]: e for e in fitting()}
        a, c = by["gray"], by["copy_back"]
        cases = {"hash": {**a, "ir": "0" * 64}, "header": {**a, "header": 99}, "not_a_loop": {**a, "header": 0}, "turn": {**a, "turn": by["upper"]["turn"]}, "kind": {**a, "kind": "magic"}, "copy_kind": {**a, "kind": "copy"},
                 "no_lanes": {**a, "lanes": 0}, "three": {**a, "lanes": 3}, "many": {**a, "lanes": 64}, "gray_as_copy": {**a, "kind": "copy", "lanes": 0}, "copy_as_lanes": {**c, "lanes": 32}}
        from evis_opt.plan_schema import PlanError
        with self.assertRaises(PlanError):
            kernels.write_evis_plan(WORK / "unknown.json", [cases.pop("kind")])
        if FAST:
            cases = {k: cases[k] for k in ("hash", "turn", "three", "copy_as_lanes")}
        with concurrent.futures.ThreadPoolExecutor(JOBS) as threads:
            jobs = {name: threads.submit(lowered, loops(), f"entry_{name}", [e]) for name, e in cases.items()}
            for name, j in jobs.items():
                so, log = j.result()
                self.assertEqual([x for s in log.values() for x, _ in s], ["skipped"], (name, log))
                self.assertEqual(text_of(so), text_of(plain()), name)

    def test_an_old_processor_gets_nothing(self):
        contracts, found = survey(loops(), WORK / "old_survey", cpu="x86-64-v2")
        self.assertEqual(planner.make(contracts, found, JOBS, force="any")[0], [])
        hashes = {k: v for m in kernels.survey(found) for k, v in m["functions"].items()}
        so, log = lowered(loops(), "old", [{**{k: v for k, v in e.items() if k != "digest"}, "ir": hashes[e["function"]]} for e in fitting()], cpu="x86-64-v2")
        self.assertEqual({x for s in log.values() for x, _ in s}, {"skipped"}, log)
        self.assertEqual(text_of(so), text_of(rustc(loops(), WORK / "old_plain", cpu="x86-64-v2")))


class Nothing(unittest.TestCase):
    def test_nothing_changes_without_a_plan(self):
        """The plugin is loaded and has nothing to do, or a plan without entries: the same file, bit for bit, as without it."""
        idle = rustc(loops(), WORK / "idle", plugins=[kernels.plugin()])
        self.assertEqual(idle.read_bytes(), plain().read_bytes())
        so, log = lowered(loops(), "empty", [])
        self.assertEqual((so.read_bytes(), log), (plain().read_bytes(), {}))
        d = WORK / "bitcode"
        d.mkdir()
        run([*RUSTC, "-Ctarget-cpu=native", "-Cno-prepopulate-passes", "--emit=llvm-bc", "--crate-type=lib", loops(), "-o", d / "in.bc"])
        for name, more in (("without", []), ("with", [f"-load-pass-plugin={kernels.plugin()}"])):
            run([kernels.LLVM / "opt", *more, "-passes=default<O3>", d / "in.bc", "-o", d / f"{name}.bc"], LIB)
        self.assertEqual((d / "without.bc").read_bytes(), (d / "with.bc").read_bytes())


class Sanitized(unittest.TestCase):
    def test_the_plugin_is_clean(self):
        """`opt` with the instrumented plugin gives what it gives with the real one: surveys, lowered code, refusals."""
        d = WORK / "asan"
        d.mkdir()
        so = kernels.seq.build_plugin(sanitize=True)
        runtime = run(["g++", "-print-file-name=libasan.so"]).stdout.strip()
        clean = {**LIB, "LD_PRELOAD": runtime, "ASAN_OPTIONS": "detect_leaks=0:alloc_dealloc_mismatch=0:detect_container_overflow=0:halt_on_error=1", "UBSAN_OPTIONS": "halt_on_error=1:print_stacktrace=1"}
        text, _ = random_library(3, 30 if FAST else 120)
        (WORK / "random3.rs").write_text(text)
        seen = set()
        for source in (loops(), WORK / "random3.rs"):
            b = d / f"{source.stem}.bc"
            run([*RUSTC, "-Ctarget-cpu=native", "-Cno-prepopulate-passes", "--emit=llvm-bc", "--crate-type=lib", f"--crate-name={source.stem}", source, "-o", b])
            opt = [kernels.LLVM / "opt", "-passes=default<O3>", b]
            arms, wrote = (("real", kernels.plugin(), LIB), ("asan", so, clean)), []
            for arm, plugin, env in arms:
                (d / f"{source.stem}_{arm}").mkdir()
                r = run([*opt, f"-load-pass-plugin={plugin}", "-o", "/dev/null"], {**env, "EVIS_SURVEY_ENGINES": "vec", "EVIS_SURVEY": d / f"{source.stem}_{arm}"})
                self.assertNotRegex(r.stderr, "Sanitizer|runtime error")
                folder = d / f"{source.stem}_{arm}/vec"
                wrote.append([(p.suffix, p.read_bytes()) for p in sorted(folder.iterdir()) if p.is_file()])
            self.assertEqual(*wrote)
            for w in (0, 32) if FAST else (0, 8, 32):
                entries = unproved(d / f"{source.stem}_real/vec", w)
                plans = {"good": entries, "wrong": [{**e, "turn": entries[i - 1]["turn"], "header": e["header"] + i % 2} for i, e in enumerate(entries)]}
                for name, some in plans.items():
                    if not some:
                        continue
                    base = d / f"{source.stem}_{w}_{name}"
                    kernels.write_evis_plan(base.with_suffix(".json"), some)
                    for arm, plugin, env in arms:
                        r = run([*opt, f"-load-pass-plugin={plugin}", "-o", f"{base}_{arm}.bc"], {**env, "EVIS_PLAN": base.with_suffix(".json"), "EVIS_LOG": f"{base}_{arm}.log"})
                        self.assertNotRegex(r.stderr, "Sanitizer|runtime error")
                    self.assertEqual(Path(f"{base}_real.bc").read_bytes(), Path(f"{base}_asan.bc").read_bytes())
                    seen |= {(name, a) for s in said(Path(f"{base}_asan.log")).values() for a, _ in s}
        self.assertLessEqual({("good", "lowered"), ("wrong", "skipped")}, seen)
        self.assertNotIn(("good", "skipped"), seen)


def setUpModule():
    global WORK
    machine.quiet()
    WORK = WORK / str(os.getpid())  # several classes may be tested side by side
    WORK.mkdir(parents=True)
    kernels.plugin()


def tearDownModule():
    shutil.rmtree(WORK, ignore_errors=True)


if __name__ == "__main__":
    unittest.main(argv=[x for x in sys.argv if x != "--fast"], verbosity=2)

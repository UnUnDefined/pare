#!/usr/bin/env python3
"""Tests of tools/evis_opt/{_context,vec,seq,hints,plan}.py and of their way into the arbiter, the command line and Dev-84.

    python3 -B tools/test_evis_e2_adapters.py [-v] [names]

The planners are replaced here, since they have tests of their own and their proofs take minutes: these tests are about what they are asked, and what
becomes of their answers. No compiler runs, and no cache of this user is read or written.
"""
import contextlib
import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from evis_bench import dev84, dev84_cache as dc  # noqa: E402
from evis_cli import driver  # noqa: E402
from evis_opt import _context, adapters, arbiter, hints, plan, plan_schema as ps, seq, vec  # noqa: E402
from evis_opt.types import CostVector, LoopFacts, OptCandidate  # noqa: E402
from pare_contract import schema  # noqa: E402

VEC, SEQ, IR, IR2 = "a" * 64, "b" * 64, "c" * 64, "d" * 64
EARLY, LATE = "optimizer_early", "vectorizer_start"


def leaf(op, w, x):
    return {"op": op, "w": w, "x": x}


def const(w, v):
    return {"op": "const", "w": w, "v": str(v)}


def node(op, w, *a):
    return {"op": op, "w": w, "a": list(a)}


def region(function, header, nodes, phis=None, hook=EARLY, module="m", most=None, **more):
    """A complete contract of a loop, or of a function without loops, as the plugin writes them. Enough of one for the blackboard."""
    c = {"schema": schema.REGION, "kind": "acyclic_function" if phis is None else "loop", "contract_complete": True, "unaccounted": [],
         "metadata": {"region_id": f"{function}#L{header}", "function": function, "demangled": function, "module": module, "hook": hook, "header": f"#{header}", "header_block": header, "depth": 1, "innermost": True,
                      "instructions": 12, "source": f"a.rs:{header}", "inlined_inner_loops": []},
         "args": [{"w": 64, "ptr": False, "nonnull": False, "noundef": True}] * 2, "effects": [], "footprint": {"ranges": [], "dependences": []}, "exits": [], "returns": [], "objects": [], "globals": [],
         "accounting": {"instructions": 1, "roles": [["ret", "return"]]}, "body": {"nodes": nodes, "no_poison_facts": [], "assumes": [], "entry_conditions": [], "opaque": []}}
    if phis is not None:
        c["body"].update(phis=phis, backedge=0)
        c.update(live_ins=[], trip={"trip_kind": "counted", "trip_bounded": True, "constant_max": None if most is None else str(most), "counted_exits": []})
    return {**c, **more}


def reads(function, header, most=None, **more):
    """state ^= the next byte. The router takes it for a reduction, a scan and a CRC. With `most` turns at the most it takes it for nothing."""
    nodes = [leaf("phi", 32, 0), leaf("arg", 64, 0), const(32, 0), leaf("load", 8, 0), node("zext", 32, 3), node("xor", 32, 0, 4), const(1, 1), const(64, 0), leaf("phi", 64, 1), const(64, 1), node("add", 64, 8, 9),
             node("gep", 64, 1, 8), node("eq", 1, 8, 9)]
    phis = [{"node": 0, "init": 2, "next": 5, "noundef": True, "affine": None}, {"node": 8, "init": 7, "next": 10, "noundef": True, "affine": {"start": 7, "step": 9}}]
    load = {"kind": "load", "ord": 0, "inst": 0, "block": 0, "guard": 6, "addr": 11, "value": 3, "bytes": 1, "object": -1, "object_offset": None, "global": -1, "noundef": True}
    out = more.pop("panics", False)
    exits = [{"cond": 6, "ord": 1, "target_kind": "normal", "live_outs": [[5]]}] + ([{"cond": 12, "ord": 0, "target_kind": "panic", "live_outs": []}] if out else [])
    return region(function, header, nodes, phis, most=most, exits=exits, effects=[load],
                  footprint={"ranges": [{"kind": "affine", "is_affine": True, "extent_proved": True, "base": 1, "start": 7, "stride_bytes": 1}], "dependences": []}, **more)


def hashes(function="mix", header=3, link=True, stir=True, factor=0x6EED0E9DA4D94A4F, floats=False, **more):
    """Two lanes of (x ^ data) * factor. `link`: the products are carried into the next turn. `stir`: with the xor."""
    nodes = [leaf("phi", 64, 0), leaf("phi", 64, 1), leaf("arg", 64, 0), leaf("arg", 64, 1), const(64, factor), node("xor" if stir else "add", 64, 0, 2), node("xor" if stir else "add", 64, 1, 3), node("mul", 64, 5, 4),
             node("mul", 64, 6, 4), const(1, 1), *([node("fadd", 64, 0, 1) | {"fmf": []}] if floats else [])]
    phis = [{"node": i, "init": 2 + i, "next": (7 + i) if link else 2 + i, "noundef": True, "affine": None} for i in (0, 1)]
    return region(function, header, nodes, phis, exits=[{"cond": 9, "ord": 0, "target_kind": "normal", "live_outs": [[7]]}], **more)


def write_lines(path, lines):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(x) + "\n" for x in lines))
    return path


class Case(unittest.TestCase):
    """A folder with contracts and a survey, no cache, and nothing of the user in the environment"""

    def setUp(self):
        self.d = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        clean = {k: v for k, v in os.environ.items() if not k.startswith(("EVIS_", "PARE_"))}
        self.enterContext(mock.patch.dict(os.environ, {**clean, "EVIS_NO_PROOF_CACHE": "1", "EVIS_PROOF_CACHE": str(self.d / "cache"), "EVIS_CACHE_KEY": str(self.d / "key"), "EVIS_PLUGIN": str(self.d / "none.so")}, clear=True))
        self.contracts, self.survey = self.d / "contracts", self.d / "survey"
        self.contracts.mkdir(), self.survey.mkdir()

    def write(self, *regions, name="a", more=()):
        write_lines(self.contracts / f"{name}.jsonl", [*regions, *more, {"schema": schema.SUMMARY}])
        return self.contracts

    def put(self, part, name="a", **value):
        """One module of a survey"""
        f = self.survey / part / f"{name}.json"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps({"kernels": "x", "module": "m", **value}))

    def plugin(self):
        """A libevis.so for those who only look whether it is there"""
        so = self.d / "evis/libevis.so"
        (so.parent / "obj/gen").mkdir(parents=True)
        so.write_bytes(b"\x7fELF")
        (so.parent / "obj/gen/evis_digests.cpp").write_text(f'const char *evisVecSourceKey() {{ return "{VEC}"; }}\nconst char *evisSeqKernelDigest() {{ return "{SEQ}"; }}\n')
        return so

    @contextlib.contextmanager
    def quiet(self):
        with contextlib.redirect_stderr(io.StringIO()) as err:
            yield err


# -- the context ----------------------------------------------------------------------------------------------------------------

class Context(Case):
    def test_the_router_decides_and_only_where_it_knows_something(self):
        ctx = _context.load(self.write(reads("f", 1), reads("f", 5, most=3), reads("g", 1, hook=LATE)))
        self.assertEqual([ctx.permits(k, "f", EARLY, 1) for k in ("vec", "seq", "parsers", "hints", "vec_prefix", "pixel")], [True, True, False, False, False, False])
        self.assertEqual([ctx.permits(k, "f", EARLY, 5) for k in _context.FAMILIES], [False] * 6)
        for at in (("f", EARLY, 2), ("f", LATE, 5), ("h", EARLY, 1)):  # no contract, so nobody has said no
            self.assertTrue(all(ctx.permits(k, *at) for k in _context.FAMILIES), at)
        self.assertEqual((ctx.permits("seq", "g", LATE, 1), ctx.anywhere("seq", "g", 1), ctx.anywhere("seq", "f", 5), ctx.anywhere("seq", "f", 9)), (True, True, False, True))
        self.assertEqual((ctx.functions("seq"), ctx.functions("hints")), ({"f", "g"}, set()))

    def test_the_words_of_the_router(self):
        from evis_contract import router
        passes = {x for xs in router.ENGINES.values() for x in xs}
        for engine, some in _context.FAMILIES.values():
            self.assertTrue(engine is None or engine in router.ENGINES)
            self.assertLessEqual(set(some), passes)

    def test_one_module_that_wants_it_is_enough(self):
        ctx = _context.load(self.write(reads("f", 1, most=3, module="m.0"), reads("f", 1, module="m.1")))
        self.assertTrue(ctx.permits("seq", "f", EARLY, 1))

    def test_fast_paths_are_left_to_the_parsers(self):
        c = reads("f", 1, region_mode="guarded_fast_path", contract_complete=False)
        self.assertTrue(_context.load(self.write(c)).permits("parsers", "f", EARLY, 1))

    def test_once_for_each_state_of_the_folder(self):
        self.write(reads("f", 1))
        with mock.patch.object(_context.router, "route", wraps=_context.router.route) as route:
            _context._loaded.cache_clear()
            first = _context.load(self.contracts)
            self.assertIs(_context.load(str(self.contracts) + "/."), first)
            self.assertEqual(route.call_count, 1)
            self.assertEqual(route.call_args.kwargs, {"mode": "compile"})
            self.write(reads("h", 1), name="b")
            self.assertIn(("h", EARLY, 1), _context.load(self.contracts).routes)
            self.assertEqual(route.call_count, 3)

    def test_nothing_there(self):
        for folder in (self.contracts, self.d / "none"):
            ctx = _context.load(folder)
            self.assertEqual((ctx.routes, bool(ctx.loops), ctx.permits("seq", "f", EARLY, 1)), ({}, False, True))
        for engine in (vec, seq, hints):
            self.assertEqual(engine.candidates(self.contracts, self.survey), [])
            self.assertEqual(engine.candidates(self.contracts, self.d / "none", 3), [])

    def test_a_compiler_that_did_not_finish(self):
        write_lines(self.contracts / "a.jsonl", [reads("f", 1)])
        self.assertRaises(schema.SchemaError, _context.load, self.contracts)

    def test_fingerprints(self):
        self.put("seq", hook=EARLY, functions={"f": IR, "g": IR}, tables={})
        self.put("seq", "late", hook=LATE, functions={"f": IR2}, tables={})
        self.put("vec", functions={"f": IR, "v": IR2}, loops=[])
        self.put("parsers", hook=EARLY, functions={"g": {"ir": IR2, "loops": []}, "p": {"ir": IR, "loops": []}})
        self.assertEqual(_context.fp_index(self.survey), {("f", EARLY): IR, ("f", LATE): IR2, ("v", EARLY): IR2, ("p", EARLY): IR})  # g has two
        self.assertEqual(_context.fp_index(self.d / "none"), {})

    def test_environment(self):
        with mock.patch.dict(os.environ, {"EVIS_A": "1"}):
            with self.assertRaises(KeyError), _context.environment(EVIS_A=None, EVIS_B=2):
                self.assertEqual((os.environ.get("EVIS_A"), os.environ["EVIS_B"]), (None, "2"))
                raise KeyError
            self.assertEqual((os.environ["EVIS_A"], os.environ.get("EVIS_B")), ("1", None))


class Cache(Case):
    def setUp(self):
        super().setUp()
        os.environ["EVIS_NO_PROOF_CACHE"] = ""

    def ask(self, names, found, about="x", **more):
        asked = []

        def work(missing):
            asked.append(list(missing))
            return {n: found[n] for n in missing if n in found}
        return _context.remembered("test", lambda: about, names, work, **more), asked

    def test_only_what_was_found_is_kept(self):
        a, b = ("f", EARLY, 1), ("g", LATE, 2)
        self.assertEqual(self.ask([a, b, a], {a: [1, (2,)]}), ({a: [1, [2]]}, [[a, b]]))
        self.assertEqual(self.ask([a, b], {b: "b"}), ({a: [1, [2]], b: "b"}, [[b]]))
        self.assertEqual(self.ask([a, b], {}), ({a: [1, [2]], b: "b"}, []))
        self.assertEqual(self.ask([a, b], {}, about="y"), ({}, [[a, b]]))  # another input
        self.assertEqual(self.ask([], {}), ({}, []))

    def test_answers_that_may_lack_something_are_not_kept(self):
        a = ("f",)
        self.assertEqual(self.ask([a], {a: 1}, whole=lambda: False), ({a: 1}, [[a]]))
        self.assertEqual(self.ask([a], {a: 2}), ({a: 2}, [[a]]))

    def test_the_benchmarks_are_not_opened(self):
        with mock.patch.object(_context, "_hashed", lambda paths, root=None: [p.relative_to(root).as_posix() for p in paths]):
            names = _context.code.__wrapped__()
        self.assertEqual([n for n in names if n.startswith("tools/pare_bench/") or n.rpartition("/")[2].startswith(("val", "test_"))], [])
        self.assertLessEqual({"tools/pare_opt_x86/planner.py", "tools/evis_opt/seq.py", "tools/evis_contract/router.py"}, set(names))
        self.assertEqual([n for n in names if n.startswith("llvm-plugin/")], [])  # what planners read there is in _context.native

    def test_switched_off(self):
        with mock.patch.dict(os.environ, {"EVIS_NO_PROOF_CACHE": "1"}):
            for _ in range(2):
                self.assertEqual(self.ask([("f",)], {("f",): 1}, about=None), ({("f",): 1}, [[("f",)]]))
        self.assertFalse((self.d / "cache").exists())

    def test_what_an_answer_depends_on(self):
        self.put("seq", hook=EARLY, functions={"f": IR}, tables={})
        ctx = _context.load(self.write(reads("f", 1)))
        first = _context.depends(ctx, self.survey / "seq")
        self.assertEqual(_context.depends(ctx, self.survey / "seq"), first)
        (self.survey / "seq/a.json").rename(self.survey / "seq/4711.json")  # the number of a process
        self.assertEqual(_context.depends(ctx, self.survey / "seq"), first)
        seen = {first}
        os.environ["EVIS_PLUGIN"] = str(self.plugin())
        seen.add(_context.depends(ctx, self.survey / "seq"))
        (self.d / "evis/libevis.so").write_bytes(b"another")
        seen.add(_context.depends(ctx, self.survey / "seq"))
        self.put("seq", "4711", hook=EARLY, functions={"f": IR2}, tables={})
        seen.add(_context.depends(ctx, self.survey / "seq"))
        seen.add(_context.depends(_context.load(self.write(reads("f", 2))), self.survey / "seq"))
        with mock.patch.object(_context, "code", lambda: "other provers"):
            seen.add(_context.depends(ctx, self.survey / "seq"))
        self.assertEqual(len(seen), 6)


# -- the engines -------------------------------------------------------------------------------------------------------------------

def crc_entry(function="f", header=1, hook=EARLY, kind="crc32c_step", ir=IR):
    return dict(function=function, ir=ir, region=f"{function}#L{header}", header=header, hook=hook, kind=kind, loads=f"{header}:0", min=8, proof=hashlib.sha256(f"{function}{header}{hook}{kind}".encode()).hexdigest())


class Planner:
    """In place of `make` of a planner. `entries`: what it finds. Remembers what it was asked, and what the environment was."""

    def __init__(self, *entries, evidence=None):
        self.entries, self.evidence, self.calls = entries, evidence or {}, []

    def __call__(self, contracts, survey, workers=None, only=None, **more):
        self.calls.append({"survey": Path(survey), "workers": workers, "only": only, "libevis": os.environ.get("EVIS_USE_LIBEVIS"), **more})
        return [dict(e) for e in self.entries], {e["proof"]: {"module": "m", **self.evidence} for e in self.entries}, {}


class Seq(Case):
    def test_only_what_the_router_leaves(self):
        from pare_opt_x86 import planner, proofs
        self.write(reads("f", 1), reads("f", 5, most=3), reads("g", 1), reads("late", 1, hook=LATE))
        self.put("seq", hook=EARLY, functions={"f": IR, "late": IR}, tables={})
        self.put("seq", "late", hook=LATE, functions={"late": IR2}, tables={})
        make = Planner(crc_entry(), crc_entry("late", hook=LATE, ir=IR2))
        os.environ["EVIS_PLUGIN"] = str(self.plugin())
        with mock.patch.object(planner, "make", make), mock.patch.object(proofs, "JOBS", 9):
            got = seq.candidates(self.contracts, self.survey, 3)
            self.assertEqual(proofs.JOBS, 3)
        call, = make.calls
        self.assertEqual((call["survey"], call["workers"], call["libevis"]), (self.survey / "seq", 3, "1"))
        asked = [c["metadata"]["function"] + str(c["metadata"]["header_block"]) for c in schema.load(self.contracts, check=False).contracts if call["only"](c)]
        self.assertEqual(asked, ["f1", "late1"])  # f5 makes three turns, and nobody has a fingerprint of g
        self.assertNotIn("EVIS_USE_LIBEVIS", os.environ)
        self.assertEqual([(c.plan_kind, c.function, c.plan_hook, c.ir_fingerprint) for c in got], [("seq_crc32c_step", "f", EARLY, IR), ("seq_crc32c_step", "late", LATE, IR2)])
        self.assertEqual((got[0].cost.kernel_uops_per_turn, got[0].cost.code_size_bytes, got[0].cost.scalar_uops_per_turn, got[0].params), (1, 12, 6, {"loads": ["1:0"], "min": 8}))
        self.assertEqual([d.verdict for d in arbiter.arbitrate(got).decisions], ["accepted"] * 2)

    def test_without_a_plugin_and_without_a_question(self):
        from pare_opt_x86 import planner
        self.write(reads("f", 5, most=3))
        self.put("seq", hook=EARLY, functions={"f": IR}, tables={})
        make = Planner(crc_entry())
        os.environ["EVIS_USE_LIBEVIS"] = "1"  # somebody else's
        with mock.patch.object(planner, "make", make):
            self.assertEqual(seq.candidates(self.contracts, self.survey), [])
            self.assertEqual(make.calls, [])  # it would have proved all kernels first
            self.write(reads("f", 1))
            self.assertEqual(len(seq.candidates(self.contracts, self.survey)), 1)
        self.assertEqual((make.calls[0]["libevis"], os.environ["EVIS_USE_LIBEVIS"]), (None, "1"))

    def test_a_survey_of_another_plugin_ends_it(self):
        from pare_opt_x86 import planner
        self.write(reads("f", 1))
        self.put("seq", hook=EARLY, functions={"f": IR}, tables={})
        with mock.patch.object(planner.proofs, "ensure", lambda: None), self.assertRaisesRegex(SystemExit, "another plugin"):
            seq.candidates(self.contracts, self.survey)

    def test_warm(self):
        from pare_opt_x86 import planner
        os.environ["EVIS_NO_PROOF_CACHE"] = ""
        self.write(reads("f", 1), reads("f", 2))
        self.put("seq", hook=EARLY, functions={"f": IR}, tables={})
        make = Planner(crc_entry())
        with mock.patch.object(planner, "make", make):
            cold, warm = (seq.candidates(self.contracts, self.survey) for _ in range(2))
            self.assertEqual(cold, warm)
            both = [[c["metadata"]["header_block"] for c in schema.load(self.contracts, check=False).contracts if x["only"](c)] for x in make.calls]
            self.assertEqual(both, [[1, 2]])  # clean negative verdict is cached when whole() is True

    RUN = dict(kind="run", **{"class": "nib"}, tables="00" * 16, set="f" * 60 + "0000", loads="7:0", ways="0", fold=1, peel=8, again=8, pause=64, long=16, min=16, function="p", ir=IR, region="p#L7", header=7, proof="5" * 64)

    def test_parsers_get_the_hook_of_the_survey(self):
        from pare_opt_parsers import plan as planner
        with mock.patch.object(_context.PlanContext, "permits", lambda self, family, *at: family == "parsers"):
            for hook in (EARLY, LATE):
                self.write(reads("p", 7, hook=hook), reads("p", 9, hook=hook))
                self.put("parsers", hook=hook, functions={"p": {"ir": IR, "loops": [{"header": 7}]}})
                make = Planner(self.RUN)
                with mock.patch.object(planner, "make", make):
                    got = seq.candidates(self.contracts, self.survey, 2)
                self.assertEqual([(c.plan_kind, c.plan_hook, c.cost.outlined, c.loop.function_loops) for c in got], [("seq_parser_run", hook, True, 2)])
                self.assertEqual([c["metadata"]["header_block"] for c in schema.load(self.contracts, check=False).contracts if make.calls[0]["only"](c)], [7])

    def test_parsers_that_can_take_no_loop(self):
        from pare_opt_parsers import plan as planner
        self.write(reads("p", 7), reads("q", 7))
        make = Planner(self.RUN)
        with mock.patch.object(_context.PlanContext, "permits", lambda self, family, *at: family == "parsers"), mock.patch.object(planner, "make", make):
            for functions in ({"p": {"ir": IR, "loops": []}}, {"p": {"ir": IR, "loops": [{"header": 8}]}, "q": {"ir": IR, "loops": []}}):
                self.put("parsers", hook=EARLY, functions=functions)
                self.assertEqual(seq.candidates(self.contracts, self.survey), [])
        self.assertEqual(make.calls, [])

    ROW = dict(schema="pare.vec_prefix.v1", module="m", function="v", header=1, growth=True, applied=False, vector=True, bits=256, size=8, slots=1, checks=1, outputs=0, convention="c", min=15, why=[], calls=["grow_one"], locs=[],
               forms=[dict(form="up", width=64, m=1, span=0, exact=True)], ranges=[dict(way="up", stride=1, span=1)])

    def prefixes(self, *rows):
        write_lines(self.survey / "vec_prefix.jsonl", rows)
        with mock.patch.object(seq, "lemmas", lambda workers: "9" * 64), self.quiet() as err:
            return seq.candidates(self.contracts, self.survey), err.getvalue()

    def test_pushes_find_their_fingerprint(self):
        got, err = self.prefixes(self.ROW)
        self.assertEqual((got, "no survey has the fingerprint" in err), ([], True))
        self.put("parsers", hook=LATE, functions={"v": {"ir": IR2, "loops": []}})
        (c,), err = self.prefixes(self.ROW, {**self.ROW, "vector": False}, {**self.ROW, "why": ["no"]})
        self.assertEqual((c.plan_kind, c.plan_engine, c.plan_hook, c.ir_fingerprint, c.header_block, err), ("seq_vec_prefix", "seq", LATE, IR2, 1, ""))
        self.assertEqual((c.cost.kernel_uops_per_turn, c.cost.outlined, c.params), (0.25, False, {"min": 16}))
        self.assertEqual(c.evidence["lemmas"], "9" * 64)
        self.put("seq", hook=EARLY, functions={"v": IR}, tables={})
        self.assertEqual(self.prefixes(self.ROW)[0], [])  # which of the two places?
        self.assertEqual([(c.plan_hook, c.ir_fingerprint) for c in self.prefixes({**self.ROW, "hook": EARLY})[0]], [(EARLY, IR)])

    def test_pushes_with_a_test_that_nobody_proved(self):
        self.put("seq", hook=EARLY, functions={"v": IR}, tables={})
        for bad in (dict(forms=[dict(form="up", width=64, m=5000, span=0, exact=True)]), dict(ranges=[dict(way="up", stride=1 << 20, span=1)]), dict(ranges=[dict(way="round", stride=1, span=1)])):
            got, err = self.prefixes({**self.ROW, **bad})
            self.assertEqual((got, "not among the claims" in err), ([], True))

    def test_the_lemmas_are_proved_once_and_only_for_a_loop(self):
        self.put("seq", hook=EARLY, functions={"v": IR}, tables={})
        for rows, want in (([self.ROW, {**self.ROW, "header": 2}, {**self.ROW, "header": 3}], [2]), ([{**self.ROW, "function": "nobody"}], [])):
            write_lines(self.survey / "vec_prefix.jsonl", rows)
            asked = []
            with mock.patch.object(seq, "lemmas", lambda workers: asked.append(workers) or "9" * 64), self.quiet():
                got = seq.candidates(self.contracts, self.survey, 2)
            self.assertEqual((asked, len(got)), (want, 3 if want else 0))

    def test_the_lemmas_are_asked(self):
        from pare_opt_vec import proofs
        claims = ["a", "b", "c"]
        with mock.patch.object(proofs, "claims", lambda: claims), mock.patch.object(proofs, "spoiled", lambda: []), mock.patch.object(proofs, "check", lambda q: None) as _:
            self.assertRegex(seq.lemmas(1), "^[0-9a-f]{64}$")
        with mock.patch.object(proofs, "claims", lambda: claims), mock.patch.object(proofs, "spoiled", lambda: []), mock.patch.object(proofs, "check", lambda q: "wrong: b" if q == "b" else None):
            self.assertRaisesRegex(SystemExit, "wrong: b", seq.lemmas, 1)


class Vec(Case):
    LOOP = dict(kind="lanes", lanes=16, turn=VEC, function="f", ir=IR, region="f#L1", header=1, proof="4" * 64)

    def test_loops_as_vectors(self):
        from pare_opt_x86_ext import planner
        turn = lambda header: dict(function="f", header=header, turn=VEC, steps=9, forks=0, vectorized=False)  # noqa: E731
        for hook in (EARLY, LATE):
            self.write(reads("f", 1, hook=hook), reads("f", 5, most=3, hook=hook))
            self.put("vec", hook=hook, functions={"f": IR}, turns={}, loops=[turn(1), turn(5), dict(function="f", header=6)])
            make = Planner(self.LOOP, evidence=dict(steps=14, cost=1.4, proofs=[]))
            with mock.patch.object(planner, "make", make):
                c, = vec.candidates(self.contracts, self.survey, 2)
            self.assertEqual((c.plan_kind, c.plan_hook, c.cost.steady, c.params), ("vec_lanes", hook, 10, dict(lanes=16, turn_sha256=VEC)))  # the planner does not say the hook
            self.assertEqual([x["header"] for x in (turn(1), turn(5)) if make.calls[0]["only"](x)], [1])
            self.assertEqual(make.calls[0]["workers"], 2)

    def test_gaps_go_to_their_own_planner(self):
        """Both planners would take some loops. Which one is asked is decided by the turn, and no loop is there twice."""
        from pare_opt_x86_ext import planner, strided_planner, strided_proofs, turns
        apart = "7" * 64
        self.write(reads("f", 1), reads("f", 5))
        self.put("vec", hook=EARLY, functions={"f": IR}, turns={VEC: dict(text="dense", blocks=[]), apart: dict(text="apart", blocks=[])},
                 loops=[dict(function="f", header=h, turn=t, steps=9, forks=0, vectorized=False) for h, t in ((1, VEC), (5, apart))])
        other = {**self.LOOP, "turn": apart, "region": "f#L5", "header": 5, "proof": "5" * 64}
        dense, strided = (Planner(self.LOOP, evidence=dict(steps=14, cost=1.4, proofs=[])), Planner(other, self.LOOP, evidence=dict(steps=14, cost=1.4, proofs=[])))
        with mock.patch.object(planner, "make", dense), mock.patch.object(strided_planner, "make", strided), mock.patch.object(turns, "Turn", lambda text: text), \
                mock.patch.object(strided_proofs, "sparse", lambda t: t == "apart"):
            got = vec.candidates(self.contracts, self.survey, 2)
        rows = [dict(function="f", header=1, turn=VEC), dict(function="f", header=5, turn=apart)]
        self.assertEqual([[x["header"] for x in rows if p.calls[0]["only"](x)] for p in (dense, strided)], [[1], [5]])
        self.assertEqual(sorted(c.header_block for c in got), [1, 5])

    def test_the_hook_of_an_entry_wins(self):
        self.assertEqual([e["hook"] for e in vec.hooked([{**self.LOOP, "hook": LATE}, self.LOOP], {})], [LATE, EARLY])
        self.assertEqual([e["hook"] for e in vec.hooked([self.LOOP], {("f", IR, 1): {LATE, EARLY}})], [EARLY, LATE])  # the same code at both places
        self.assertEqual([e["hook"] for e in vec.hooked([self.LOOP], {("f", IR2, 1): {LATE}})], [EARLY])

    def test_pixels(self):
        from pare_opt_pixel import planner
        formula = "u8*1[0] -> u8*1[0] ; 0.0 = <3*u8:0.0>"
        entry = planner.entry(formula, "vmovdqa ymm1, [rip + .Lk0]\n.Lround:\nvmovdqu ymm0, [rsi]\njne .Lround\nret\n", "8" * 64, 24)
        self.write(reads("f", 5, most=3))
        row = dict(formula=formula, module="m", function="f", action="skipped", why="")
        seen = []

        def make(formulas, path):
            seen.append((formulas, os.environ.get("EVIS_WORKERS")))
            path.write_text(json.dumps({"version": 1, "kernels": [entry]}))
        for rows, want in (([row], [("pixel_kernels", -1)]), ([{**row, "header": 5}], []), ([{**row, "header": 7}], [("pixel_kernels", -1)]), ([{**row, "header": 7, "ir": IR, "hook": LATE}], [("stage2_lowering", 7)]),
                           ([{**row, "formula": ""}], [])):
            write_lines(self.survey / "pixel.jsonl", rows)
            with mock.patch.object(planner, "make", make):
                got = vec.candidates(self.contracts, self.survey, 2)
            self.assertEqual([(c.section, c.header_block) for c in got], want, rows)
            self.assertTrue(all(set(c.params) == {"formula", "asm", "min"} and not c.cost.beats_llvm_vec_measured for c in got))
        self.assertEqual(seen, [([formula], "2")] * 3)

    def test_guards_need_no_contract_and_no_router(self):
        from pare_clang import apart_guard
        loops = [dict(id=f"foo#{i}", function="foo", header_block=2 + i, digest=IR) for i in range(2)]
        f = self.survey / "clang_guard/x.json"
        f.parent.mkdir()
        f.write_text(json.dumps(dict(version=1, module=SEQ, name="x.c", min_turns=32, loops=loops)))
        asked = []

        def make(draft, folder, plan):
            d = json.loads(Path(draft).read_text())
            asked.append([x["id"] for x in d["loops"]])
            some = [dict(id=x["id"], digest=x["digest"], noalias=[0], proof="9" * 64) for x in d["loops"] if x["id"] == "foo#1"]
            apart_guard.write_plan(plan, d["module"], some)
            return {x["id"]: {"cells": 1} for x in some}, {"foo#0": "no"}
        os.environ["EVIS_NO_PROOF_CACHE"] = ""
        with mock.patch.object(apart_guard, "make", make):
            for _ in range(2):
                c, = vec.candidates(self.contracts, self.survey)
                self.assertEqual((c.section, c.function, c.header_block, c.ir_fingerprint, c.params), ("stage0_clang_guards", "foo", 3, SEQ, dict(id="foo#1", draft_sha256=IR, noalias=[0])))
                self.assertEqual(c.evidence, {"cells": 1})
        self.assertEqual(asked, [["foo#0", "foo#1"], ["foo#0"]])


class Hints(Case):
    BLOCKS = [dict(ops=["br"], loop=-1, to=[1], bits=[])] + [dict(ops=["icmp", "br"], loop=1, tests=f"test {i}", to=[1, 2], bits=[]) for i in range(1, 6)]
    VERSION = dict(id="v", kind="version", block=1, tests="t", requires=["guard"], loop=dict(header=1, depth=1), ways=[dict(block=1, to=2, tests="t")], guard=[["arg", 64, 0]])

    def complete(self, *hs):
        with self.quiet() as err:
            return hints.complete(dict(function="f", blocks=6, hints=list(hs)), dict(blocks=self.BLOCKS)), err.getvalue()

    def test_what_the_loader_asks_for(self):
        edge, bit = dict(id="e", kind="edge", block=1, to=2), dict(id="b", kind="bit", block=1, at=0, value=True, tests="t", requires=[])
        got, err = self.complete(edge, bit, self.VERSION, dict(id="w", **{k: v for k, v in self.VERSION.items() if k not in ("id", "requires")}))
        self.assertEqual(got[0], dict(edge, tests="test 1", requires=[]))
        self.assertEqual((got[1], got[2], got[3]["requires"], err), (bit, self.VERSION, ["guard"], ""))
        self.assertEqual(self.complete({**edge, "block": 0})[0][0]["tests"], "")  # a block without a test

    def test_one_damaged_hint_does_not_spoil_the_plan(self):
        good = dict(id="e", kind="edge", block=1, to=2, tests="t", requires=[])
        bad = [{k: v for k, v in good.items() if k != "to"}, {**good, "to": 6}, {**good, "to": True}, {**good, "id": " "}, {**good, "block": 6}, {**good, "block": -1}, {**good, "requires": ["x"]}, {**good, "kind": "wish"},
               {**good, "loop": dict(header=1, depth=0)}, {**good, "loop": dict(header=9, depth=1)}, dict(id="b", kind="bit", block=1, at=0, value=1), {**self.VERSION, "ways": []}, {**self.VERSION, "requires": []},
               {**self.VERSION, "guard": []}, {k: v for k, v in self.VERSION.items() if k != "loop"}, {**good, "id": "again"}]
        for h in bad[:-1]:
            got, err = self.complete(h)
            self.assertEqual((got, "is left out" in err), ([], True), h)
        self.assertEqual([h["id"] for h in self.complete(good, bad[-1])[0]], ["e"])  # the same way twice

    def run_with(self, functions, late=0, hook=LATE):
        from pare_opt_hints import planner
        record = lambda f: dict(schema=planner.RECORD, module="m", function=f, fingerprint=IR, hook=hook, blocks=self.BLOCKS, loops=[])  # noqa: E731
        write_lines(self.survey / "hints/record-1-a.jsonl", [record("f"), record("g")])
        asked = []

        def made(contracts, record, workers, only):
            asked.append(sorted(only))
            return {"functions": [f for f in functions if f["function"] in only], "summary": {"not_used": {"out of time": late} if late else {}}}
        with mock.patch.object(planner, "plan", made), mock.patch.object(_context.PlanContext, "functions", lambda self, family: {"f"}):
            return hints.candidates(self.contracts, self.survey, 2), asked

    F = dict(module="m", function="f", fingerprint=IR, blocks=6, hints=[dict(id="e", kind="edge", block=1, to=2, loop=dict(header=1, depth=1), region="f#L1", contract="x", claims=[], solver_goals=1, rewritten=0)])

    def test_from_the_record_to_the_plan(self):
        for hook in (LATE, EARLY):
            (c,), asked = self.run_with([self.F], hook=hook)
            self.assertEqual(asked, [["f"]])  # the router has nothing for g
            self.assertEqual((c.plan_hook, c.ir_fingerprint, c.params["tests"], c.params["requires"], c.params["to"], c.header_block), (hook, IR, "test 1", [], 2, 1))
            e, = arbiter.make_plan(arbiter.arbitrate([c]), VEC, SEQ)[0]["stage1_hints"]
            self.assertEqual((e["hook"], e["blocks"], e["hints"][0]["tests"]), (hook, 6, "test 1"))

    def test_an_answer_in_a_hurry_is_not_kept(self):
        os.environ["EVIS_NO_PROOF_CACHE"] = ""
        self.assertEqual([len(self.run_with([self.F], late=n)[1]) for n in (1, 0, 0)], [1, 1, 0])

    def test_multiplications_side_by_side(self):
        self.assertEqual(hints.side_by_side(hashes()), 2)
        for name, c in {"nothing carried": hashes(link=False), "a sum of products": hashes(stir=False), "a shift": hashes(factor=1 << 20), "a shift and an addition": hashes(factor=(1 << 20) + 1), "floating point": hashes(floats=True),
                        "no multiplication": reads("f", 1)}.items():
            self.assertEqual(hints.side_by_side(c), 0, name)
        c = hashes()
        c["body"]["nodes"][8]["a"] = [7, 4]  # the second one waits for the first
        self.assertEqual(hints.side_by_side(c), 0)
        c = hashes()
        c["body"]["nodes"][5], c["body"]["nodes"][6] = node("lshr", 64, 0, 9), node("lshr", 64, 1, 9)
        c["body"]["nodes"][9], c["body"]["nodes"][4] = const(64, 40), const(64, 0x9E3779B1)
        self.assertEqual(hints.side_by_side(c), 0)  # 32 bits by 32 bits is one instruction

    def test_without_slp(self):
        self.write(hashes(), hashes(header=8), hashes("other", hook=LATE), reads("f", 1))
        self.assertEqual(hints.candidates(self.contracts, self.survey), [])  # without a fingerprint the plugin would not try, but believe
        self.put("seq", hook=EARLY, functions={"mix": IR, "f": IR}, tables={})
        self.put("seq", "late", hook=LATE, functions={"other": IR2}, tables={})
        got = hints.candidates(self.contracts, self.survey)
        self.assertEqual([(c.section, c.function, c.plan_hook, c.ir_fingerprint, c.params) for c in got],
                         [("stage3_anti_slp", f, hook, ir, dict(widths=[64], mode="suppress_64")) for f, hook, ir in (("mix", EARLY, IR), ("other", LATE, IR2))])
        p, _ = arbiter.make_plan(arbiter.arbitrate(got), VEC, SEQ)
        self.assertEqual((ps.verify_plan(p), [e["proof"] for e in p["stage3_anti_slp"]]), ((True, []), ["static:anti_slp_v1"] * 2))


# -- the arbiter and the adapters ------------------------------------------------------------------------------------------------

def cand(engine, kind, function="f", header=7, hook="OptimizerEarly", params=None, uops=8.0):
    cost = None if engine == "evis_hints" else CostVector(uops, 1.0, 8, 8, 16, 120, False)
    return OptCandidate(engine, kind, "m", function, hook, IR, header, "r", "", params or {}, cost, f"{function}{header}{kind}", {}, LoopFacts(False, 1, 1, False))


class Arbiter(Case):
    def edge(self, header, name="e", **more):
        return cand("evis_hints", "edge", header=header, params=dict(id=name, kind="edge", block=header, to=1, tests="", requires=[], blocks=30), **more)

    def test_hints_give_way_in_the_whole_function(self):
        slp = cand("evis_hints", "anti_slp", header=-1, params=dict(widths=[64], mode="suppress_64"))
        inside = cand("evis_hints", "anti_slp", header=7, params=dict(widths=[32], mode="suppress_32"))
        r = arbiter.arbitrate([cand("evis_seq", "scan"), self.edge(3), self.edge(3, function="g"), self.edge(3, "l", hook="VectorizerStart"), slp, inside])
        self.assertEqual([d.verdict for d in r.decisions], ["accepted", "inside_replaced_loop", "accepted", "accepted", "accepted", "inside_replaced_loop"])
        self.assertEqual(r.decisions[1].winner, "evis_seq:scan f#7")
        r = arbiter.arbitrate([cand("evis_seq", "scan", uops=1.0), self.edge(3)])  # a kernel that loses replaces nothing
        self.assertEqual([d.verdict for d in r.decisions], ["margin_rejected", "accepted"])

    def test_the_step_comes_after_eight_bytes_at_once(self):
        self.assertEqual(arbiter._ORDER[:3], ("seq_crc_fold", "seq_crc32c", "seq_crc32c_step"))
        self.assertEqual([k for k in arbiter._ORDER if k != "seq_crc32c_step"], list(ps.TIE_BREAK))
        self.assertNotIn("seq_crc32c_step", ps.arbiter_block()["tie_break"])  # the plugin compares it word for word
        r = arbiter.arbitrate([cand("evis_seq", k) for k in ("scan", "crc32c_step", "crc32c")])
        self.assertEqual([d.candidate.kind for d in r.accepted], ["crc32c"])

    def test_outlined_where_the_plugin_outlines(self):
        from pare_opt_x86 import kernels
        scan = dict(crc_entry(kind="scan"), **{"class": "full"}, tables="22" * 32, every_turn=1, peel=8, min=32)
        fold = dict(crc_entry("g", kind="crc_fold"), width=32, order="lsb", poly="edb88320", min=64)
        kernels.write_plan(self.d / "p.json", [scan, fold, dict(crc_entry(header=9), kind="hex_decode")])
        one, two = [reads("f", 1), reads("g", 1)], [reads("f", 5), reads("g", 5)]
        for regions, outlined in ((one + two, True), (one, False), ([], True)):  # without a contract the harder case is assumed
            loops = adapters.Loops(self.write(*regions))
            got = adapters.from_x86(self.d / "p.json", loops)
            self.assertEqual([c.cost.outlined for c in got], [outlined, outlined, False])
            self.assertEqual([g.passed for g in arbiter.gates(got[0]) if g.name == "code_size"], [True])  # 247 bytes

    def test_hooks(self):
        from pare_opt_x86_ext import kernels
        for hook in (EARLY, LATE, None):
            kernels.write_plan(self.d / "e.json", [{**Vec.LOOP, **({"hook": hook} if hook else {})}])
            (self.d / "e.proofs.json").write_text(json.dumps({"entries": {"4" * 64: dict(steps=14, cost=1.4)}}))
            self.assertEqual(adapters.from_x86_ext(self.d / "e.json")[0].plan_hook, hook or EARLY)
        kernels.write_plan(self.d / "e.json", [{**Vec.LOOP, "hook": "somewhere"}])
        self.assertRaisesRegex(adapters.AdapterError, "no such hook", adapters.from_x86_ext, self.d / "e.json")


# -- the command line -------------------------------------------------------------------------------------------------------------

class Command(Case):
    def cli(self, *more, **env):
        return subprocess.run([sys.executable, "-B", str(ROOT / "tools/evis_opt/plan.py"), str(self.contracts), str(self.survey), str(self.d / "out/evis_plan.json"), *map(str, more)], capture_output=True, text=True,
                              env={**os.environ, **env}, cwd=self.d)

    def test_plan(self):
        self.write(hashes())
        self.put("seq", hook=EARLY, functions={"mix": IR}, tables={})
        so = self.plugin()
        r = self.cli("--plugin", so, "--workers", 2, EVIS_ENGINES="hints,anti_slp")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertTrue(r.stdout.startswith("1 entries from 1 candidates: 1 stage3_anti_slp\n"), r.stdout)
        made = ps.read_plan(self.d / "out/evis_plan.json")
        self.assertEqual((made["digests"]["vec_source"], made["digests"]["seq_kernels"], made["stage3_anti_slp"][0]["function"]), (VEC, SEQ, "mix"))
        side = json.loads((self.d / "out/evis_plan.proofs.json").read_text())
        self.assertEqual((side["plan_sha256"], len(side["arbiter_decisions"])), (made["digests"]["plan_sha256"], 1))

    def test_nothing_to_do_is_a_plan_too(self):
        self.write(reads("f", 5, most=3))
        r = self.cli(EVIS_PLUGIN=str(self.plugin()))
        self.assertEqual((r.returncode, r.stdout), (0, "0 entries from 0 candidates: nothing to do\n"), r.stderr)
        self.assertEqual(ps.entries_of(ps.read_plan(self.d / "out/evis_plan.json")), [])

    def test_no_plan_if_anything_is_wrong(self):
        self.write(reads("f", 1))
        so = self.plugin()
        for name, more, env, why in (("no plugin", (), {}, "is not built"), ("no such engine", ("--plugin", so), {"EVIS_ENGINES": "sqe"}, "no engine sqe")):
            r = self.cli(*more, **env)
            self.assertEqual((r.returncode, why in r.stderr, (self.d / "out").exists()), (1, True, False), (name, r.stderr))
        (so.parent / "obj/gen/evis_digests.cpp").unlink()
        r = self.cli("--plugin", so)
        self.assertEqual((r.returncode, "no evis_digests.cpp" in r.stderr, (self.d / "out").exists()), (1, True, False), r.stderr)
        self.assertRaisesRegex(SystemExit, "no folder of survey", plan.make, self.contracts, self.d / "none", self.d / "x.json")

    def test_a_file_that_changes_under_our_hands(self):
        os.environ["EVIS_PLUGIN"] = str(self.plugin())
        write = arbiter.write

        def damaged(path, *more):
            made = write(path, *more)
            Path(path).write_text(Path(path).read_text().replace(VEC, IR))
            return made
        with mock.patch.object(arbiter, "write", damaged), self.assertRaisesRegex(SystemExit, "is not what was written"):
            plan.make(self.contracts, self.survey, self.d / "x.json")

    def test_all_three_engines_in_one_plan(self):
        from pare_opt_x86 import planner
        os.environ["EVIS_PLUGIN"] = str(self.plugin())
        self.write(reads("f", 1), hashes())
        self.put("seq", hook=EARLY, functions={"f": IR, "mix": IR}, tables={})
        with mock.patch.object(planner, "make", Planner(crc_entry())):
            made, r = plan.make(self.contracts, self.survey, self.d / "x.json", 2)
        self.assertEqual([(s, e["function"]) for s, _, e in ps.entries_of(made)], [("stage2_lowering", "f"), ("stage3_anti_slp", "mix")])
        self.assertEqual(made["stage2_lowering"][0]["kind"], "seq_crc32c_step")

    def test_the_driver_asks_with_its_workers(self):
        os.environ["EVIS_PLUGIN"] = str(self.plugin())
        back, got = driver.Libevis(), []
        ask = lambda name: mock.patch.object(sys.modules[name], "candidates", lambda *a: got.append((name, *a)) or [])  # noqa: E731
        with ask("evis_opt.vec"), ask("evis_opt.seq"), ask("evis_opt.hints"):
            for env, want in (({}, 1), ({"EVIS_WORKERS": "4"}, 4), ({"EVIS_WORKERS": ""}, 1)):
                got.clear()
                with mock.patch.dict(os.environ, env):
                    back.candidates(self.d)
                self.assertEqual(got, [(n, self.contracts, self.survey, want) for n in driver.ENGINES])
            got.clear()
            with mock.patch.dict(os.environ, {"EVIS_ENGINES": "anti_slp"}):
                back.candidates(self.d)
            self.assertEqual([n for n, *_ in got], ["evis_opt.hints"])

    def test_what_the_plugin_says(self):
        """Rows as evis_hints.cpp and the lowering write them, in the words of the lock."""
        os.environ["EVIS_PLUGIN"] = str(self.plugin())
        write_lines(self.d / "apply.jsonl", [dict(engine="seq", action="lowered", function="f", kind="seq_scan"), dict(engine="hints", module="m", applied=1, hints=[["h1", "applied"], ["h2", "no such function"]]),
                                             dict(engine="anti_slp", function="mix", what="without SLP"), dict(engine="anti_slp", function="k", what="SLP packs none of them")])
        got = driver.Libevis().log(self.d)
        self.assertEqual([(x["kind"], x["action"], x.get("why")) for x in got], [("seq_scan", "lowered", None), ("hint", "applied", None), ("hint", "skipped", "no such function"), ("anti_slp", "applied", None),
                                                                              ("anti_slp", "skipped", "SLP packs none of them")])
        env = lambda: driver.Libevis().apply_env(self.d, arbiter.arbitrate([]))["EVIS_ANTI_SLP"]  # noqa: E731
        self.assertEqual(env(), "auto")
        os.environ["EVIS_ENGINES"] = "seq"
        self.assertEqual(env(), "off")


# -- Dev-84 -----------------------------------------------------------------------------------------------------------------------

class Dev84(Case):
    def test_the_words_of_libevis(self):
        """The names are looked up in the plugin: a variable that it does not read would go unnoticed."""
        source = (ROOT / "llvm-plugin/evis/evis_common.cpp").read_text()
        env = {**dc.contract_env("libevis.so"), **dc.survey_env("libevis.so"), **dc.LIBEVIS, **dc.LIBEVIS_PLAN, **dict.fromkeys(dc.PLUGINS["libevis"])}
        for name in env:
            self.assertIn(f'"{name}"', source)
        self.assertEqual(dc.PLUGINS["libevis"], ("EVIS_PLAN", "EVIS_LOG", "EVIS_SURVEY"))
        with mock.patch.dict(os.environ, {"EVIS_PLUGIN": str(self.plugin())}):
            ours = driver.Libevis().survey_env(self.d)
            apply = driver.Libevis().apply_env(self.d, arbiter.arbitrate([]))
        flags = lambda e: set(e["EVIS_CONTRACT_FLAGS"].split(","))  # noqa: E731
        both = {**dc.contract_env("libevis.so"), **dc.survey_env("libevis.so")}
        self.assertEqual((set(both), flags(both)), (set(ours), flags(ours)))  # the same survey as `evis rustc` makes
        self.assertEqual({k: v for k, v in both.items() if v is not None and k != "EVIS_CONTRACT_FLAGS"}, {k: v for k, v in ours.items() if isinstance(v, str) and k != "EVIS_CONTRACT_FLAGS"})
        self.assertEqual({k: v for k, v in apply.items() if isinstance(v, str)}, {**dc.LIBEVIS, **dc.LIBEVIS_PLAN})
        self.assertEqual(flags(dc.contract_env("libevis.so", {"CALLS": "1", "UNDEF": "0", "ACYCLIC": "7"})), {"calls", "acyclic=7"})

    def test_the_older_plugins_are_asked_as_before(self):
        self.assertEqual(dc.survey_env("/x/libpare_x86_lower.so"), {"PARE_X86_SURVEY": None})
        self.assertEqual(dc.contract_env("/x/libpare_contract.so"), {"PARE_CONTRACT_OUT": None, **{f"PARE_CONTRACT_{k}": v for k, v in dc.MODES.items()}})

    def cache(self):
        cache = dc.Cache(self.d / "dev")
        self.addCleanup(cache.close)
        return cache

    def test_surveys(self):
        got, so = [], self.plugin()
        with mock.patch.object(dc.Cache, "_record", lambda self, name, split, flavour, plugins, variables, workers: got.append((name.split("/")[0], variables))), mock.patch.multiple(
                dc, extract_key=lambda *a: "k", lower_key=lambda *a: "k"):
            cache = self.cache()
            cache.contracts("train", "count", so), cache.lowered("train", "count", so)
        self.assertEqual(got, [("surveys", dc.contract_env(so)), ("lowered", dc.survey_env(so))])

    def test_arms(self):
        got, so, p = [], self.plugin(), self.d / "p.json"
        p.write_text("{}")

        def cargo(src, target, tools, base, more, only, keep, workers, env):
            got.append((more, env))
            target.mkdir()
            return "", 0.0
        with mock.patch.multiple(dc, cargo=cargo, seed_cargo_target=lambda *a: 0.0, plain_key=lambda *a: "p"), mock.patch.multiple(
                dc.Cache, plain=lambda *a: self.d, sources=lambda *a: self.d, tools=lambda *a: self.d, _finish=lambda *a, **k: {"sha256": ""}, _intact=lambda *a: True):
            cache = self.cache()
            for plans, env in (((str(p),), ()), ((None,), ()), ((str(p),), (("EVIS_ENGINES", "seq"), ("EVIS_ANTI_SLP", "off")))):
                cache.arm("train", "count", dc.Arm((str(so),), plans, env))
        files = {"EVIS_PLAN": "plan0.json", "EVIS_LOG": "log0.jsonl"}
        said = [{k: Path(v).name if k in files else v for k, v in env.items()} for _, env in got]
        self.assertEqual(said, [{**dc.LIBEVIS, **dc.LIBEVIS_PLAN, **files}, {**dc.LIBEVIS, "EVIS_LOG": "log0.jsonl"}, {**dc.LIBEVIS, "EVIS_ENGINES": "seq", "EVIS_ANTI_SLP": "off", **files}])
        self.assertEqual(got[0][0], (f"-Zllvm-plugins={so}",))

    def test_the_planner(self):
        so = self.plugin()
        kept = self.d / "kept/libevis.so"
        kept.parent.mkdir()
        kept.write_bytes(so.read_bytes())  # without evis_digests.cpp, as in the cache
        run = dev84.Run.__new__(dev84.Run)
        run.a = mock.Mock(planner=None, workers=2, plugin=[str(so)])
        run.splits = []  # nothing but the survey says what there is to do, and all of it is planned
        run.plugins, run.plans, run.notes, run.surveys = [kept], [None], [], {("train", "count"): (self.write(reads("f", 5, most=3)), {kept: self.survey})}
        with mock.patch.object(dev84, "OUT", self.d / "out"):
            run.plan()
        self.assertEqual(run.notes, ["plan train count libevis: 0 entries from 0 candidates: nothing to do"])
        made = ps.read_plan(run.plans[0].format(split="train", flavour="count"))
        self.assertEqual(made["digests"]["seq_kernels"], SEQ)


if __name__ == "__main__":
    unittest.main()

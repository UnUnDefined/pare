#!/usr/bin/env python3
"""Tests of train_cc: its manifest, its plain programs, and the runner with the real libevis.so on two of the twelve libraries.

    python3 -B tools/evis_slot.py --slots 2 -- python3 -B tools/test_evis_train_cc.py [-v] [name of a test]

Set EVIS_PLUGIN to use a matching libevis.so built in another worktree.

A few seconds if the programs are in ~/.cache/evis-train-cc, and one or two minutes if everything has to be downloaded and built. train_cc is open, so evis
may see it. Of Val-Fresh only the manifest is read here.
"""
import argparse
import contextlib
import io
import json
import os
import re
import subprocess
import sys
import tarfile
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

TOOLS = Path(__file__).resolve().parent
sys.path[:0] = [str(TOOLS)]
from evis_bench import train_cc as tc  # noqa: E402
from evis_bench import val_fresh  # noqa: E402
from evis_cli import cc  # noqa: E402

WORKERS = int(os.environ.get("EVIS_WORKERS") or 1)
PLUGIN = Path(os.environ.get("EVIS_PLUGIN") or tc.vf.plugin_path()).resolve()
MANIFEST = json.loads(tc.MANIFEST.read_text(encoding="utf-8"))
ROWS = MANIFEST["workloads"]
SPEC = ["miniz_deflate", "stb_dxt_blocks", "stb_vorbis_audio", "cjson_doc", "libtommath_arith", "nanopb_wire", "tre_regex", "wren_vm", "csparse_la", "clipper2_bool", "nanoflann_kdtree", "timsort_records"]
SMOKE = ("cjson_doc", "timsort_records")  # one in C and one in C++, both built in seconds
flat = lambda x: re.sub("[^a-z0-9]+", "_", x.lower())  # noqa: E731


class Manifest(unittest.TestCase):
    def test_schema(self):
        self.assertEqual(MANIFEST["schema"], "evis.train_cc.v1")
        self.assertEqual(MANIFEST["base_flags"], {k: list(tc.vf.CC["wall"]) for k in ("c", "cpp")})
        self.assertEqual(MANIFEST["admission"], {"own_library_ir_pct_min": tc.OWN_MIN, "alloc_ir_pct_max": tc.ALLOC_MAX, "plain_ms": list(tc.MS)})
        for name, w in ROWS.items():
            with self.subTest(name):
                self.assertRegex(name, r"^[a-z0-9]+(_[a-z0-9]+)+$")
                self.assertIn(w["lang"], ("c", "cpp"))
                self.assertRegex(w["sha256"], "^[0-9a-f]{64}$")
                self.assertRegex(w["commit"], "^[0-9a-f]{40}$")
                self.assertTrue(w["url"].startswith("https://") and w["url"].endswith(w["commit"]), "the address is not that of one commit")
                self.assertRegex(w["expected_checksum"], "^[0-9a-f]{16}$")
                self.assertTrue(w["license"] and w["version"] and len(w["workload"]) > 20)
                self.assertEqual(w["harness"], [f"{name}.{'c' if w['lang'] == 'c' else 'cpp'}"])
                self.assertAlmostEqual(sum(w["ir_by"].values()), 100, delta=0.1)
                self.assertAlmostEqual(w["ir_by"]["own"], w["own_library_ir_pct"], delta=0.02)

    def test_admission(self):
        self.assertEqual((tc.OWN_MIN, tc.ALLOC_MAX, tc.MS), (50.0, 20.0, (0.2, 15.0)))
        for name, w in ROWS.items():
            self.assertEqual(tc.verdict(w), [], name)
        good = {"own_library_ir_pct": 50.0, "alloc_ir_pct": 20.0, "plain_ms": 0.2}
        self.assertEqual(tc.verdict(good), [])
        for k, x in (("own_library_ir_pct", 49.99), ("alloc_ir_pct", 20.01), ("plain_ms", 0.19), ("plain_ms", 15.1)):
            self.assertEqual(len(tc.verdict({**good, k: x})), 1)

    def test_roster(self):
        self.assertEqual(len(ROWS), 12)
        self.assertEqual(sum(w["lang"] == "cpp" for w in ROWS.values()), 3)
        self.assertEqual(list(ROWS), SPEC, "a workload was swapped: docs/train_cc_report.md has to say why")
        for k in ("domain", "library"):
            self.assertEqual(len({w[k] for w in ROWS.values()}), 12, f"a {k} is there twice")

    def test_no_overlap(self):
        """With Val-Fresh and with Dev-84. Names are compared, also if one is only the beginning of the other: css and css_parser are the same library."""
        fresh = json.loads(val_fresh.MANIFEST.read_text(encoding="utf-8"))["workloads"]
        tiers = json.loads((tc.HERE / "corpus_tiers.json").read_text(encoding="utf-8"))["workloads"]
        self.assertEqual((len(fresh), len(tiers)), (28, 84))
        known = {flat(x) for n, w in fresh.items() for x in (n, w["library"], *w.get("own", ()))} | {flat(n) for n in tiers}
        same = lambda a, b: a == b or a.startswith(b + "_") or b.startswith(a + "_")  # noqa: E731
        self.assertTrue(same("lodepng_image", "lodepng") and not same("css", "csparse"))
        for name, w in ROWS.items():
            for x in {flat(name), flat(w["library"]), flat(w["url"].split("/")[4])}:
                self.assertEqual([k for k in known if same(k, x)], [], name)
        hashes = {w["sha256"] for w in fresh.values()}
        self.assertEqual([n for n, w in ROWS.items() if w["sha256"] in hashes], [])

    def test_no_plain_hashes(self):
        plain = re.compile(r"hash|crc|adler|sha[0-9]|md[45]|blake|xxh|sip|murmur|fnv|wyh|checksum|digest", re.I)
        self.assertEqual([n for n, w in ROWS.items() if plain.search(f"{n} {w['library']} {w['domain']}")], [])

    def test_frozen(self):
        self.assertEqual(MANIFEST["frozen"]["harness_sha256"], tc.vf.harness_files(tc.SOURCES))
        with mock.patch.object(tc.vf, "harness_files", lambda s: {}), self.assertRaisesRegex(SystemExit, "not what the manifest was frozen with"):
            tc.main(["run"])
        with mock.patch("sys.stderr"), self.assertRaises(SystemExit):
            tc.arguments(["admit", "--freeze", "--only", "x"])

    def test_nothing_from_upstream_is_in_git(self):
        with mock.patch.dict(os.environ):
            os.environ.pop("EVIS_TRAIN_CC_CACHE", None)
            self.assertFalse(tc.cache().resolve().is_relative_to(tc.ROOT))
        said = subprocess.run(["git", "-C", str(tc.ROOT), "ls-files", "-co", "--exclude-standard", "tools/evis_bench"], capture_output=True, text=True, check=True).stdout.split()
        ours = [f for f in said if "train_cc" in f]
        self.assertGreater(len(ours), 12)
        self.assertEqual([f for f in ours if not f.endswith((".c", ".cpp", ".h", ".py", ".json"))], [])
        self.assertEqual([f for f in ours if (tc.ROOT / f).stat().st_size > 40_000], [])


class Flags(unittest.TestCase):
    def test_evis_cc_takes_every_command(self):
        """With one unknown option evis-cc leaves the file to clang and says nothing, and all numbers would be those of plain code."""
        files = 0
        for name, w in ROWS.items():
            self.assertFalse([f for f in w["flags"] if re.search(r"-O|-m|no-|ffast|SSE|AVX", f)], name)
            for flavour in ("wall", "wall64", "count"):
                self.assertEqual(tc.vf.CC[flavour][0], "-O3")
                for cxx, args, out in tc.vf.cc_commands(name, w, flavour, Path("/tmp/x"), tc.SOURCES):
                    found, why = cc.job(args, cxx)
                    self.assertIsNone(why, f"{name}: {args}")
                    self.assertEqual((found[1], found[3]), (out, "3"))
                    self.assertTrue(found[0].is_file(), found[0])
                    self.assertEqual(cxx, w["lang"] == "cpp")
                    files += 1
        self.assertEqual(files, 3 * sum(len(w["harness"]) + len(w["sources"]) for w in ROWS.values()))

    def test_no_simd_by_hand(self):
        """Neither intrinsics nor assembler in what is compiled, except in branches for other compilers"""
        by_hand = re.compile(r"\b(_mm\d*_\w+|__m(128|256|512)[id]?|__builtin_ia32_\w+)\b")
        allowed = {"clipper.engine.cpp"}  # three macros for _MSC_VER
        for name, w in ROWS.items():
            home = tc.archive(w)
            files = [home / s for s in w["sources"]] or [p for i in w["include"] for p in (home / i).rglob("*.h*") if p.stem in (w["library"], "timsort")]
            self.assertTrue(files, name)
            for f in files:
                if by_hand.search(f.read_text(errors="replace")):
                    self.assertIn(f.name, allowed, name)


class Plain(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.inputs = tc.data(MANIFEST)
        cls.built = tc.programs(ROWS, ("wall", "wall64", "count"), workers=WORKERS)

    def test_results(self):
        """Every flavour, a second process, and three runs in one process"""
        jobs = [(n, f, reps) for n, f in self.built for reps in ((1, 1, 3) if f == "wall" else (1,))]
        with ThreadPoolExecutor(WORKERS) as pool:
            said = list(pool.map(lambda j: tc.vf.result(self.built[j[0], j[1]].folder / "workloads", j[0], self.inputs, j[2]), jobs))
        self.assertEqual(len(jobs), 5 * 12)
        self.assertEqual([(*j, x) for j, x in zip(jobs, said) if x != ROWS[j[0]]["expected_checksum"]], [])

    def test_order_of_functions(self):
        """The clock compares programs whose functions lie in random orders. Every program can be linked that way, and still computes the same."""
        def check(name):
            with tempfile.TemporaryDirectory(dir=tc.cache()) as d:
                p = self.built[name, "wall64"]
                a, b = p.link(Path(d, "a"), 1), p.link(Path(d, "b"), 2)
                return name, a.read_bytes() != b.read_bytes(), tc.vf.result(a, name, self.inputs), tc.vf.result(b, name, self.inputs)
        with ThreadPoolExecutor(WORKERS) as pool:
            for name, differ, a, b in pool.map(check, ROWS):
                self.assertTrue(differ, name)
                self.assertEqual({a, b}, {ROWS[name]["expected_checksum"]}, name)


class Counting(unittest.TestCase):
    TEXT = """ob=(1) /x/workloads
fl=(1) /lib/a.cpp
fn=(1) hot
0x10 1 60
cob=(2) /usr/lib/libstdc++.so.6
cfn=(2) _Znwm
calls=1 0
0x14 1 30
ob=(2)
fn=(2)
0x100 0 4
cfn=(3) 0x00000000049d4210
calls=1 0
0x104 0 26
fn=(3)
0x200 0 2
cob=(3) /usr/lib/libc.so.6
cfn=(4) malloc
calls=1 0
0x204 0 24
ob=(3)
fn=(4)
0x300 0 24
ob=(2)
fn=(5) 0x00000000049d4999
0x400 0 1
cob=(3)
cfn=(6) memcpy
calls=1 0
0x404 0 9
ob=(3)
fn=(6)
0x500 0 9
totals: 100
"""

    def test_stubs_of_libstdcxx(self):
        """`operator new` calls malloc through a jump without a name. That is one call of the allocator and not two, and the jump to memcpy is none."""
        share = lambda text: tc.vf.shares(text, lambda path: path.startswith("/lib/"), lambda at: {0x10: ["/lib/a.cpp"]})  # noqa: E731
        self.assertEqual(share(self.TEXT)["alloc"], 0.54)
        named = share(tc.stubs_named(self.TEXT))
        self.assertEqual((named["alloc"], named["own"], named["ir"]), (0.30, 0.60, 100))
        self.assertIn("fn=(5) 0x00000000049d4999", tc.stubs_named(self.TEXT))
        self.assertEqual(tc.stubs_named(self.TEXT.replace("0x00000000049d4210", "f")), self.TEXT.replace("0x00000000049d4210", "f"))

    def test_run_profiles(self):
        """Both arms use their own count binary. Call edges and the top-twelve cut never change the denominator."""
        name = "cjson_doc"
        row = ROWS[name]
        checksum = row["expected_checksum"]

        def build(rows, flavours, plugin=None, workers=1):
            arm = "evis" if plugin else "plain"
            p = tc.vf.Program(tc.cache() / arm)
            p.folder.mkdir(exist_ok=True)
            (p.folder / "about.json").write_text(json.dumps({"sha256": arm, "changed": True, "said": []}))
            return {(name, f): p for f in flavours}

        def dump(p, workload, inputs, *flags):
            self.assertEqual((workload, flags), (name, ("--dump-instr=yes", "--compress-pos=no")))
            hot = 40 if p.folder.name == "evis" else 60
            text = self.TEXT.replace("0x10 1 60", f"0x10 1 {hot}")
            tail = "".join(f"fn=small{i}\n0x600 0 1\n" for i in range(10))
            label = "summary" if p.folder.name == "plain" else "totals"
            return text.replace("totals: 100", tail + f"{label}: {hot + 50}"), checksum

        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, {"EVIS_TRAIN_CC_CACHE": d}), contextlib.ExitStack() as stack:
            plugin = Path(d, "libevis.so")
            plugin.touch()
            a = argparse.Namespace(mode="dev", only=name, plugin=plugin, workers=2, cpu=0)
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            call = stack.enter_context(mock.patch.object(tc.vf, "callgrind", side_effect=dump))
            stack.enter_context(mock.patch.object(tc.vf, "owner", return_value=lambda path: True))
            stack.enter_context(mock.patch.object(tc.vf, "stacks", return_value={0x10: ["/lib/a.cpp"]}))
            stack.enter_context(mock.patch.object(tc.vf, "versions", return_value={"valgrind": "test"}))
            stack.enter_context(mock.patch.object(tc.builds, "calm", return_value=1))
            stack.enter_context(mock.patch.object(tc.builds, "pace", return_value=1))
            stack.enter_context(mock.patch.object(tc, "compare", return_value={"ratio": 1, "half_width": 0}))
            for _ in range(2):
                r = json.loads(json.dumps(tc.run(a, {"data": []}, {name: row}, build)))
                self.assertEqual(set(r), {"schema", "about", "versions", "machine", "summary", "workloads", "said", "wrong", "errors", "seconds"})
                self.assertEqual((r["schema"], r["summary"]["same_result"], r["wrong"], r["errors"]), ("evis.train_cc.run.v1", 1, [], []))
                w = r["workloads"][name]
                self.assertEqual((w["result"], w["plain_ir"], w["evis_ir"]), (checksum, 110, 90))
                for arm, hot in (("plain", 60), ("evis", 40)):
                    total, functions = w[arm + "_ir"], w[arm + "_functions"]
                    self.assertEqual(len(functions), 12)
                    self.assertEqual(functions[0], {"name": "hot", "ir": hot, "share": hot / total})
                    self.assertEqual(functions[1]["ir"], 26)  # malloc and its stub
                    self.assertLess(sum(f["ir"] for f in functions), total)
            self.assertEqual(call.call_count, 2, "warm profiles should not start Callgrind again")
            r = tc.run(a, {"data": []}, {name: {**row, "expected_checksum": "0" * 16}}, build)
            self.assertEqual(r["summary"]["same_result"], 0)
            self.assertIn(f"plain computes {checksum}, evis {checksum}", r["wrong"][0])


class Keep(unittest.TestCase):
    def test_environment(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, {"EVIS_TRAIN_CC_CACHE": f"{d}/cache"}):
            for value in ("", "0"):
                os.environ["EVIS_KEEP"] = value
                self.assertNotIn("EVIS_KEEP", tc.vf.evis_environment("so", 2))
            self.assertFalse(tc.cache().exists())
            del os.environ["EVIS_KEEP"]
            other = Path(d, "other", "dir")
            for dest in (tc.cache() / "keep", other):
                if dest == other:
                    os.environ["EVIS_KEEP"] = str(dest)
                env = tc.vf.evis_environment("so", 2)
                self.assertEqual(env, {**val_fresh.evis_environment("so", 2), "EVIS_KEEP": str(dest), "EVIS_DISCOVERY_MODE": "compile"})
                self.assertTrue(dest.is_dir())
                self.assertNotIn("EVIS_KEEP", val_fresh.evis_environment("so", 2))

    def test_cached_build_keeps_binary(self):
        """One cold build, then one replay for a new destination even if two callers arrive together."""
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, {"EVIS_TRAIN_CC_CACHE": d}):
            os.environ.pop("EVIS_KEEP", None)
            entry = "build/cc/test/evis-count-key"
            folder = tc.cache() / entry
            compiled = []

            def jobs(name, row, flavour, plugin, sources, out):
                def compile_one(workers):
                    compiled.append(out)
                    (out / ".ready").touch()
                yield 0, compile_one

            with mock.patch.object(tc.vf, "cc_entry", return_value=entry), mock.patch.object(tc.vf, "cc_tasks", jobs):
                for keep, expected in ((None, 1), ("", 1), ("0", 1), (f"{d}/another", 2)):
                    if keep is not None:
                        os.environ["EVIS_KEEP"] = keep
                    with ThreadPoolExecutor(2) as pool:
                        results = [pool.submit(tc.program, "test", {}, "count", "so", 2) for _ in range(2)]
                        self.assertEqual([r.result().folder for r in results], [folder, folder])
                    self.assertEqual(len(compiled), expected)
            self.assertEqual(compiled[0], folder)
            self.assertNotEqual(compiled[1], folder)
            self.assertFalse(compiled[1].exists())


class Downloads(unittest.TestCase):
    def test_hash_folder_and_copies(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, {"EVIS_TRAIN_CC_CACHE": f"{d}/cache"}):
            top = Path(d, "big-1")
            for f in ("part/src/a.c", "part/conf.in", "partly/b.c", "c.c"):
                (top / f).parent.mkdir(parents=True, exist_ok=True)
                (top / f).write_text(f)
            with tarfile.open(f"{d}/big.tar.gz", "w:gz") as t:
                t.add(top, "big-1")
            row = {"name": "big", "url": Path(d, "big.tar.gz").as_uri(), "sha256": tc.vf.sha256(f"{d}/big.tar.gz"), "folder": "part", "copies": {"conf.in": "src/conf.h"}}
            home = tc.archive(row)
            self.assertEqual(sorted(str(f.relative_to(home)) for f in home.rglob("*") if f.is_file()), [".ready", "conf.in", "src/a.c", "src/conf.h"])
            self.assertTrue(home.is_relative_to(d))
            with self.assertRaisesRegex(tc.Failed, "the manifest says"):
                tc.archive({**row, "name": "other", "sha256": "0" * 64})
            self.assertEqual([f.name for f in Path(d, "cache/downloads").iterdir()], ["big.tar.gz"])


class Report(unittest.TestCase):
    def test_table(self):
        time = lambda ratio, half: {"prev_ns": 1e6, "new_ns": 1e6 * ratio, "ratio": ratio, "half_width": half}  # noqa: E731
        rows = {"a_one": {"lang": "c", "plain_ir": 200, "evis_ir": 100, "time": time(0.5, 0.01), "changes": {"seq_scan": 2}},
                "b_two": {"lang": "c", "plain_ir": 100000, "evis_ir": 100050, "time": time(0.99, 0.02), "changes": {}},
                "c_three": {"lang": "cpp", "plain_ir": 100, "evis_ir": 200, "time": time(2.0, 0.01), "changes": {"seq_scan": 1, "hint": 1}}}
        s = tc.summary(rows, ["c_three: computes 1 (count)", "c_three: computes 1 (time)"])
        self.assertEqual((s["workloads"], s["same_result"], s["changes"]), (3, 2, {"seq_scan": 3, "hint": 1}))
        for what in ("instructions", "time"):
            x = s[what]
            self.assertEqual((x["faster"], x["flat"], x["slower"], x["worst"][0], x["best"][0]), (1, 1, 1, "c_three", "a_one"), what)
            self.assertAlmostEqual(x["overall"]["x"], 1, delta=0.01)
            self.assertAlmostEqual(x["cpp"]["x"], 0.5)
        text = tc.markdown({"about": {"mode": "dev"}, "summary": s, "workloads": rows, "errors": ["no plugin"], "wrong": ["c_three: computes 1 (count)"], "said": [], "machine": {"cpu": 1}, "seconds": 1})
        for part in ("**Overall Geomean**", "| **Faster / Flat / Slower** | 1 / 1 / 1 | 1 / 1 / 1 |", "| **Worst Workload** | c_three x0.5000 | c_three x0.5000", "C Geomean (2)", "C++ Geomean (1)", "2 of 3 programs", "**ERROR:** no plugin", "| WRONG |", "3 seq_scan"):
            self.assertIn(part, text)

    def test_a_cache_of_its_own(self):
        """The copy of val_fresh.py in train_cc has our cache, and the module that everybody else imports is as it was."""
        self.assertIsNot(tc.vf, val_fresh)
        with mock.patch.dict(os.environ):
            for k in ("EVIS_TRAIN_CC_CACHE", "EVIS_VAL_FRESH_CACHE"):
                os.environ.pop(k, None)
            self.assertEqual((tc.vf.cache().name, val_fresh.cache().name), ("evis-train-cc", "evis-val-fresh"))
        self.assertEqual(tc.vf.evis_environment("so", 1)["EVIS_DISCOVERY_MODE"], "compile")


@unittest.skipUnless(PLUGIN.is_file(), "libevis.so is not built")
class Evis(unittest.TestCase):
    def test_run(self):
        """The command that people type, with the real evis-cc, evis-c++ and libevis.so: the same results bit for bit, and something was changed."""
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()) as said:
            code = tc.main(["run", "--mode", "dev", "--only", ",".join(SMOKE), "--out", f"{d}/run.json", "--workers", str(WORKERS), "--plugin", str(PLUGIN)])
            r = json.loads(Path(d, "run.json").read_text())
        self.assertEqual((code, r["wrong"], r["errors"]), (0, [], []))
        self.assertEqual(sorted(r["workloads"]), sorted(SMOKE))
        for name, w in r["workloads"].items():
            self.assertEqual(w["result"], ROWS[name]["expected_checksum"])
            self.assertGreater(w["time"]["new_ns"], 0)
            for arm, plugin in (("plain", None), ("evis", PLUGIN)):
                p = tc.program(name, ROWS[name], "count", plugin, WORKERS)
                original = tc.vf.counted(p, name, tc.data(MANIFEST))
                self.assertEqual((w[arm + "_ir"], w["result"]), (original["ir"], original["result"]))
                functions = w[arm + "_functions"]
                self.assertTrue(0 < len(functions) <= 12)
                self.assertEqual(functions, sorted(functions, key=lambda f: -f["ir"]))
                for f in functions:
                    self.assertTrue(f["name"] and f["ir"] > 0)
                    self.assertEqual(f["share"], f["ir"] / original["ir"])
        self.assertTrue(r["workloads"]["cjson_doc"]["changes"], "evis-cc left cJSON as it was")
        self.assertIn("Layer-2 Summary", said.getvalue())
        print(f"\n  {', '.join(f'''{n} x{w['plain_ir'] / w['evis_ir']:.3f} instructions, {sum(w['changes'].values())} changes''' for n, w in r['workloads'].items())}", file=sys.stderr)

    def test_evis_cc_goes_through_libevis(self):
        """The object of cJSON.c has a lock that names libevis.so, so it did not come from clang alone or from the older plugins."""
        p = tc.program("cjson_doc", ROWS["cjson_doc"], "wall64", PLUGIN, WORKERS)
        lock = json.loads(next((p.folder / "keep").glob("*cJSON.o.evis-lock.json")).read_text())
        self.assertEqual((lock["backend"], list(lock["plugins"])), ("libevis", ["libevis.so"]))
        self.assertTrue(lock["applied"])

    def test_no_plugin(self):
        with tempfile.TemporaryDirectory() as d, self.assertRaisesRegex(SystemExit, "is not built"):
            tc.run(argparse.Namespace(mode="dev", only="", plugin=Path(d, "none.so"), workers=1, cpu=None), MANIFEST, {})


if __name__ == "__main__":
    unittest.main()

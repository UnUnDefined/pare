#!/usr/bin/env python3
"""Tests for consolidation, structural speedups, NEUTRAL allowlist, and legacy cleanup.

    python3 -B tools/evis_slot.py --slots 2 -- python3 -B tools/test_evis_consolidation.py -v
"""
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import test_evis_e2_adapters as e2  # noqa: E402
from evis_opt import _context, adapters  # noqa: E402
from pare_alive2 import noundef_gate  # noqa: E402
from pare_contract import region as regions, schema, verify  # noqa: E402
from pare_opt_x86_ext import machine, planner, proofs, strided_proofs  # noqa: E402
from pare_x86_core import solver  # noqa: E402

z = solver.z


class NamesDiskCache(unittest.TestCase):
    """Disk cache for `_context._names` + `_target_readers`: hit, invalidation, parity, and measured speedup."""

    def _run_probe(self, env_extra, root=ROOT):
        script = (
            "import json, sys, time; "
            f"sys.path.insert(0, {str(TOOLS)!r}); "
            "from evis_opt import _context; "
            "t0 = time.perf_counter(); "
            f"ps = [str(p) for p in _context._planning({str(root)!r})]; "
            "t1 = time.perf_counter(); "
            "tr = sorted(_context._target_readers()); "
            "t2 = time.perf_counter(); "
            "print(json.dumps({'planning': ps, 'target_readers': tr, "
            "'planning_ms': (t1 - t0) * 1000.0, 'target_ms': (t2 - t1) * 1000.0}))"
        )
        env = {k: v for k, v in os.environ.items() if k not in ("EVIS_NO_PROOF_CACHE", "EVIS_PROOF_CACHE", "EVIS_NAMES_DISK_CACHE")}
        env.update(env_extra)
        r = subprocess.run([sys.executable, "-B", "-c", script], capture_output=True, text=True, check=True, env=env)
        return json.loads(r.stdout)

    def test_parity_and_measured_cold_process_speedup(self):
        with tempfile.TemporaryDirectory() as td:
            cache_dir = Path(td) / "cache"
            uncached = self._run_probe({"EVIS_PROOF_CACHE": str(cache_dir), "EVIS_NAMES_DISK_CACHE": "0"})
            self.assertFalse(cache_dir.exists(), "EVIS_NAMES_DISK_CACHE=0 must not write cache files")

            no_cache = self._run_probe({"EVIS_PROOF_CACHE": str(cache_dir), "EVIS_NO_PROOF_CACHE": "1"})
            self.assertFalse(cache_dir.exists(), "EVIS_NO_PROOF_CACHE=1 must not write cache files")
            self.assertEqual(no_cache["planning"], uncached["planning"])

            cold_populate = self._run_probe({"EVIS_PROOF_CACHE": str(cache_dir), "EVIS_NAMES_DISK_CACHE": "1"})
            self.assertEqual(cold_populate["planning"], uncached["planning"])
            self.assertEqual(cold_populate["target_readers"], uncached["target_readers"])
            cache_files = list((cache_dir / "names").glob("names-v*.json"))
            self.assertEqual(len(cache_files), 1)
            self.assertEqual(list((cache_dir / "names").glob(".*")), [], "no leftover temp files")

            warm = self._run_probe({"EVIS_PROOF_CACHE": str(cache_dir), "EVIS_NAMES_DISK_CACHE": "1"})
            self.assertEqual(warm["planning"], uncached["planning"])
            self.assertEqual(warm["target_readers"], uncached["target_readers"])
            # Cold uncached is ~750-1000ms; warm disk-cached hit must be far faster (< 150ms, >= 5x speedup).
            self.assertLess(warm["planning_ms"], 150.0, f"warm planning too slow: {warm['planning_ms']:.1f}ms vs uncached {uncached['planning_ms']:.1f}ms")
            self.assertGreater(uncached["planning_ms"] / max(warm["planning_ms"], 0.1), 5.0,
                               f"expected >=5x speedup: uncached={uncached['planning_ms']:.1f}ms warm={warm['planning_ms']:.1f}ms")

    def test_invalidation_on_edit_layout_change_and_corrupt_cache(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            root, cache_dir = td / "repo", td / "cache"
            (root / "tools/evis_opt").mkdir(parents=True)
            (root / "tools/evis_opt/__init__.py").write_text("")
            (root / "tools/evis_opt/a.py").write_text("X = 1\n")
            (root / "tools/extra").mkdir(parents=True)
            (root / "tools/extra/__init__.py").write_text("")
            (root / "tools/extra/b.py").write_text("Y = 2\n")

            with mock.patch.dict(os.environ, {"EVIS_PROOF_CACHE": str(cache_dir), "EVIS_NAMES_DISK_CACHE": "1"}):
                os.environ.pop("EVIS_NO_PROOF_CACHE", None)
                _context._NAMES_MEM.clear()
                s1 = _context.sources(root)
                self.assertEqual([p.relative_to(root / "tools").as_posix() for p in s1], ["evis_opt/__init__.py", "evis_opt/a.py"])

                # 1. Corrupt the on-disk JSON -> graceful fallback & repair
                cpath = _context._names_disk_cache_path((root / "tools").resolve())
                self.assertTrue(cpath.is_file())
                cpath.write_text("{corrupt json")
                _context._NAMES_MEM.clear()
                s1_repaired = _context.sources(root)
                self.assertEqual(s1_repaired, s1)
                self.assertIsInstance(json.loads(cpath.read_text()), dict)

                # 2. Edit a.py to import extra.b -> mtime/size changes -> invalidates a.py
                (root / "tools/evis_opt/a.py").write_text("from extra import b\nX = b.Y\n")
                _context._NAMES_MEM.clear()
                s2 = _context.sources(root)
                self.assertIn("extra/b.py", [p.relative_to(root / "tools").as_posix() for p in s2])

                # 3. Add a brand new module extra/c.py referenced by a string literal -> layout hash changes
                (root / "tools/evis_opt/a.py").write_text("from extra import b\nREF = 'extra.c'\n")
                _context._NAMES_MEM.clear()
                s3 = _context.sources(root)
                self.assertNotIn("extra/c.py", [p.relative_to(root / "tools").as_posix() for p in s3])

                # Now create extra/c.py WITHOUT touching a.py! Layout change must invalidate cached a.py!
                (root / "tools/extra/c.py").write_text("Z = 3\n")
                _context._NAMES_MEM.clear()
                s4 = _context.sources(root)
                self.assertIn("extra/c.py", [p.relative_to(root / "tools").as_posix() for p in s4])

                # Verify bit-identical to EVIS_NAMES_DISK_CACHE=0
                with mock.patch.dict(os.environ, {"EVIS_NAMES_DISK_CACHE": "0"}):
                    self.assertEqual(_context.sources(root), s4)


class SchemaLoadCache(unittest.TestCase):
    """In-memory cache for `schema.load` + deduplicated JSONL parsing in `adapters.Loops` and `_context._loaded`."""

    def setUp(self):
        schema.clear_load_cache()
        _context._loaded.cache_clear()

    def _write_folder(self, d, count=20, header_offset=0):
        d.mkdir(parents=True, exist_ok=True)
        rows = [e2.reads(f"fn_{i}", i + header_offset) for i in range(count)]
        rows.append({
            "schema": schema.POST_OPT, "module": "m", "function": "fn_0",
            "loops": [{"kind": "vector", "source": f"a.rs:{header_offset}"}],
            "scalar_loops": 0, "remainder_loops": 0, "vectorized_loops": 1,
            "vector_insns": 4, "total_insns": 10, "is_vectorized": True,
        })
        rows.append({"schema": schema.SUMMARY})
        (d / "a.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        return d

    def test_hit_invalidation_and_mutation_safety(self):
        with tempfile.TemporaryDirectory() as td:
            d = self._write_folder(Path(td) / "c", count=10, header_offset=0)
            a = schema.load(d, check=False)
            info1 = schema._load_cached.cache_info()
            self.assertEqual((info1.hits, info1.misses), (0, 1))

            # Repeat call hits cache
            b = schema.load(d, check=False)
            info2 = schema._load_cached.cache_info()
            self.assertEqual((info2.hits, info2.misses), (1, 1))
            self.assertEqual(a.contracts, b.contracts)
            self.assertEqual(a.post_opt, b.post_opt)
            self.assertEqual(a.summaries, b.summaries)

            # Mutating returned lists, top-level dicts, and metadata dicts does NOT poison cache
            a.contracts[0]["kind"] = "mutated"
            a.contracts[0]["metadata"]["function"] = "mutated"
            a.contracts.clear()
            a.summaries.clear()
            a.post_opt.clear()
            c = schema.load(d, check=False)
            self.assertEqual(len(c.contracts), 10)
            self.assertEqual(c.contracts[0]["kind"], "loop")
            self.assertEqual(c.contracts[0]["metadata"]["function"], "fn_0")
            self.assertEqual(len(c.summaries), 1)
            self.assertEqual(len(c.post_opt), 1)

            # Same-size in-place overwrite still invalidates cache immediately
            p = d / "a.jsonl"
            old_text = p.read_text(encoding="utf-8")
            new_text = old_text.replace('"fn_0"', '"fn_Z"')
            self.assertEqual(len(old_text), len(new_text))
            p.write_text(new_text, encoding="utf-8")
            d2 = schema.load(d, check=False)
            self.assertEqual(d2.contracts[0]["metadata"]["function"], "fn_Z")
            self.assertGreater(schema._load_cached.cache_info().misses, 1)

    def test_loops_and_context_deduplicate_jsonl_parsing(self):
        with tempfile.TemporaryDirectory() as td:
            d = self._write_folder(Path(td) / "c", count=30)
            real_loads = json.loads
            calls = 0

            def counted_loads(*a, **kw):
                nonlocal calls
                calls += 1
                return real_loads(*a, **kw)

            with mock.patch.object(schema.json, "loads", side_effect=counted_loads), mock.patch.object(adapters.json, "loads", side_effect=counted_loads):
                ctx = _context.load(d)
                first_calls = calls
                # Calling adapters.Loops(d) again must hit schema.load cache -> ZERO new json.loads calls!
                loops_again = adapters.Loops(d)
                self.assertEqual(calls, first_calls, "adapters.Loops(d) should reuse schema.load cache without re-parsing")
                self.assertEqual(loops_again.of.keys(), ctx.loops.of.keys())
                self.assertEqual(loops_again.vector, ctx.loops.vector)
                self.assertEqual(loops_again.count, ctx.loops.count)
                # Explicit from_output matches identically
                loops_from = adapters.Loops.from_output(schema.load(d, check=False), d)
                self.assertEqual(loops_from.of.keys(), ctx.loops.of.keys())
                self.assertEqual(loops_from.vector, ctx.loops.vector)

            # Synthetic folder without SUMMARY line still falls back cleanly in adapters.Loops
            no_sum = Path(td) / "no_summary"
            no_sum.mkdir()
            (no_sum / "only.jsonl").write_text(json.dumps(e2.reads("solo", 3)) + "\n", encoding="utf-8")
            loops_fb = adapters.Loops(no_sum)
            self.assertIn(("solo", _context.EARLY, 3), loops_fb.of)

    def test_bounded_lru_and_speedup(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            d = self._write_folder(td / "big", count=200)
            schema.clear_load_cache()
            t0 = time.perf_counter()
            schema.load(d, check=False)
            cold_ms = (time.perf_counter() - t0) * 1000.0
            t1 = time.perf_counter()
            for _ in range(15):
                schema.load(d, check=False)
            warm_15_ms = (time.perf_counter() - t1) * 1000.0
            self.assertLess(warm_15_ms / 15.0, max(cold_ms * 0.5, 2.0))
            # Bounded LRU: loading 12 distinct folders keeps currsize <= 8
            for i in range(12):
                sub = self._write_folder(td / f"f{i}", count=2)
                schema.load(sub, check=False)
            self.assertLessEqual(schema._load_cached.cache_info().currsize, 8)


class NeutralEnvVars(e2.Case):
    """NEUTRAL allowlist prevents non-semantic cache splits while keeping semantic flags fail-closed."""

    def setUp(self):
        super().setUp()
        self.put("seq", hook=_context.EARLY, functions={"f": e2.IR}, tables={})
        self.ctx = _context.load(self.write(e2.reads("f", 1)))

    def test_non_semantic_vars_do_not_split_depends(self):
        base = str(_context.depends(self.ctx, self.survey / "seq"))
        neutral_cases = {
            "EVIS_STRICT": "1",
            "EVIS_BACKEND": "libevis",
            "EVIS_SINGLE_FRONTEND": "1",
            "EVIS_CRATES": "foo,bar",
            "EVIS_PYTHON_SET": "1",
            "EVIS_CC_NAME": "evis-cc",
            "EVIS_RUST_SYMEX": "0",
            "EVIS_NO_ACCEL": "1",
            "EVIS_SOLVER_SERIAL": "1",
            "EVIS_WORKER_MAX_RSS_MB": "1024",
            "EVIS_KEEP_Z3": "1",
            "EVIS_CLANG": "/usr/bin/clang",
            "EVIS_LOG": "/tmp/evis.log",
            "EVIS_ACCEL_OUT": "/tmp/accel",
            "EVIS_NAMES_DISK_CACHE": "0",
            "EVIS_CHECKPOINT_SAVE": "/tmp/cp",
            "EVIS_CHECKPOINT_LOAD": "/tmp/cp",
            "EVIS_WERROR": "1",
            "EVIS_ASAN": "1",
            "PARE_CLANG_CACHE": "/tmp/cc",
            "PARE_LLVM_CACHE": "/tmp/llvm",
            "EVIS_TRAIN_CC_CACHE": "/tmp/tcc",
            "EVIS_VAL_FRESH_CACHE": "/tmp/vfc",
            "PARE_GLOBAL_ANTT_CACHE": "/tmp/antt",
            "EVIS_YICES_DELEGATE": "auto",
            "EVIS_ACKERMANN_LEE": "auto",
            "EVIS_ACKERMANN_VERIFY": "auto",
            "EVIS_ACKERMANN_ORDER": "second",
            # Canonicalized by config.solver_fingerprint(): explicit default equals unset
            "EVIS_LEE_SAT": "auto",
            "EVIS_SECOND_SOLVER": "auto",
            "EVIS_BZ_SAT_SOLVER": "auto",
        }
        for k, v in neutral_cases.items():
            with self.subTest(var=k), mock.patch.dict(os.environ, {k: v}):
                self.assertEqual(str(_context.depends(self.ctx, self.survey / "seq")), base, f"{k}={v} unexpectedly split Depends")

    def test_semantic_and_unknown_vars_still_split_depends(self):
        base = str(_context.depends(self.ctx, self.survey / "seq"))
        semantic_cases = {
            "EVIS_ENGINES": "vec",
            "EVIS_SAT_BICLIQUE": "0",
            "EVIS_ANTI_SLP": "0",
            "EVIS_PROOF_SECONDS": "120",
            "EVIS_FORCE_SCAN": "1",
            "EVIS_DISCOVERY_MODE": "compile",
            "EVIS_PARSER_BITS": "1",
            "PARE_UNKNOWN_FUTURE_FLAG": "1",
        }
        for k, v in semantic_cases.items():
            with self.subTest(var=k), mock.patch.dict(os.environ, {k: v}):
                self.assertNotEqual(str(_context.depends(self.ctx, self.survey / "seq")), base, f"semantic flag {k}={v} MUST split Depends")


class PlannerHashingAndSinglePass(unittest.TestCase):
    """Memoized 78-file SHA-256 hashing, single-pass `equal_parts`, and single-pass `strided_proofs`."""

    def test_files_hashes_and_functions_digest_memoization(self):
        planner._files_hashes_cached.cache_clear()
        planner._recalled_functions_digest_cached.cache_clear()

        expected_hashes = [hashlib.sha256(f.read_bytes()).hexdigest() for f in planner.files()]
        h1 = planner.files_hashes()
        h2 = planner.files_hashes()
        self.assertEqual(h1, expected_hashes)
        self.assertEqual(h2, expected_hashes)
        self.assertIsNot(h1, h2, "returns fresh list copy")
        self.assertGreaterEqual(planner._files_hashes_cached.cache_info().hits, 1)

        expected_fn = hashlib.sha256(repr([machine.functions_of(m) for m in (planner, verify, regions)]).encode()).hexdigest()
        d1 = planner._recalled_functions_digest()
        d2 = planner._recalled_functions_digest()
        self.assertEqual(d1, expected_fn)
        self.assertEqual(d2, expected_fn)
        self.assertGreaterEqual(planner._recalled_functions_digest_cached.cache_info().hits, 1)

    def test_equal_parts_single_pass_parity(self):
        def reference_equal_parts(wanted, given, roots):
            parts, widths = {}, {}
            for x, kind, args in proofs.parts_of([*wanted, *given, *roots]):
                if kind == z.Z3_OP_UNINTERPRETED and not args:
                    widths[x.decl().name()] = x.size() if z.is_bv(x) else 1
            for x, kind, args in proofs.parts_of(roots):
                if args and z.is_bv(x) and (x.size() == 8 or x.size() in (64, 128, 256) and kind != z.Z3_OP_CONCAT):
                    parts[x.get_id()] = x
            parts = list(parts.values())
            run = solver.Evaluator([*wanted, *given, *parts])
            rng, n = random.Random(1), len(wanted)
            marks = list(zip(*[run.run({k: rng.getrandbits(w) for k, w in widths.items()}) for _ in range(32)]))
            places, found = {}, {}
            for x, m in zip(parts, marks[2 * n:]):
                for b in range(x.size() // 8):
                    places.setdefault(tuple(v >> 8 * b & 255 for v in m), []).append((x, b))
            for i in range(n):
                good = tuple(k for k, ok in enumerate(marks[n + i]) if ok)
                if len(good) >= 8:
                    if good not in found:
                        found[good] = {}
                        for m, at in places.items():
                            found[good].setdefault(tuple(m[k] for k in good), []).extend(at)
                    yield i, found[good].get(tuple(marks[i][k] for k in good), [])

        a, b = z.BitVecs("a b", 64)
        c = z.BitVec("c", 8)
        cond = z.UGT(a, z.BitVecVal(3, 64))
        s = (a + b) ^ z.BitVecVal(0x1122334455667788, 64)
        root = z.Concat(s, (a - b) + z.BitVecVal(7, 64))
        wanted = [z.Extract(7, 0, s), z.Extract(15, 8, s), c ^ z.BitVecVal(1, 8)]
        given = [cond, z.BoolVal(True), cond]
        roots = [root, c ^ z.BitVecVal(1, 8)]

        got = [(i, [(x.get_id(), b_) for x, b_ in xs]) for i, xs in proofs.equal_parts(wanted, given, roots)]
        ref = [(i, [(x.get_id(), b_) for x, b_ in xs]) for i, xs in reference_equal_parts(wanted, given, roots)]
        self.assertEqual(got, ref)
        self.assertTrue(got[0][1] and got[1][1] and got[2][1])

    def test_strided_sums_goal_reuses_parts_of(self):
        a, b = z.BitVecs("a b", 64)
        # Non-trivial BMUL + constant foldable subexpression
        expr = (a * z.BitVecVal(3, 64) + b * z.BitVecVal(5, 64)) + (z.BitVecVal(2, 64) + z.BitVecVal(4, 64)) * a
        goal = z.Extract(31, 0, expr) == z.Extract(31, 0, a * z.BitVecVal(9, 64) + b * z.BitVecVal(5, 64))

        calls = 0
        real_parts_of = proofs.parts_of

        def counted_parts_of(roots):
            nonlocal calls
            calls += 1
            return real_parts_of(roots)

        sums = strided_proofs.Sums()
        with mock.patch.object(proofs, "parts_of", side_effect=counted_parts_of):
            out = sums.goal(goal)
        self.assertIsNotNone(out)
        # Previously 5+ calls (check BMUL + folded + check factor + bits + same + subcalls); now <= 2!
        self.assertLessEqual(calls, 2, f"expected <=2 parts_of calls in Sums.goal, got {calls}")


class FetchHeadersFastPath(unittest.TestCase):
    """`llvm-plugin/fetch_headers.sh` fast-paths via atomic stamp without re-reading 100+ MB `libLLVM.so`."""

    def test_stamp_skips_cmp_on_warm_hit_and_invalidates_on_change(self):
        script = ROOT / "llvm-plugin/fetch_headers.sh"
        text = script.read_text(encoding="utf-8")
        rustc_commit = next(line.split("=", 1)[1].strip() for line in text.splitlines() if line.startswith("RUSTC_COMMIT="))
        llvm_commit = next(line.split("=", 1)[1].split()[0].strip() for line in text.splitlines() if line.startswith("LLVM_COMMIT="))
        lib_name = next(line.split("=", 1)[1].strip() for line in text.splitlines() if line.startswith("LIB="))

        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            fake_bin = td / "bin"
            fake_sysroot = td / "sysroot"
            fake_cache = td / "cache"
            fake_dev = fake_cache / "rust-dev"
            (fake_bin).mkdir()
            (fake_sysroot / "lib").mkdir(parents=True)
            (fake_dev / "lib").mkdir(parents=True)
            (fake_dev / "include/llvm/Config").mkdir(parents=True)
            (fake_dev / "include/llvm/Support").mkdir(parents=True)

            (fake_dev / "include/llvm/Config/llvm-config.h").write_text("// ok\n")
            (fake_dev / "include/llvm/Support/VCSRevision.h").write_text(f'#define LLVM_REVISION "{llvm_commit}"\n')
            payload = b"ELF-libLLVM-dummy-payload" * 1024
            (fake_sysroot / "lib" / lib_name).write_bytes(payload)
            (fake_dev / "lib" / lib_name).write_bytes(payload)

            cmp_log = td / "cmp.log"
            real_cmp = shutil.which("cmp")
            (fake_bin / "cmp").write_text(f'#!/bin/sh\necho cmp >> "{cmp_log}"\nexec "{real_cmp}" "$@"\n')
            (fake_bin / "cmp").chmod(0o755)
            (fake_bin / "rustc").write_text(
                f'#!/bin/sh\n'
                f'if [ "$1" = "-vV" ]; then echo "commit-hash: {rustc_commit}"; exit 0; fi\n'
                f'if [ "$1" = "--print" ] && [ "$2" = "sysroot" ]; then echo "{fake_sysroot}"; exit 0; fi\n'
                f'exit 1\n'
            )
            (fake_bin / "rustc").chmod(0o755)

            env = dict(os.environ, PATH=f"{fake_bin}:{os.environ['PATH']}", PARE_LLVM_CACHE=str(fake_cache))

            # Run 1 (no stamp): runs `cmp` once and creates `.libllvm-verified`
            r1 = subprocess.run(["bash", str(script)], capture_output=True, text=True, check=True, env=env)
            self.assertEqual(r1.stdout.strip(), str(fake_dev))
            self.assertEqual(len(cmp_log.read_text().splitlines()), 1)
            self.assertTrue((fake_dev / ".libllvm-verified").is_file())

            # Run 2 (warm stamp hit): does NOT invoke `cmp`!
            r2 = subprocess.run(["bash", str(script)], capture_output=True, text=True, check=True, env=env)
            self.assertEqual(r2.stdout.strip(), str(fake_dev))
            self.assertEqual(len(cmp_log.read_text().splitlines()), 1, "warm hit must skip cmp -s")

            # Modify libLLVM.so in dev (same content rewritten with extra byte -> invalidates stamp!)
            (fake_dev / "lib" / lib_name).write_bytes(payload + b"!")
            (fake_sysroot / "lib" / lib_name).write_bytes(payload + b"!")
            r3 = subprocess.run(["bash", str(script)], capture_output=True, text=True, check=True, env=env)
            self.assertEqual(r3.stdout.strip(), str(fake_dev))
            self.assertEqual(len(cmp_log.read_text().splitlines()), 2, "stat change must re-run cmp -s")

            # Run 4 hits updated stamp without re-running `cmp`
            r4 = subprocess.run(["bash", str(script)], capture_output=True, text=True, check=True, env=env)
            self.assertEqual(r4.stdout.strip(), str(fake_dev))
            self.assertEqual(len(cmp_log.read_text().splitlines()), 2)

    def test_real_fetch_headers_succeeds(self):
        r = subprocess.run(["bash", str(ROOT / "llvm-plugin/fetch_headers.sh")], capture_output=True, text=True, check=True)
        dev = Path(r.stdout.strip())
        self.assertTrue((dev / "include/llvm/Config/llvm-config.h").is_file())


class Alive2CleanupAndNoundefIntact(unittest.TestCase):
    """`pare_alive2/noundef_gate.py` and active test modules stay intact; dead pre-merge patches are removed."""

    def test_noundef_gate_intact_and_dead_patches_removed(self):
        alive2 = TOOLS / "pare_alive2"
        self.assertTrue((alive2 / "noundef_gate.py").is_file())
        for dead in ("merge_gate.patch", "merge_no_value.patch", "merge_straight_blocks.patch", "INTEGRATION.md"):
            self.assertFalse((alive2 / dead).exists(), f"dead historical file still present: {dead}")
        ruling = noundef_gate.judge(e2.reads("f", 1))
        self.assertTrue(ruling.ok, ruling.refused)


if __name__ == "__main__":
    unittest.main()

"""Driver contract tests independent of the BCE prover and LLVM BCE pass."""
from contextlib import redirect_stderr
from io import StringIO
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

if __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import pare_llvm_driver as driver
from pare_cargo_wrap import build_wrapper
from pare_wrap_gen import digest, save


SIMD = dict(function="simd", cert="bytes:find_first_non_ascii", preheader="start",
            header="loop", exit="end", args=["p", "n"])
BCE = dict(kind="eliminate", function="checked", block="bb", keep_block="ok", drop_block="panic",
           panic_kind="bounds", check_reason="dominated", proof={"verified": True})
VERSION = dict(kind="version_loop", function="versioned", preheader="start", header="loop",
               blocks=["loop"], guard={}, eliminations=[BCE, dict(BCE, block="bb2")], proof={})


def discover_bce(ir, *, timeout_ms, allow_version_loop):
    return dict(schema="pare.bce.v1", input_sha256=digest(ir.read_bytes()),
                sites=[BCE, VERSION] if allow_version_loop else [BCE], diagnostics=[], stats={})


# This executable also fronts the real compile-ll for the rustc test. Keep
# verification of the plan independent of both the driver and mock prover.
LLVM = r'''#!/usr/bin/env python3
import hashlib, json, os, sys
from pathlib import Path

stage, source, *args = sys.argv[1:]
with open(os.environ["TRACE"], "a") as trace:
    print(json.dumps(sys.argv[1:]), file=trace)
data = Path(source).read_bytes()
out = Path(args[args.index("-o") + 1])
if stage in ("rewrite-ll", "bce-ll"):
    plan = json.loads(Path(args[args.index("--plan") + 1]).read_bytes())
    assert plan["input_sha256"] == hashlib.sha256(data).hexdigest()
    if stage == "bce-ll":
        assert plan["schema"] == "pare.bce.v1" and "--verify" in args
        if os.getenv("FAIL_BCE") == "stale":
            sys.exit(0)
        if os.getenv("FAIL_BCE"):
            out.write_text("partial")
            sys.exit("BCE verification rejected")
    out.write_bytes(data + b"\n; " + stage.encode() + b"\n")
else:
    assert stage == "compile-ll" and "--verify" in args
    if "REAL_LLVM" in os.environ:
        os.execv(os.environ["REAL_LLVM"], sys.argv)
    out.write_bytes(data)
'''

MAP = """define void @map(ptr %dst, i64 %n) {
entry:
  %empty = icmp eq i64 %n, 0
  br i1 %empty, label %done, label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %next, %loop ]
  %p = getelementptr i8, ptr %dst, i64 %i
  %x = load i8, ptr %p
  %y = add i8 %x, 1
  store i8 %y, ptr %p
  %next = add i64 %i, 1
  %exit = icmp eq i64 %next, %n
  br i1 %exit, label %done, label %loop
done:
  ret void
}
"""


class DriverTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.trace = self.root / "calls.jsonl"
        self.enterContext(mock.patch.dict(os.environ, TRACE=str(self.trace)))
        for key in list(os.environ):
            if key.startswith("PARE_") or key in ("FAIL_BCE", "REAL_LLVM"):
                del os.environ[key]
        tool = self.root / "pare-llvm"
        tool.write_text(LLVM)
        tool.chmod(0o755)
        self.enterContext(mock.patch.object(driver, "BIN", self.root))
        self.discover = self.enterContext(mock.patch.object(driver, "discover", return_value=[]))
        self.scan = mock.Mock(side_effect=discover_bce)
        self.enterContext(mock.patch.dict(sys.modules, pare_bce=SimpleNamespace(discover_bce=self.scan)))
        self.member = "unit.unit.hash-cgu.0.rcgu.o"
        self.ir = self.root / "unit.ll"
        self.ir.write_text("; ModuleID = 'unit.hash-cgu.0'\n" + MAP)
        self.report = self.root / "unit.pare-ir.json"
        self.ctx = dict(out=str(self.root / "unit"), previous={}, report=str(self.report))

    def calls(self):
        if not self.trace.exists():
            return []
        return [json.loads(line) for line in self.trace.read_text().splitlines()]

    def replace(self):
        objects, records = driver.replacements(self.ctx, [self.member], self.root)
        self.assertEqual(json.loads(self.report.read_bytes())["modules"], records)
        return objects.get(self.member), records[0]

    def test_default_auto_bce_only(self):
        obj, record = self.replace()
        self.scan.assert_called_once_with(self.ir, timeout_ms=250, allow_version_loop=True)
        self.assertEqual(record["sites_count"], 0)
        self.assertEqual(record["bce_sites"], [BCE, VERSION])
        self.assertEqual(record["bce_sites_count"], 2)
        self.assertEqual(record["bce_eliminated"], 1)
        self.assertEqual(record["bce_versioned_loops"], 1)
        self.assertEqual(record["bce_versioned_checks"], 2)
        for key in ("bce_scan_ns", "bce_rewrite_ns", "compile_ns"):
            self.assertGreater(record[key], 0)
        self.assertIsNone(record["bce_fallback_reason"])
        bce, compile_ll = self.calls()
        self.assertEqual(bce[:2], ["bce-ll", str(self.ir)])
        self.assertNotIn("--no-post-opt", bce)
        self.assertEqual(compile_ll, ["compile-ll", str(self.ir.with_suffix(".pare-bce.ll")),
                                      "--verify", "-o", str(obj)])
        self.assertEqual(record["object_sha256"], digest(obj.read_bytes()))

    def test_simd_then_bce(self):
        self.discover.return_value = [SIMD]
        obj, record = self.replace()
        simd = self.ir.with_suffix(".pare.ll")
        bce = self.ir.with_suffix(".pare-bce.ll")
        plan = self.ir.with_suffix(".bce.plan.json")
        self.scan.assert_called_once_with(simd, timeout_ms=250, allow_version_loop=True)
        self.assertEqual(self.calls(), [
            ["rewrite-ll", str(self.ir), "--plan", str(self.ir.with_suffix(".plan.json")), "-o", str(simd)],
            ["bce-ll", str(simd), "--plan", str(plan), "-o", str(bce), "--verify"],
            ["compile-ll", str(bce), "--verify", "-o", str(obj)],
        ])
        data = json.loads(plan.read_bytes())
        self.assertEqual(data, dict(schema="pare.bce.v1", input_sha256=digest(simd.read_bytes()),
                                    sites=[BCE, VERSION]))
        self.assertNotEqual(data["input_sha256"], digest(self.ir.read_bytes()))
        self.assertEqual(record["sites"], [SIMD])
        self.assertEqual(obj.read_bytes(), bce.read_bytes())

    def test_ablation(self):
        for mode in ("0", "off", "false"):
            with self.subTest(mode=mode), mock.patch.dict(os.environ, PARE_BCE=mode):
                self.assertIsNone(self.replace()[0])
        self.scan.assert_not_called()
        self.assertEqual(self.calls(), [])
        os.environ.update(PARE_BCE="on", PARE_BCE_POST_OPT="0", PARE_BCE_VERSION_LOOP="0",
                          PARE_BCE_TIMEOUT_MS="42")
        _, record = self.replace()
        self.scan.assert_called_once_with(self.ir, timeout_ms=42, allow_version_loop=False)
        self.assertEqual(record["bce_sites"], [BCE])
        self.assertEqual(record["bce_versioned_loops"], 0)
        self.assertIn("--no-post-opt", self.calls()[0])

    def test_missing_plugin(self):
        sys.modules["pare_bce"] = None
        for mode in ("auto", "0"):
            with mock.patch.dict(os.environ, PARE_BCE=mode, PARE_STRICT="1"):
                self.assertIsNone(self.replace()[0])
        for mode in ("1", "on", "true"):
            with mock.patch.dict(os.environ, PARE_BCE=mode), self.assertRaisesRegex(RuntimeError, "pare_bce"):
                self.replace()

    def test_empty_scan_does_not_recompile(self):
        self.scan.side_effect = None
        self.scan.return_value = dict(schema="pare.bce.v1", sites=[], input_sha256=digest(self.ir.read_bytes()))
        obj, record = self.replace()
        self.assertIsNone(obj)
        self.assertEqual(self.calls(), [])
        self.assertEqual(record["bce_sites_count"], 0)
        self.assertEqual(record["bce_rewrite_ns"], 0)
        self.assertGreater(record["bce_scan_ns"], 0)

    def test_explicit_and_roundtrip_skip_automatic_passes(self):
        sys.modules["pare_bce"] = None
        os.environ.update(PARE_BCE="1", PARE_STRICT="1", PARE_CEGIS="1")
        plan = self.root / "explicit.json"
        save(plan, driver.planner.plan(self.ir, [SIMD]))
        for env, suffix in [({"PARE_PLAN": str(plan)}, ".pare.ll"), ({"PARE_ROUNDTRIP": "1"}, ".ll")]:
            with self.subTest(env=env), mock.patch.dict(os.environ, env):
                obj, record = self.replace()
                self.assertEqual(obj.read_bytes(), self.ir.with_suffix(suffix).read_bytes())
                self.assertNotIn("cegis_ns", record)
        self.discover.assert_not_called()

    def test_rewrite_failure_preserves_prior_stage(self):
        os.environ["FAIL_BCE"] = "1"
        for sites in ([], [SIMD]):
            with self.subTest(simd=bool(sites)), redirect_stderr(StringIO()) as warnings:
                self.discover.return_value = sites
                obj, record = self.replace()
                self.assertIn("warning: Pare skipped BCE", warnings.getvalue())
                self.assertIn("BCE verification rejected", record["bce_fallback_reason"])
                self.assertIsNone(record["fallback_reason"])
                self.assertGreater(record["bce_rewrite_ns"], 0)
                if sites:
                    self.assertEqual(obj.read_bytes(), self.ir.with_suffix(".pare.ll").read_bytes())
                else:
                    self.assertIsNone(obj)
                    self.assertEqual(record["compile_ns"], 0)

    def test_stale_output_is_never_compiled(self):
        self.ir.with_suffix(".pare-bce.ll").write_text("old output")
        os.environ["FAIL_BCE"] = "stale"
        with redirect_stderr(StringIO()):
            obj, record = self.replace()
        self.assertIsNone(obj)
        self.assertIn("fresh IR", record["bce_fallback_reason"])
        self.assertEqual(record["compile_ns"], 0)

    def test_scan_failure_and_stale_digest_preserve_simd(self):
        self.discover.return_value = [SIMD]
        stale = discover_bce(self.ir, timeout_ms=250, allow_version_loop=True)
        self.scan.side_effect = [RuntimeError("solver failed"), stale]
        for detail in ("solver failed", "input_sha256"):
            with self.subTest(detail=detail), redirect_stderr(StringIO()):
                obj, record = self.replace()
                self.assertIn(detail, record["bce_fallback_reason"])
                self.assertEqual(obj.read_bytes(), self.ir.with_suffix(".pare.ll").read_bytes())
                self.assertEqual(record["bce_rewrite_ns"], 0)
        self.assertNotIn("bce-ll", [args[0] for args in self.calls()])

    def test_strict_scan_and_rewrite(self):
        self.discover.return_value = [SIMD]
        os.environ.update(PARE_STRICT="1", FAIL_BCE="1")
        for scan, detail in [(RuntimeError("solver failed"), "solver failed"),
                             (discover_bce, "BCE verification rejected")]:
            self.scan.side_effect = scan
            with self.subTest(detail=detail), self.assertRaisesRegex(RuntimeError, detail):
                self.replace()
            record, = json.loads(self.report.read_bytes())["modules"]
            self.assertIn(detail, record["bce_fallback_reason"])
            self.assertEqual(record["compile_ns"], 0)

    def test_cegis_disabled_does_not_import(self):
        os.environ["PARE_BCE"] = "0"
        with mock.patch("builtins.__import__", wraps=__import__) as imports:
            for mode in (None, "0"):
                if mode is not None:
                    os.environ["PARE_CEGIS"] = mode
                obj, record = self.replace()
                self.assertIsNone(obj)
                self.assertNotIn("cegis_sites", record)
                self.assertNotIn("cegis_ns", record)
        imported = {call.args[0] for call in imports.call_args_list}
        self.assertNotIn("pare_cegis", imported)
        self.assertNotIn("pare_bce", imported)

    def test_cegis_cache_and_telemetry(self):
        import pare_cegis

        # Exercise the actual lifter, cache writer and authenticated warm read.
        # Only the expensive external proof build is stubbed.
        def build(out, loop):
            return dict(symbol=loop.symbol, loop_sha256=loop.loop_sha256, abi_sig=loop.abi_sig,
                        bytes_hex="c3", bytes_sha256=digest(b"\xc3"), axioms="none",
                        cegis={"verdict": "UNSAT"}, rattle=pare_cegis.shared.proof.REV)

        cache = self.root / "cegis"
        os.environ.update(PARE_CEGIS="1", PARE_CACHE=str(self.root), PARE_BCE="0")
        with mock.patch.object(pare_cegis, "_build", side_effect=build) as builder, \
                mock.patch.object(pare_cegis, "synthesize", wraps=pare_cegis.synthesize) as synth:
            for _ in range(2):
                obj, record = self.replace()
                self.assertIsNone(obj)
                self.assertGreater(record["cegis_ns"], 0)
                site, = record["cegis_sites"]
                self.assertEqual(site["function"], "map")
                self.assertEqual(site["abi_sig"], "dst: *mut u8, len: usize")
                self.assertEqual(site["bytes_sha256"], digest(b"\xc3"))
                self.assertTrue((cache / (site["loop_sha256"] + ".json")).is_file())
            builder.assert_called_once()
            self.assertEqual(synth.call_args_list, [mock.call(self.ir.read_bytes(), symbol="map",
                                                             cache_dir=cache)] * 2)
        self.assertEqual(self.calls(), [])

    def test_cegis_skips_rewritten_and_limits_rejected_candidates(self):
        os.environ.update(PARE_CEGIS="1", PARE_CEGIS_CACHE=str(self.root / "custom"), PARE_STRICT="1")
        self.ir.write_text(self.ir.read_text().splitlines()[0] + "\n" + "".join(
            MAP.replace("@map", "@" + name) for name in ("simd", "checked", "one", "two", "three")))
        self.discover.return_value = [SIMD]
        synth = mock.Mock(side_effect=ValueError("unsupported map"))
        sys.modules["pare_cegis"] = SimpleNamespace(synthesize=synth)
        obj, record = self.replace()
        self.assertIsNotNone(obj)
        self.assertEqual(record["cegis_sites"], [])
        self.assertEqual([call.kwargs["symbol"] for call in synth.call_args_list], ["one", "two"])
        self.assertEqual(synth.call_args.kwargs["cache_dir"], self.root / "custom")
        self.assertIn("unsupported map", record["cegis_diagnostics"][0]["reason"])
        self.assertIsNone(record["fallback_reason"])

    def test_cegis_home_default_and_slow_candidate(self):
        os.environ.update(HOME=str(self.root), PARE_CEGIS="1", PARE_BCE="0")
        self.ir.write_text(self.ir.read_text() + MAP.replace("@map", "@other"))
        synth = mock.Mock(side_effect=ValueError("unsupported"))
        sys.modules["pare_cegis"] = SimpleNamespace(synthesize=synth)
        with mock.patch.object(driver, "perf_counter_ns", side_effect=range(0, 10**10, 10**9)):
            self.replace()
        synth.assert_called_once_with(self.ir.read_bytes(), symbol="map", cache_dir=self.root / ".cache/pare/cegis")

    def test_rustc_bce_only_rlib_link_and_audit(self):
        wrapper = build_wrapper()
        # Give the real wrapper an isolated bin directory and import path.
        # This stub takes precedence even when the real prover is installed.
        root = self.root
        shutil.copy2(wrapper, root / "pare-rustc")
        (root / "pare-ir").symlink_to(wrapper.parent / "pare-ir")
        (root / "tools").mkdir()
        shutil.copy2(driver.__file__, root / "tools")
        (root / "pare_bce.py").write_text(f"""
import hashlib

def discover_bce(ir, *, timeout_ms, allow_version_loop):
    assert timeout_ms == 71 and not allow_version_loop
    return dict(schema="pare.bce.v1", input_sha256=hashlib.sha256(ir.read_bytes()).hexdigest(),
                sites=[{BCE!r}], diagnostics=[], stats={{}})
""")
        linker = root / "linker"
        linker.write_text("""#!/usr/bin/env python3
import hashlib, os, sys
from pathlib import Path

obj, = [Path(a) for a in sys.argv[1:] if a.endswith(".rcgu.o") and "-cgu." in a]
Path(os.environ["LINK_HASH"]).write_text(hashlib.sha256(obj.read_bytes()).hexdigest())
os.execvp("cc", ["cc", *sys.argv[1:]])
""")
        linker.chmod(0o755)
        env = dict(os.environ, PARE_ENABLE="1", PARE_MODE="ir", PARE_PLANNER="witness", PARE_STRICT="1",
                   PARE_ROOT=str(root), PARE_PYTHON=sys.executable, PARE_CACHE=str(root / "cache"),
                   PARE_BCE="true", PARE_BCE_TIMEOUT_MS="71", PARE_BCE_VERSION_LOOP="0",
                   PARE_BCE_POST_OPT="0", REAL_LLVM=str(wrapper.parent / "pare-llvm"),
                   LINK_HASH=str(root / "linked.sha256"),
                   PYTHONPATH=os.pathsep.join([str(root), str(Path(driver.__file__).parent)]))
        rustc = [root / "pare-rustc", "rustc", "--edition=2021", "-O", "-Ccodegen-units=1"]
        lib = root / "libcheck.rlib"
        (root / "lib.rs").write_text("#[inline(never)] pub fn read(x: &[u8], i: usize) -> u8 { x[i] }")
        exe = root / "app"
        (root / "main.rs").write_text("""
fn main() {
    let bytes = std::hint::black_box([17, 42]);
    assert_eq!(check::read(&bytes, std::hint::black_box(1)), 42);
    println!("ok");
}
""")
        subprocess.run([*rustc, "--crate-name=check", "--crate-type=rlib", root / "lib.rs", "-o", lib],
                       env=env, check=True)
        args = [*rustc, "--crate-name=app", "--crate-type=bin", root / "main.rs", "--extern", f"check={lib}",
                f"-Clinker={linker}", "-o", exe]
        subprocess.run(args, env=env, check=True)
        self.assertEqual(subprocess.check_output([exe]), b"ok\n")
        self.assertEqual([call[0] for call in self.calls()], ["bce-ll", "compile-ll"] * 2)
        for call in self.calls()[::2]:
            self.assertIn("--no-post-opt", call)
        self.assertNotIn("pare_certs_embedded.o", driver.members(lib))
        for path in (lib, exe):
            record, = json.loads(Path(str(path) + ".pare-ir.json").read_bytes())["modules"]
            self.assertEqual(record["sites_count"], 0)
            self.assertEqual(record["bce_eliminated"], 1)
            self.assertEqual(record["bce_versioned_loops"], 0)
            self.assertEqual(record["bce_versioned_checks"], 0)
            self.assertGreater(record["bce_scan_ns"], 0)
            self.assertGreater(record["bce_rewrite_ns"], 0)
            if path == lib:
                linked_hash = digest(subprocess.check_output(["ar", "p", lib, record["member"]]))
            else:
                linked_hash = Path(env["LINK_HASH"]).read_text()
            self.assertEqual(record["object_sha256"], linked_hash)
        lock = json.loads(Path(str(exe) + ".pare-lock.json").read_bytes())
        self.assertEqual(lock["binary_sha256"], digest(exe.read_bytes()))
        self.assertEqual(lock["leaves"], {})
        self.assertEqual(driver.archive.audit(exe, driver.archive.checked()), {})

        # rustc hides successful linker stderr. The parent must relay BCE
        # diagnostics even when there is no general CGU failure.
        proc = subprocess.run(args, env=dict(env, FAIL_BCE="1", PARE_STRICT="0"),
                              capture_output=True, text=True, check=True)
        self.assertIn("warning: Pare skipped BCE", proc.stderr)
        self.assertIn("BCE verification rejected", proc.stderr)
        self.assertEqual(subprocess.check_output([exe]), b"ok\n")


if __name__ == "__main__":
    unittest.main()

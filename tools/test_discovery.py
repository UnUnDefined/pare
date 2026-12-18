"""End-to-end source discovery, compiler attribution and optimizer routing."""

import json
from pathlib import Path
import platform
import subprocess
import tempfile
import unittest

import discovery
from proof import ROOT

DEMO = ROOT / "examples/discovery"


class Discovery(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)

    def scan(self, path, *args, code=0):
        child = subprocess.run(
            ["cargo", "simd-discover", path, *args, "--json"],
            cwd=ROOT,
            text=True,
            capture_output=True,
        )
        self.assertEqual(child.returncode, code, child.stdout + child.stderr)
        return json.loads(child.stdout)

    def test_static_does_not_build_or_follow_links(self):
        (self.root / "Cargo.toml").write_text("deliberately not a Cargo project")
        (self.root / "build.rs").write_text('fn main() { panic!("must never run") }')
        file = self.root / "src with spaces.rs"
        file.write_text("""fn borders() {
    let _ = "while false { }";
    scan!(loop {});
    // for v in arr {}
    loop { while let Some(x) = next() { process(x); } break; }
}
""")
        (self.root / "target").mkdir()
        (self.root / "target/broken.rs").write_text("fn broken(")
        (self.root / "link.rs").symlink_to(file)
        (self.root / "cycle").symlink_to(self.root, target_is_directory=True)
        report = self.scan(self.root / "Cargo.toml")
        self.assertEqual(report["files"], 2)
        self.assertEqual(report["kinds"], {"loop": 1, "while let": 1})
        self.assertEqual(report["llvm_statuses"], {"unknown": 2})
        self.assertEqual(report["macros"], 2)
        self.assertEqual(report["loops"][1]["depth"], 1)
        self.assertEqual(self.scan(file)["loops"], report["loops"])

    def test_bad_tuning_arguments_preserve_discovery(self):
        out = self.root / "run"
        result = self.scan(DEMO, "--out", out, "--tune", "--sizes", "-1", code=1)
        self.assertEqual(result["candidates"], 1)
        self.assertEqual(result["tuning"]["exit_code"], 1)
        self.assertTrue((out / "discovery.json").is_file())
        self.assertFalse((out / "tuning/policy.rs").exists())

    def test_partial_scan_stops_tuning(self):
        (self.root / "good.rs").write_bytes((DEMO / "src/lib.rs").read_bytes())
        (self.root / "bad.rs").write_text("fn unfinished(")
        (self.root / "binary.rs").write_bytes(bytes([0xFF]))
        out = self.root / "run"
        report = self.scan(self.root, "--tune", "--out", out, code=1)
        self.assertEqual(len(report["errors"]), 2)
        self.assertEqual(report["candidates"], 1)
        self.assertEqual(json.loads((out / "discovery.json").read_text()), report)
        self.assertFalse((out / "tuning").exists())

    def test_unrecognized_workload_cannot_trigger_optimizer(self):
        file = self.root / "other.rs"
        file.write_text("fn b(x:&[f32])->f32{x.iter().sum()}")
        out = self.root / "out"
        r = self.scan(file, "--out", out, "--tune", code=1)
        self.assertEqual(r["candidates"], 0)
        self.assertEqual(r["loops"][0]["kind"], "iterator.sum")
        self.assertFalse((out / "tuning").exists())

    def test_remarks_prefer_inner_and_preserve_uncertainty(self):
        file = self.root / "a.rs"
        file.write_text("fn f() {\n  loop {\n    while x { y(); }\n  }\n}\n")
        log = self.root / "raw.log"
        log.write_text(f"""remark: {file}:3:7: vectorized loop (vectorization width: 8)
remark: a.rs:3:8: loop not vectorized
remark: a.rs:3:0: loop not vectorized
remark: a.rs:1:1: loop not vectorized
remark: ../other/a.rs:2:4: loop not vectorized
""")
        r = self.scan(file, "--remarks", log)
        self.assertEqual(len(r["unmatched_remarks"]), 3)
        inner, outer = r["loops"]
        self.assertEqual((inner["kind"], inner["llvm"]), ("while", "mixed"))
        self.assertEqual((outer["kind"], outer["llvm"]), ("loop", "unknown"))
        self.assertEqual(len(inner["remarks"]), 2)

    def test_duplicate_workspace_paths_are_ambiguous(self):
        for package in ["a", "b"]:
            path = self.root / package / "src"
            path.mkdir(parents=True)
            (path / "lib.rs").write_text("fn f() { loop {} }")
        log = self.root / "remarks.log"
        log.write_text("remark: src/lib.rs:1:10: loop not vectorized\n")
        r = self.scan(self.root, "--remarks", log)
        self.assertEqual(len(r["unmatched_remarks"]), 1)
        self.assertEqual(r["llvm_statuses"], {"unknown": 2})

    def test_live_compiler_and_renamed_parameters(self):
        report = self.scan(DEMO, "--llvm", "lib")
        self.assertEqual(report["candidates"], 1)
        self.assertEqual(len(report["loops"]), 5)
        self.assertEqual(report["evidence"], "lib")
        candidate = report["loops"][0]
        self.assertEqual(candidate["function"], "accumulate")
        self.assertEqual(
            candidate["candidate"]["example_call"],
            "crate::policy::add_scaled(output, input, weight);",
        )
        # Diagnostics and vector widths vary between LLVM versions and CPUs.
        self.assertTrue(
            all(row["llvm"] == "unknown" or row["remarks"] for row in report["loops"])
        )
        with self.assertRaises(ValueError):
            discovery.collect(DEMO, "invalid", None)

    @unittest.skipUnless(
        platform.system() == "Linux"
        and platform.machine() == "x86_64"
        and "avx2" in Path("/proc/cpuinfo").read_text().split(),
        "requires AVX2 Linux",
    )
    def test_cli_json_stays_clean_and_forwards_strict_status(self):
        out = self.root / "output"
        result = self.scan(
            DEMO,
            "--tune",
            "--quick",
            "--out",
            out,
            "--sizes",
            "0,7,31",
            "--layouts",
            "0:0",
            "--require-all",
            code=2,
        )
        self.assertEqual(result["tuning"]["exit_code"], 2)
        self.assertEqual(json.loads((out / "discovery.json").read_text()), result)
        self.assertTrue((out / "tuning/policy.rs").is_file())
        self.assertEqual(
            json.loads((out / "tuning/run.json").read_text())["rattle"], "identity only"
        )


if __name__ == "__main__":
    unittest.main()

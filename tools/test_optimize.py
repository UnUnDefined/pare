"""Selection, reporting and end-to-end negative controls for the tuner."""

import csv
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import unittest

import audit
import kernel
import optimize as opt


class Selection(unittest.TestCase):
    def test_workload(self):
        self.assertEqual(
            opt.workload("2,0..2", "4:60,4:60,0:0"),
            [(n, s, d) for n in range(3) for s, d in [(0, 0), (4, 60)]],
        )
        for sizes, layouts in [
            ("-1", "0:0"),
            ("7..3", "0:0"),
            ("0..4096", "0:0"),
            ("0..3000", "0:0,4:4"),
            ("1", "1:0"),
            ("1", "0:64"),
        ]:
            with (
                self.subTest(sizes=sizes, layouts=layouts),
                self.assertRaises(ValueError),
            ):
                opt.workload(sizes, layouts)

    def test_ranking_and_validation(self):
        k, empty = (8, 0, 0), (0, 0, 0)
        choices = ["add_scaled", "add_scaled_x2", "add_scaled_x4"]
        ranking = {
            (k, choices[0]): (1.05, 5),
            (k, choices[1]): (1.2, 6),
            (k, choices[2]): (2.1, 4),
            (empty, choices[1]): (3.0, 6),
        }
        picks = opt.train({k: choices, empty: [choices[1]]}, ranking, 6)
        self.assertEqual(picks, {k: choices[1]})
        confirm = {(k, "selected"): (1.10, 10), (k, "dispatch"): (1.11, 9)}
        self.assertEqual(opt.validate(picks, confirm, 12, "selected"), picks)
        self.assertEqual(opt.validate(picks, confirm, 12, "dispatch"), {})
        self.assertEqual(
            opt.validate(picks, {(k, "selected"): (1.099, 12)}, 12, "selected"), {}
        )
        self.assertEqual(opt.validate({}, confirm, 12, "selected"), {})

    def test_pair_ratios(self):
        self.assertEqual(opt.summarize([(1, 2), (9, 3), (8, 8), (4, 2)]), (1.5, 2))

    def test_generated_policy(self):
        k = (7, 4, 8)
        code = opt.policy({k: "exact"}, {k: "add_scaled"})
        self.assertIn("(7, 4, 8) => simd_bridge::candidates::exact::<7>,", code)
        self.assertIn("(7, 4, 8) => simd_bridge::add_scaled(dst, src, scale)", code)
        self.assertEqual(code.count("_ => simd_bridge::reference"), 2)
        self.assertNotIn("unsafe", code)
        self.assertNotIn("candidates", opt.registry([k], False))
        self.assertIn("exact::<7>", opt.registry([k], True))
        with self.assertRaises(ValueError):
            opt.policy({k: "unknown"}, {})

    def test_holdout_does_not_reward_fallback_or_mislabel_rust(self):
        k = (7, 0, 0)
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            for op, score, expected, evidence in [
                (None, (1.9, 12), "fallback", "Rust reference"),
                ("exact", (1.8, 12), "win", "experimental Rust"),
                ("add_scaled", (1.1, 9), "unconfirmed", "AnTT model + encoding"),
                ("add_scaled", (1.1, 10), "win", "AnTT model + encoding"),
            ]:
                plan = {k: op} if op else {}
                won = opt.report(
                    out, [k], {"selected": plan}, {(k, "selected"): score}, 12, True
                )
                self.assertEqual(won, expected == "win")
                with (out / "summary.csv").open() as stream:
                    row = next(csv.DictReader(stream))
                    self.assertEqual(
                        (row["outcome"], row["evidence"]), (expected, evidence)
                    )
            self.assertEqual(opt.evidence("add_scaled", False), "pinned bytes")


@unittest.skipUnless(
    platform.system() == "Linux"
    and platform.machine() == "x86_64"
    and "avx2" in Path("/proc/cpuinfo").read_text().split(),
    "tuner requires Linux x86-64 AVX2",
)
class Integration(unittest.TestCase):
    def test_strict_sweep_and_corrupted_elf(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "trial"
            command = [
                sys.executable,
                opt.ROOT / "tools/optimize.py",
                "--quick",
                "--sizes",
                "0,7,64,257",
                "--layouts",
                "0:0,0:16",
                "--experimental",
                "--require-all",
                "--keep-elf",
                "--out",
                out,
            ]
            # An empty array is a control, so this must fail the strict gate.
            run = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(run.returncode, 2, run.stdout + run.stderr)
            metadata = json.loads((out / "run.json").read_text())
            self.assertFalse(metadata["all_won"])
            self.assertEqual(
                metadata["policy_sha256"],
                hashlib.sha256((out / "policy.rs").read_bytes()).hexdigest(),
            )
            self.assertEqual(metadata["rattle"], "identity only")
            with (out / "summary.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 16)
            self.assertTrue(
                all(r["outcome"] == "fallback" for r in rows if r["elements"] == "0")
            )
            elf = out / "bridge-trial"
            self.assertEqual(opt.identities(elf), metadata["holdout"])
            data = elf.read_bytes()
            broken = out / "never-executed"
            for version, (_, length, _) in opt.VARIANTS.items():
                entry = kernel.extract(
                    data, f"simd_bridge_variant_v{version}".encode(), length
                )
                changed = bytearray(data)
                changed[entry.offset] ^= 1
                broken.write_bytes(changed)
                with self.assertRaisesRegex(ValueError, "wrong bytes"):
                    opt.identities(broken)
            audit.audit(out)
            for filename, msg in [
                ("policy.rs", "policy differs"),
                ("summary.csv", "summary differs"),
            ]:
                path = out / filename
                original = path.read_bytes()
                path.write_bytes(original + b"tampered")
                with self.assertRaisesRegex(ValueError, msg):
                    audit.audit(out)
                path.write_bytes(original)
            # An existing output directory may contain data worth keeping.
            again = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(again.returncode, 1)
            self.assertIn("File exists", again.stderr)


if __name__ == "__main__":
    unittest.main()

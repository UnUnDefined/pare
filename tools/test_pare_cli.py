#!/usr/bin/env python3
"""End-to-end smoke tests for `cargo pare` (`find`, `derive`, `measure`, `emit`, `audit`)."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent.parent
RATTLE = Path.home() / "rattle-lab" / "rattle"


def run_pare(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["cargo", "pare", *args],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=True,
    )


class TestCargoPareCLI(unittest.TestCase):
    def test_find_with_llvm_oracle_json(self):
        proc = run_pare("find", "examples/pare_work_elim/src/lib.rs", "--llvm-oracle", "--json")
        data = json.loads(proc.stdout)
        names = {m["function"] for m in data["maps"]}
        self.assertEqual(
            names,
            {
                "stock_reconciliation",
                "raise_floor",
                "distributive_scale",
                "bounded_gap",
                "sat_min_collapse",
                "double_xor_mask",
            },
        )
        stock = next(m for m in data["maps"] if m["function"] == "stock_reconciliation")
        self.assertEqual(stock["superopt"]["best_effect"], "copy_src")
        self.assertTrue(stock["llvm_o3"]["found"])
        self.assertTrue(stock["llvm_o3"]["has_loop"])

    def test_derive_measure_emit_audit_roundtrip(self):
        with tempfile.TemporaryDirectory(prefix="pare_cli_test_") as td:
            td_path = Path(td)
            derive_out = td_path / "derived"
            run_pare(
                "derive",
                "examples/pare_work_elim/src/lib.rs",
                "--only",
                "raise_floor",
                "--out",
                str(derive_out),
                "--rattle",
                str(RATTLE),
            )
            d_manifest = json.loads((derive_out / "derive_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(len(d_manifest["kernels"]), 1)
            k0 = d_manifest["kernels"][0]
            self.assertEqual(k0["function"], "raise_floor")
            self.assertIn("rattle_pare4", k0["rattle"])

            meas_out = td_path / "measured"
            run_pare(
                "measure",
                "examples/pare_work_elim/src/lib.rs",
                "--only",
                "raise_floor",
                "--sizes",
                "1,8,64",
                "--layouts",
                "0:0,32:48",
                "--pairs",
                "4",
                "--micros",
                "100",
                "--bootstrap",
                "100",
                "--rattle",
                str(RATTLE),
                "--out",
                str(meas_out),
            )
            audit_proc = run_pare("audit", str(meas_out), "--source", "examples/pare_work_elim/src/lib.rs")
            audit_json = json.loads(audit_proc.stdout)
            self.assertEqual(audit_json["status"], "ok")

            emit_out = td_path / "emitted"
            run_pare("emit", str(meas_out), "--out", str(emit_out), "--source", "examples/pare_work_elim/src/lib.rs")
            lock = json.loads((emit_out / "pare.lock.json").read_text(encoding="utf-8"))
            self.assertEqual(lock["audit"]["status"], "ok")
            self.assertEqual(len(lock["kernels"]), 1)
            self.assertTrue((emit_out / "raise_floor.rs").is_file())


if __name__ == "__main__":
    unittest.main()

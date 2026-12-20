#!/usr/bin/env python3
"""PR 1 & PR 2 end-to-end tests + ALL 6 mandatory negative mutation controls + zero-exec audit proof."""

import copy
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pare_ablate as ab
import pare_audit as pa

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = Path.home() / "rattle-lab" / "rattle"


class ParePR1PR2Tests(unittest.TestCase):
    def test_end_to_end_ablation_zero_exec_audit_and_six_negative_controls(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "target") as tmp:
            out = Path(tmp) / "run"
            res = ab.run_ablation(
                ROOT / "examples/synthesis",
                out,
                upstream_rattle=UPSTREAM,
                only=["scaled_add"],
                sizes="1,8,31,64",
                layouts="0:0,32:48",
                pairs=4,
                micros=300,
                bootstrap=200,
                mixed_control=True,
                enable_tv=True,
                pin_cpu=0,
            )
            self.assertEqual(res["audit"]["status"], "ok")
            self.assertEqual(res["audit"]["executed_archived_workers"], 0)
            self.assertGreater(res["audit"]["z3_proofs_rechecked"], 0)
            self.assertGreaterEqual(res["audit"]["elf_symbols_verified"], 3)

            # 0. Prove zero-execution audit NEVER spawns any subprocess!
            with mock.patch.object(subprocess, "run", side_effect=AssertionError("subprocess.run called!")), \
                 mock.patch.object(subprocess, "check_output", side_effect=AssertionError("subprocess.check_output called!")), \
                 mock.patch.object(subprocess, "Popen", side_effect=AssertionError("subprocess.Popen called!")):
                clean = pa.audit_bundle(out, source_root=ROOT / "examples/synthesis", strict_z3=True)
                self.assertEqual(clean["status"], "ok")

            def clone_out(name: str) -> Path:
                dst = Path(tmp) / name
                shutil.copytree(out, dst)
                return dst

            # Negative Control 1: Mutate guard_predicate in candidate_records.json
            c1 = clone_out("mut1_guard")
            recs = json.loads((c1 / "candidate_records.json").read_text())
            recs[0]["guard_predicate"] = "k_fake_tampered"
            (c1 / "candidate_records.json").write_text(json.dumps(recs))
            with self.assertRaises(ValueError):
                pa.audit_bundle(c1, source_root=ROOT / "examples/synthesis", strict_z3=True)

            # Negative Control 2: Mutate superopt expression in kernel_pare.json (+ recompute manifest hash)
            c2 = clone_out("mut2_expr")
            kdir = next(c2.glob("kernel-*"))
            kmeta = json.loads((kdir / "kernel_pare.json").read_text())
            kmeta["superopt"]["best"] = ["sub", "dst", ["mul", "src", "k"]]  # WRONG sign!
            (kdir / "kernel_pare.json").write_text(json.dumps(kmeta))
            man = json.loads((c2 / "pare_manifest.json").read_text())
            man["kernels"][0]["metadata_sha256"] = pa.file_sha256(kdir / "kernel_pare.json")
            (c2 / "pare_manifest.json").write_text(json.dumps(man))
            with self.assertRaises(ValueError):
                pa.audit_bundle(c2, source_root=ROOT / "examples/synthesis", strict_z3=True)

            # Negative Control 3: Permute paired sample order in holdout_fixed.csv (swap round 0 and round 1 of same arm+case!)
            c3 = clone_out("mut3_order")
            kdir3 = next(c3.glob("kernel-*"))
            lines = (kdir3 / "holdout_fixed.csv").read_text().splitlines()
            first_key = tuple(lines[1].split(",")[:5])
            second_idx = next(i for i in range(2, len(lines)) if tuple(lines[i].split(",")[:5]) == first_key)
            lines[1], lines[second_idx] = lines[second_idx], lines[1]
            (kdir3 / "holdout_fixed.csv").write_text("\n".join(lines) + "\n")
            with self.assertRaises(ValueError):
                pa.audit_bundle(c3, source_root=ROOT / "examples/synthesis", strict_z3=True)

            # Negative Control 4: Flip 1 byte in compiled ELF binary (inside linked Rattle symbol!)
            c4 = clone_out("mut4_elf")
            kdir4 = next(c4.glob("kernel-*"))
            elf_p = kdir4 / "pare_driver"
            data = bytearray(elf_p.read_bytes())
            kmeta4 = json.loads((kdir4 / "kernel_pare.json").read_text())
            off = kmeta4["rattle"]["rattle_pare4"]["elf_offset"]
            data[off] ^= 0x01
            elf_p.write_bytes(bytes(data))
            with self.assertRaises(ValueError):
                pa.audit_bundle(c4, source_root=ROOT / "examples/synthesis", strict_z3=True)

            # Negative Control 5: Tamper with frozen_policy after holdout
            c5 = clone_out("mut5_policy")
            kdir5 = next(c5.glob("kernel-*"))
            kmeta5 = json.loads((kdir5 / "kernel_pare.json").read_text())
            kmeta5["frozen_policy"]["selected_arm"] = "tampered_arm"
            (kdir5 / "kernel_pare.json").write_text(json.dumps(kmeta5))
            man5 = json.loads((c5 / "pare_manifest.json").read_text())
            man5["kernels"][0]["metadata_sha256"] = pa.file_sha256(kdir5 / "kernel_pare.json")
            (c5 / "pare_manifest.json").write_text(json.dumps(man5))
            with self.assertRaises(ValueError):
                pa.audit_bundle(c5, source_root=ROOT / "examples/synthesis", strict_z3=True)

            # Negative Control 6: Holdout data leakage into policy selection MUST raise!
            all_recs = json.loads((out / "candidate_records.json").read_text())
            hold_recs = [r for r in all_recs if r["timing_phase"] == "holdout_fixed"]
            self.assertTrue(hold_recs)
            with self.assertRaises(ValueError):
                pa.select_frozen_policy(hold_recs)


if __name__ == "__main__":
    unittest.main()

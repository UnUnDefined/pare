"""End-to-end checks for cargo pare discover. No machine speed is required."""

import json
import subprocess
import sys
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parent))
import pare_folds as pf

BALANCE = pf.ROOT / "examples/fold_discovery/balance.rs"


class PolicyTests(unittest.TestCase):
    def test_reject_holdout_loss_without_retuning(self):
        good = {"eligible": True, "geomean": 2.0}
        fail = {"eligible": False, "geomean": 0.8}
        report = {
            "a": {"train": good, "holdout": good},
            "b": {"train": {"eligible": True, "geomean": 4.0}, "holdout": fail},
        }
        self.assertEqual(pf.choose(report)[0], "native")
        report["b"]["train"] = fail
        self.assertEqual(pf.choose(report)[0], "a")
        self.assertEqual(pf.choose({})[0], "native")

    def test_paired_times_and_short_veto(self):
        rows = ["phase,case,variant,pair,native_ns,candidate_ns,native_reps,candidate_reps"]
        for phase in ("train", "holdout"):
            for size in ("small", "medium", "large"):
                for group in range(6):
                    for pair in range(1, 11):
                        # Same total time with twice as many calls. Tiny cases lose 10 ns.
                        cand = 400 if phase == "holdout" and size == "small" else 100
                        rows.append(f"{phase},{size}_{group},v,{pair},100,{cand},10,20")
        scores = pf.summary("\n".join(rows), ["v"])["v"]
        self.assertAlmostEqual(scores["train"]["geomean"], 2.0)
        self.assertTrue(scores["train"]["eligible"])
        self.assertTrue(scores["holdout"]["short_veto"])
        self.assertFalse(scores["holdout"]["eligible"])
        with self.assertRaises(ValueError):
            pf.summary("\n".join(rows[:-1]), ["v"])

    def test_reject_modified_plan_and_wrong_context(self):
        with tempfile.TemporaryDirectory() as td:
            raw = pf.dump({"schema": pf.SCHEMA, "context": {"build": 1}, "entries": {}}).encode()
            p = Path(td) / (sha256(raw).hexdigest() + ".json")
            p.write_bytes(raw)
            with self.assertRaisesRegex(ValueError, "different tools"):
                pf.read_plan(p, {"build": 2})
            p.write_bytes(raw + b"\n")
            with self.assertRaisesRegex(ValueError, "content-addressed"):
                pf.read_plan(p, {"build": 1})


class Integration(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def run_cli(self, src, folder, *opts, ok=True):
        path = self.root / folder
        cmd = [
            sys.executable,
            "-B",
            pf.TOOLS / "pare_cli.py",
            "discover",
            src,
            "--out",
            path,
            *opts,
        ]
        r = subprocess.run(cmd, cwd=pf.ROOT, text=True, capture_output=True, check=False)
        if not ok:
            self.assertNotEqual(r.returncode, 0)
            return
        self.assertEqual(r.returncode, 0, r.stderr)
        return json.loads((path / "discovery.json").read_text())

    def test_balance_and_control_and_reuse(self):
        d = self.run_cli(BALANCE, "cold", "--timeout-ms", "12000")
        a, b = d["functions"]
        self.assertEqual((a["laws"]["absorber"], a["laws"]["merge"]), ("k", "sat_add"))
        self.assertIn("1056 differential inputs", a["checks"])
        self.assertEqual(a["selected"], "native")
        if 'target_feature="avx2"' in d["context"]["cfg"]:
            self.assertEqual(a["linked"]["bytes"], 290)
        self.assertEqual((b["laws"]["absorber"], b["laws"]["merge"]), (None, None))
        self.assertEqual(b["selected"], "native")
        self.assertNotIn("plan", d)
        # Use a controlled selection so this test is deterministic even on busy CI.
        plan = {
            "schema": pf.SCHEMA,
            "context": d["context"],
            "entries": {a["fingerprint"]: {"ir": a["ir"], "laws": a["laws"], "selected": "rust32"}},
        }
        raw = pf.dump(plan).encode()
        path = self.root / (sha256(raw).hexdigest() + ".json")
        path.write_bytes(raw)
        renamed = self.root / "renamed.rs"
        renamed.write_text(
            BALANCE.read_text()
            .replace("remaining", "after_cost")
            .replace("balance", "amount")
            .replace("floor", "reserve")
        )
        replay = self.run_cli(renamed, "warm", "--timeout-ms", "0", "--reuse", path)
        x, y = replay["functions"]
        self.assertTrue(x["reused"])
        self.assertFalse(y["reused"])
        self.assertEqual(x["selected"], "rust32")
        self.assertEqual(x["fingerprint"], a["fingerprint"])
        self.assertNotEqual(y["fingerprint"], x["fingerprint"])
        self.assertTrue(y["laws"]["evidence"]["timed_out"])
        self.assertIn("pub fn after_cost", (self.root / "warm/selected/after_cost.rs").read_text())
        self.run_cli(renamed, "warm", ok=False)

    def test_refuse_hidden_writes_or_invalid_types(self):
        src = self.root / "other.rs"
        src.write_text("pub fn copy(xs:&mut [u32]) { for x in xs { *x=0; } }")
        rejected = self.run_cli(src, "skipped")
        self.assertEqual(rejected["functions"], [])
        self.assertEqual(rejected["rejected"][0]["name"], "copy")
        src.write_text(
            "pub fn bad(xs:&[u32])->u32 {let mut s=0u32; for &x in xs {"
            "s = s.wrapping_add(other);} s }"
        )
        self.assertFalse(self.run_cli(src, "unbound")["functions"])
        src.write_text(
            "pub fn bad(xs:&[u32])->u32 {let mut s=0u32; for &x in xs {"
            "let y=1.0; s = s.wrapping_add(x);} s }"
        )
        self.assertFalse(self.run_cli(src, "float")["functions"])

    def test_no_timed_promotion_without_nonabsorbing_input(self):
        # The only possible initial state is the discovered stopping value.
        source = self.root / "always.rs"
        source.write_text(
            "pub fn always(xs:&[u32])->u32 {let mut s=0u32; for &x in xs {s = s.min(x);} s }"
        )
        d = self.run_cli(source, "fixed", "--measure")
        self.assertEqual(d["functions"][0]["selected"], "native")
        self.assertIn("no full-scan witness", d["functions"][0]["reason"])
        self.assertNotIn("plan", d)

    def test_tamper_in_linked_bytes_rejected(self):
        with patch.object(pf.gen.kernel, "extract") as get:
            get.return_value.code = b"x"
            with self.assertRaisesRegex(ValueError, "linked merge"):
                pf.gen.verify_leaf(
                    BALANCE,
                    {
                        "symbol": "s",
                        "function": "f",
                        "bytes": 1,
                        "bytes_sha256": sha256(b"z").hexdigest(),
                    },
                )


if __name__ == "__main__":
    unittest.main()

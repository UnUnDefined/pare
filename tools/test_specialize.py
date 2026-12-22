"""Tests of dispatch and specialized SIMD writes."""

import json
from pathlib import Path
import subprocess
import tempfile
import unittest

from audit_synthesis import audit
from proof import ROOT
import specialize
import synth_codegen as gen


class Specialize(unittest.TestCase):
    def test_policy_groups_only_short_cases(self):
        keys = [(n, offset, 0) for n in [0, 31, 512] for offset in [0, 4, 8, 12]]
        scores = {
            (key, "specialized"): (1.25, 12) if key[1] else (0.95, 0) for key in keys
        }
        picks = specialize.pooled(keys, scores, 12, ["specialized"])
        self.assertEqual(
            set(picks), {k for k in keys if k[0] == 31 or k[0] == 512 and k[1]}
        )
        validation = {
            (key, "dispatch"): (1.11, 10) if key[1] >= 8 else (1.4, 9) for key in picks
        }
        self.assertEqual(
            set(specialize.pooled(picks, validation, 12)), {(512, 8, 0), (512, 12, 0)}
        )

    def test_bounds_and_conflicting_arms(self):
        self.assertEqual(
            specialize.lengths((k, 0, 0) for k in range(600)), list(range(16, 80))
        )
        ir = {"expr": ["xor", "dst", "k"], "order": ["dst", "k"]}
        for bad in [[32, 32], [1], [512], ["unsafe"]]:
            with self.assertRaises(ValueError):
                gen.module(ir, gen.lower(ir["expr"]), sizes=bad)
        with self.assertRaises(ValueError):
            gen.module(
                ir,
                gen.lower(ir["expr"]),
                picks={(31, 0, 0): "specialized", (31, 0, 4): "compact"},
                sizes=[31],
            )

    def test_specialized_consumer(self):
        # Compile with the portable target, exercising runtime ISA checks.
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            expr = ["sat_add", "dst", ["mul", "src", "k"]]
            ir = {"expr": expr, "order": ["src", "dst", "k"]}
            plan = gen.lower(expr)
            code = gen.module(ir, plan, sizes=[16, 31, 64, 257, 511])
            (work / "generated.rs").write_text(code)
            (work / "check.rs").write_text("""
mod generated;
use std::panic::{catch_unwind,AssertUnwindSafe};
fn main(){
    let mut rng=0x534c1f3bu32;
    let mut next=||{rng=rng.wrapping_mul(1664525).wrapping_add(1013904223);rng};
    for n in (0..=80).chain([256,257,510,511,512,513,1024]) {
        let src:Vec<_>=(0..n).map(|_|next()).collect();
        for keys in [[0;4],[1,0,0,0],[u32::MAX;4],[0x80000000,0,1,2],[next(),next(),next(),next()]]{
            let mut a:Vec<_>=(0..n+2).map(|_|next()).collect();
            let mut b=a.clone();
            for k in keys {
                for i in 0..n {
                    b[i+1]=b[i+1].saturating_add(src[i].wrapping_mul(k));
                }
                generated::apply_specialized(&src,&mut a[1..1+n],k);
            }
            assert_eq!(a,b);
        }
    }
    std::panic::set_hook(Box::new(|_|{}));
    for (n,m) in [(2,1),(1,0),(8,7),(16,17),(17,16),(513,512)]{
        let mut dst=vec![17;n];
        let src=vec![3;m];
        assert!(catch_unwind(AssertUnwindSafe(||generated::apply_specialized(&src,&mut dst,4))).is_err());
        assert_eq!(dst,vec![17;n]);
    }
}
""")
            subprocess.run(
                ["rustc", "--edition=2024", "-O", "-Awarnings", "check.rs"],
                cwd=work,
                check=True,
            )
            subprocess.run([work / "check"], check=True)

    def test_cli_and_audit(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "out"
            subprocess.run(
                [
                    "cargo",
                    "simd-synthesize",
                    "examples/synthesis",
                    "--only",
                    "mix",
                    "--specialize",
                    "--tune",
                    "--quick",
                    "--sizes",
                    "1,8,15,16,31,511,512,513",
                    "--layouts",
                    "0:0,4:4",
                    "--out",
                    out,
                ],
                check=True,
                cwd=ROOT,
                stdout=subprocess.DEVNULL,
            )
            audit(out)
            row = json.loads((out / "kernel-01/kernel.json").read_text())
            self.assertEqual(row["fixed_lengths"], [16, 31, 511])
            summary = out / "summary.csv"
            summary.write_text(
                summary.read_text().replace(",specialized,", ",compact,", 1)
            )
            with self.assertRaisesRegex(ValueError, "summary differs"):
                audit(out)


if __name__ == "__main__":
    unittest.main()

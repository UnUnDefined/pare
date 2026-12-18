"""End-to-end tests of synthesis and the boundary with untrusted syntax."""

import json
import platform
from pathlib import Path
import subprocess
import tempfile
import unittest
import xml.etree.ElementTree as ET

from audit_synthesis import audit
from proof import ROOT
import synth_codegen as gen
import synth_rattle


class IR(unittest.TestCase):
    def test_reject_unknown_tokens_or_out_of_range_values(self):
        for expr in [
            "user_call()",
            "src",
            -1,
            True,
            2**32,
            ["div", "dst", 1],
            ["shl", "dst", 32],
            ["shr", "dst", "k"],
            ["mul", "dst"],
        ]:
            with self.subTest(expr=expr), self.assertRaises(ValueError):
                gen.validate({"expr": expr, "order": ["k", "dst"]})

    def test_rattle_limits(self):
        expr = "src"
        for _ in range(6):
            expr = ["mul", "k", expr]
        self.assertTrue(synth_rattle.supports(expr))
        self.assertFalse(synth_rattle.supports(["add", expr, 0]))
        self.assertFalse(synth_rattle.supports(["shr", "dst", "k"]))

    def test_compact_folds_and_reuses_memory_operands(self):
        expr = ["add", "dst", ["mul", "src", "k"]]
        original = synth_rattle._Loop(expr, True)
        compact = synth_rattle._Loop(expr, True, compact=True)
        self.assertEqual(original.accesses, compact.accesses)
        self.assertEqual(len(original.ops), 5)
        self.assertEqual(
            [op.split()[0] for op in compact.ops], ["vpmull", "vpadd", "vstore"]
        )
        self.assertEqual([t[0] for t in compact.commuted], ["mul_comm", "add_comm"])
        diff = ["sub", ["max", "dst", "src"], ["min", "dst", "src"]]
        reused = synth_rattle._Loop(diff, True, compact=True)
        self.assertEqual(reused.accesses, [0, 1, 0])
        self.assertEqual(len(reused.reuse), 2)
        self.assertEqual(reused.commuted, [])

    def test_compact_four_and_eight_group_unrolling(self):
        from synth_wide import add_wide

        body = "eight elements at a time\nabbrev pub blocks\n    ∷ label blocks"
        # Eight simultaneous broadcasts would overlap the eight live results.
        dense = ["sat_add", 1, 2]
        for value in range(3, 8):
            dense = ["add", dense, value]
        for expr, copies in [
            ("k", 8),
            ("src", 8),
            (["sub", "dst", "src"], 8),
            (dense, 4),
        ]:
            vector = synth_rattle._Loop(expr, True, compact=True)
            asm, _ = add_wide(body, "", vector)
            self.assertEqual(asm.count("∷ vstore "), copies)
            for index in range(copies):
                self.assertIn(f"vstore (indexed rdi rax size32 {32 * index})", asm)
            self.assertIn(f"lea rcx (at rax {8 * copies})", asm)

    def test_assembly_symbols_do_not_alias(self):
        expr = ["mul", "src", "k"]
        ir = {"expr": expr, "order": ["dst", "src", "k"]}
        names = [gen.symbol(expr, v) for v in gen.RATTLE_VARIANTS]
        self.assertEqual(len(set(names)), 2)
        self.assertEqual(names[0], gen.symbol(expr))
        with self.assertRaises(ValueError):
            gen.module(ir, gen.lower(expr), picks={(7, 0, 0): "rattle_compact"})
        with self.assertRaises(ValueError):
            gen.module(ir, gen.lower(expr), code={"rattle_compact": b""})

    def test_cached_choices_can_survive_a_failed_dispatch(self):
        ir = {"expr": ["xor", "dst", 42], "order": ["dst"]}
        module = gen.module(
            ir, gen.lower(ir["expr"]), picks={}, cached={(7, 0, 4): "compact"}
        )
        choose, apply = module.split("pub fn apply")
        self.assertIn("(7, 4)=>compact,", choose)
        self.assertNotIn("compact", apply)
        self.assertIn("reference(dst, src, k)", apply)

    def test_lowering_uses_the_expression(self):
        expr = ["sat_add", "src", ["mul", "dst", "k"]]
        plan = gen.lower(expr)
        self.assertEqual(
            plan,
            [
                "add_epi32",
                "src",
                [
                    "min_epu32",
                    ["mullo_epi32", "dst", "k"],
                    ["xor_si256", "src", gen.MASK],
                ],
            ],
        )
        module = gen.module({"expr": expr, "order": ["dst", "src", "k"]}, plan)
        for op in [
            "_mm256_min_epu32",
            "_mm_min_epu32",
            "_mm512_min_epu32",
            "_mm512_mask_storeu_epi32",
        ]:
            self.assertIn(op, module)
        self.assertNotIn("_mm256_sub_epi32", module)


@unittest.skipUnless(
    platform.system() == "Linux"
    and platform.machine() == "x86_64"
    and "avx2" in Path("/proc/cpuinfo").read_text().split(),
    "AVX2 Linux only",
)
class Synthesis(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def synthesize(self, source, *args, status=0):
        path = self.root / "test.rs"
        path.write_text(source)
        out = self.root / "output"
        child = subprocess.run(
            ["cargo", "simd-synthesize", path, "--out", out, "--json", *args],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        self.assertEqual(child.returncode, status, child.stderr + child.stdout)
        self.assertEqual(source, path.read_text())
        report = json.loads(child.stdout)
        self.assertEqual(report, json.loads((out / "discovery.json").read_text()))
        return out, report

    def test_no_source_execution_and_no_guess_on_dependencies(self):
        source = """compile_error!("scanned file must never be built");
        fn f(x: &mut [u32]) {
            for i in 0..x.len() { x[i]=x[i].rotate_left(1); }
        }
        fn bad(x: &mut [u32]) {
            for i in 0..x.len() { x[i]=x[i-1].wrapping_sub(1); }
        }"""
        out, report = self.synthesize(source)
        self.assertEqual(len(report["synthesis"]["kernels"]), 1)
        self.assertEqual(sum(bool(row["unsupported"]) for row in report["loops"]), 1)
        self.assertNotIn("compile_error", (out / "kernel-01/generated.rs").read_text())
        audit(out)

    def test_native_reference_and_strict_tuning(self):
        source = """pub fn adjust(s: &[u32], d: &mut [u32]) {
            assert_eq!(s.len(), d.len());
            for (x,&y) in d.iter_mut().zip(s) {
                let a = y.rotate_right(35);
                *x = x.saturating_sub(a ^ u32::MAX);
            }
        }"""
        out, report = self.synthesize(
            source,
            "--against-source",
            "--tune",
            "--quick",
            "--sizes",
            "0,1,7,31,128",
            "--layouts",
            "0:0,4:4",
            "--require-all",
            "--keep-elf",
            status=2,
        )
        self.assertEqual(len(report["synthesis"]["kernels"]), 1)
        self.assertEqual(
            report["loops"][0]["synthesis_call"], "generated::apply(s, d);"
        )
        chart = ET.parse(out / "performance.svg")
        cells = [node.attrib for node in chart.iter() if "data-mode" in node.attrib]
        self.assertEqual(len(cells), 5 * 3)
        self.assertEqual(
            {c["data-mode"] for c in cells}, {"best_simd", "cached", "dispatch"}
        )
        page = (out / "performance.html").read_text()
        self.assertEqual(page.count("<tr data-fn="), 5 * 3 * 2)
        audit(out)
        self.assertIn(",cached,", (out / "summary.csv").read_text())
        # A consumer may use a different edition and omit target-cpu=native.
        # select() must release the borrow and preserve the source-first API.
        (out / "consumer.rs").write_text(
            """#[path="kernel-01/generated.rs"] mod generated;
fn main() {
    let mut dst = [100u32; 31];
    let src = [!8u32; 31];
    let op = generated::select(&dst, &src);
    op(&src, &mut dst);
    op(&src, &mut dst);
    assert_eq!(dst, [98; 31]);
    let mut single = [10u32];
    generated::apply(&src[..1], &mut single);
    op(&src[..1], &mut single);
    assert_eq!(single, [8]);
}
"""
        )
        subprocess.run(
            ["rustc", "--edition=2024", "-O", "consumer.rs"], cwd=out, check=True
        )
        subprocess.run([out / "consumer"], cwd=out, check=True)
        for name in ["summary.csv", "kernel-01/generated.rs", "kernel-01/trial"]:
            path = out / name
            saved = path.read_bytes()
            path.write_bytes(saved + b"tamper")
            with self.assertRaises(ValueError):
                audit(out)
            path.write_bytes(saved)

    def test_unsupported_has_no_artifact(self):
        out, report = self.synthesize(
            "fn f(a:&mut[u32]){for d in a { *d += 1; }}", status=1
        )
        self.assertIsNone(report["loops"][0]["ir"])
        self.assertFalse(list(out.rglob("generated.rs")))

    def test_unmatched_filter_preserves_diagnostics(self):
        out, report = self.synthesize(
            "fn ok(a:&mut[u32]) { for x in a { *x ^= 1; } }",
            "--only",
            "ok",
            "--only",
            "missing",
            status=1,
        )
        self.assertIn("missing", report["synthesis"]["message"])
        self.assertFalse(list(out.rglob("generated.rs")))

    def test_rattle_gate_prevents_silent_downgrade(self):
        out, report = self.synthesize(
            "fn f(a:&mut[u32]){for d in a { *d ^= 1; }}",
            "--rattle",
            self.root,
            "--require-rattle",
            status=1,
        )
        self.assertTrue(report["synthesis"]["errors"])
        self.assertFalse(list(out.rglob("generated.rs")))


if __name__ == "__main__":
    unittest.main()

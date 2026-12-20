"""Run fresh linked proofs, independent kernel mutations and pinned measurements.

PARE_OUT selects the parent for the two fresh artifact directories. The CPU
defaults to the first allowed logical CPU, overridable with PARE_SCAN_CPU.
"""

from dataclasses import replace
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from statistics import median
import subprocess
import sys
import timeit
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kernel
import pare_ir_v2 as ir
import pare_scan_rattle as scan
import pare_series_rattle as series
from test_pare_series_rattle import UPSTREAM, disassemble, negative, output


# Change one instruction in the original proof's environment. Check the
# implementation without the encoding theorem, which would fail trivially.
MUTATIONS = {
    "fib_mod32": [
        ("multiply", "imul rax (reg rcx)", "imul rax (reg rdx)", "loop"),
        ("square", "imul r8 (reg rdx)", "imul r8 (reg rcx)", "square"),
        ("halfword", "832827963", "832827962", "implements"),
    ],
    "prefix_sum_u32": [
        ("pairs", "vpsll size64 6 5 32", "vpsll size64 6 5 31", "blocks"),
        ("cross", "vinsert 6 0 6", "vinsert 6 0 5", "blocks"),
        ("carry", "vpadd size32 1 1 (vreg 7)", "vpadd size32 1 1 (vreg 5)", "blocks"),
        ("tail", "add rdx (mem", "add rax (mem", "singles"),
    ],
}


def negative_controls(out, kind, found):
    original = (out / "src/Code.antt").read_text()
    damaged = bytearray((out / "bench").read_bytes())
    damaged[found.offset + len(found.code) - 1] ^= 1
    changed = kernel.extract(bytes(damaged), ("pare_" + kind).encode(), len(found.code))
    if changed.code == found.code:
        raise AssertionError("linked mutation missed the symbol")

    # --kernel both stops on the first refusal. Run each separately so that
    # both kernels have to reject the original proof over each replacement.
    for engine in ("new", "proved"):
        with patch.object(series, "CORE_ARGS", [*series.CORE_ARGS, "--kernel", engine]):
            for name, before, after, target in MUTATIONS[kind]:
                if before not in original:
                    raise AssertionError(f"missing mutation site {before!r}")
                altered = original.replace(before, after, 1)
                negative(out, f"{name}-{engine}", altered, "Code", target)
            negative(out, f"elf-byte-{engine}", series.linked_module(changed.code),
                     "Linked", "encoding")


def benchmark(out):
    cpu = os.environ.get("PARE_SCAN_CPU", str(min(os.sched_getaffinity(0))))
    results = subprocess.check_output(["taskset", "-c", cpu, out / "bench"], text=True)
    (out / "results.txt").write_text(results)
    print(f"cpu={cpu} {results}", end="")
    return results


class ScanTest(unittest.TestCase):
    def check_artifact(self, kind, renamed):
        out, found = scan.synthesize(kind, UPSTREAM, output(kind))
        record = (out / "verification.json").read_bytes()
        meta = json.loads(record)
        self.assertEqual(meta["kernels"], ["new", "proved"])
        self.assertEqual(meta["axioms"], [])
        self.assertEqual(meta["symbol"], "pare_" + kind)
        self.assertEqual(meta["ir_sha256"], ir.fingerprint_ir(renamed))
        self.assertEqual(meta["symbol_sha256"], sha256(found.code).hexdigest())
        self.assertEqual(meta["elf_sha256"], sha256((out / "bench").read_bytes()).hexdigest())
        for key in ("implements_statement", "bridge_statement", "proof_oantt_sha256"):
            self.assertRegex(meta[key], "^[a-f0-9]{64}$")
        scope = ir.CertificateScope(
            meta["backend"], meta["target"], meta["abi"], frozenset(meta["features"]),
            sha256(record).hexdigest(),
        )
        index = ir.VerifiedIndex(scope)
        index.register(scan.MODELS[kind], found.code, expected_ir_sha256=meta["ir_sha256"],
                       expected_code_sha256=meta["symbol_sha256"])
        self.assertEqual(index.lookup(renamed), found.code)
        elapsed = median(timeit.repeat(lambda: index.lookup(renamed), number=500, repeat=7))
        print(f"{kind} verified lookup {elapsed * 1e6 / 500:.2f} us")
        self.assertLess(elapsed / 500, 0.001)
        # A renamed model must emit exactly the module that was linked and
        # proved, with the right return convention and AVX2 guard.
        self.assertEqual(scan.compile_cached(renamed, index), (out / "generated.rs").read_text())
        self.assertIsNone(scan.compile_cached(renamed, ir.VerifiedIndex(scope)))
        unsupported = [
            replace(scope, abi="win64"), replace(scope, backend="kraken"),
            replace(scope, target="aarch64-unknown-linux-gnu"),
        ]
        if isinstance(renamed.body, ir.Scan):
            unsupported.append(replace(scope, features=frozenset()))
            exclusive = replace(renamed, body=replace(renamed.body, inclusive=False))
            self.assertIsNone(scan.compile_cached(exclusive, index))
        for other in unsupported:
            foreign = ir.VerifiedIndex(other)
            foreign.register(renamed, found.code, expected_ir_sha256=meta["ir_sha256"],
                             expected_code_sha256=meta["symbol_sha256"])
            self.assertIsNone(scan.compile_cached(renamed, foreign))
        elapsed = median(timeit.repeat(
            lambda: scan.compile_cached(renamed, index), number=250, repeat=5
        ))
        print(f"{kind} cached Rust emission {elapsed * 1e6 / 250:.2f} us")
        self.assertLess(elapsed / 250, 0.010)
        native = disassemble(out, "native")
        jumps = re.findall(r"([0-9a-f]+):\s+j\w+\s+([0-9a-f]+)", native)
        self.assertTrue(any(int(dst, 16) < int(src, 16) for src, dst in jumps))
        self.assertNotRegex(native, r"\b[xyz]mm\d+")
        asm = disassemble(out, meta["symbol"])
        negative_controls(out, kind, found)
        results = benchmark(out)
        self.assertIn("n=1048576 ", results)
        self.assertRegex(results, r"differential=\d+ passed")
        return asm, len(found.code)

    def test_fib_mod32(self):
        renamed = ir.LoopIR(
            ir.Scalar.U32, (ir.Param("count", ir.Role.VALUE),),
            ir.Recurrence("count", (ir.State("x", 0, "y"),
                                    ir.State("y", 1, ("add", "x", "y"))), "x"),
        )
        asm, size = self.check_artifact("fib_mod32", renamed)
        self.assertLessEqual(size, 110)
        self.assertIn("imul", asm)
        self.assertIn("shr", asm)

    def test_prefix_sum_u32(self):
        renamed = ir.LoopIR(
            ir.Scalar.U32, (ir.Param("out", ir.Role.MUT),),
            ir.Scan("out", "total", 0, ("add", "total", "out")),
        )
        asm, _ = self.check_artifact("prefix_sum_u32", renamed)
        for op in ("vpsllq", "vpshufb", "vinserti128", "vpermd"):
            self.assertEqual(asm.count(op), 4)
        self.assertEqual(asm.count("vpaddd"), 20)
        self.assertIn("vzeroupper", asm)


if __name__ == "__main__":
    unittest.main()

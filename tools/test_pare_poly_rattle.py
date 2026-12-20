"""Replay exact linked Pare symbols, reject mutations, and time Rust on CPU 0."""

import re
import unittest
from unittest.mock import patch

import pare_poly_rattle as poly
import pare_series_rattle as shared
import z3
from test_pare_series_rattle import (
    UPSTREAM,
    benchmark,
    corrupt_elf,
    disassemble,
    mutate,
    output,
)


def backward_branches(asm):
    jumps = re.findall(r"([0-9a-f]+):\s+j\w+\s+([0-9a-f]+)", asm)
    return sum(int(dst, 16) < int(src, 16) for src, dst in jumps)


def naive_counterexample():
    n = z3.BitVec("n", 32)
    naive = z3.UDiv(n * (n - 1) * (2 * n - 1), 6)
    correct = z3.LShR(n, 1) * ((n - 1) | 1) * (2 * n - 1) * poly.INV3
    solver = z3.Solver()
    # Keep the witness small enough to also check with an ordinary Python sum.
    solver.add(z3.ULE(n, 1400), naive != correct)
    if solver.check() != z3.sat:
        raise AssertionError("expected a counterexample to wrapping division")
    model = solver.model()
    value, wrong, right = (model.eval(t).as_long() for t in (n, naive, correct))
    expected = sum(i * i for i in range(value)) & poly.MASK
    if expected != right or expected == wrong:
        raise AssertionError("invalid Z3 witness")
    print(f"Z3 naive wrapping /6: sat n={value} naive={wrong} exact={right}")


class PolyTest(unittest.TestCase):
    def test_naive(self):
        naive_counterexample()

    @patch.object(shared, "CORE_ARGS", [*shared.CORE_ARGS, "--kernel", "both"])
    def test_kernels(self):
        for kind in poly.KINDS:
            with self.subTest(kind=kind):
                out, found = poly.synthesize(kind, UPSTREAM, output(kind))
                symbol = "pare_" + kind
                asm = disassemble(out, symbol)
                native = disassemble(out, "native")
                loops = backward_branches(native)
                print(f"{kind} native backward branches={loops}")
                if kind in ("split_add_series", "find_first_ge"):
                    self.assertGreater(loops, 0)
                if kind == "find_first_ge":
                    self.assertNotRegex(native, r"\b[xyz]mm\d+")
                    self.assertEqual(asm.count("vpminud"), 4)
                    self.assertEqual(asm.count("vpcmpeqd"), 4)
                    # Pinned Rattle Forms.integer_opcode emits VORPS for any_bits.
                    self.assertEqual(asm.count("vorps"), 3)
                    self.assertEqual(asm.count("vpmovmskb"), 5)
                    self.assertIn("tzcnt", asm)
                    self.assertIn("shr", asm)
                    mutate(
                        out,
                        "threshold",
                        "vpminu size32 2 7",
                        "vpminu size32 2 1",
                        "blocks",
                    )
                    mutate(
                        out,
                        "merge",
                        "vor size32 4 4 (vreg 5)",
                        "vor size32 4 4 (vreg 4)",
                        "check",
                    )
                    mutate(
                        out,
                        "order",
                        "vpmovmsk size8 r8 0",
                        "vpmovmsk size8 r8 1",
                        "pinpoint",
                    )
                    mutate(out, "scale", "shr r8 2", "shr r8 1", "finish")
                    mutate(
                        out, "tail", "cmp r8 (reg rdx)", "cmp rdx (reg r8)", "singles"
                    )
                else:
                    self.assertNotRegex(asm, r"\b(?:j\w+|i?div|call)\b")
                    mutate(
                        out, "parity", "or r8 (imm 1)", "or r8 (imm 0)", "implements"
                    )
                    if kind == "sum_sq":
                        mutate(
                            out,
                            "inverse",
                            str(poly.INV3),
                            str(poly.INV3 - 1),
                            "implements",
                        )
                    elif kind == "sum_cube":
                        mutate(
                            out,
                            "square",
                            "imul rax (reg rax)",
                            "imul rax (reg r8)",
                            "implements",
                        )
                    else:
                        self.assertRegex(native, r"\bxor\b")
                        self.assertRegex(native, r"\band\b")
                        mutate(
                            out,
                            "slope",
                            "imul rax (reg rdx)",
                            "imul rax (reg rcx)",
                            "implements",
                        )
                corrupt_elf(out, symbol, found)
                benchmark(out)


if __name__ == "__main__":
    unittest.main()

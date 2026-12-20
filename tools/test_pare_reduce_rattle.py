"""Run the full dual-check, negative controls and pinned benchmark for each fold."""

import unittest
from unittest.mock import patch

import pare_reduce_rattle as reduce
from test_pare_series_rattle import (
    UPSTREAM,
    benchmark,
    corrupt_elf,
    disassemble,
    mutate,
    output,
)


class ReductionTest(unittest.TestCase):
    @patch.object(
        reduce.shared, "CORE_ARGS", [*reduce.shared.CORE_ARGS, "--kernel", "both"]
    )
    def test_reductions(self):
        for kind in reduce.KINDS:
            with self.subTest(kind=kind):
                out, found = reduce.synthesize(kind, UPSTREAM, output(kind))
                symbol = "pare_" + kind + ("_3" if kind == "sat_add_shr" else "")
                asm = disassemble(out, symbol)
                disassemble(out, "native")
                for op in (
                    "vpcmpeqd",
                    "vpmovmskb",
                    "test",
                    "jne",
                    "vextracti128",
                    "vpshufd",
                ):
                    self.assertIn(op, asm)
                width = 32 if "sat_add" in kind else 128
                self.assertEqual(asm.count("YMMWORD PTR"), width // 8)
                self.assertEqual(asm.count("vpmovmskb"), 1)
                self.assertIn(f"add    r8,{width:#x}", asm)
                arg = (
                    "reg rcx"
                    if kind == "clamped_sat_add"
                    else ("imm 0" if kind in ("and", "min") else "imm 4294967295")
                )
                mutate(
                    out, "absorber", f"mov rax ({arg})", "mov rax (imm 123)", "check"
                )
                mutate(out, "mask", "test r10 r10", "test r8 r8", "check")
                if "sat_add" in kind:
                    mutate(
                        out,
                        "vector",
                        "vpadd size32 1 5 (vreg 2)",
                        "vpsub size32 1 5 (vreg 2)",
                        "blocks",
                    )
                else:
                    mutate(
                        out, "stride", "add r8 (imm 128)", "add r8 (imm 96)", "blocks"
                    )
                    inst = {"min": "vpminu", "and": "vand", "or": "vor"}[kind]
                    mutate(
                        out,
                        "vector",
                        f"{inst} size32 1 1 (vreg 3)",
                        f"{inst} size32 1 1 (vreg 1)",
                        "blocks",
                    )
                corrupt_elf(out, symbol, found)
                benchmark(out)


if __name__ == "__main__":
    unittest.main()

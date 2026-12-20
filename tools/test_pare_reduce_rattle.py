"""Run the full dual-check, negative controls and pinned benchmark for each fold."""

import json
import sys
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
                    inst = {
                        "min": "vpminu",
                        "max": "vpmaxu",
                        "and": "vand",
                        "or": "vor",
                    }[kind]
                    mutate(
                        out,
                        "vector",
                        f"{inst} size32 1 1 (vreg 3)",
                        f"{inst} size32 1 1 (vreg 1)",
                        "blocks",
                    )
                corrupt_elf(out, symbol, found)
                benchmark(out)


def verify_max():
    import pare_ood_rattle as ood

    upstream, root, _ = ood.arguments(["max"])
    out, found = reduce.synthesize("max", upstream, root / "max")
    asm = ood.disassemble(out, "pare_max")
    ood.disassemble(out, "native")
    if "vpmaxud" not in asm or asm.count("YMMWORD PTR") != 16:
        raise AssertionError("wrong max lowering")
    controls = [
        (
            "absorber",
            "check",
            f"narrow (mov rax (imm {reduce.MAX}))",
            "narrow (mov rax (imm 123))",
        ),
        ("mask", "check", "test r10 r10", "test r8 r8"),
        ("stride", "blocks", "add r8 (imm 128)", "add r8 (imm 96)"),
        (
            "vector",
            "blocks",
            "vpmaxu size32 1 1 (vreg 3)",
            "vpminu size32 1 1 (vreg 3)",
        ),
        ("horizontal", "finish", "narrow (vpshufd 1 0 78)", "narrow (vpshufd 1 0 0)"),
        (
            "tail",
            "singles",
            "narrow (mov r11 (mem (indexed rdi r8 size32 0)))",
            "narrow (mov r11 (mem (indexed rdi r8 size32 4)))",
        ),
    ]
    ops = reduce.instructions("max", 0, reduce.MAX)
    path = out / "verification.json"
    meta = json.loads(path.read_text())
    meta["kernels"] = ["new", "proved"]
    meta["negative"] = ood.controls(out, "pare_max", found, ops, controls)
    log = ood.checks.checked(out, out / "bench.log", ["taskset", "-c", "8", "./bench"])
    if "differential=22625 passed" not in log or log.count("speedup=") != 4:
        raise AssertionError("incomplete max run")
    meta["bench"] = log.splitlines()
    path.write_text(json.dumps(meta, indent=2) + "\n")
    print(
        log,
        f"max: {len(meta['negative'])} mutations rejected by front end and both kernels",
    )


if __name__ == "__main__":
    if "--rattle" in sys.argv:
        verify_max()
    else:
        unittest.main()

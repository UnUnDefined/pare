#!/usr/bin/env python3
"""Full fusion suite. Set PARE_OUT to a fresh directory to keep all evidence together."""

import json
import re
import unittest
from unittest.mock import patch

import pare_fusion_rattle as fusion
from test_pare_series_rattle import (
    UPSTREAM,
    benchmark,
    corrupt_elf,
    disassemble,
    mutate,
    output,
)


def mutations(kind):
    """Each source mutation must fail the named semantic lemma before encoding."""
    if kind == fusion.PIPELINE:
        hi = f"narrow (mov r9 (imm {fusion.HI}))\n    ∷ narrow (cmp"
        return [
            (
                "constant",
                hi,
                hi.replace(str(fusion.HI), str(fusion.HI - 1)),
                "by_singles",
            ),
            ("op", "vpadd size32 2 2", "vpmull size32 2 2", "by_wide"),
            (
                "clamp",
                "vpminu size32 3 3 (vreg 6)",
                "vpminu size32 3 3 (vreg 5)",
                "by_wide",
            ),
            ("mask", "vxor size32 1 1 (vreg 7)", "vxor size32 1 1 (vreg 6)", "by_wide"),
        ]
    constant = (
        ("constant", "vpsrl size32 3 3 3", "vpsrl size32 3 3 4", "blocks")
        if fusion.SHIFTS[kind]
        else (
            "constant",
            "mov r11 (imm 4294967295)",
            "mov r11 (imm 4294967294)",
            "implements",
        )
    )
    return [
        constant,
        ("op", "vpadd size32 2 2 (vreg 8)", "vpmull size32 2 2 (vreg 8)", "blocks"),
        ("absorber", "mov rax (reg rcx)", "mov rax (imm 123)", "check"),
        ("mask", "vpermq 1 0 78", "vpermq 1 0 79", "horizontal_sum"),
    ]


def controls(kind, out, found):
    """The 'both' run short-circuits on failure in 'new'. Check 'proved' too."""
    cases = mutations(kind)
    names = [case[0] for case in cases] + ["elf-byte"]
    for mode, expected in [("both", "new"), ("proved", "proved")]:
        flags = [*fusion.shared.CORE_ARGS, "--kernel", mode]
        with patch.object(fusion.shared, "CORE_ARGS", flags):
            for case in cases:
                mutate(out, *case)
            # Flip a byte in a copy of the final ELF. Re-extract it with
            # kernel.py, then recheck the encoding theorem. Never execute it.
            corrupt_elf(out, "pare_" + kind, found)
        for name in names:
            log = out / f"{name}.antt-core.log"
            if f"kernel: {expected}" not in log.read_text():
                raise AssertionError(f"missing {expected} rejection for {name}")
            log.rename(out / f"{name}.antt-core-{expected}.log")
    return names


def vector_loops(asm):
    """Collect vector loop bodies using the branch destinations in objdump."""
    lines = {}
    bodies = []
    for line in asm.splitlines():
        match = re.match(r"\s*([0-9a-f]+):\s+(.*)", line)
        if not match:
            continue
        address, op = int(match[1], 16), match[2]
        lines[address] = op
        branch = re.match(r"j\w+\s+([0-9a-f]+)\s", op)
        if branch and (start := int(branch[1], 16)) < address:
            loop = "\n".join(lines[pc] for pc in lines if pc >= start)
            if "ymm" in loop:
                bodies.append(loop)
    return bodies


class FusionTest(unittest.TestCase):
    def test_input_contracts(self):
        for invalid in (-1, 2**32, False, 0.5):
            for hi, mask in ((invalid, 1), (1, invalid)):
                with self.assertRaises(ValueError):
                    fusion.pipeline_modules(UPSTREAM, hi, mask)

    def check_code(self, kind, out):
        asm = disassemble(out, "pare_" + kind)
        native = disassemble(out, "native")
        self.assertNotRegex(asm, r"\b(call|push|pop|rsp)\b")
        self.assertIn("vpmulld", asm)
        if kind == fusion.PIPELINE:
            baseline = vector_loops(native)
            for op in ("vpmulld", "vpminud", "vpxor"):
                self.assertTrue(any(op in body for body in baseline), op)
            self.assertFalse(
                any(
                    "vpminud" in body and ("vpmulld" in body or "vpxor" in body)
                    for body in baseline
                )
            )
            wide = vector_loops(asm)[0]
            for op in ("vpmulld", "vpaddd", "vpminud", "vxorps", "vmovups"):
                self.assertEqual(wide.count(op), 4)
            self.assertEqual(wide.count("YMMWORD PTR"), 12)
        else:
            self.assertIn("call", native)
            self.assertRegex(native, r"vmov\w+\s+YMMWORD PTR .*?,ymm")
            self.assertRegex(native, r"add\s+\w+,DWORD PTR")
            self.assertIn("cmovb", native)
            self.assertEqual(asm.count("YMMWORD PTR"), 4)
            self.assertEqual(asm.count("vpsrld"), 4 if fusion.SHIFTS[kind] else 0)
            self.assertNotRegex(
                asm, r"\b\w+\s+(?:[XY]MMWORD|DWORD|QWORD) PTR \[[^\]]+\],"
            )
            for op in ("vpermq", "vpaddq", "vmovq", "jae"):
                self.assertIn(op, asm)

    def test_linked_kernels(self):
        for kind in fusion.KINDS:
            with self.subTest(kind=kind):
                out, found = fusion.synthesize(kind, UPSTREAM, output(kind))
                self.check_code(kind, out)
                names = controls(kind, out, found)
                (out / "controls.json").write_text(json.dumps(names) + "\n")
                benchmark(out)
                results = (out / "results.txt").read_text()
                self.assertRegex(results, r"differential=[1-9]\d+ passed")
                for n in (1048576, 8388608):
                    self.assertEqual(
                        results.count(f"n={n} "), 1 if kind == fusion.PIPELINE else 4
                    )


if __name__ == "__main__":
    unittest.main()

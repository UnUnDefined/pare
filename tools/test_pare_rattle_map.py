#!/usr/bin/env python3
"""Verify `rattle_pare4` & `rattle_pare8` with BOTH AnTT checkers + negative mutation controls + write-only copy."""

from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pare_rattle_map as prm
import pare_superopt as ps
import proof
import verify

UPSTREAM = Path.home() / "rattle-lab" / "rattle"


class PareRattleMapTests(unittest.TestCase):
    def test_scaled_add_blend_and_write_only_pass_both_antt_checkers(self):
        cases = [
            ("scaled_add", ["add", "dst", ["mul", "src", "k"]], "rattle_pare4"),
            ("blend", ["or", ["and", "dst", ["xor", "k", 0xFFFF_FFFF]], ["and", "src", "k"]], "rattle_pare4"),
            ("stock_recon_write_only", "src", "rattle_pare4"),
            ("raise_floor_superopt", ["min", "k", ["max", "dst", "src"]], "rattle_pare8"),
        ]
        for name, expr, variant in cases:
            with self.subTest(kernel=name, variant=variant):
                code = prm.encode(UPSTREAM, expr, variant)
                self.assertGreater(len(code), 64)
                res = verify.replay(
                    UPSTREAM,
                    code,
                    True,
                    transform=lambda proj, e=expr, v=variant: prm.transform(proj, e, v),
                )
                self.assertTrue(res.get("checker_sha256") and res.get("core_sha256"), f"unexpected replay dict: {res}")
                print(f"PASS {name} ({variant}): {len(code)} bytes, both antt & antt-core admitted, axioms=none")

    def test_negative_mutations_fail_antt(self):
        expr = ["add", "dst", ["mul", "src", "k"]]
        code = prm.encode(UPSTREAM, expr, "rattle_pare4")

        # 1. Flip 1 byte of machine code -> Bridge.antt must fail!
        bad_code = bytes([code[0] ^ 1]) + code[1:]
        with self.assertRaises(Exception):
            verify.replay(
                UPSTREAM,
                bad_code,
                False,
                transform=lambda proj: prm.transform(proj, expr, "rattle_pare4"),
            )

        # 2. Mutate fast_s0 scalar threshold (cmp rsi 4 -> cmp rsi 5) -> Proof.antt must fail!
        def bad_fast_guard(proj):
            prm.transform(proj, expr, "rattle_pare4")
            p = proj / "src/assembly/specs/AddScaled.antt"
            p.write_text(p.read_text().replace("cmp rsi (imm 4)", "cmp rsi (imm 5)", 1))

        with self.assertRaises(Exception):
            verify.replay(UPSTREAM, code, False, transform=bad_fast_guard)


if __name__ == "__main__":
    unittest.main()

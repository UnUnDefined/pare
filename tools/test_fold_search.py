"""Regression tests for universal reduction-law discovery."""

import json
import unittest
from unittest.mock import patch

if __package__:
    from . import pare_fold_search as search
else:
    import pare_fold_search as search


MAX = (1 << 32) - 1
BALANCE = ["max", ["sat_sub", "acc", "elem"], "k"]
WRAPPING = ["max", ["sub", "acc", "elem"], "k"]


def evaluate(op, x, y):
    """Independent evaluator for replaying counterexamples."""
    return {
        "add": (x + y) & MAX,
        "sub": (x - y) & MAX,
        "mul": (x * y) & MAX,
        "sat_add": min(MAX, x + y),
        "sat_sub": max(0, x - y),
        "min": min(x, y),
        "max": max(x, y),
        "and": x & y,
        "or": x | y,
        "xor": x ^ y,
    }[op]


class DiscoveryTests(unittest.TestCase):
    def solve(self, step):
        result = search.discover(step, timeout_ms=12000)
        self.assertEqual(result, json.loads(json.dumps(result)))
        self.assertFalse(result["evidence"]["timed_out"])
        return result

    def test_nonassociative_step_has_an_associative_summary(self):
        result = self.solve(BALANCE)
        self.assertEqual((result["absorber"], result["merge"]), ("k", "sat_add"))
        proved = {
            (q["law"], q["candidate"], q["partition"])
            for q in result["evidence"]["queries"]
            if q["result"] == "unsat"
        }
        self.assertEqual(
            proved,
            {
                ("absorber", "k", "all"),
                ("merge", "sat_add", "carry"),
                ("merge", "sat_add", "no_carry"),
                ("associativity", "sat_add", "all"),
            },
        )

    def test_wrapping_variant_rejects_all_merges_with_real_witnesses(self):
        result = self.solve(WRAPPING)
        self.assertIsNone(result["absorber"])
        self.assertIsNone(result["merge"])

        def update(s, x, k):
            return max((s - x) & MAX, k)

        rejected = set()
        for q in result["evidence"]["queries"]:
            if q["result"] != "sat":
                continue
            case, candidate = q["counterexample"], q["candidate"]
            x, k = case["elem"], case["k"]
            if q["law"] == "absorber":
                state = k if candidate == "k" else candidate
                self.assertNotEqual(update(state, x, k), state)
            else:
                self.assertEqual(q["law"], "merge")
                rejected.add(candidate)
                state, y = case["acc"], case["next"]
                self.assertEqual(q["partition"] == "carry", x + y > MAX)
                self.assertNotEqual(
                    update(update(state, x, k), y, k),
                    update(state, evaluate(candidate, x, y), k),
                )
        self.assertEqual(rejected, set(search.OPS))

    def test_literal_stop_and_carry_split(self):
        result = self.solve(["min", ["sat_add", "acc", "elem"], 27])
        self.assertEqual((result["absorber"], result["merge"]), (27, "sat_add"))
        # A wrapping add would pass most small examples but fails on carry.
        add = next(
            q
            for q in result["evidence"]["queries"]
            if q["candidate"] == "add" and q["partition"] == "carry"
        )
        self.assertEqual(add["result"], "sat")
        self.assertGreater(add["counterexample"]["elem"] + add["counterexample"]["next"], MAX)

    def test_independent_laws(self):
        for step, absorber, merge in (
            (("sub", "acc", "elem"), None, "add"),
            (("or", "acc", "elem"), MAX, "or"),
            (("and", "acc", "elem"), 0, "and"),
            (("sat_sub", "acc", ("mul", 2, "elem")), 0, None),
        ):
            with self.subTest(step=step):
                result = self.solve(step)
                self.assertEqual((result["absorber"], result["merge"]), (absorber, merge))

    def test_nonabsorbing_timing_input(self):
        state, floor, charge = search.steady_input(BALANCE, "start", "k")
        self.assertNotEqual(state, floor)
        self.assertEqual(max(state - charge, floor), state)
        self.assertIsNone(search.steady_input(("min", "acc", "elem"), 0, 0))
        self.assertIsNone(search.steady_input(WRAPPING, "seed", None))

    def test_invalid_inputs(self):
        for step in (
            True,
            -1,
            MAX + 1,
            [],
            ["add", "acc"],
            ["bad", "acc", "elem"],
            ["xor", "next", "elem"],
            ["xor", "k\0", "elem"],
        ):
            with self.subTest(step=step), self.assertRaises(ValueError):
                search.discover(step)
        for budget in (-1, True, 0.5):
            with self.subTest(budget=budget), self.assertRaises(ValueError):
                search.discover(BALANCE, timeout_ms=budget)

    def test_zero_budget(self):
        with patch.object(search.z3, "SolverFor") as solver:
            result = search.discover(BALANCE, timeout_ms=0)
            solver.assert_not_called()
        self.assertTrue(result["evidence"]["timed_out"])
        self.assertIsNone(result["absorber"])
        self.assertIsNone(result["merge"])

    def test_partial_proof_never_admits_merge(self):
        # Simulate a timeout on the no-carry branch, then on associativity.
        for success_count in (2, 3):
            with patch.object(search.z3, "SolverFor") as solver:
                solver.return_value.check.side_effect = [search.z3.unsat] * success_count + [
                    search.z3.unknown
                ]
                solver.return_value.reason_unknown.return_value = "timeout"
                result = search.discover(["add", "acc", "elem"])
                self.assertIsNone(result["merge"])
                self.assertTrue(result["evidence"]["timed_out"])
                self.assertEqual(result["evidence"]["queries"][-1]["result"], "unknown")


if __name__ == "__main__":
    unittest.main()

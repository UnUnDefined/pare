"""Pare v2 wire compatibility, discovery and fail-closed regression tests."""

from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from statistics import median
import sys
from time import perf_counter_ns
import timeit
import unittest
from unittest.mock import patch

import z3

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pare_discover_v2 as discover
from pare_discover_v2 import (
    Transition,
    discover_absorber,
    discover_affine_or_matrix_recurrence,
    discover_associativity,
)
from pare_ir_v2 import (
    CertificateScope,
    LoopIR,
    Map,
    Op,
    Param,
    Pipeline,
    Recurrence,
    Reduce,
    Role,
    Scalar,
    Scan,
    Search,
    State,
    VerifiedIndex,
    canonical_json,
    fingerprint_ir,
    from_json,
)


def fib(n="n", x="a", y="b"):
    states = (State(x, 0, y), State(y, 1, ("add", x, y)))
    return LoopIR(Scalar.U32, (Param(n, Role.VALUE),), Recurrence(n, states, x))


def prefix(dst="dst", acc="acc"):
    step = (Op.ADD, acc, dst)
    return LoopIR(Scalar.U32, (Param(dst, Role.MUT),), Scan(dst, acc, 0, step))


def examples(d="dst", s="src", k="key", a="acc"):
    params = (Param(d, Role.MUT), Param(s, Role.SLICE), Param(k, Role.VALUE))
    scale = Map(d, ("add", d, ("mul", k, s)))
    scan = Scan(d, a, 0, ("add", a, d))
    fold = Reduce(a, k, ("min", a, d))
    search = Search(("uge", d, k))
    return [
        LoopIR(Scalar.U32, params, body)
        for body in (scale, scan, fold, search, Pipeline((scale, scan, fold)))
    ] + [fib(k, a, d)]


def fixture_index():
    scope = CertificateScope(
        "rattle", "x86_64-linux", "sysv", frozenset({"avx2"}), sha256(b"fixture").hexdigest()
    )
    index = VerifiedIndex(scope)
    for i, node in enumerate(examples()):
        code = bytes([i]) * 256
        index.register(
            node, code,
            expected_ir_sha256=fingerprint_ir(node),
            expected_code_sha256=sha256(code).hexdigest(),
        )
    return index


def benchmark():
    """Per-call timings on alpha-renamed models. No proof checking or I/O."""
    index = fixture_index()
    print("family,operation,median_us,p99_us")
    for i, node in enumerate(examples("out", "in", "k", "total")):
        if index.lookup(node) != bytes([i]) * 256:
            raise ValueError("fixture miss")
        for run in (fingerprint_ir, index.lookup):
            for _ in range(256):
                run(node)
            samples = []
            for _ in range(10_000):
                start = perf_counter_ns()
                run(node)
                samples.append(perf_counter_ns() - start)
            samples.sort()
            print(f"{type(node.body).__name__},{run.__name__},"
                  f"{median(samples) / 1000:.3f},{samples[9899] / 1000:.3f}")


class LoopIRTests(unittest.TestCase):
    def test_wire_fixtures(self):
        self.assertEqual(
            canonical_json(fib()),
            '[2,"u32",["value"],["recurrence","v0",[[0,"v2"],[1,["add","v1","v2"]]],"v1",false]]',
        )
        self.assertEqual(
            fingerprint_ir(fib()),
            "d7be00ad81e8cfa1e99388541e91a3e71813331456b117b360f93b0f24858696",
        )
        self.assertEqual(
            canonical_json(prefix()),
            '[2,"u32",["mut"],["scan","v0",0,["add","v1","v0"],true]]',
        )

    def test_all_widths_all_families_renamed_and_round_tripped(self):
        original = examples()
        renamed = examples("v2", "v0", "v1", "v3")
        for left, right in zip(original, renamed, strict=True):
            for ty in Scalar:
                a, b = replace(left, scalar=ty), replace(right, scalar=ty)
                self.assertEqual(fingerprint_ir(a), fingerprint_ir(b))
                self.assertEqual(canonical_json(from_json(canonical_json(a))), canonical_json(a))
        self.assertEqual(fingerprint_ir(prefix()), fingerprint_ir(prefix("β", "κ")))

    def test_semantic_distinctions_survive_alpha_renaming(self):
        scale, scan, fold, search, pipeline, _ = examples()
        rec = fib()
        nodes = [
            scale, scan, fold, search, pipeline, rec,
            replace(scale, scalar=Scalar.U64),
            replace(scale, params=tuple(reversed(scale.params))),
            replace(scale, body=Map("dst", ("add", "src", ("mul", "key", "dst")))),
            replace(scan, body=replace(scan.body, inclusive=False)),
            replace(scan, body=replace(scan.body, init=1)),
            replace(scan, body=replace(scan.body, step=("add", "dst", "dst"))),
            replace(pipeline, body=Pipeline((scan.body, scale.body, fold.body))),
            replace(rec, body=replace(rec.body, result="b")),
            replace(rec, body=replace(rec.body, count=12)),
            replace(rec, body=replace(rec.body, states=tuple(reversed(rec.body.states)))),
        ]
        self.assertEqual(len({fingerprint_ir(n) for n in nodes}), len(nodes))

    def test_wrapping_add_alone_cannot_identify_either_certificate(self):
        # Both variants have the same signatures and wrapping_add token as
        # certified kernels. Their states, writes and results are different.
        count_ones = replace(fib(), body=Recurrence(
            "n", (State("s", 0, ("add", "s", 1)),), "s"
        ))
        plus_one = replace(prefix(), body=Map("dst", ("add", "dst", 1)))
        scope = CertificateScope(
            "rattle", "x86_64-unknown-linux-gnu", "sysv", frozenset({"avx2"}),
            sha256(b"fixture").hexdigest(),
        )
        index = VerifiedIndex(scope)
        for model, code in ((fib(), b"fib"), (prefix(), b"prefix")):
            index.register(
                model, code, expected_ir_sha256=fingerprint_ir(model),
                expected_code_sha256=sha256(code).hexdigest(),
            )
        self.assertEqual(index.lookup(fib("count", "x", "y")), b"fib")
        self.assertEqual(index.lookup(prefix("data", "sum")), b"prefix")
        self.assertIsNone(index.lookup(count_ones))
        self.assertIsNone(index.lookup(plus_one))

    def test_indexed_series_and_full_width_literal(self):
        states = (State("s", (1 << 64) - 1, ("add", "s", "i")),)
        series = LoopIR(Scalar.U64, (), Recurrence(256, states, "s", "i"))
        self.assertEqual(canonical_json(from_json(canonical_json(series))), canonical_json(series))
        with self.assertRaises(ValueError):
            fingerprint_ir(replace(series, body=replace(series.body, result="i")))

    def test_invalid_nodes_fail_before_cache_lookup(self):
        scale, scan, fold, _, _, _ = examples()
        rec = fib()
        bad = [
            replace(scale, params=scale.params + (scale.params[0],)),
            replace(scale, body=Map("src", "dst")),
            replace(scan, body=replace(scan.body, acc="key")),
            replace(scan, body=replace(scan.body, inclusive=1)),
            replace(scan, body=replace(scan.body, init="dst")),
            replace(fold, body=Pipeline((fold.body, scale.body))),
            replace(fold, body=Pipeline((fold.body,))),
            replace(rec, body=replace(rec.body, states=())),
            replace(rec, body=replace(rec.body, count="a")),
            replace(rec, body=replace(rec.body, index="b")),
        ]
        for value in (True, -1, 1 << 32, "acc", ("unknown", 0, 1), ("add", 0)):
            bad.append(replace(scale, body=Map("dst", value)))
        for node in bad:
            with self.subTest(node=node), self.assertRaises(ValueError):
                fingerprint_ir(node)

    def test_wire_version_and_normal_form(self):
        s = canonical_json(prefix())
        for invalid in (" " + s, s.replace("[2,", "[1,"), s.replace("v1", "v2")):
            with self.assertRaises(ValueError):
                from_json(invalid)

    def test_renamed_cache_hits_and_timing(self):
        index = fixture_index()
        scope = index.scope
        renamed = examples("out", "in", "k", "total")
        for i, node in enumerate(renamed):
            self.assertEqual(index.lookup(node), bytes([i]) * 256)
            for changed in (
                replace(scope, backend="kraken"),
                replace(scope, abi="win64"),
                replace(scope, features=frozenset()),
                replace(scope, manifest_sha256=sha256(b"other").hexdigest()),
            ):
                self.assertNotEqual(changed.key(node), scope.key(node))

        # Recompute every time, even when the same Python object is passed.
        def per_call(fn):
            return median(timeit.repeat(fn, number=250, repeat=5)) / 250

        node = renamed[4]  # Three-pass pipeline, including two local scopes.
        self.assertLess(per_call(lambda: fingerprint_ir(node)), 0.0001)
        self.assertLess(per_call(lambda: index.lookup(node)), 0.001)

    def test_manifest_binding_and_corruption(self):
        def digest(code):
            return sha256(code).hexdigest()

        scope = CertificateScope("rattle", "x86_64", "sysv", frozenset(), digest(b"test"))
        index = VerifiedIndex(scope)
        expected = dict(expected_ir_sha256=fingerprint_ir(fib()), expected_code_sha256=digest(b"A"))
        self.assertIsNone(index.lookup(fib()))
        with self.assertRaises(ValueError):
            index.register(fib(), b"B", **expected)
        with self.assertRaises(ValueError):
            index.register(prefix(), b"A", **expected)
        self.assertIsNone(index.lookup(fib()))
        index.register(fib(), b"A", **expected)
        with self.assertRaises(ValueError):
            index.register(fib(), b"B", expected_ir_sha256=fingerprint_ir(fib()),
                           expected_code_sha256=digest(b"B"))
        self.assertEqual(index.lookup(fib("count", "lo", "hi")), b"A")
        self.assertIsNone(index.lookup(prefix()))
        key = scope.key(fib())
        index._entries[key] = replace(index._entries[key], code=b"B")
        with self.assertRaises(ValueError):
            index.lookup(fib())


class DiscoveryTests(unittest.TestCase):
    def test_unsigned_semantics(self):
        for ty in Scalar:
            bits = ty.bits
            top = (1 << bits) - 1
            for expr, expected in (
                (("sat_sub", 0, 1), 0),
                (("sat_add", top, 2), top),
                (("shr", top, bits + 1), top >> 1),
                (("shl", top, bits), top),
                (("uge", top, 1), 1),
                (("eq", 0, top), 0),
            ):
                value = z3.simplify(discover._lower(expr, bits)).as_long()
                self.assertEqual(value, expected)

    def test_absorbers_across_widths(self):
        for ty in Scalar:
            bits = ty.bits
            top = (1 << bits) - 1
            for op, value in (
                ("mul", 0), ("and", 0), ("min", 0),
                ("or", top), ("max", top), ("sat_add", top),
                ("add", None), ("xor", None),
            ):
                with self.subTest(op=op, bits=bits):
                    self.assertEqual(discover_absorber([op, "s", "x"], "s", "x", bits), value)

    def test_clamped_saturation(self):
        for cap in (0, 731, 1 << 31, "budget"):
            step = ("min", ("sat_add", "s", "x"), cap)
            self.assertEqual(discover_absorber(step, "s", "x", 32), cap)

    def test_arbitrary_z3_terms_and_counterexample_refinement(self):
        a, b = z3.BitVecs("a b", 32)
        # Conjugating AND by XOR produces a nontrivial literal fixed point.
        k = 0x5A634A2C
        self.assertEqual(discover_absorber(((a ^ k) & (b ^ k)) ^ k, a, b, 32), k)
        # Both synthesis seeds look like identities, but x=1 refutes every z.
        self.assertIsNone(discover_absorber(a + b * (b + 1), a, b, 32))
        self.assertIsNone(discover_absorber(a + z3.BitVec("key", 32), a, b, 32))

    def test_associativity(self):
        for op in ("add", "and", "or", "xor", "min", "max", "mul", "sat_add"):
            with self.subTest(op=op):
                self.assertTrue(discover_associativity((op, "a", "b"), "a", "b", "c", 32))
        a, b, c, k = z3.BitVecs("a b c k", 64)
        self.assertTrue(discover_associativity(a + b + k, a, b, c, 64))
        self.assertFalse(discover_associativity(a - b, a, b, c, 64))
        self.assertFalse(discover_associativity(a + 2 * b, a, b, c, 64))

    def test_affine_and_general_matrix(self):
        infer = discover_affine_or_matrix_recurrence
        self.assertEqual(
            infer({"x": ("sub", ("mul", "x", 5), 1)}, 8),
            Transition(((5,),), (255,)),
        )
        x, y, p, q = z3.BitVecs("x y p q", 32)
        symbolic = infer({x: p * x + q}, 32)
        self.assertTrue(symbolic.matrix[0][0].eq(p))
        self.assertTrue(symbolic.bias[0].eq(q))
        self.assertEqual(
            infer({x: x * 4 + y * 7, y: x - 2 * y}, 32),
            Transition(((4, 7), (1, 0xFFFF_FFFE)), (0, 0)),
        )

    def test_discover_from_the_two_kernel_models(self):
        model = fib()
        steps = {s.name: s.step for s in model.body.states}
        self.assertEqual(
            discover_affine_or_matrix_recurrence(steps, model.scalar.bits),
            Transition(((0, 1), (1, 1)), (0, 0)),
        )
        scan = prefix().body
        self.assertTrue(discover_associativity(scan.step, scan.acc, scan.dst, "c", 32))

    def test_non_linear_or_translated_pair_is_rejected(self):
        x, y = z3.BitVecs("x y", 16)
        for step in ({x: x * x}, {x: y, y: x + y + x * y}, {x: x + 1, y: y}):
            self.assertIsNone(discover_affine_or_matrix_recurrence(step, 16))

    def test_malformed_solver_inputs_and_capture(self):
        for expr in (
            True, -1, 1 << 32, ("bad", 0, 0), z3.BitVec("a", 64),
            "a\0other", z3.BitVec(1, 32), z3.ZeroExt(16, z3.BitVec("x", 16)),
        ):
            with self.assertRaises(ValueError):
                discover_absorber(expr, "a", "b", 32)
        with self.assertRaises(ValueError):
            discover_associativity(("add", "a", "c"), "a", "b", "c", 32)
        with self.assertRaises(ValueError):
            discover_absorber("a", "a", "a", 32)
        with self.assertRaises(ValueError):
            discover_absorber("a", "a", "b", 24)
        with self.assertRaises(ValueError):
            discover_affine_or_matrix_recurrence({"a": 1, "b": 2, "c": 3}, 8)

    def test_unknown_is_never_a_proof(self):
        with patch.object(discover, "MAX_ROUNDS", 1):
            a, b = z3.BitVecs("a b", 8)
            with self.assertRaises(discover.Inconclusive):
                discover_absorber(a + b * (b + 1), a, b, 8)
        with patch.object(z3.Solver, "check", return_value=z3.unknown):
            with self.assertRaises(discover.Inconclusive):
                discover_associativity(("add", "a", "b"), "a", "b", "c", 32)
            with self.assertRaises(discover.Inconclusive):
                discover_absorber(("mul", "a", "b"), "a", "b", 32)
            with self.assertRaises(discover.Inconclusive):
                discover_affine_or_matrix_recurrence({"a": "a"}, 8)


if __name__ == "__main__":
    if sys.argv[1:] == ["--bench"]:
        benchmark()
    else:
        unittest.main()

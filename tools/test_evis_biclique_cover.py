#!/usr/bin/env python3
"""Formal soundness, fallback, kill-switch, and fork-safety tests for SAT biclique
byte-class synthesis in `tools/pare_contract/isa_cover.py`.

Run:
    EVIS_NO_PROOF_CACHE=1 /home/micah/envs/simd-bridge/bin/python -B tools/evis_slot.py --slots 2 -- \
        /home/micah/envs/simd-bridge/bin/python -B tools/test_evis_biclique_cover.py -v
"""

from __future__ import annotations

import ast
import ctypes
import os
from pathlib import Path
import random
import sys
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

from pare_contract import isa_cover, laws, proof_cache, region as regions, schema, solvers  # noqa: E402


def _bitmask_of(chars) -> int:
    m = 0
    for b in chars:
        m |= 1 << int(b)
    return m


def _table_of(chars, hit: int = 1) -> list[int]:
    return [hit if b in chars else 0 for b in range(256)]


def _distinct_nonempty_rows(chars) -> int:
    return len({sum(1 << lo for lo in range(16) if ((hi << 4) | lo) in chars) for hi in range(16)} - {0})


def _distinct_nonempty_cols(chars) -> int:
    return len({sum(1 << hi for hi in range(16) if ((hi << 4) | lo) in chars) for lo in range(16)} - {0})


def _latin1_ident_10rows() -> set[int]:
    upper = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    lower = "abcdefghijklmnopqrstuvwxyz"
    digits = "0123456789"
    base = {ord(c) for c in (upper + lower + digits + "_~!@$%^&*+=<>.?/-")}
    return (
        base
        | (set(range(0xA1, 0xB0)) - {0xAD})
        | {0xB5, 0xBA}
        | set(range(0xC0, 0xD0))
        | (set(range(0xD0, 0xE0)) - {0xD7})
        | (set(range(0xF0, 0x100)) - {0xF7})
    )


def _cp1252_token_10rows() -> set[int]:
    upper = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    lower = "abcdefghijklmnopqrstuvwxyz"
    digits = "0123456789"
    base = {ord(c) for c in ("!#$%&'*+-.^_`|~" + digits + upper + lower)}
    return (
        base
        | {0x80, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89, 0x8A, 0x8B, 0x8C, 0x8E}
        | {0x91, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9A, 0x9B, 0x9C, 0x9E, 0x9F}
        | (set(range(0xA1, 0xB0)) - {0xAD})
        | (set(range(0xC0, 0x100)) - {0xD7, 0xF7})
    )


def _synthetic_rank_k_charset(seed: int, rank_k: int, min_rows: int = 12, min_cols: int = 12) -> set[int]:
    """Construct a deterministic 256-byte charset of boolean rank <= rank_k with >= min_rows distinct rows."""
    rng = random.Random(seed)
    mask_k = (1 << rank_k) - 1
    for _ in range(2000):
        lo = [rng.randint(1, mask_k) for _ in range(16)]
        hi = [rng.randint(1, mask_k) for _ in range(16)]
        chars = {b for b in range(256) if (lo[b & 15] & hi[b >> 4]) != 0}
        if 0 < len(chars) < 256 and _distinct_nonempty_rows(chars) >= min_rows and _distinct_nonempty_cols(chars) >= min_cols:
            return chars
    raise AssertionError(f"failed to generate synthetic rank-{rank_k} charset")


def _make_lut_contract(chars: set[int], hit: int = 1, as_bool: bool = True) -> dict:
    """Build a minimal schema-valid acyclic RegionContract implementing `b in chars` via a 256-byte constant LUT."""
    lut_bytes = bytes(hit if b in chars else 0 for b in range(256)).hex()
    # nodes:
    #   0: const 1 (w=1) [always-true guard]
    #   1: arg b (w=8, x=0)
    #   2: zext b -> i64 (w=64) [table offset]
    #   3: global ptr (w=64, x=0)
    #   4: add ptr + offset (w=64)
    #   5: load byte from lut (w=8, x=0)
    #   if as_bool:
    #     6: const 0 (w=8)
    #     7: ne(node5, 0) (w=1) -> return node 7
    #   else:
    #     return node 5 (w=8)
    nodes = [
        {"op": "const", "w": 1, "v": "1"},
        {"op": "arg", "w": 8, "x": 0},
        {"op": "zext", "w": 64, "a": [1]},
        {"op": "global", "w": 64, "x": 0},
        {"op": "add", "w": 64, "a": [3, 2]},
        {"op": "load", "w": 8, "x": 0},
    ]
    if as_bool:
        nodes.append({"op": "const", "w": 8, "v": "0"})
        nodes.append({"op": "ne", "w": 1, "a": [5, 6]})
        ret_node = 7
    else:
        ret_node = 5

    name = f"test_charset_{'bool' if as_bool else 'hit'}"
    args = [{
        "w": 8,
        "ptr": False,
        "dereferenceable": 0,
        "dereferenceable_or_null": 0,
        "can_be_freed": False,
        "align": 1,
        "noalias": False,
        "nonnull": False,
        "readonly": True,
        "writeonly": False,
        "noundef": True,
    }]
    c = {
        "schema": schema.REGION,
        "kind": "acyclic_function",
        "contract_complete": True,
        "region_mode": "full",
        "has_fallback_exit": False,
        "metadata": {
            "module": "test_biclique",
            "function": name,
            "demangled": name,
            "region_id": f"{name}#fn",
            "hook": "optimizer_early",
            "opt_level": "3",
            "optsize": False,
            "header": "#0",
            "header_block": 0,
            "blocks": 1,
            "instructions": 2,
            "inlined_inner_loops": [],
            "inlined_calls": [],
            "has_undef": False,
            "undef_decides": False,
            "has_float": False,
            "locs": [],
        },
        "args": args,
        "objects": [],
        "globals": [
            {
                "name": "LUT_256",
                "size": 256,
                "immutable": True,
                "global_mutable": False,
                "interposable": False,
                "externally_initialized": False,
                "thread_local": False,
                "definitive_initializer": True,
                "bytes": lut_bytes,
            },
        ],
        "body": {
            "no_poison_facts": [],
            "assumes": [],
            "entry_conditions": [],
            "opaque": [],
            "nodes": nodes,
        },
        "effects": [
            {
                "kind": "load",
                "ord": 0,
                "block": 0,
                "inst": 0,
                "guard": 0,
                "addr": 4,
                "value": 5,
                "bytes": 1,
                "volatile": False,
                "atomic": False,
                "object": -1,
                "global": 0,
                "object_offset": 2,
            },
        ],
        "exits": [
            {
                "from_block": 0,
                "to_block": None,
                "target_kind": "return",
                "cond": 0,
                "ord": 1,
                "effects_before": [0],
                "values": [ret_node],
            },
        ],
        "returns": [0],
        "accounting": {
            "instructions": 2,
            "roles": [
                ["load", "load", 5],
                ["ret", "return", ret_node],
            ],
        },
        "function": {
            "complete": True,
            "enter": None,
            "args": args,
            "effects": [],
            "ends": [{"kind": "return", "guard": 0, "values": [ret_node]}],
        },
        "footprint": {
            "ranges": [
                {
                    "kind": "lut",
                    "extent_proved": True,
                    "is_affine": False,
                    "offset_lo": 0,
                    "offset_hi": 256,
                },
            ],
            "dependences": [],
        },
        "unaccounted": [],
    }
    return schema.validate(c)


class TestBicliqueCover(unittest.TestCase):
    def setUp(self) -> None:
        isa_cover._BICLIQUE_CACHE.clear()
        isa_cover._known.clear()

    @classmethod
    def tearDownClass(cls) -> None:
        isa_cover.close_biclique_solver()

    def test_01_static_purity_and_proof_cache_isolation(self) -> None:
        """isa_cover.py respects pare_contract purity rules (no subprocess, re, .ll, importlib) and stays out of gate."""
        src = (TOOLS / "pare_contract/isa_cover.py").read_text(encoding="utf-8")
        self.assertNotIn(".ll", src.replace(".llvm", ""))
        self.assertNotIn("subprocess", src)
        tree = ast.parse(src)
        imports = [n for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom))]
        names = {a.name.split(".")[0] for n in imports for a in n.names} | {
            n.module for n in imports if isinstance(n, ast.ImportFrom) and n.module
        }
        self.assertFalse(names & {"re", "regex", "fnmatch", "importlib", "runpy", "pkgutil"}, names)
        gate_files = set(proof_cache.reach("hacks.gate", never=("claims.gate", "proof_cache.*"))[0])
        self.assertNotIn("isa_cover", gate_files)

    def test_02_fast_path_le8_rows_unchanged_zero_sat_calls(self) -> None:
        """Charsets with <= 8 distinct non-empty rows stay on the 0.01ms deterministic path and never invoke SAT."""
        charsets = {
            "hex_digit": {ord(c) for c in "0123456789ABCDEFabcdef"},
            "json_structural": {ord(c) for c in "{}[]:,\"\\\t\n\r "},
            "http_tchar": {ord(c) for c in "!#$%&'*+-.^_`|~0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"},
            "smt2_structural": {ord(c) for c in "();|\"\t\n\x0c\r "},
        }
        with mock.patch.object(isa_cover, "synthesize_biclique_pair", side_effect=AssertionError("SAT called on <=8 rows!")):
            for name, chars in charsets.items():
                with self.subTest(name=name):
                    self.assertLessEqual(_distinct_nonempty_rows(chars), 8)
                    tbl = _table_of(chars)
                    out_on = list(isa_cover._class_test(tbl, test=True))
                    with mock.patch.dict(os.environ, {"EVIS_SAT_BICLIQUE": "0"}):
                        out_off = list(isa_cover._class_test(tbl, test=True))
                    self.assertEqual(len(out_on), 1)
                    self.assertEqual(out_on, out_off)
                    op, params = out_on[0]
                    self.assertEqual(op, "pshufb_pair")
                    self.assertTrue(params["test"])
                    self.assertTrue(isa_cover.verify_biclique_concrete(_bitmask_of(chars), params["low"], params["high"]))

    def test_03_gt8_rows_rank_le8_real_and_synthetic_unlocked(self) -> None:
        """SAT biclique unlocks 9..16-row rank-<=8 charsets (latin1, cp1252, synthetic 12-row rank 7/8, crown_16)."""
        cases = [
            ("latin1_ident_10rows", _latin1_ident_10rows()),
            ("cp1252_token_10rows", _cp1252_token_10rows()),
            ("synth_12row_rank7", _synthetic_rank_k_charset(seed=107, rank_k=7, min_rows=12, min_cols=12)),
            ("synth_12row_rank8", _synthetic_rank_k_charset(seed=208, rank_k=8, min_rows=12, min_cols=12)),
            ("crown_16_rank6", {(r << 4) | c for r in range(16) for c in range(16) if r != c}),
        ]
        for name, chars in cases:
            with self.subTest(name=name):
                self.assertGreater(_distinct_nonempty_rows(chars), 8)
                bm = _bitmask_of(chars)
                # Test both test=True (w=1) and hit=0x55 (w=8) paths in _class_test
                for mode_kwargs, tbl in (
                    ({"test": True}, _table_of(chars, hit=1)),
                    ({"hit": 0x55}, _table_of(chars, hit=0x55)),
                ):
                    with mock.patch.dict(os.environ, {"EVIS_SAT_BICLIQUE": "auto"}):
                        out = list(isa_cover._class_test(tbl, **mode_kwargs))
                    self.assertEqual(len(out), 1, f"{name} ({mode_kwargs}) failed to synthesize")
                    op, params = out[0]
                    self.assertEqual(op, "pshufb_pair")
                    low, high = params["low"], params["high"]
                    self.assertTrue(isa_cover.verify_biclique_concrete(bm, low, high))
                    status, verdicts = isa_cover.verify_biclique_smt2_dual(bm, low, high)
                    self.assertEqual(status, "unsat", verdicts)
                    self.assertGreaterEqual(sum(1 for v in verdicts.values() if v == "unsat"), 2, verdicts)

    def test_04_end_to_end_region_contract_and_formal_gate(self) -> None:
        """ISACover().propose_all unlocks a >8-row LUT RegionContract and passes full laws.check(..., sure=True)."""
        for name, chars, as_bool, hit in (
            ("latin1_bool", _latin1_ident_10rows(), True, 1),
            ("cp1252_hit", _cp1252_token_10rows(), False, 0x2A),
        ):
            with self.subTest(name=name):
                c = _make_lut_contract(chars, hit=hit, as_bool=as_bool)
                reg = regions.RegionContract(c)
                ic = isa_cover.ISACover()

                with mock.patch.dict(os.environ, {"EVIS_SAT_BICLIQUE": "0"}):
                    base = ic.propose_all(reg)
                self.assertEqual(base, [], f"expected no pshufb_pair when kill-switch=0, got {base}")

                with mock.patch.dict(os.environ, {"EVIS_SAT_BICLIQUE": "auto"}):
                    found = ic.propose_all(reg)
                self.assertEqual(len(found), 1, f"expected 1 Cover, got {found}")
                claim = found[0].claim
                self.assertEqual(claim.op, "pshufb_pair")
                if as_bool:
                    self.assertTrue(claim.params.get("test"))
                else:
                    self.assertEqual(claim.params.get("hit"), hit)

                # Full RegionContract formal proof gate (Bitwuzla + Z3 in pare_contract/laws.py)
                proof = laws.check(c, claim, sure=True)
                self.assertTrue(proof.ok, f"laws.check failed: {proof.reason}")
                self.assertEqual(proof.summary["instruction"], "pshufb_pair")

    def test_05_unrealizable_rank_ge9_returns_none(self) -> None:
        """Provably unrealizable rank->=9 charsets cleanly return None (both fast fooling-set bound and SAT UNSAT)."""
        unrealizable = {
            "diag_9_rank9": {(i << 4) | i for i in range(9)},
            "diag_16_rank16": {(i << 4) | i for i in range(16)},
            "upper_tri_9_rank9": {(r << 4) | c for r in range(9) for c in range(9) if r <= c},
            "random_50pct": {b for b in range(256) if random.Random(1337).random() < 0.5},
        }
        # Re-seed random_50pct cleanly (generator above created fresh RNG per b!)
        rng = random.Random(1337)
        unrealizable["random_50pct"] = {b for b in range(256) if rng.random() < 0.5}

        for name, chars in unrealizable.items():
            with self.subTest(name=name):
                bm = _bitmask_of(chars)
                self.assertIsNone(isa_cover.synthesize_biclique_pair(bm))
                self.assertEqual(list(isa_cover._class_test(_table_of(chars), test=True)), [])

        # Also directly verify SAT encoding itself (without fooling-set shortcut) proves UNSAT on diag_9 in both solvers!
        diag9_bm = _bitmask_of(unrealizable["diag_9_rank9"])
        smt2, *_ = isa_cover.build_biclique_synth_smt2(diag9_bm, allow_fooling_shortcut=False)
        self.assertIsNotNone(smt2)
        lee_st, _ = isa_cover._solve_lee_qfbv(smt2, timeout_ms=2000, want_model=False)
        bz_st, _ = isa_cover._solve_bitwuzla_qfbv(isa_cover._strip_check_sat(smt2), timeout_ms=2000, want_model=False)
        self.assertEqual(bz_st, "unsat")
        if lee_st != "unavailable":
            self.assertEqual(lee_st, "unsat")

    def test_06_dual_solver_negative_mutants_and_soundness_alarm(self) -> None:
        """1-bit flipped negative mutants MUST be rejected ('sat' in BOTH solvers) and solver disagreements MUST raise."""
        chars = _latin1_ident_10rows()
        bm = _bitmask_of(chars)
        pair = isa_cover.synthesize_biclique_pair(bm)
        self.assertIsNotNone(pair)
        low, high = pair

        # Positive proof: dual UNSAT
        st, vd = isa_cover.verify_biclique_smt2_dual(bm, low, high)
        self.assertEqual(st, "unsat", vd)

        # Negative mutant 1: clear matching bits in low[b&15] for a member byte b -> drops b from S
        sample_in = next(iter(chars))
        bad_low = list(low)
        bad_low[sample_in & 15] &= (~high[sample_in >> 4]) & 0xFF
        self.assertFalse(isa_cover.verify_biclique_concrete(bm, bad_low, high))
        mst1, mvd1 = isa_cover.verify_biclique_smt2_dual(bm, bad_low, high)
        self.assertEqual(mst1, "sat", mvd1)
        self.assertGreaterEqual(sum(1 for v in mvd1.values() if v == "sat"), 2, mvd1)

        # Negative mutant 2: flip 1 bit in high[b>>4] to force a false positive on a non-member byte
        sample_out = next(b for b in range(256) if b not in chars and low[b & 15] != 0)
        bad_high = list(high)
        bit_to_set = low[sample_out & 15] & -low[sample_out & 15]  # lowest set bit in low[lo]
        bad_high[sample_out >> 4] |= bit_to_set
        self.assertFalse(isa_cover.verify_biclique_concrete(bm, low, bad_high))
        mst2, mvd2 = isa_cover.verify_biclique_smt2_dual(bm, low, bad_high)
        self.assertEqual(mst2, "sat", mvd2)
        self.assertGreaterEqual(sum(1 for v in mvd2.values() if v == "sat"), 2, mvd2)

        # Soundness alarm: if two independent solvers ever disagree (unsat vs sat), MUST raise RuntimeError
        with mock.patch.object(isa_cover, "_solve_lee_qfbv", return_value=("unsat", {})), \
             mock.patch.object(isa_cover, "_solve_bitwuzla_qfbv", return_value=("sat", {})):
            with self.assertRaisesRegex(RuntimeError, "soundness alarm"):
                isa_cover.verify_biclique_smt2_dual(bm, low, high)

    def test_07_bitwuzla_fallback_and_z3_second_solver(self) -> None:
        """When pare-bv-sat is unavailable, Step 1 falls back to Bitwuzla and Step 2 dual-verifies via Bitwuzla + Z3."""
        chars = _cp1252_token_10rows()
        bm = _bitmask_of(chars)
        with mock.patch.dict(os.environ, {"EVIS_PARE_BV_SAT": "/nonexistent/pare-bv-sat", "EVIS_SAT_BICLIQUE": "1"}):
            pair = isa_cover.synthesize_biclique_pair(bm)
            self.assertIsNotNone(pair)
            low, high = pair
            self.assertTrue(isa_cover.verify_biclique_concrete(bm, low, high))
            st, vd = isa_cover.verify_biclique_smt2_dual(bm, low, high)
            self.assertEqual(st, "unsat", vd)
            self.assertEqual(vd, {"bitwuzla": "unsat", "z3": "unsat"})

    def test_08_kill_switch_and_memoization(self) -> None:
        """EVIS_SAT_BICLIQUE=0 disables >8-row synthesis even after cache warm; memoization avoids re-solving."""
        chars = _latin1_ident_10rows()
        bm = _bitmask_of(chars)
        tbl = _table_of(chars)

        with mock.patch.dict(os.environ, {"EVIS_SAT_BICLIQUE": "1"}):
            first = isa_cover.synthesize_biclique_pair(bm)
            self.assertIsNotNone(first)
            # Mutate returned list -> must NOT corrupt cache
            first[0][0] ^= 0xFF
            with mock.patch.object(isa_cover, "_solve_lee_qfbv", side_effect=AssertionError("cache miss!")), \
                 mock.patch.object(isa_cover, "_solve_bitwuzla_qfbv", side_effect=AssertionError("cache miss!")):
                second = isa_cover.synthesize_biclique_pair(bm)
            self.assertIsNotNone(second)
            self.assertTrue(isa_cover.verify_biclique_concrete(bm, second[0], second[1]))

        # Kill-switch MUST still return None even though bm is cached!
        with mock.patch.dict(os.environ, {"EVIS_SAT_BICLIQUE": "0"}):
            self.assertIsNone(isa_cover.synthesize_biclique_pair(bm))
            self.assertEqual(list(isa_cover._class_test(tbl, test=True)), [])

    def test_09_fork_safety_and_clean_reap(self) -> None:
        """Forking after warming pare-bv-sat leaves both parent and child healthy with zero leaked/corrupted pipes."""
        parent_bm1 = _bitmask_of(_latin1_ident_10rows())
        child_bm = _bitmask_of(_cp1252_token_10rows())
        parent_bm2 = _bitmask_of(_synthetic_rank_k_charset(seed=999, rank_k=7, min_rows=12, min_cols=12))

        # Warm persistent pare-bv-sat daemon in parent before fork
        p1 = isa_cover.synthesize_biclique_pair(parent_bm1)
        self.assertIsNotNone(p1)
        parent_proc_pid = solvers._L1_LEE.proc.pid if solvers._L1_LEE.proc is not None else None

        r_fd, w_fd = os.pipe()
        pid = os.fork()
        if pid == 0:
            os.close(r_fd)
            code = 0
            try:
                # Child must NOT inherit parent's open proc handle!
                assert solvers._L1_LEE.proc is None, f"child inherited proc: {solvers._L1_LEE.proc}"
                isa_cover._BICLIQUE_CACHE.clear()
                res = isa_cover.synthesize_biclique_pair(child_bm)
                assert res is not None, "child synthesis returned None"
                assert isa_cover.verify_biclique_concrete(child_bm, res[0], res[1]), "child concrete check failed"
                st, vd = isa_cover.verify_biclique_smt2_dual(child_bm, res[0], res[1])
                assert st == "unsat", f"child dual verify failed: {vd}"
                child_proc_pid = solvers._L1_LEE.proc.pid if solvers._L1_LEE.proc is not None else -1
                if parent_proc_pid is not None:
                    assert child_proc_pid != parent_proc_pid, "child reused parent daemon pid!"
                isa_cover.close_biclique_solver()
                os.write(w_fd, f"OK:{child_proc_pid}".encode("utf-8"))
            except BaseException as exc:
                os.write(w_fd, f"ERR:{exc!r}".encode("utf-8"))
                code = 1
            finally:
                os.close(w_fd)
                os._exit(code)

        os.close(w_fd)
        msg = os.read(r_fd, 4096).decode("utf-8", "replace")
        os.close(r_fd)
        _, wait_status = os.waitpid(pid, 0)
        self.assertEqual(wait_status, 0, f"child failed: {msg}")
        self.assertTrue(msg.startswith("OK:"), msg)

        # Parent's daemon must STILL be healthy and able to synthesize & dual-verify a brand-new charset!
        p2 = isa_cover.synthesize_biclique_pair(parent_bm2)
        self.assertIsNotNone(p2)
        self.assertTrue(isa_cover.verify_biclique_concrete(parent_bm2, p2[0], p2[1]))
        st2, vd2 = isa_cover.verify_biclique_smt2_dual(parent_bm2, p2[0], p2[1])
        self.assertEqual(st2, "unsat", vd2)

        # Explicit close cleanly terminates and reaps daemon
        isa_cover.close_biclique_solver()
        self.assertIsNone(solvers._L1_LEE.proc)


if __name__ == "__main__":
    ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)  # PR_SET_DUMPABLE = 0
    unittest.main()

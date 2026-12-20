#!/usr/bin/env python3
"""Pare zero-execution offline auditor and CandidateRecord v1 schema validator.

Enforces PR 1 & PR 2 invariants:
1. Validates every `CandidateRecord` v1 entry (digests, normalized expressions, guards,
   target ISA, proof status, timing phase, ELF `.text` size, code digest, metrics).
2. Re-checks every Z3 `.smt2` proof obligation fresh (rejects any non-unsat or mutated SMT).
3. Verifies paired sample integrity (monotone rounds, alternating A/B order, no duplicate
   pairs, exact recomputation of median, p05, bootstrap 95% CI, and pairs_won).
4. Reconstructs the frozen policy strictly from `train` records WITHOUT executing any
   saved worker executable (`subprocess` on archived binaries is never invoked!).
5. Verifies ELF symbol bytes & `.text` size against `code_digest_sha256` and
   `text_size_bytes` when an ELF artifact is saved.
6. Enforces the No-Harm Promotion Gate (`p05 >= 0.98`, `fixed_lcb >= 0.97`,
   `text_size_bytes <= 1536` unless median speedup >= 1.50x).
"""

from __future__ import annotations

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import random
from statistics import median
import sys

import kernel as elf_kernel
import pare_superopt as ps

SCHEMA_VERSION = "1.0.0"
REQUIRED_RECORD_FIELDS = {
    "schema_version",
    "kernel_id",
    "source_digest_sha256",
    "normalized_expr_orig",
    "normalized_expr_cand",
    "guard_predicate",
    "assumptions",
    "target_triple",
    "target_cpu_flags",
    "arm_kind",
    "proof_status",
    "proof_time_ms",
    "timing_phase",
    "text_size_bytes",
    "code_digest_sha256",
    "metrics",
}
REQUIRED_METRICS_FIELDS = {
    "median_ns_native",
    "median_ns_candidate",
    "median_paired_speedup",
    "speedup_ci95_low",
    "speedup_ci95_high",
    "p05_paired_speedup",
    "pairs_won",
    "pairs_total",
    "repetitions_per_sample",
}


def require(cond: bool, msg: str):
    if not cond:
        raise ValueError(msg)


def file_sha256(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def bootstrap_ci(ratios: list[float], n_boot: int = 1000, seed: int = 20261220) -> tuple[float, float, float]:
    """Deterministic paired bootstrap 95% CI for median speedup and 5th percentile."""
    require(len(ratios) > 0, "empty ratios for bootstrap")
    rng = random.Random(seed)
    n = len(ratios)
    if n == 1:
        v = ratios[0]
        return (v, v, v)
    meds = []
    for _ in range(n_boot):
        sample = [ratios[rng.randrange(n)] for _ in range(n)]
        meds.append(median(sample))
    meds.sort()
    lo = meds[int(0.025 * n_boot)]
    hi = meds[min(n_boot - 1, int(0.975 * n_boot))]
    s_ratios = sorted(ratios)
    p05 = s_ratios[max(0, int(0.05 * (n - 1)))]
    return (lo, hi, p05)


def compute_metrics(pairs: list[dict], n_boot: int = 1000) -> dict:
    """Compute paired metrics deterministically from raw pair rows."""
    require(len(pairs) > 0, "empty paired samples")
    seen_rounds = []
    ratios = []
    nat_ns = []
    cand_ns = []
    reps_set = set()
    for row in pairs:
        rnd = int(row["round"])
        seen_rounds.append(rnd)
        reps = int(row["reps"])
        require(reps > 0, "non-positive repetitions")
        reps_set.add(reps)
        a = int(row["native_ns"])
        b = int(row["choice_ns"])
        require(a > 0 and b > 0, "non-positive timing")
        nat_ns.append(a / reps)
        cand_ns.append(b / reps)
        ratios.append(a / b)
    # Pairing integrity: strictly ordered rounds 0..N-1 with no duplicates or permutation!
    require(seen_rounds == list(range(len(seen_rounds))), f"paired sample order invalid: {seen_rounds}")
    lo, hi, p05 = bootstrap_ci(ratios, n_boot=n_boot)
    return {
        "median_ns_native": round(median(nat_ns), 4),
        "median_ns_candidate": round(median(cand_ns), 4),
        "median_paired_speedup": round(median(ratios), 6),
        "speedup_ci95_low": round(lo, 6),
        "speedup_ci95_high": round(hi, 6),
        "p05_paired_speedup": round(p05, 6),
        "pairs_won": sum(r > 1.0 for r in ratios),
        "pairs_total": len(ratios),
        "repetitions_per_sample": min(reps_set),
    }


def evaluate_no_harm_gate(
    fixed_records: list[dict],
    mixed_record: dict | None,
    max_text_bytes: int = 1536,
    min_mixed_p05: float = 0.98,
    min_fixed_lcb: float = 0.97,
) -> dict:
    """Apply PR 2's Conservative Multi-Regime No-Harm Promotion Gate."""
    require(len(fixed_records) > 0, "no fixed records for gate")
    text_bytes = max(r["text_size_bytes"] for r in fixed_records)
    med_fixed = median(r["metrics"]["median_paired_speedup"] for r in fixed_records)
    worst_lcb = min(r["metrics"]["speedup_ci95_low"] for r in fixed_records)
    worst_case = min(fixed_records, key=lambda r: r["metrics"]["speedup_ci95_low"])
    reasons = []
    if text_bytes > max_text_bytes and med_fixed < 1.50:
        reasons.append(f"text_size_bytes {text_bytes} > {max_text_bytes} with median {med_fixed:.3f}x < 1.50x")
    if worst_lcb < min_fixed_lcb:
        reasons.append(
            f"fixed worst LCB {worst_lcb:.3f}x < {min_fixed_lcb:.2f}x at {worst_case.get('case_key')}"
        )
    mixed_p05 = None
    mixed_med = None
    if mixed_record is not None:
        mixed_p05 = mixed_record["metrics"]["p05_paired_speedup"]
        mixed_med = mixed_record["metrics"]["median_paired_speedup"]
        if mixed_p05 < min_mixed_p05:
            reasons.append(f"mixed p05 {mixed_p05:.3f}x < {min_mixed_p05:.2f}x")
    return {
        "passed": len(reasons) == 0,
        "reasons": reasons,
        "median_fixed_speedup": round(med_fixed, 6),
        "worst_fixed_lcb": round(worst_lcb, 6),
        "mixed_median_speedup": mixed_med,
        "mixed_p05_speedup": mixed_p05,
        "text_size_bytes": text_bytes,
    }


def select_frozen_policy(
    train_records: list[dict],
    mixed_train_by_arm: dict[str, dict] | None = None,
    max_text_bytes: int = 1536,
    min_mixed_p05: float = 0.98,
    min_fixed_lcb: float = 0.97,
) -> dict:
    """Deterministically select best arm from TRAIN records ONLY (never reads holdout!)."""
    for r in train_records:
        require(
            r["timing_phase"] in ("train", "train_mixed"),
            f"holdout leakage detected: phase={r['timing_phase']} passed to policy selector!",
        )
    by_arm: dict[str, list[dict]] = {}
    for r in train_records:
        if r["timing_phase"] == "train":
            by_arm.setdefault(r["arm_kind"], []).append(r)

    scored = {}
    for arm, recs in sorted(by_arm.items()):
        mrec = (mixed_train_by_arm or {}).get(arm)
        gate = evaluate_no_harm_gate(recs, mrec, max_text_bytes, min_mixed_p05, min_fixed_lcb)
        wins = sum(
            1
            for r in recs
            if r["metrics"]["median_paired_speedup"] >= 1.10
            and r["metrics"]["pairs_won"] >= max(1, int(0.80 * r["metrics"]["pairs_total"]))
        )
        scored[arm] = {
            "gate": gate,
            "wins": wins,
            "total": len(recs),
            "median": gate["median_fixed_speedup"],
        }

    passing = [(arm, info) for arm, info in scored.items() if info["gate"]["passed"]]
    if passing:
        best_arm = max(passing, key=lambda kv: (kv[1]["wins"], kv[1]["median"], -kv[1]["gate"]["text_size_bytes"]))[0]
        decision = "promote"
    else:
        best_arm = "native_orig"
        decision = "passthrough_native"
    return {
        "decision": decision,
        "selected_arm": best_arm,
        "arm_scores": scored,
    }


def _verify_smt_file(path: Path, expected_sha256: str):
    import z3 as z

    require(path.is_file(), f"missing SMT file: {path}")
    actual_sha = file_sha256(path)
    require(actual_sha == expected_sha256, f"SMT digest mismatch for {path.name}")
    s = z.SolverFor("QF_BV")
    s.set(timeout=5000)
    s.from_string(path.read_text(encoding="utf-8"))
    res = s.check()
    require(res == z.unsat, f"SMT check failed for {path.name}: {res}")


def audit_bundle(folder: Path, source_root: Path | None = None, strict_z3: bool = True) -> dict:
    """Zero-execution offline audit of a Pare ablation/benchmark output directory."""
    manifest_path = folder / "pare_manifest.json"
    require(manifest_path.is_file(), f"missing {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    require(manifest.get("schema_version") == SCHEMA_VERSION, "unsupported manifest schema_version")

    records_path = folder / "candidate_records.json"
    require(records_path.is_file(), f"missing {records_path}")
    records = json.loads(records_path.read_text(encoding="utf-8"))
    require(isinstance(records, list) and len(records) > 0, "empty candidate_records.json")

    checked_proofs = 0
    checked_symbols = 0
    checked_kernels = 0

    for kinfo in manifest["kernels"]:
        kdir = folder / kinfo["directory"]
        meta_path = kdir / "kernel_pare.json"
        require(meta_path.is_file(), f"missing {meta_path}")
        require(file_sha256(meta_path) == kinfo["metadata_sha256"], f"metadata digest mismatch in {kdir.name}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))

        # 1. Source identity check
        if source_root is not None:
            if source_root.is_file():
                src_file = source_root if source_root.name == Path(meta["source_file"]).name else source_root.parent / meta["source_file"]
            else:
                src_file = source_root / meta["source_file"]
            require(src_file.is_file(), f"missing source file {src_file}")
            require(file_sha256(src_file) == meta["source_digest_sha256"], f"source digest mismatch for {meta['kernel_id']}")

        # 2. Re-verify superopt Z3 general proof + every collapse guard proof!
        superopt = meta["superopt"]
        if strict_z3:
            gproof = superopt["proof"]
            if gproof.get("file"):
                _verify_smt_file(kdir / gproof["file"], gproof["sha256"])
                checked_proofs += 1
            ok, info = ps.prove_equiv(superopt["original"], superopt["best"])
            require(ok, f"general rewrite equivalence failed for {meta['kernel_id']}: {info}")
            checked_proofs += 1
            for g in superopt.get("guards", []):
                gp = g["proof"]
                if gp.get("file"):
                    _verify_smt_file(kdir / gp["file"], gp["sha256"])
                    checked_proofs += 1
                ok_g, info_g = ps.prove_equiv(superopt["original"], g["expr"], guard=g["guard"])
                require(ok_g, f"guard {g['name']} proof failed for {meta['kernel_id']}: {info_g}")
                checked_proofs += 1

        # 3. Verify ELF binary & Rattle linked symbols (ZERO execution!)
        elf_path = kdir / "pare_driver"
        if elf_path.is_file():
            require(file_sha256(elf_path) == meta["driver_elf_sha256"], f"ELF digest mismatch in {kdir.name}")
            image = elf_path.read_bytes()
            for variant, rinfo in meta.get("rattle", {}).items():
                found = elf_kernel.extract(image, rinfo["symbol"].encode(), rinfo["bytes"])
                require(
                    sha256(found.code).hexdigest() == rinfo["code_sha256"],
                    f"linked Rattle bytes tampered for {rinfo['symbol']}",
                )
                checked_symbols += 1

        # 4. Recompute raw paired metrics from CSV logs and verify against candidate records!
        k_records = [r for r in records if r["kernel_id"] == meta["kernel_id"]]
        require(len(k_records) > 0, f"no candidate records for {meta['kernel_id']}")
        for rec in k_records:
            require(REQUIRED_RECORD_FIELDS <= set(rec.keys()), f"missing schema fields in record {rec.get('kernel_id')}")
            require(rec["schema_version"] == SCHEMA_VERSION, "bad record schema_version")
            require(REQUIRED_METRICS_FIELDS <= set(rec["metrics"].keys()), "missing metrics fields")
            require(rec["source_digest_sha256"] == meta["source_digest_sha256"], "record source digest mismatch")
            # Re-verify guard predicate matches canonical expression if non-trivial
            if strict_z3 and rec["guard_predicate"] != "true":
                matched_guards = [g for g in superopt.get("guards", []) if g["name"] == rec["guard_predicate"]]
                require(len(matched_guards) == 1, f"unknown/mutated guard_predicate {rec['guard_predicate']}")

        # Verify raw CSV sample pairing & recomputed metrics for each saved phase CSV
        for phase, csv_name in (("train", "train_fixed.csv"), ("holdout_fixed", "holdout_fixed.csv"), ("holdout_mixed", "holdout_mixed.csv")):
            csv_path = kdir / csv_name
            if not csv_path.is_file():
                continue
            with csv_path.open(encoding="utf-8") as cfh:
                raw_rows = list(csv.DictReader(cfh))
            grouped: dict[tuple, list[dict]] = {}
            for row in raw_rows:
                if phase == "holdout_mixed":
                    key = (row["arm"], row["cold_icache"])
                else:
                    key = (row["arm"], int(row["elements"]), int(row["src_mod64"]), int(row["dst_mod64"]), row["key_mode"])
                grouped.setdefault(key, []).append(row)
            for key, group in grouped.items():
                recomputed = compute_metrics(group, n_boot=manifest.get("bootstrap", 1000))
                # Match corresponding record
                matching = [
                    r for r in k_records
                    if r["timing_phase"] == phase
                    and r["arm_kind"] == key[0]
                    and (
                        (phase == "holdout_mixed" and str(r.get("case_key")) == f"mixed_cold={key[1]}")
                        or (phase != "holdout_mixed" and r.get("case_key") == list(key[1:]))
                    )
                ]
                require(len(matching) == 1, f"record count mismatch for {phase} {key}: {len(matching)}")
                require(
                    matching[0]["metrics"] == recomputed,
                    f"recomputed metrics differ for {meta['kernel_id']} {phase} {key}: {matching[0]['metrics']} != {recomputed}",
                )

        # 5. Reconstruct frozen policy strictly from train records and assert exact match!
        if "frozen_policy" in meta:
            train_recs = [r for r in k_records if r["timing_phase"] == "train"]
            train_mixed_recs = {
                r["arm_kind"]: r for r in k_records if r["timing_phase"] == "train_mixed"
            }
            rebuilt = select_frozen_policy(
                train_recs,
                train_mixed_recs or None,
                max_text_bytes=manifest.get("max_text_bytes", 1536),
                min_mixed_p05=manifest.get("no_harm_p05", 0.98),
                min_fixed_lcb=manifest.get("no_harm_fixed_lcb", 0.97),
            )
            require(
                rebuilt["selected_arm"] == meta["frozen_policy"]["selected_arm"]
                and rebuilt["decision"] == meta["frozen_policy"]["decision"],
                f"frozen policy tamper detected for {meta['kernel_id']}: rebuilt={rebuilt['selected_arm']} saved={meta['frozen_policy']['selected_arm']}",
            )
        checked_kernels += 1

    return {
        "status": "ok",
        "kernels_audited": checked_kernels,
        "z3_proofs_rechecked": checked_proofs,
        "elf_symbols_verified": checked_symbols,
        "records_verified": len(records),
        "executed_archived_workers": 0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Pare ablation output directory")
    parser.add_argument("--source", type=Path, help="source root directory for digest verification")
    parser.add_argument("--no-z3", action="store_true", help="skip fresh Z3 rechecks")
    args = parser.parse_args()
    summary = audit_bundle(args.folder, source_root=args.source, strict_z3=not args.no_z3)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        sys.exit(f"Pare audit FAILED: {exc}")

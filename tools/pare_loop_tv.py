#!/usr/bin/env python3
"""Prove candidate loop edges and emit a module-bound pare.llvm.v2 plan.

Use the same rustc toolchain as pare-llvm. The proof model has the leaf's
valid-slice preconditions (see pare_tv.prove). A positive model proof is
necessary but insufficient: discovery also requires an exact local cert ABI.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import z3

if __package__:
    from .pare_tv.llvm import Function, Reject, module, require
    from .pare_tv.prove import CHECKED, DELIM, HAM, REDUCE, REV, SCAN, SEEDED, SUM, Validator
else:
    from pare_tv.llvm import Function, Reject, module, require
    from pare_tv.prove import CHECKED, DELIM, HAM, REDUCE, REV, SCAN, SEEDED, SUM, Validator


CATALOG = Path(__file__).resolve().parents[1] / "certs/pare_certs.tsv"


def signatures():
    rows = {}
    for line in CATALOG.read_text().splitlines():
        key, _, _, sig, *_ = line.split("\t")
        params, _, result = sig.partition(" -> ")
        require(key not in rows, "duplicate_certificate")
        rows[key] = ([p.split(": ")[1] for p in params.split(", ")], result)
    return rows


def expected_abi(site):
    key = site["cert"]
    byte = "*const u8"
    if key == HAM:
        return [byte, byte, "usize"], "usize"
    if key == REV:
        return [byte, "*mut u8", "usize"], ""
    if key == SEEDED:
        return ["*mut u32", "usize", "u32"], "u32"
    if key == SUM:
        return (["*mut u32"] + ["*const u32"] * (len(site["args"]) - 2) + ["usize"], "")
    if key.startswith(SCAN):
        return ["*mut u8", "usize"], ""
    if key in CHECKED:
        ty = key.split("_")[-1]
        return ["*const " + ty] * 2 + ["*mut " + ty, "usize"], "usize"
    if key in REDUCE:
        ty = f"u{REDUCE[key]}"
        if key == "reduce:max":
            return ["*const " + ty, "usize", ty], ty
        return ["*const " + ty, "usize"], ty
    count = int(key[-1]) if key.startswith(DELIM) else 0
    return [byte, "usize"] + ["u8"] * count, "usize"


def validate_candidates(raw, findings, cert_keys=None, *, timeout_ms=500):
    """Only the symbol, block and suggested model cross the scanner boundary."""
    try:
        return _validate(raw, findings, cert_keys, timeout_ms)
    except Reject as exc:
        # LLVM parse/verification and catalog errors invalidate every site.
        reason = str(exc)
        return [], dict(proved_unsat=0, rejected=len(findings),
                        reasons={reason: len(findings)}, rejections=[dict(reason=reason)])


def _validate(raw, findings, cert_keys, timeout_ms):
    table = signatures()
    allowed = set(table if cert_keys is None else cert_keys)
    groups = defaultdict(list)
    sites, errors = [], []

    def reject(reason, symbol=None, header=None, cert=None):
        errors.append(dict(reason=reason, function=symbol, header=header, cert=cert))

    for hint in findings:
        if not isinstance(hint, dict):
            reject("invalid_hint")
            continue
        symbol = hint.get("symbol")
        header = hint.get("header_bb") or hint.get("block")
        cert = hint.get("recommended_cert")
        if not all(isinstance(x, str) and x for x in (symbol, header, cert)):
            reject("invalid_hint")
            continue
        groups[symbol].append((header, cert))
    if groups:
        with module(raw) as mod:
            for symbol, candidates in groups.items():
                try:
                    fn = Function(mod, symbol)
                except Reject as exc:
                    for head, cert in candidates:
                        reject(str(exc), symbol, head, cert)
                    continue
                covered = set()
                for head, cert in candidates:
                    try:
                        validator = Validator(fn, head, cert, timeout_ms)
                        r = validator.r
                        require(not covered.intersection(r.blocks), "overlapping_region")
                        try:
                            site = validator.run()
                        except Reject as exc:
                            # Older discovery only suggests the void variant.
                            # Start a new proof, including the seed and escapes.
                            if cert != SUM or str(exc) not in ("carry_seed", "unexpected_escape"):
                                raise
                            validator = Validator(fn, head, SEEDED, timeout_ms)
                            r = validator.r
                            site = validator.run()
                        # Composition may have added a prologue or tail.
                        require(not covered.intersection(r.blocks), "overlapping_region")
                        key = site["cert"]
                        require(key in table, "missing_certificate")
                        require(key in allowed, "certificate_filter")
                        require(table[key] == expected_abi(site), "certificate_abi")
                        covered.update(r.blocks)
                        sites.append(site)
                    except Reject as exc:
                        reject(str(exc), symbol, head, cert)
                    except (ValueError, TypeError, AttributeError, IndexError, KeyError,
                            RecursionError, z3.Z3Exception) as exc:
                        reject("unsupported_ir_" + type(exc).__name__, symbol, head, cert)
    diagnostics = dict(proved_unsat=len(sites), rejected=len(errors),
                       reasons=dict(Counter(e["reason"] for e in errors)), rejections=errors)
    return sites, diagnostics


def _discover(raw, ir_path, pare_ir_bin, cert_keys, timeout_ms):
    try:
        report = json.loads(subprocess.check_output([pare_ir_bin, ir_path, "--json"]))
        if not isinstance(report, dict) or not isinstance(report.get("findings"), list):
            raise ValueError("expected findings array")
    except (OSError, subprocess.CalledProcessError, ValueError, RecursionError) as exc:
        return [], dict(proved_unsat=0, rejected=0, reasons={},
                        scanner_error=type(exc).__name__)
    return validate_candidates(raw, report["findings"], cert_keys, timeout_ms=timeout_ms)


def discover_tv(ir_path, pare_ir_bin, cert_keys=None) -> tuple[list[dict], dict]:
    """Return certified sites and structured per-candidate rejections."""
    return _discover(Path(ir_path).read_bytes(), ir_path, pare_ir_bin, cert_keys, 500)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ir", type=Path)
    parser.add_argument("--pare-ir", default="pare-ir")
    parser.add_argument("--cert", action="append")
    parser.add_argument("--timeout-ms", type=int, default=500)
    args = parser.parse_args()
    raw = args.ir.read_bytes()
    sites, diagnostics = _discover(raw, args.ir, args.pare_ir, args.cert, args.timeout_ms)
    plan = dict(schema="pare.llvm.v2", input_sha256=hashlib.sha256(raw).hexdigest(), sites=sites)
    print(json.dumps(plan))
    print(json.dumps(diagnostics), file=sys.stderr)
    if "scanner_error" in diagnostics:
        raise SystemExit(2)


if __name__ == "__main__":
    main()

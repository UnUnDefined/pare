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
import re
from pathlib import Path
import subprocess
import sys

import z3

if __package__:
    from .pare_tv import fp, transforms
    from .pare_tv.llvm import Function, Reject, module, require
    from .pare_tv.prove import BYTE_CLASSES, CHECKED, COUNT, COUNT_LUT, DELIM, HAM, REDUCE, SCAN, SEEDED, SUM, Validator
else:
    from pare_tv import fp, transforms
    from pare_tv.llvm import Function, Reject, module, require
    from pare_tv.prove import BYTE_CLASSES, CHECKED, COUNT, COUNT_LUT, DELIM, HAM, REDUCE, SCAN, SEEDED, SUM, Validator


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
    if key in BYTE_CLASSES or key == COUNT_LUT:
        return [byte, "usize", byte], "usize"
    if key == COUNT:
        return [byte, "usize", "u8"], "usize"
    if key == HAM:
        return [byte, byte, "usize"], "usize"
    if key in fp.ABIS:
        return fp.ABIS[key]
    if key in transforms.ABIS:
        return transforms.ABIS[key]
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


def validate_candidates(raw, findings, cert_keys=None, *, timeout_ms=500, emit_plan=False):
    """Only the symbol, block and suggested model cross the scanner boundary."""
    try:
        return _validate(raw, findings, cert_keys, timeout_ms, emit_plan)
    except Reject as exc:
        # LLVM parse/verification and catalog errors invalidate every site.
        reason = str(exc)
        return [], dict(proved_unsat=0, rejected=len(findings),
                        reasons={reason: len(findings)}, rejections=[dict(reason=reason)])


def _validate(raw, findings, cert_keys, timeout_ms, emit_plan):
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
                        model = BYTE_CLASSES[0] if cert.startswith(DELIM) and cert not in table else cert
                        validator = Validator(fn, head, model, timeout_ms, catalog=table)
                        r = validator.r
                        require(not covered.intersection(r.blocks), "overlapping_region")
                        try:
                            site = validator.run()
                        except Reject as exc:
                            # A search hint can name a narrower predicate than
                            # the IR. Start over and derive the kernel from P.
                            if (cert not in BYTE_CLASSES and cert.startswith("bytes:find_first_")
                                    and str(exc) in ("delimiter_count", "search_predicate")):
                                validator = Validator(fn, head, BYTE_CLASSES[0], timeout_ms, catalog=table)
                            elif cert == SUM and str(exc) in ("carry_seed", "unexpected_escape"):
                                validator = Validator(fn, head, SEEDED, timeout_ms)
                            else:
                                raise
                            r = validator.r
                            site = validator.run()
                        # Composition may have added a prologue or tail.
                        require(not covered.intersection(r.blocks), "overlapping_region")
                        key = site["cert"]
                        require(key in table, "missing_certificate")
                        require(key in allowed, "certificate_filter")
                        require(table[key] == expected_abi(site), "certificate_abi")
                        # Keep the model proof separate from the cost decision.
                        # A branch-only search on a merged slice adds a call
                        # and a dispatch to the join without replacing any
                        # escaping index computation. This is especially costly
                        # inside large functions with many live values.
                        if (emit_plan and validator.search and r.split
                                and not site["early_incoming"] and not site["normal_incoming"]
                                and len(fn.blocks) >= 256):
                            src, length = validator.inputs[0], validator.length
                            require(not (src.op == length.op == "phi"
                                         and src.bb == length.bb == r.pre),
                                    "merged_control_search")
                        # Model validation also covers legacy narrow sums.
                        # Floating point seeds use the output width.
                        if emit_plan and "post_add" in site:
                            require(table[key][1] in ("usize", "u64", "i64", "f32", "f64"), "post_add_width")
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


def byte_candidates(raw, findings):
    """Supplement older scanners that only report equality searches.

    This cheap textual prefilter supplies untrusted hints only. All CFG,
    dataflow, effects and operands are re-derived from verified LLVM values.
    """
    seen = defaultdict(set)
    for hint in findings:
        if not isinstance(hint, dict):
            continue
        symbol, head = hint.get("symbol"), hint.get("header_bb") or hint.get("block")
        key = hint.get("recommended_cert")
        if all(isinstance(x, str) for x in (symbol, head, key)):
            seen[symbol, head].add(key)
    definitions = rb"^define [^\n@]*@([-\w$.]+)\([^\n]*\{\n(.*?)^\}"
    labels = rb"^([-\w$.]+):[^\n]*\n((?:[ \t]+[^\n]*\n)+)"
    for definition in re.finditer(definitions, raw, re.M | re.S):
        body = definition[2]
        if b" = load i8," not in body or b" = phi " not in body:
            continue
        blocks = {m[1]: m[2] for m in re.finditer(labels, body, re.M)}
        for head, code in blocks.items():
            if (b" = load i8," not in code or b"  store " in code
                    or not re.search(rb" = phi (?:i64|ptr) ", code)
                    or not (b"br i1 " in code or b"switch i8 " in code)):
                continue
            symbol, header = definition[1].decode(), head.decode()
            parents = re.findall(rb", %([-\w$.]+) \]", code.split(b" = load i8,")[0])
            if (head in parents and b" = phi i64 " in code and b" = zext i1 " in code
                    and re.search(rb"icmp (?:\w+ )*i8 ", code)):
                count = code.count(b" = load i8,")
                key = COUNT if count == 1 else HAM
                if count in (1, 2) and not seen[symbol, header].intersection((COUNT, COUNT_LUT, HAM)):
                    yield dict(symbol=symbol, header_bb=header, recommended_cert=key)
                continue
            if head in parents:
                if not re.search(rb" = (?:and|or|select) i1 ", code):
                    continue
            elif not any(b"br i1 " in blocks.get(p, b"") and
                         b"label %" + head in blocks[p] for p in parents):
                continue
            if (symbol, header) not in seen:
                yield dict(symbol=symbol, header_bb=header, recommended_cert=BYTE_CLASSES[0])


def _discover(raw, ir_path, pare_ir_bin, cert_keys, timeout_ms):
    try:
        report = json.loads(subprocess.check_output([pare_ir_bin, ir_path, "--json"]))
        if not isinstance(report, dict) or not isinstance(report.get("findings"), list):
            raise ValueError("expected findings array")
    except (OSError, subprocess.CalledProcessError, ValueError, RecursionError) as exc:
        return [], dict(proved_unsat=0, rejected=0, reasons={},
                        scanner_error=type(exc).__name__)
    hints = report["findings"]
    if cert_keys is None or any(key.startswith("bytes:find_first_") or key in (COUNT, COUNT_LUT, HAM)
                                for key in cert_keys):
        hints = hints + list(byte_candidates(raw, hints))
    return validate_candidates(raw, hints, cert_keys, timeout_ms=timeout_ms, emit_plan=True)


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

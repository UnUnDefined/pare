#!/usr/bin/env python3
"""Build and independently replay the optional AVX2/BMI1 two-delimiter 64-byte loop.

Run from the repository root with the pinned Python, Rust, Z3 and AnTT toolchains.
    python3 -B tools/pare_index2_wide.py --out /tmp/pare-index2-wide
The output directory must be fresh. The existing store remains untouched.
"""

import argparse
import json
import os
from pathlib import Path

import pare_stage1_rattle as stage1
import test_pare_stage1_rattle as checks
import pare_cert_store as store

KIND = "index_delim2_u32"
WIDTH = 64
KEY = "stage1:index_delim2_u32_wide"
SYMBOL = "pare_index_delim2_u32_wide"
ABI = "src: *const u8, len: usize, d0: u8, d1: u8, out: *mut u32 -> usize"


def specialize(modules):
    """Widen the mask invariant and its drain loop, preserving rank and the public bridge."""
    pre, scalar = modules["Stage1"].split("-- Scalar reference")
    pre = pre.replace(
        "from RattleAssembly.Proofs.Masks use has_bit-with_bits",
        "from RattleAssembly.Proofs.Masks use has_bit-with_bits, with_bits-lt\n"
        "from native.Nat use mul_assoc, pow-add",
    )
    extra = stage1.proof.ROOT / "proof/synthesis/Index2Mask64.antt"
    prefix = pre[:pre.index("pub start :")]
    drain = pre[pre.index("pub empty :"):]
    prefix = prefix.replace("32-byte window", "64-byte window").replace("with_bits 32", "with_bits 64")
    drain = drain.replace("trailing_zeros-with_bits 32 32", "trailing_zeros-with_bits 64 0")
    modules["Stage1"] = prefix + extra.read_text() + "\n" + drain.replace("32", "64") + "-- Scalar reference" + scalar

    # Each vector still has 32 lanes. The outer cursor advances by 64 only
    # after every bit of the combined mask has been drained in input order.
    pr = modules["Proof"].replace("from native.Bits use bit_and_self\n", "")
    for old, new in (
        ("b + 64", "b + 128"),
        ("b + 32", "b + 64"),
        ("32 < k", "64 < k"),
        ("t < 32", "t < 64"),
        ("skip b (t + 1) 32", "skip b (t + 1) 64"),
        ("skip b 0 32", "skip b 0 64"),
        ("drain 33", "drain 65"),
        ("run (within 0 b omega (", "run (within 0 b omega (within 0 (b + 32) omega ("),
        ("zeroes))) next))", "zeroes))) next)))"),
        ("miss, mask, bit_and_self (residual hit b 0)", "miss, mask"),
    ):
        if old not in pr:
            raise ValueError(f"changed proof template: {old}")
        pr = pr.replace(old, new)
    start = pr.index("        let load :")
    end = pr.index("        let add_zero", start)
    second = pr[start:end].replace("let load :", "let load_hi :").replace("b +", "b + 32 +")
    pr = pr[:end] + second + pr[end:]
    view = "(combine _ _ _ _ (equality _ _ _ _ load key.k0) (equality _ _ _ _ load key.k1))"
    if "start hit b _ " + view not in pr:
        raise ValueError("changed movemask proof template")
    modules["Proof"] = pr.replace(
        "start hit b _ " + view,
        "start hit b _ _ " + view + "\n          " + view.replace("load ", "load_hi "),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--cpu", type=int, default=min(os.sched_getaffinity(0)))
    parser.add_argument("--rattle", type=Path, default=stage1.shared.UPSTREAM)
    args = parser.parse_args()
    os.sched_setaffinity(0, {args.cpu})
    stage1.shared.UPSTREAM = args.rattle.resolve()
    stage1.BINS = stage1.scanners.BINS = stage1.shared.UPSTREAM / "antt/target/release"
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError("expected an empty output directory")
    found = stage1.build(out, KIND, WIDTH, symbol=SYMBOL)
    meta = stage1.certify(out, KIND, found, specialize=specialize, symbol=SYMBOL)
    print(f"Dual replay passed, {len(found.code)} bytes, {meta['symbol_sha256']}", flush=True)
    meta["z3_checks"] = stage1.prove_algebra(out / "smt", KIND, width=WIDTH)
    meta["differential"] = checks.differential(out, KIND, cpu=args.cpu)
    print(meta["differential"], flush=True)
    meta["controls"] = checks.controls(out, KIND, found, width=WIDTH, symbol=SYMBOL)
    print("Rejected:", [m["name"] for m in meta["controls"]])
    (out / "verification.json").write_text(json.dumps(meta, indent=2) + "\n")
    entry = store._extract_beyond_cert(KEY, "stage1", ABI, out, SYMBOL)
    if not entry:
        raise RuntimeError("no certificate")
    (out / "certificate.json").write_text(json.dumps(entry, indent=2) + "\n")
    bundled = json.loads((stage1.proof.ROOT / "certs/pare_certs.json").read_text())
    records = {cert["cert_key"]: cert for cert in bundled["certificates"]}
    records[KEY] = entry
    store.write_store(out / "store", records)
    print(out / "certificate.json")


if __name__ == "__main__":
    main()

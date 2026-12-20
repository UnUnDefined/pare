#!/usr/bin/env python3
"""Pare (`cargo pare`) — Proof-Guided Work-Eliminating Compiler for Rust.

Subcommands (mapped 1-to-1 to compiler trust boundaries):
  discover Infer, test and optionally time optimizations for standalone u32 folds.
  scan     Discover natural loops and fold laws in LLVM IR or a trusted Cargo project.
  fast     Sub-10ms native Rust proof-carrying compiler fast-path (verified dual-AnTT cert store).
  certs    Build, inspect, or cryptographically verify the dual-AnTT (`axioms: none`) cert store.
  find     Scan Rust source + run Post-LLVM Work-Remaining Oracle (`rustc -O3 --emit=llvm-ir`).
  derive   Search & prove rewrites (Z3 + Dual-Ended LLVM-IR TV + optional Dual-AnTT Rattle).
  measure  Run paired 4-way ablation + adversarial mixed-regime cold-I-cache control + No-Harm Gate.
  emit     Audit a frozen bundle and emit standalone Rust modules + `pare.lock.json`.
  audit    Zero-execution offline verifier for digests, Z3 SMT proofs, ELF bytes, and policies.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import discovery
import pare_ablate as ab
import pare_audit as pa
import pare_codegen as pc
import pare_llvm_tv as tv
import pare_rattle_map as prm
import pare_superopt as ps
import synth_rattle as sr
import verify


def _detect_extended_patterns(src_text: str) -> list[dict]:
    """Detect Pare beyond-map patterns (absorbing reductions & modular series/recurrences)."""
    found = []
    fn_re = re.compile(r"pub\s+fn\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(([^)]*)\)\s*(?:->\s*([A-Za-z0-9_]+))?\s*\{")
    for m in fn_re.finditer(src_text):
        name, params, ret = m.group(1), m.group(2), m.group(3)
        start = m.end()
        depth = 1
        pos = start
        while pos < len(src_text) and depth > 0:
            if src_text[pos] == "{":
                depth += 1
            elif src_text[pos] == "}":
                depth -= 1
            pos += 1
        body = src_text[start : pos - 1]
        clean_p = params.replace(" ", "")
        if not ret and "&mut[u32]" in clean_p and "&[u32]" in clean_p and body.count("for ") >= 3:
            found.append({"function": name, "family": "fusion:fused_3pass_pipeline"})
        elif not ret and clean_p.count("&mut[u32]") == 1 and "&[u32]" not in clean_p and "wrapping_add" in body:
            found.append({"function": name, "family": "scan:prefix_sum_u32"})
        elif ret == "u32" and "&[u32]" in clean_p:
            if body.count("for ") >= 2 and "saturating_add" in body and ".min(" in body:
                found.append({"function": name, "family": "fusion:fused_scaled_clamped_sum", "absorber": "cap"})
            elif "saturating_add" in body and ".min(" in body:
                found.append({"function": name, "family": "absorbing_reduction:clamped_sat_add", "absorber": "cap"})
            elif "saturating_add" in body and ">> 3" in body:
                found.append({"function": name, "family": "absorbing_reduction:sat_add_shr3", "absorber": "0xFFFF_FFFF"})
            else:
                for pat, kind, absorber in (
                    ("saturating_add", "absorbing_reduction:sat_add", "0xFFFF_FFFF"),
                    (".min(", "absorbing_reduction:min", "0"),
                    ("&=", "absorbing_reduction:and", "0"),
                    ("|=", "absorbing_reduction:or", "0xFFFF_FFFF"),
                ):
                    if pat in body:
                        found.append({"function": name, "family": kind, "absorber": absorber})
                        break
        elif ret == "usize" and "&[u32]" in clean_p:
            if ".position(" in body or (">=" in body and "return " in body):
                found.append({"function": name, "family": "early_exit_search:find_first_ge"})
        elif ret == "usize" and "&[u8]" in clean_p:
            nkeys = clean_p.count(":u8")
            if nkeys in (3, 4) and ".position(" in body:
                found.append({"function": name, "family": f"bytes:find_first_delim{nkeys}"})
            elif "128" in body or "0x80" in body or "is_ascii" in body:
                found.append({"function": name, "family": "bytes:find_first_non_ascii"})
            elif ".count()" in body or "+= 1" in body:
                found.append({"function": name, "family": "bytes:count_byte"})
        elif ret == "u32" and "&" not in clean_p and "for " in body:
            if "^" in body and "&" in body and "<< 1" in body:
                found.append({"function": name, "family": "poly:split_add_series"})
            elif "wrapping_add" in body and "wrapping_mul" not in body and clean_p.count(":") == 1:
                found.append({"function": name, "family": "scan:fib_mod32"})
            elif "wrapping_mul" in body or "wrapping_add" in body:
                found.append({"function": name, "family": "modular_recurrence_or_series"})
    return found


def cmd_find(args):
    root, files = discovery.sources(args.source)
    report = discovery.parse(root, files)
    results = []
    for row in report["loops"]:
        src_file = Path(report["root"]) / row["file"]
        src_text = src_file.read_text(encoding="utf-8")
        fn = row["function"]
        llvm_info = None
        if args.llvm_oracle:
            try:
                llvm_info = tv.inspect_llvm_work(src_text, fn)
            except Exception as exc:
                llvm_info = {"found": False, "error": str(exc)}
        superopt_preview = None
        if row["ir"]:
            so = ps.superoptimize(row["ir"]["expr"], row["ir"]["order"])
            superopt_preview = {
                "original_effect": so["original_effect"],
                "best_effect": so["best_effect"],
                "improved": so["improved"],
                "guards": [g["name"] for g in so["guards"]],
            }
        results.append({
            "file": row["file"],
            "line": row["line"],
            "function": fn,
            "eligible_map": bool(row["ir"]),
            "reason": row.get("reason"),
            "superopt": superopt_preview,
            "llvm_o3": llvm_info,
        })

    extended = []
    for f in files:
        for item in _detect_extended_patterns(f.read_text(encoding="utf-8")):
            item["file"] = str(f.relative_to(root))
            if args.llvm_oracle:
                try:
                    item["llvm_o3"] = tv.inspect_llvm_work(f.read_text(encoding="utf-8"), item["function"])
                except Exception as exc:
                    item["llvm_o3"] = {"found": False, "error": str(exc)}
            extended.append(item)

    payload = {"root": str(root), "maps": results, "extended": extended}
    if args.json:
        print(json.dumps(payload, indent=2))
        return 0
    print(f"Pare scan: {root} ({len(results)} map loop(s), {len(extended)} extended pattern(s))")
    for r in results:
        status = "ELIGIBLE" if r["eligible_map"] else f"SKIP ({r['reason']})"
        so = r["superopt"]
        extra = ""
        if so:
            extra = f" | {so['original_effect']}->{so['best_effect']} guards={so['guards']}"
        if r["llvm_o3"] and r["llvm_o3"].get("found"):
            li = r["llvm_o3"]
            extra += f" | LLVM-O3: loop={li['has_loop']} insts={li['instructions']} loads={li['loads']} stores={li['stores']}"
        print(f"  {r['file']}:{r['line']}  {r['function']:22s}  {status}{extra}")
    for e in extended:
        extra = ""
        if e.get("llvm_o3") and e["llvm_o3"].get("found"):
            li = e["llvm_o3"]
            extra = f" | LLVM-O3: loop={li['has_loop']} insts={li['instructions']}"
        print(f"  {e['file']}  {e['function']:22s}  {e['family']}{extra}")
    return 0


def cmd_derive(args):
    root, files = discovery.sources(args.source)
    report = discovery.parse(root, files)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    found = [r for r in report["loops"] if r["ir"] and (not args.only or r["function"] in args.only)]
    if not found:
        raise ValueError("no eligible map loops matched")
    entries = []
    for idx, row in enumerate(found, 1):
        fn = row["function"]
        ir = row["ir"]
        src_file = Path(report["root"]) / row["file"]
        src_text = src_file.read_text(encoding="utf-8")
        kdir = out / f"kernel-{idx:02}-{fn}"
        kdir.mkdir(parents=True, exist_ok=True)
        tv_front = tv.validate_rust_against_model(src_text, fn, ir, is_candidate_avx2=False)
        so = ps.superoptimize(ir["expr"], ir["order"], out_dir=kdir)
        rattle_streams = {}
        rattle_meta = {}
        if args.rattle and "src" in ir["order"] and sr.supports(so["best"]):
            code = prm.encode(args.rattle, so["best"], "rattle_pare4")
            chk = verify.replay(
                args.rattle,
                code,
                True,
                transform=lambda proj, e=so["best"]: prm.transform(proj, e, "rattle_pare4"),
            )
            rattle_streams["rattle_pare4"] = code
            rattle_meta["rattle_pare4"] = {
                "symbol": pc.rattle_symbol(so["best"], "rattle_pare4"),
                "bytes": len(code),
                "code_sha256": sha256(code).hexdigest(),
                **chk,
            }
        mod_code = pc.generate_ablation_module(ir, so, rattle_streams, rattle_expr=so["best"], enable_guards=True)
        (kdir / "pare_module.rs").write_text(mod_code, encoding="utf-8")
        entries.append({
            "function": fn,
            "file": row["file"],
            "tv_frontend": tv_front,
            "superopt": so,
            "rattle": rattle_meta,
            "module_sha256": pa.file_sha256(kdir / "pare_module.rs"),
        })
    manifest = {"schema_version": pa.SCHEMA_VERSION, "kernels": entries}
    (out / "derive_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Derived & formally verified {len(entries)} kernel(s) in {out}")
    return 0


def cmd_measure(args):
    ab.run_ablation(
        args.source,
        args.out,
        upstream_rattle=args.rattle,
        only=args.only,
        sizes=args.sizes,
        layouts=args.layouts,
        key_mode=args.key_mode,
        pairs=args.pairs,
        micros=args.micros,
        bootstrap=args.bootstrap,
        mixed_control=not args.no_mixed,
        enable_tv=not args.no_tv,
        pin_cpu=args.pin_cpu,
    )
    return 0


def cmd_emit(args):
    bundle = args.bundle.resolve()
    audit_res = pa.audit_bundle(bundle, source_root=args.source, strict_z3=True)
    manifest = json.loads((bundle / "pare_manifest.json").read_text(encoding="utf-8"))
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    lock_entries = []
    for kinfo in manifest["kernels"]:
        kdir = bundle / kinfo["directory"]
        meta = json.loads((kdir / "kernel_pare.json").read_text(encoding="utf-8"))
        pol = meta["frozen_policy"]
        arm = pol["selected_arm"]
        fn = meta["kernel_id"]
        if pol["decision"] == "promote":
            src_mod = (kdir / "pare_module.rs").read_text(encoding="utf-8")
            # Expose clean `pub fn apply` pointing to the promoted arm
            out_rs = out / f"{fn}.rs"
            out_rs.write_text(
                src_mod
                + f"\n/// Promoted by Pare No-Harm Gate: `{arm}`\n"
                + f"pub fn apply(dst: &mut [u32], src: &[u32], k: u32) {{ {arm}(dst, src, k); }}\n",
                encoding="utf-8",
            )
            emitted_sha = pa.file_sha256(out_rs)
        else:
            out_rs = out / f"{fn}.rs"
            out_rs.write_text(
                f"// Pare No-Harm Gate kept unmodified native Rust for `{fn}` (zero wrapper overhead).\n"
                f"// Original source SHA-256: {meta['source_digest_sha256']}\n",
                encoding="utf-8",
            )
            emitted_sha = pa.file_sha256(out_rs)
        lock_entries.append({
            "kernel_id": fn,
            "decision": pol["decision"],
            "selected_arm": arm,
            "source_digest_sha256": meta["source_digest_sha256"],
            "emitted_file": out_rs.name,
            "emitted_sha256": emitted_sha,
            "rattle_symbols": {
                rv: {"symbol": r["symbol"], "bytes": r["bytes"], "code_sha256": r["code_sha256"]}
                for rv, r in meta.get("rattle", {}).items()
            },
        })
    lock = {
        "schema_version": pa.SCHEMA_VERSION,
        "audit": audit_res,
        "kernels": lock_entries,
    }
    (out / "pare.lock.json").write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8")
    print(f"Emitted {len(lock_entries)} kernel artifact(s) + pare.lock.json to {out}")
    return 0


def cmd_audit(args):
    summary = pa.audit_bundle(args.folder, source_root=args.source, strict_z3=not args.no_z3)
    print(json.dumps(summary, indent=2))
    return 0


def cmd_fast(args):
    root = Path(__file__).resolve().parent.parent
    fast_bin = root / "target/release/pare-fast"
    if not fast_bin.is_file():
        subprocess.run(["cargo", "build", "--release", "--bin", "pare-fast"], cwd=root, check=True)
    res = subprocess.run([str(fast_bin), *args.fast_args])
    return res.returncode


def cmd_discover(args):
    import pare_folds
    return pare_folds.cli(args)


def cmd_certs(args):
    import pare_cert_store as pcs
    root = Path(__file__).resolve().parent.parent
    if args.rebuild:
        pcs.build_cert_store(args.out)
    else:
        cpath = (args.out or (root / "certs")) / "pare_certs.json"
        store = json.loads(cpath.read_text(encoding="utf-8"))
        if args.json:
            print(json.dumps(store, indent=2))
        else:
            print(f"Pare verified cert store ({cpath}): {store['count']} dual-AnTT (axioms={store['axioms']}) certs")
            for c in store["certificates"]:
                print(f"  {c['cert_key']:48s} {c['bytes_len']:4d}B  sym={c['symbol']}  bridge={c['bridge_sha256'][:12]}")
    if args.verify:
        fast_bin = root / "target/release/pare-fast"
        if not fast_bin.is_file():
            subprocess.run(["cargo", "build", "--release", "--bin", "pare-fast"], cwd=root, check=True)
        tsv = (args.out or (root / "certs")) / "pare_certs.tsv"
        res = subprocess.run([str(fast_bin), "--certs", str(tsv), "--verify-all"])
        return res.returncode
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(prog="cargo pare", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_discover = sub.add_parser("discover", help="infer, test and optionally time u32 fold rewrites",
                                description="Compile and run accepted functions from trusted standalone Rust.")
    p_discover.add_argument("source", type=Path)
    p_discover.add_argument("--out", type=Path, required=True, help="fresh output directory")
    p_discover.add_argument("--timeout-ms", type=int, default=3000, help="Z3 budget per function")
    p_discover.add_argument("--pin-cpu", type=int, help="logical CPU for tests and timings")
    p_discover.add_argument("--measure", action="store_true", help="time candidates and select on wins")
    p_discover.add_argument("--reuse", type=Path, help="trusted measured plan JSON from a previous run")
    p_discover.set_defaults(func=cmd_discover)

    import pare_ood_discover
    pare_ood_discover.configure(sub.add_parser("scan", help="discover loops and fold laws in a Cargo project or LLVM IR"))

    p_fast = sub.add_parser("fast", help="sub-10ms native Rust proof-carrying compiler fast-path")
    p_fast.add_argument("fast_args", nargs=argparse.REMAINDER)
    p_fast.set_defaults(func=cmd_fast)

    p_certs = sub.add_parser("certs", help="build, inspect, or verify the dual-AnTT certificate store")
    p_certs.add_argument("--rebuild", action="store_true", help="re-harvest certificates from verified build artifacts")
    p_certs.add_argument("--verify", action="store_true", help="cryptographically SHA-256 verify all certs via pare-fast")
    p_certs.add_argument("--out", type=Path, help="certificate directory (default: certs/)")
    p_certs.add_argument("--json", action="store_true")
    p_certs.set_defaults(func=cmd_certs)

    p_find = sub.add_parser("find", help="scan Rust source and inspect post-LLVM-O3 work")
    p_find.add_argument("source", type=Path)
    p_find.add_argument("--llvm-oracle", action="store_true", help="compile at -O3 to measure surviving IR work")
    p_find.add_argument("--json", action="store_true")
    p_find.set_defaults(func=cmd_find)

    p_derive = sub.add_parser("derive", help="search, prove, and emit verified candidates")
    p_derive.add_argument("source", type=Path)
    p_derive.add_argument("--out", type=Path, required=True)
    p_derive.add_argument("--rattle", type=Path)
    p_derive.add_argument("--only", action="append")
    p_derive.set_defaults(func=cmd_derive)

    p_measure = sub.add_parser("measure", help="run paired ablation & adversarial mixed-regime suite")
    p_measure.add_argument("source", type=Path)
    p_measure.add_argument("--out", type=Path, required=True)
    p_measure.add_argument("--rattle", type=Path)
    p_measure.add_argument("--only", action="append")
    p_measure.add_argument("--sizes", default=ab.DEFAULT_SIZES)
    p_measure.add_argument("--layouts", default=ab.DEFAULT_LAYOUTS)
    p_measure.add_argument("--key-mode", default="ordinary")
    p_measure.add_argument("--pairs", type=int, default=12)
    p_measure.add_argument("--micros", type=int, default=600)
    p_measure.add_argument("--bootstrap", type=int, default=1000)
    p_measure.add_argument("--no-mixed", action="store_true")
    p_measure.add_argument("--no-tv", action="store_true")
    p_measure.add_argument("--pin-cpu", type=int, default=0)
    p_measure.set_defaults(func=cmd_measure)

    p_emit = sub.add_parser("emit", help="audit bundle and emit standalone Rust + pare.lock.json")
    p_emit.add_argument("bundle", type=Path)
    p_emit.add_argument("--out", type=Path, required=True)
    p_emit.add_argument("--source", type=Path)
    p_emit.set_defaults(func=cmd_emit)

    p_audit = sub.add_parser("audit", help="zero-execution offline verifier")
    p_audit.add_argument("folder", type=Path)
    p_audit.add_argument("--source", type=Path)
    p_audit.add_argument("--no-z3", action="store_true")
    p_audit.set_defaults(func=cmd_audit)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        sys.exit(f"cargo pare failed: {exc}")

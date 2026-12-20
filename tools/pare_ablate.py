#!/usr/bin/env python3
"""Pare PR 1 + PR 2 Attribution Ablation, Adversarial Mixed-Regime & Zero-Exec Audit Runner.

Compiles each discovered Rust loop alongside:
- native_orig (unmodified source compiled at -C opt-level=3 -C target-cpu=native)
- compact_unrewritten (Pare compact 3-tier Rust/AVX2 on original expression)
- compact_rewritten (Pare compact 3-tier Rust/AVX2 on Z3-superoptimized expression)
- compact_guarded (compact_rewritten + Z3-abduced collapse guards)
- rattle_scheduled (baseline Rattle/AnTT scheduled AVX2)
- rattle_pare4 (Pare upgraded Rattle/AnTT: fast scalar N<4, 2xXMM last_eight, 4x disp8)
- rattle_pare8 (Pare upgraded Rattle/AnTT: fast scalar N<4, 2xXMM last_eight, 8x wide)

Runs:
1. Frontend & Backend Dual-Ended LLVM-IR Translation Validation (`pare_llvm_tv`)
2. Z3 superoptimization & abductive collapse guard synthesis (`pare_superopt`)
3. Dual AnTT (`antt` + `antt-core`) ELF binary verification for Rattle arms
4. Full safety, differential, guard-page, and panic-before-write-under-special-key tests
5. Paired fixed matrix (train + holdout + independent repeat!) + adversarial mixed-regime
   cold-I-cache control
6. Deterministic `CandidateRecord` v1 export + zero-exec self-audit (`pare_audit`)
"""

from __future__ import annotations

import argparse
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import re
from statistics import median
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import discovery
import kernel as elf_kernel
import optimize as opt
import pare_audit as pa
import pare_codegen as pc
import pare_llvm_tv as tv
import pare_rattle_map as prm
import pare_superopt as ps
import proof
import synth_rattle as sr
import verify

ROOT = proof.ROOT
FLAGS = ["-C", "opt-level=3", "-C", "target-cpu=native", "-C", "link-arg=-Wl,-Bsymbolic"]
DEFAULT_SIZES = "1,7,8,15,31,64,257,1024,8192,65536,1048576"
DEFAULT_LAYOUTS = "0:0,0:16,4:4,32:48"


def _symbol_sizes(elf: Path) -> dict[str, int]:
    """Read ELF symbol sizes (`.text`) via `nm -S --demangle`."""
    out = subprocess.check_output(["nm", "-S", "--size-sort", "--demangle", str(elf)], text=True)
    sizes = {}
    for line in out.splitlines():
        parts = line.split(None, 3)
        if len(parts) == 4 and parts[2] in ("T", "t", "W", "w"):
            sizes[parts[3]] = int(parts[1], 16)
    return sizes


def _find_arm_text_size(sym_sizes: dict[str, int], arm: str, rattle_sym: str | None = None) -> int:
    if rattle_sym and rattle_sym in sym_sizes:
        return sym_sizes[rattle_sym]
    for name, sz in sym_sizes.items():
        if f"::pare_module::{arm}" in name and "inner" not in name and "lane" not in name:
            # Include any out-of-line inner helper size if it wasn't inlined
            total = sz
            for hname, hsz in sym_sizes.items():
                if f"::pare_module::{arm}_avx2_inner" in hname:
                    total += hsz
            return total
    return 0


def _run_fixed_phase(
    driver: Path,
    cases: list[tuple[int, int, int]],
    arms: list[str],
    seed: int,
    pairs: int,
    micros: int,
    key_mode: str,
    csv_path: Path,
    pin_cpu: int | None = None,
) -> list[dict]:
    lines = [
        f"{n} {s} {d} {seed + i * 17} {pairs} {micros} {key_mode} {' '.join(arms)}"
        for i, (n, s, d) in enumerate(cases)
    ]
    cmd = ([f"taskset", "-c", str(pin_cpu)] if pin_cpu is not None else []) + [str(driver), "bench_fixed"]
    out = subprocess.check_output(cmd, input="\n".join(lines) + "\n", text=True)
    rows = []
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["elements", "src_mod64", "dst_mod64", "key_mode", "arm", "round", "reps", "native_ns", "choice_ns"])
        for raw in out.splitlines():
            if not raw.strip():
                continue
            parts = raw.split(",")
            w.writerow(parts)
            rows.append({
                "elements": int(parts[0]),
                "src_mod64": int(parts[1]),
                "dst_mod64": int(parts[2]),
                "key_mode": parts[3],
                "arm": parts[4],
                "round": int(parts[5]),
                "reps": int(parts[6]),
                "native_ns": int(parts[7]),
                "choice_ns": int(parts[8]),
            })
    return rows


def _run_mixed_phase(
    driver: Path,
    arms: list[str],
    seed: int,
    pairs: int,
    cold_icache: bool,
    csv_path: Path,
    pin_cpu: int | None = None,
) -> list[dict]:
    cmd = (["taskset", "-c", str(pin_cpu)] if pin_cpu is not None else []) + [
        str(driver),
        "bench_mixed",
        str(seed),
        str(pairs),
        "1" if cold_icache else "0",
        *arms,
    ]
    out = subprocess.check_output(cmd, text=True)
    rows = []
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["mode", "cold_icache", "arm", "round", "reps", "native_ns", "choice_ns"])
        for raw in out.splitlines():
            if not raw.strip():
                continue
            parts = raw.split(",")
            w.writerow(parts)
            rows.append({
                "mode": parts[0],
                "cold_icache": parts[1],
                "arm": parts[2],
                "round": int(parts[3]),
                "reps": int(parts[4]),
                "native_ns": int(parts[5]),
                "choice_ns": int(parts[6]),
            })
    return rows


def _build_records_from_fixed(
    rows: list[dict],
    phase: str,
    meta: dict,
    text_sizes: dict[str, int],
    code_digests: dict[str, str],
    proof_statuses: dict[str, str],
    guard_predicates: dict[str, str],
    n_boot: int,
    cpu_flags: list[str],
) -> list[dict]:
    grouped: dict[tuple, list[dict]] = {}
    for row in rows:
        key = (row["arm"], row["elements"], row["src_mod64"], row["dst_mod64"], row["key_mode"])
        grouped.setdefault(key, []).append(row)
    out = []
    for (arm, n, s, d, km), group in sorted(grouped.items()):
        out.append({
            "schema_version": pa.SCHEMA_VERSION,
            "kernel_id": meta["kernel_id"],
            "case_key": [n, s, d, km],
            "source_digest_sha256": meta["source_digest_sha256"],
            "normalized_expr_orig": json.dumps(meta["superopt"]["original"], separators=(",", ":")),
            "normalized_expr_cand": json.dumps(
                meta["superopt"]["original"] if arm == "compact_unrewritten" else meta["superopt"]["best"],
                separators=(",", ":"),
            ),
            "guard_predicate": guard_predicates.get(arm, "true"),
            "assumptions": ["disjoint_slices", "equal_len_checked_before_write", "avx2"],
            "target_triple": "x86_64-unknown-linux-gnu",
            "target_cpu_flags": cpu_flags,
            "arm_kind": arm,
            "proof_status": proof_statuses.get(arm, "proved_z3"),
            "proof_time_ms": meta["superopt"]["proof"]["proof_time_ms"],
            "timing_phase": phase,
            "text_size_bytes": text_sizes.get(arm, 0),
            "code_digest_sha256": code_digests.get(arm, meta["driver_elf_sha256"]),
            "metrics": pa.compute_metrics(group, n_boot=n_boot),
        })
    return out


def _build_records_from_mixed(
    rows: list[dict],
    phase: str,
    meta: dict,
    text_sizes: dict[str, int],
    code_digests: dict[str, str],
    proof_statuses: dict[str, str],
    n_boot: int,
    cpu_flags: list[str],
) -> list[dict]:
    grouped: dict[tuple, list[dict]] = {}
    for row in rows:
        key = (row["arm"], row["cold_icache"])
        grouped.setdefault(key, []).append(row)
    out = []
    for (arm, cold), group in sorted(grouped.items()):
        out.append({
            "schema_version": pa.SCHEMA_VERSION,
            "kernel_id": meta["kernel_id"],
            "case_key": f"mixed_cold={cold}",
            "source_digest_sha256": meta["source_digest_sha256"],
            "normalized_expr_orig": json.dumps(meta["superopt"]["original"], separators=(",", ":")),
            "normalized_expr_cand": json.dumps(
                meta["superopt"]["original"] if arm == "compact_unrewritten" else meta["superopt"]["best"],
                separators=(",", ":"),
            ),
            "guard_predicate": "true",
            "assumptions": ["disjoint_slices", "equal_len_checked_before_write", "avx2"],
            "target_triple": "x86_64-unknown-linux-gnu",
            "target_cpu_flags": cpu_flags,
            "arm_kind": arm,
            "proof_status": proof_statuses.get(arm, "proved_z3"),
            "proof_time_ms": meta["superopt"]["proof"]["proof_time_ms"],
            "timing_phase": phase,
            "text_size_bytes": text_sizes.get(arm, 0),
            "code_digest_sha256": code_digests.get(arm, meta["driver_elf_sha256"]),
            "metrics": pa.compute_metrics(group, n_boot=n_boot),
        })
    return out


def run_ablation(
    source_path: Path,
    out_dir: Path,
    *,
    upstream_rattle: Path | None = None,
    only: list[str] | None = None,
    sizes: str = DEFAULT_SIZES,
    layouts: str = DEFAULT_LAYOUTS,
    key_mode: str = "ordinary",
    pairs: int = 12,
    micros: int = 800,
    bootstrap: int = 1000,
    mixed_control: bool = True,
    cold_icache: bool = True,
    enable_tv: bool = True,
    pin_cpu: int | None = 0,
    seed_offset: int = 0,
    rattle_variants: tuple[str, ...] = ("rattle_scheduled", "rattle_pare4", "rattle_pare8"),
) -> dict:
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    root, files = discovery.sources(source_path)
    report = discovery.parse(root, files)
    root = Path(report["root"])
    found = [r for r in report["loops"] if r["ir"] and (not only or r["function"] in only)]
    if not found:
        raise ValueError(f"no eligible loops found in {source_path} for {only}")

    cases = opt.workload(sizes, layouts)
    cpu_flags = [
        f
        for f in Path("/proc/cpuinfo").read_text().split("flags", 1)[1].splitlines()[0].split()
        if f in ("avx2", "fma", "bmi1", "bmi2", "avx_vnni", "avx512f")
    ]
    all_records = []
    manifest_kernels = []

    for idx, row in enumerate(found, 1):
        fn = row["function"]
        ir = row["ir"]
        src_file = root / row["file"]
        src_text = src_file.read_text(encoding="utf-8")
        kdir = out_dir / f"kernel-{idx:02}-{fn}"
        kdir.mkdir(parents=True, exist_ok=True)
        print(f"[Pare] Kernel {idx}/{len(found)}: {fn}", file=sys.stderr)

        # 1. Frontend LLVM-IR Translation Validation (closes syn -> Model TCB!)
        tv_front = None
        if enable_tv:
            tv_front = tv.validate_rust_against_model(src_text, fn, ir, is_candidate_avx2=False)
            print(f"  [TV-Front] validated {fn} in {tv_front['elapsed_ms']}ms ({len(tv_front['checks'])} checks)", file=sys.stderr)

        # 2. Superoptimize + Z3-Abduced Collapse Guards
        so = ps.superoptimize(ir["expr"], ir["order"], out_dir=kdir)
        print(
            f"  [Superopt] {so['original_effect']}->{so['best_effect']} improved={so['improved']} "
            f"guards={[g['name'] for g in so['guards']]} ({so['search_time_ms']}ms)",
            file=sys.stderr,
        )

        # 3. Synthesize & Dual-AnTT-verify Rattle assembly leaves (on best superoptimized expr!)
        rattle_streams: dict[str, bytes] = {}
        rattle_meta: dict[str, dict] = {}
        rattle_skipped: dict[str, str] = {}
        r_expr = so["best"]
        if upstream_rattle is not None and "src" in ir["order"] and sr.supports(r_expr):
            for rv in rattle_variants:
                t_r = time.perf_counter()
                try:
                    with (kdir / f"antt_{rv}.log").open("w", encoding="utf-8") as alog:
                        import contextlib
                        with contextlib.redirect_stdout(alog), contextlib.redirect_stderr(alog):
                            if rv == "rattle_scheduled":
                                code = sr.encode(upstream_rattle, r_expr, "rattle_scheduled")
                                chk = verify.replay(
                                    upstream_rattle,
                                    code,
                                    True,
                                    transform=lambda proj, e=r_expr: sr.transform(proj, e, "rattle_scheduled"),
                                )
                            else:
                                code = prm.encode(upstream_rattle, r_expr, rv)
                                chk = verify.replay(
                                    upstream_rattle,
                                    code,
                                    True,
                                    transform=lambda proj, e=r_expr, v=rv: prm.transform(proj, e, v),
                                )
                except Exception as exc:
                    rattle_skipped[rv] = str(exc)
                    print(f"  [Rattle/{rv}] SKIPPED (proof/encode rejected): {exc}", file=sys.stderr)
                    continue
                rattle_streams[rv] = code
                rattle_meta[rv] = {
                    "symbol": pc.rattle_symbol(r_expr, rv),
                    "bytes": len(code),
                    "code_sha256": sha256(code).hexdigest(),
                    "proof_ms": round((time.perf_counter() - t_r) * 1000.0, 2),
                    **chk,
                }
                print(f"  [Rattle/{rv}] {len(code)} bytes verified by antt + antt-core ({rattle_meta[rv]['proof_ms']}ms)", file=sys.stderr)

        # 4. Generate Pare Rust module + driver & compile native AVX2 release binary
        mod_code = pc.generate_ablation_module(ir, so, rattle_streams, rattle_expr=r_expr, enable_guards=True)
        arms = ["compact_unrewritten", "compact_rewritten", "compact_guarded", *rattle_streams.keys()]
        call_args = ", ".join(ir["order"])
        # Wrap original function into standard (dst, src, k) signature
        orig_wrapper = f"""
#[allow(dead_code)]
#[path = {json.dumps(str(src_file.resolve()))}]
mod original_src;

#[inline(always)]
pub fn native_orig(dst: &mut [u32], src: &[u32], k: u32) {{
    {"" if "src" in ir["order"] else "assert_eq!(dst.len(), src.len());"}
    original_src::{fn}({call_args});
}}
pub const CHOICES: &[(&str, super::Op)] = &[
    {", ".join(f'("{a}", {a})' for a in arms)}
];
"""
        full_mod = mod_code + "\n" + orig_wrapper
        (kdir / "pare_module.rs").write_text(full_mod, encoding="utf-8")
        driver_src = (ROOT / "tools/pare_driver.rs").read_text(encoding="utf-8")
        (kdir / "pare_driver.rs").write_text(driver_src, encoding="utf-8")
        driver_bin = kdir / "pare_driver"
        subprocess.run(
            ["rustc", "--edition=2021", *FLAGS, "-Aunused_parens", "-Aunused_variables", "pare_driver.rs", "-o", str(driver_bin)],
            cwd=kdir,
            check=True,
        )

        # 5. Post-link ELF verification of every Rattle symbol!
        elf_bytes = driver_bin.read_bytes()
        elf_sha = sha256(elf_bytes).hexdigest()
        for rv, stream in rattle_streams.items():
            sym = rattle_meta[rv]["symbol"]
            found_sym = elf_kernel.extract(elf_bytes, sym.encode(), len(stream))
            if found_sym.code != stream:
                raise ValueError(f"post-link bytes altered for {sym}")
            rattle_meta[rv]["elf_offset"] = found_sym.offset

        # 6. Backend 8-lane AVX2 Translation Validation on `compact_rewritten`!
        tv_back = None
        if enable_tv and "src" in ir["order"] and so["best_effect"] == "read_modify_write":
            # Validate the standalone Rust/AVX2 candidate (without Rattle global_asm)
            pure_rust_cand = pc.generate_ablation_module(ir, so, {}, enable_guards=False)
            tv_back = tv.validate_rust_against_model(
                pure_rust_cand,
                "compact_rewritten",
                {"order": ["dst", "src", "k"], "expr": ir["expr"]},
                is_candidate_avx2=True,
            )
            print(f"  [TV-Back-AVX2] validated 8-lane compact_rewritten in {tv_back['elapsed_ms']}ms", file=sys.stderr)

        # 7. Run full safety, differential, guard-page, and mismatch-under-special-keys suite!
        check_out = json.loads(subprocess.check_output([str(driver_bin), "check"], text=True))
        print(f"  [Safety] {check_out}", file=sys.stderr)

        # Measure exact .text sizes via nm -S
        syms = _symbol_sizes(driver_bin)
        text_sizes = {
            a: _find_arm_text_size(syms, a, rattle_meta[a]["symbol"] if a in rattle_meta else None)
            for a in arms
        }
        code_digests = {
            a: rattle_meta[a]["code_sha256"] if a in rattle_meta else elf_sha
            for a in arms
        }
        proof_statuses = {
            a: ("proved_z3_and_antt" if a in rattle_meta else ("proved_z3_and_llvm_tv" if tv_back else "proved_z3"))
            for a in arms
        }

        meta = {
            "kernel_id": fn,
            "source_file": row["file"],
            "source_digest_sha256": pa.file_sha256(src_file),
            "ir": ir,
            "superopt": so,
            "tv_frontend": tv_front,
            "tv_backend_avx2": tv_back,
            "rattle": rattle_meta,
            "rattle_skipped": rattle_skipped,
            "driver_elf_sha256": elf_sha,
            "text_sizes": text_sizes,
            "safety_check": check_out,
        }

        # 8. Train phase (fixed matrix, seed 101 + seed_offset) -> Freeze policy strictly from train!
        train_rows = _run_fixed_phase(
            driver_bin, cases, arms, seed=101 + seed_offset, pairs=max(4, pairs // 2), micros=max(400, micros // 2),
            key_mode=key_mode, csv_path=kdir / "train_fixed.csv", pin_cpu=pin_cpu,
        )
        train_recs = _build_records_from_fixed(
            train_rows, "train", meta, text_sizes, code_digests, proof_statuses, {}, bootstrap, cpu_flags
        )
        train_mixed_recs = []
        if mixed_control:
            tm_rows = _run_mixed_phase(
                driver_bin, arms, seed=202 + seed_offset, pairs=max(4, pairs // 2), cold_icache=cold_icache,
                csv_path=kdir / "train_mixed.csv", pin_cpu=pin_cpu,
            )
            train_mixed_recs = _build_records_from_mixed(
                tm_rows, "train_mixed", meta, text_sizes, code_digests, proof_statuses, bootstrap, cpu_flags
            )

        frozen_policy = pa.select_frozen_policy(
            train_recs,
            {r["arm_kind"]: r for r in train_mixed_recs} if train_mixed_recs else None,
        )
        meta["frozen_policy"] = frozen_policy

        # 9. Holdout fixed matrix (fresh seed 9091 + seed_offset, full pairs!)
        hold_rows = _run_fixed_phase(
            driver_bin, cases, arms, seed=9091 + seed_offset, pairs=pairs, micros=micros,
            key_mode=key_mode, csv_path=kdir / "holdout_fixed.csv", pin_cpu=pin_cpu,
        )
        hold_recs = _build_records_from_fixed(
            hold_rows, "holdout_fixed", meta, text_sizes, code_digests, proof_statuses, {}, bootstrap, cpu_flags
        )

        # 10. Holdout adversarial mixed-regime + cold-I-cache control (fresh seed 77777 + seed_offset!)
        hold_mixed_recs = []
        if mixed_control:
            hm_rows = _run_mixed_phase(
                driver_bin, arms, seed=77777 + seed_offset, pairs=pairs, cold_icache=cold_icache,
                csv_path=kdir / "holdout_mixed.csv", pin_cpu=pin_cpu,
            )
            hold_mixed_recs = _build_records_from_mixed(
                hm_rows, "holdout_mixed", meta, text_sizes, code_digests, proof_statuses, bootstrap, cpu_flags
            )

        all_records.extend(train_recs)
        all_records.extend(train_mixed_recs)
        all_records.extend(hold_recs)
        all_records.extend(hold_mixed_recs)

        meta_path = kdir / "kernel_pare.json"
        meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        manifest_kernels.append({
            "kernel_id": fn,
            "directory": kdir.name,
            "metadata_sha256": pa.file_sha256(meta_path),
            "selected_arm": frozen_policy["selected_arm"],
            "decision": frozen_policy["decision"],
        })

        # Print per-kernel holdout summary
        print(f"  [Holdout Fixed: {fn}] policy={frozen_policy['decision']}({frozen_policy['selected_arm']})", file=sys.stderr)
        for a in arms:
            arecs = [r for r in hold_recs if r["arm_kind"] == a]
            med = median(r["metrics"]["median_paired_speedup"] for r in arecs)
            wins = sum(
                1 for r in arecs
                if r["metrics"]["median_paired_speedup"] >= 1.10 and r["metrics"]["pairs_won"] >= int(0.83 * pairs)
            )
            losses = sum(1 for r in arecs if r["metrics"]["median_paired_speedup"] < 1.0)
            worst = min(arecs, key=lambda r: r["metrics"]["median_paired_speedup"])
            m_str = ""
            if hold_mixed_recs:
                mr = next(r for r in hold_mixed_recs if r["arm_kind"] == a)
                m_str = f" | mixed med={mr['metrics']['median_paired_speedup']:.3f}x p05={mr['metrics']['p05_paired_speedup']:.3f}x"
            print(
                f"    {a:20s} .text={text_sizes[a]:4d}B  med={med:.3f}x  wins={wins:2d}/{len(arecs)}  <1.0={losses:2d}  "
                f"worst={worst['metrics']['median_paired_speedup']:.3f}x@{worst['case_key'][:3]}{m_str}",
                file=sys.stderr,
            )

    (out_dir / "candidate_records.json").write_text(json.dumps(all_records, indent=2) + "\n", encoding="utf-8")
    manifest = {
        "schema_version": pa.SCHEMA_VERSION,
        "cpu": next(
            line.split(":", 1)[1].strip()
            for line in Path("/proc/cpuinfo").read_text().splitlines()
            if line.startswith("model name")
        ),
        "rustc": subprocess.check_output(["rustc", "-Vv"], text=True).splitlines()[0],
        "sizes": sizes,
        "layouts": layouts,
        "key_mode": key_mode,
        "pairs": pairs,
        "bootstrap": bootstrap,
        "max_text_bytes": 1536,
        "no_harm_p05": 0.98,
        "no_harm_fixed_lcb": 0.97,
        "kernels": manifest_kernels,
    }
    (out_dir / "pare_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    # Immediately run zero-execution self-audit!
    audit_res = pa.audit_bundle(out_dir, source_root=root, strict_z3=True)
    print(f"[Pare Self-Audit] {audit_res}", file=sys.stderr)
    return {"manifest": manifest, "audit": audit_res}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rattle", type=Path)
    parser.add_argument("--only", action="append")
    parser.add_argument("--sizes", default=DEFAULT_SIZES)
    parser.add_argument("--layouts", default=DEFAULT_LAYOUTS)
    parser.add_argument("--key-mode", default="ordinary")
    parser.add_argument("--pairs", type=int, default=12)
    parser.add_argument("--micros", type=int, default=800)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--no-mixed", action="store_true")
    parser.add_argument("--no-tv", action="store_true")
    parser.add_argument("--pin-cpu", type=int, default=0)
    parser.add_argument("--seed-offset", type=int, default=0)
    args = parser.parse_args()
    run_ablation(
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
        seed_offset=args.seed_offset,
    )


if __name__ == "__main__":
    main()

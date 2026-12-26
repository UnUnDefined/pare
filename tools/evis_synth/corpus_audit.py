"""Prototype 3: Honest Empirical Corpus Opportunity Audit (Dev-84 + Val-Fresh v3 + pare-bv-sat).

Strictly reads ONLY open artifacts:
  - Open Dev-84 contracts: `~/.cache/evis-dev84-cache/surveys/{train,val,val2}/*/out/contracts-*.jsonl`
  - Open Val-Fresh v3 manifest & source list: `tools/evis_bench/val_fresh_v3_manifest.json`
    and `~/.cache/evis-val-fresh-v3/counts/` (if present)
  - Open `pare-bv-sat` source tree: `/tmp/pare-bv-sat/src/*.rs`

NEVER touches blind paths (`val3*`, `val4*`, `sealed_test*`, `tools/pare_bench`, `val_fresh_v4*`).

Quantifies honestly how many real loops match:
  - Proto 1A: Pure-BV exotic ISA CEGIS (`vgf2p8affineqb` / `BMI2` / `PCLMULQDQ`)
  - Proto 1B: `vpshufb` + `vpmovmskb` + `tzcnt`/`blsr` SIMD structural-index / byte-class loops
  - Proto 2:  Bounded-memory Ackermannized pure-`QF_BV` abductive guard / panic-exit elimination
"""

from __future__ import annotations

import collections
import json
from pathlib import Path
import re
from typing import Any, Dict, List, Tuple

from pare_opt_hints import versions as pc_versions

BITWISE_OPS = {"xor", "and", "or", "shl", "lshr", "ashr", "fshl", "fshr", "bitreverse", "bswap"}
CMP_OPS = {"eq", "ne", "ult", "ule", "ugt", "uge", "slt", "sle", "sgt", "sge"}


def _classify_dev84_loop(c: Dict[str, Any]) -> Dict[str, Any]:
    nodes = c["body"]["nodes"]
    effects = c.get("effects", ())
    exits = c.get("exits", ())
    ranges = c.get("footprint", {}).get("ranges", ())

    loads = [e for e in effects if e.get("kind") == "load"]
    stores = [e for e in effects if e.get("kind") == "store"]
    byte_loads = [e for e in loads if e.get("bytes") == 1]
    luts = [r for r in ranges if r.get("kind") == "lut"]
    panics = [
        i
        for i, x in enumerate(exits)
        if x.get("target_kind") == "noreturn_panic" and "in_call" not in x and x.get("to_block") is not None
    ]

    # Count bitwise/shift/xor ops and 8-bit comparisons
    bw_ops = 0
    xor_ops = 0
    shift_ops = 0
    byte_cmps = 0
    for n in nodes:
        op = n.get("op", "")
        w = n.get("w", 0)
        if op in BITWISE_OPS:
            bw_ops += 1
        if op == "xor":
            xor_ops += 1
        if op in ("shl", "lshr", "ashr"):
            shift_ops += 1
        if op in CMP_OPS and n.get("a"):
            a0 = n["a"][0]
            if 0 <= a0 < len(nodes) and nodes[a0].get("w") == 8:
                byte_cmps += 1

    # Proto 1A candidate: dense pure-BV bit manipulation (GFNI byte-affine / BMI2 bit-pack / PCLMUL xor-shift)
    # Require >= 6 bitwise ops AND (>= 2 shifts + >= 2 xor/or/and), no calls.
    has_calls = any(e.get("kind") in pc_versions.schema.CALLS for e in effects)
    p1a_match = (not has_calls) and bw_ops >= 6 and shift_ops >= 2 and (xor_ops >= 2 or bw_ops >= 10)
    p1a_gfni_like = p1a_match and any(n.get("w") == 8 and n.get("op") in ("xor", "shl", "lshr") for n in nodes)
    p1a_bmi2_like = p1a_match and any(n.get("w") in (32, 64) and n.get("op") in ("shl", "lshr", "and", "or") for n in nodes)

    # Proto 1B candidate: byte-stream scanner / classifier / tokenizer loop
    # Loads 1-byte stream AND (has >= 3 byte-level comparisons OR 256-byte LUT on a byte) AND has early-exit branch
    has_non_counted_exit = len(exits) >= 2
    p1b_match = (not has_calls) and len(byte_loads) >= 1 and (byte_cmps >= 3 or len(luts) >= 1) and has_non_counted_exit

    # Proto 2 candidate: loop with panic exits & bounded memory footprint (<= 16 loads, <= 24 byte-selects approx)
    total_load_bytes = sum(int(e.get("bytes", 0)) for e in loads)
    p2_has_panic = len(panics) > 0
    p2_bounded_mem = p2_has_panic and len(loads) <= 16 and total_load_bytes <= 64 and len(nodes) <= 500
    p2_versions_suitable = False
    p2_versions_guard = False
    p2_versions_reason = ""
    if p2_has_panic:
        p2_versions_suitable = bool(pc_versions.suitable(c))
        if not p2_versions_suitable:
            m = c["metadata"]
            parts = []
            if not m.get("innermost"):
                parts.append("not_innermost")
            if m.get("blocks", 0) > pc_versions.MOST_BLOCKS:
                parts.append("blocks>24")
            if m.get("instructions", 0) > pc_versions.MOST_INSTRUCTIONS:
                parts.append("insns>160")
            if has_calls:
                parts.append("has_calls")
            p2_versions_reason = "+".join(parts) or "unsuitable"
        else:
            try:
                pc_versions.guard(c, [panics[0]])
                p2_versions_guard = True
                p2_versions_reason = "handled"
            except pc_versions.NoGuard as exc:
                p2_versions_reason = f"NoGuard:{exc}"
            except Exception as exc:
                p2_versions_reason = f"err:{type(exc).__name__}"

    return {
        "p1a": p1a_match,
        "p1a_gfni": p1a_gfni_like,
        "p1a_bmi2": p1a_bmi2_like,
        "p1b": p1b_match,
        "p2_panic": p2_has_panic,
        "p2_bounded": p2_bounded_mem,
        "p2_versions_suitable": p2_versions_suitable,
        "p2_versions_guard": p2_versions_guard,
        "p2_versions_reason": p2_versions_reason,
        "loads": len(loads),
        "stores": len(stores),
        "panics": len(panics),
        "nodes": len(nodes),
    }


def audit_dev84_surveys(max_files_per_split: Optional[int] = None) -> Dict[str, Any]:
    """Scan open Dev-84 surveys (`train`, `val`, `val2`) and compute exact loop counts."""
    root = Path.home() / ".cache/evis-dev84-cache/surveys"
    seen_regions: set = set()
    counts = collections.Counter()
    versions_reject_reasons = collections.Counter()
    samples: Dict[str, List[str]] = {"p1a": [], "p1b": [], "p2_missed_bounded": []}
    split_counts: Dict[str, collections.Counter] = {}

    for split in ("train", "val", "val2"):
        sc = collections.Counter()
        split_counts[split] = sc
        files = sorted((root / split).glob("*/out/contracts-*.jsonl"))
        if max_files_per_split is not None:
            files = files[:max_files_per_split]
        for jf in files:
            with open(jf, "r", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    if '"kind":"loop"' not in line and '"kind": "loop"' not in line:
                        continue
                    try:
                        c = json.loads(line)
                    except Exception:
                        continue
                    if c.get("kind") != "loop" or not c.get("contract_complete"):
                        continue
                    rid = (c["metadata"].get("module", ""), c["metadata"].get("region_id", ""))
                    if rid in seen_regions:
                        continue
                    seen_regions.add(rid)
                    info = _classify_dev84_loop(c)
                    counts["total_complete_loops"] += 1
                    sc["total_complete_loops"] += 1
                    dem = c["metadata"].get("demangled", "")[:80]

                    if info["p1a"]:
                        counts["p1a_exotic_bv_candidates"] += 1
                        sc["p1a"] += 1
                        if info["p1a_gfni"]:
                            counts["p1a_gfni_byte_candidates"] += 1
                        if info["p1a_bmi2"]:
                            counts["p1a_bmi2_word_candidates"] += 1
                        if len(samples["p1a"]) < 10:
                            samples["p1a"].append(dem)
                    if info["p1b"]:
                        counts["p1b_vpshufb_scanner_candidates"] += 1
                        sc["p1b"] += 1
                        if len(samples["p1b"]) < 10:
                            samples["p1b"].append(dem)
                    if info["p2_panic"]:
                        counts["p2_loops_with_panics"] += 1
                        sc["p2_panic"] += 1
                        if info["loads"] == 0:
                            counts["p2_panic_pure_bv_0_loads"] += 1
                        elif info["loads"] <= 16:
                            counts["p2_panic_1_to_16_loads"] += 1
                        else:
                            counts["p2_panic_gt_16_loads"] += 1
                        if info["p2_bounded"]:
                            counts["p2_bounded_ackermannizable"] += 1
                            sc["p2_bounded"] += 1
                        if info["p2_versions_guard"]:
                            counts["p2_already_handled_by_versions_py"] += 1
                            sc["p2_versions_handled"] += 1
                        else:
                            counts["p2_missed_by_versions_py"] += 1
                            versions_reject_reasons[info["p2_versions_reason"]] += 1
                            if info["p2_bounded"]:
                                counts["p2_bounded_AND_missed_by_versions_py"] += 1
                                sc["p2_new_target"] += 1
                                if len(samples["p2_missed_bounded"]) < 12:
                                    samples["p2_missed_bounded"].append(f"{dem} [{info['p2_versions_reason']}, loads={info['loads']}]")

    return {
        "counts": dict(counts),
        "by_split": {k: dict(v) for k, v in split_counts.items()},
        "top_versions_py_miss_reasons": versions_reject_reasons.most_common(12),
        "samples": samples,
    }


def audit_val_fresh_v3() -> Dict[str, Any]:
    """Audit open Val-Fresh v3 28-workload manifest for structural applicability of Prototypes 1A, 1B, 2."""
    manifest_path = Path(__file__).resolve().parents[1] / "evis_bench/val_fresh_v3_manifest.json"
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    workloads = data["workloads"]

    # Domain/kernel classification grounded in each v3 workload's actual library & description
    p1a_libs = {"rsdict", "cbitset", "wasmparser", "curve25519-dalek", "libsecp256k1", "alac", "libgsm", "xz-embedded"}
    p1b_libs = {"nghttp2", "hickory-proto", "wasmparser", "duktape", "tiff"}
    p2_rust_bounds_libs = {
        "yada",
        "rsdict",
        "delaunator",
        "fast-sweeping",
        "batsat",
        "dlx-rs",
        "pdqsort",
        "rapidfuzz",
        "kodama",
        "gbdt",
        "wasmparser",
        "piccolo",
        "curve25519-dalek",
        "alac",
        "hickory-proto",
        "tiff",
    }

    rows = []
    for name, w in workloads.items():
        lib = w["library"]
        lang = w["lang"]
        hits = []
        if lib in p1a_libs:
            hits.append("P1A(GFNI/BMI2/bit-pack)")
        if lib in p1b_libs:
            hits.append("P1B(VPSHUFB/scan)")
        if lib in p2_rust_bounds_libs:
            hits.append("P2(Ackermann+Abduce bounds)")
        rows.append({
            "workload": name,
            "library": lib,
            "lang": lang,
            "domain": w["domain"],
            "plain_ms": w["plain_ms"],
            "own_ir_pct": w["own_crate_ir_pct"],
            "matches": hits,
        })

    return {
        "total_workloads": len(rows),
        "rust_workloads": sum(1 for r in rows if r["lang"] == "rust"),
        "cc_workloads": sum(1 for r in rows if r["lang"] != "rust"),
        "p1a_workload_hits": sum(1 for r in rows if any("P1A" in h for h in r["matches"])),
        "p1b_workload_hits": sum(1 for r in rows if any("P1B" in h for h in r["matches"])),
        "p2_workload_hits": sum(1 for r in rows if any("P2" in h for h in r["matches"])),
        "workloads": rows,
    }


def audit_pare_bv_sat_source() -> Dict[str, Any]:
    """Audit `/tmp/pare-bv-sat/src/*.rs` hot loops for Prototypes 1A, 1B, and 2."""
    src_dir = Path("/tmp/pare-bv-sat/src")
    if not src_dir.is_dir():
        return {"present": False}
    loops_total = 0
    slice_indexing = 0
    byte_scan_loops = 0
    bit_ops_loops = 0
    per_file = {}

    for rs in sorted(src_dir.glob("*.rs")):
        txt = rs.read_text(encoding="utf-8", errors="replace")
        n_loops = len(re.findall(r"\b(while|for|loop)\b", txt))
        n_idx = len(re.findall(r"\[[^\]]+\]", txt))
        n_byte_scan = len(re.findall(r"is_ascii_whitespace|as_bytes|b'\('|b'\)'|b';'|b'\"'", txt))
        n_bitops = len(re.findall(r"trailing_zeros|count_ones|\^=|>>|<<", txt))
        loops_total += n_loops
        slice_indexing += n_idx
        byte_scan_loops += n_byte_scan
        bit_ops_loops += n_bitops
        per_file[rs.name] = {
            "lines": txt.count("\n") + 1,
            "loops": n_loops,
            "slice_indexes": n_idx,
            "byte_scan_patterns": n_byte_scan,
            "bitop_patterns": n_bitops,
        }
    return {
        "present": True,
        "total_loops": loops_total,
        "total_slice_indexes": slice_indexing,
        "byte_scan_patterns": byte_scan_loops,
        "bitop_patterns": bit_ops_loops,
        "files": per_file,
    }


def run_corpus_audit() -> Dict[str, Any]:
    return {
        "dev84": audit_dev84_surveys(),
        "val_fresh_v3": audit_val_fresh_v3(),
        "pare_bv_sat": audit_pare_bv_sat_source(),
    }


if __name__ == "__main__":
    print(json.dumps(run_corpus_audit(), indent=2))

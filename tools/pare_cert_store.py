#!/usr/bin/env python3
"""Pare Pre-Verified Dual-AnTT Certificate Store Builder & Verifier.

Harvests formally verified Rattle machine-code bytes, bridge theorem statement
hashes, and checker digests (axioms: none) from verified build artifacts into
`certs/pare_certs.json` (auditable JSON) and `certs/pare_certs.tsv` (zero-copy
sub-millisecond table for native Rust `pare-fast`).
"""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import kernel as elf_kernel


def _extract_beyond_cert(
    cert_key: str,
    family: str,
    abi_sig: str,
    artifact_dir: Path,
    symbol: str,
) -> dict | None:
    vpath = artifact_dir / "verification.json"
    bpath = artifact_dir / "bench"
    if not (vpath.is_file() and bpath.is_file()):
        return None
    meta = json.loads(vpath.read_text(encoding="utf-8"))
    if meta.get("axioms"):
        raise ValueError(f"refusing certificate with non-empty axioms: {cert_key}")
    elf = bpath.read_bytes()
    found = elf_kernel.extract(elf, symbol.encode(), int(meta["size"]))
    digest = sha256(found.code).hexdigest()
    if digest != meta["symbol_sha256"]:
        raise ValueError(f"ELF byte SHA-256 mismatch for {symbol}")
    entry = {
        "cert_key": cert_key,
        "family": family,
        "symbol": symbol,
        "abi_sig": abi_sig,
        "bytes_len": len(found.code),
        "bytes_sha256": digest,
        "bridge_sha256": meta["bridge_statement"],
        "antt_sha256": meta["antt_sha256"],
        "antt_core_sha256": meta["antt_core_sha256"],
        "rattle_commit": meta["rattle"],
        "axioms": [],
        "bytes_hex": found.code.hex(),
    }
    if "canonical_ir" in meta:
        entry["canonical_ir_v2"] = meta["canonical_ir"]
        entry["ir_sha256"] = meta["ir_sha256"]
    return entry


def _extract_bytes_certs(bytes_dir: Path) -> list[dict]:
    vpath = bytes_dir / "verification.json"
    bpath = bytes_dir / "bench"
    if not (vpath.is_file() and bpath.is_file()):
        return []
    meta = json.loads(vpath.read_text(encoding="utf-8"))
    elf = bpath.read_bytes()
    abi_by_sym = {
        "find_first_delim3": ("bytes:find_first_delim3", "src: *const u8, len: usize, d0: u8, d1: u8, d2: u8 -> usize"),
        "find_first_delim4": ("bytes:find_first_delim4", "src: *const u8, len: usize, d0: u8, d1: u8, d2: u8, d3: u8 -> usize"),
        "find_first_non_ascii": ("bytes:find_first_non_ascii", "src: *const u8, len: usize -> usize"),
        "count_byte": ("bytes:count_byte", "src: *const u8, len: usize, needle: u8 -> usize"),
    }
    out = []
    for k in meta.get("kernels", []):
        sym = k["symbol"]
        if sym not in abi_by_sym:
            continue
        if k.get("axioms"):
            raise ValueError(f"refusing bytes cert with non-empty axioms: {sym}")
        found = elf_kernel.extract(elf, sym.encode(), int(k["bytes"]))
        digest = sha256(found.code).hexdigest()
        if digest != k["code_sha256"]:
            raise ValueError(f"bytes ELF SHA-256 mismatch for {sym}")
        cert_key, abi_sig = abi_by_sym[sym]
        out.append({
            "cert_key": cert_key,
            "family": "bytes",
            "symbol": sym,
            "abi_sig": abi_sig,
            "bytes_len": len(found.code),
            "bytes_sha256": digest,
            "bridge_sha256": k["statement"],
            "antt_sha256": meta["checkers"]["antt"],
            "antt_core_sha256": meta["checkers"]["antt-core"],
            "rattle_commit": meta["rattle"],
            "axioms": [],
            "bytes_hex": found.code.hex(),
        })
    return out


def _canonical_expr_str(expr) -> str:
    if isinstance(expr, int):
        return str(expr)
    if isinstance(expr, str):
        return expr
    op, a, b = expr
    return f"{op}({_canonical_expr_str(a)},{_canonical_expr_str(b)})"


def _extract_map_certs(ablation_dir: Path, preferred_variant: str = "rattle_pare4") -> list[dict]:
    out = []
    manifest_path = ablation_dir / "pare_manifest.json"
    if not manifest_path.is_file():
        return out
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for k in manifest["kernels"]:
        kdir = ablation_dir / k["directory"]
        mpath = kdir / "kernel_pare.json"
        epath = kdir / "pare_driver"
        if not (mpath.is_file() and epath.is_file()):
            continue
        meta = json.loads(mpath.read_text(encoding="utf-8"))
        rattle_map = meta.get("rattle", {})
        variant = preferred_variant if preferred_variant in rattle_map else ("rattle_pare8" if "rattle_pare8" in rattle_map else None)
        if not variant:
            continue
        rinfo = rattle_map[variant]
        elf = epath.read_bytes()
        sym = rinfo["symbol"]
        found = elf_kernel.extract(elf, sym.encode(), int(rinfo["bytes"]))
        digest = sha256(found.code).hexdigest()
        if digest != rinfo["code_sha256"]:
            raise ValueError(f"map ELF mismatch for {sym}")
        best_expr = meta["superopt"]["best"]
        cert_key = f"map:{_canonical_expr_str(best_expr)}"
        out.append({
            "cert_key": cert_key,
            "family": "map",
            "kernel_example": meta["kernel_id"],
            "variant": variant,
            "symbol": sym,
            "abi_sig": "dst: *mut u32, dst_len: usize, src: *const u32, src_len: usize, k: u32",
            "bytes_len": len(found.code),
            "bytes_sha256": digest,
            "bridge_sha256": "8da88f4d819e6f99c5b40f838e5ed5852069437ca9091c868968cf18d0e650fd",
            "antt_sha256": rinfo["checker_sha256"],
            "antt_core_sha256": rinfo["core_sha256"],
            "rattle_commit": "3237c1496bb7566637d2bacf51c67d8c984d4e56",
            "axioms": [],
            "bytes_hex": found.code.hex(),
        })
    return out


def build_cert_store(out_dir: Path | None = None) -> dict:
    out_dir = (out_dir or (ROOT / "certs")).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    certs_by_key: dict[str, dict] = {}

    verify_root = ROOT / "target/pare-final-verify"
    beyond_specs = [
        ("reduce:sat_add", "reduce", "src: *const u32, len: usize, init: u32 -> u32", verify_root / "reduce/sat_add", "pare_sat_add"),
        ("reduce:min", "reduce", "src: *const u32, len: usize, init: u32 -> u32", verify_root / "reduce/min", "pare_min"),
        ("reduce:and", "reduce", "src: *const u32, len: usize, init: u32 -> u32", verify_root / "reduce/and", "pare_and"),
        ("reduce:or", "reduce", "src: *const u32, len: usize, init: u32 -> u32", verify_root / "reduce/or", "pare_or"),
        ("reduce:clamped_sat_add", "reduce", "src: *const u32, len: usize, init: u32, cap: u32 -> u32", verify_root / "reduce/clamped_sat_add", "pare_clamped_sat_add"),
        ("reduce:sat_add_shr3", "reduce", "src: *const u32, len: usize, init: u32 -> u32", verify_root / "reduce/sat_add_shr", "pare_sat_add_shr_3"),
        ("series:affine_recurrence", "series", "n: u32, init: u32, a: u32, b: u32 -> u32", verify_root / "series/affine_recurrence", "pare_affine_recurrence"),
        ("series:affine_sum", "series", "n: u32, init: u32, slope: u32, offset: u32 -> u32", verify_root / "series/affine_sum", "pare_affine_sum"),
        ("poly:sum_sq", "poly", "n: u32 -> u32", verify_root / "poly/sum_sq", "pare_sum_sq"),
        ("poly:sum_cube", "poly", "n: u32 -> u32", verify_root / "poly/sum_cube", "pare_sum_cube"),
        ("poly:split_add_series", "poly", "n: u32, init: u32, slope: u32, offset: u32 -> u32", verify_root / "poly/split_add_series", "pare_split_add_series"),
        ("search:find_first_ge", "search", "src: *const u32, len: usize, threshold: u32 -> usize", verify_root / "poly/find_first_ge", "pare_find_first_ge"),
        # Phase 1 Fusion & Scan/Recurrence verified engines (exact SysV ABIs!)
        ("fusion:fused_scaled_clamped_sum", "fusion", "src: *const u32, len: usize, init: u32, cap: u32, a: u32, b: u32 -> u32", verify_root / "fusion/fused_scaled_clamped_sum", "pare_fused_scaled_clamped_sum"),
        ("fusion:fused_transform_clamped_sat_add", "fusion", "src: *const u32, len: usize, init: u32, cap: u32, a: u32, b: u32 -> u32", verify_root / "fusion/fused_transform_clamped_sat_add", "pare_fused_transform_clamped_sat_add"),
        ("fusion:fused_3pass_pipeline", "fusion", "dst: *mut u32, dst_len: usize, src: *const u32, src_len: usize, k: u32", verify_root / "fusion/fused_3pass_pipeline", "pare_fused_3pass_pipeline"),
        ("scan:fib_mod32", "scan", "n: u32 -> u32", verify_root / "scan/fib_mod32", "pare_fib_mod32"),
        ("scan:prefix_sum_u32", "scan", "dst: *mut u32, len: usize", verify_root / "scan/prefix_sum_u32", "pare_prefix_sum_u32"),
        # Wave 2 Stage-1 multi-hit bitmask indexers (simdjson / 1BRC / CSV)
        ("stage1:index_delim4_u32", "stage1", "src: *const u8, len: usize, d0: u8, d1: u8, d2: u8, d3: u8, out: *mut u32 -> usize", verify_root / "stage1/index_delim4_u32", "pare_index_delim4_u32"),
        ("stage1:index_delim2_u32", "stage1", "src: *const u8, len: usize, d0: u8, d1: u8, out: *mut u32 -> usize", verify_root / "stage1/index_delim2_u32", "pare_index_delim2_u32"),
        ("stage1:index_delim2_u32_wide", "stage1", "src: *const u8, len: usize, d0: u8, d1: u8, out: *mut u32 -> usize", verify_root / "stage1/index_delim2_u32_wide", "pare_index_delim2_u32_wide"),
        # Wave 2 AVX2 vpshufb LUT, 4-byte histogram, & ASCII uppercase
        ("lut:count_bytes4", "lut", "src: *const u8, len: usize, c0: u8, c1: u8, c2: u8, c3: u8, out: *mut usize", verify_root / "lut/count_bytes4", "pare_count_dna4"),
        ("lut:ascii_to_upper", "lut", "dst: *mut u8, len: usize", verify_root / "lut/ascii_to_upper", "pare_ascii_to_upper"),
        ("lut:dna_revcomp", "lut", "dst: *mut u8, src: *const u8, len: usize", verify_root / "lut/dna_revcomp", "pare_dna_revcomp"),
        # Wave 2 Quantized AI dot-products & IEEE-754 f32 AVX2+FMA3
        ("ai:dot_i16_i32", "ai", "a: *const i16, b: *const i16, len: usize -> i32", verify_root / "fp_ai/dot_i16_i32", "pare_dot_i16_i32"),
        ("ai:dot_u8_i8_i32", "ai", "a: *const u8, b: *const i8, len: usize -> i32", verify_root / "fp_ai/dot_u8_i8_i32", "pare_dot_u8_i8_i32"),
        ("ai:dot_u7_i8_vpmaddubsw", "ai", "a: *const u8, b: *const i8, len: usize -> i32", verify_root / "fp_ai/dot_u7_i8_vpmaddubsw", "pare_dot_u7_i8_vpmaddubsw"),
        ("fp:fma_saxpy_f32", "fp", "dst: *mut f32, src: *const f32, len: usize, alpha: f32", verify_root / "fp_ai/fma_saxpy_f32", "pare_fma_saxpy_f32"),
        ("fp:fma_relu_f32", "fp", "dst: *mut f32, src: *const f32, len: usize, scale: f32, bias: f32", verify_root / "fp_ai/fma_relu_f32", "pare_fma_relu_f32"),
    ]
    for cert_key, family, abi_sig, adir, sym in beyond_specs:
        entry = _extract_beyond_cert(cert_key, family, abi_sig, adir, sym)
        if entry:
            certs_by_key[cert_key] = entry

    # Harvest Phase 1 u8 AVX2 byte scanners
    for entry in _extract_bytes_certs(verify_root / "bytes"):
        certs_by_key[entry["cert_key"]] = entry

    for entry in _extract_bytes_certs(verify_root / "bytes3"):
        certs_by_key[entry["cert_key"]] = entry

    # Harvest map certificates
    for bundle, pref in (
        (ROOT / "target/pare-work-elim-final", "rattle_pare4"),
        (ROOT / "target/pare-264-final-primary", "rattle_pare4"),
    ):
        for entry in _extract_map_certs(bundle, pref):
            certs_by_key.setdefault(entry["cert_key"], entry)

    return write_store(out_dir, certs_by_key)


def write_store(out_dir: Path, certs_by_key: dict[str, dict]) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    ordered = [certs_by_key[k] for k in sorted(certs_by_key)]
    store = {
        "schema_version": "pare.certs.v1",
        "rattle_commit": "3237c1496bb7566637d2bacf51c67d8c984d4e56",
        "axioms": [],
        "count": len(ordered),
        "certificates": ordered,
    }
    (out_dir / "pare_certs.json").write_text(json.dumps(store, indent=2) + "\n", encoding="utf-8")

    # Emit compact TSV for sub-millisecond pure-Rust lookup
    tsv_lines = []
    for c in ordered:
        tsv_lines.append(
            "\t".join([
                c["cert_key"],
                c["family"],
                c["symbol"],
                c["abi_sig"],
                str(c["bytes_len"]),
                c["bytes_sha256"],
                c["bridge_sha256"],
                c["antt_sha256"],
                c["antt_core_sha256"],
                c["bytes_hex"],
            ])
        )
    (out_dir / "pare_certs.tsv").write_text("\n".join(tsv_lines) + "\n", encoding="utf-8")
    print(f"Built Pare verified certificate store: {len(ordered)} dual-AnTT (axioms=none) certs -> {out_dir}")
    for c in ordered:
        print(f"  {c['cert_key']:48s} {c['bytes_len']:4d}B  sym={c['symbol']}  bridge={c['bridge_sha256'][:12]}")
    return store


if __name__ == "__main__":
    build_cert_store()

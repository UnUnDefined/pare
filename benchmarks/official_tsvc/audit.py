"""Check both Pare locks, then inspect the actual linked ELF and native loops."""

import json
import re
import sys
from hashlib import sha256
from pathlib import Path

sys.path.insert(0, "../../tools")
from kernel import extract

BUILD = Path(".build")
HITS = {
    "s111_prefix_sum": "scan:prefix_sum_u32",
    "s311_sat_add_reduction": "reduce:sat_add",
    "s311_clamped_reduction": "reduce:clamped_sat_add",
    "s315_min_reduction": "reduce:min",
    "s3110_find_first_ge": "search:find_first_ge",
    "s_fusion_map_reduce": "fusion:fused_scaled_clamped_sum",
    "s_fusion_3pass_pipeline": "fusion:fused_3pass_pipeline",
    "s_work_elim_reconcile": "map:src",
    "s_work_elim_double_xor": "map:and(src,k)",
    "s_work_elim_blend": "map:xor(dst,and(k,xor(dst,src)))",
}
CONTROLS = {"s000_control_saxpy", "s311_control_wrapping_sum"}
PROBE = {"saxpy_direct": "map:add(dst,mul(src,k))"}


def require(ok, message):
    if not ok:
        raise SystemExit(f"TSVC audit failed: {message}")


def check_lock(directory, source, expected, controls, certs):
    lock_path = BUILD / directory / "pare.lock.json"
    lock = json.loads(lock_path.read_text())
    src = Path(source).read_bytes()
    names = set(re.findall(r"^pub fn (\w+)\(", src.decode(), re.M))
    require(names == expected.keys() | controls, f"unexpected functions in {source}")
    require(lock["source_sha256"] == sha256(src).hexdigest(), source)
    require(lock["verified_hits"] == len(expected) and lock["cache_misses"] == 0, lock_path)
    hits = lock["kernels"]
    require(len(hits) == len(expected), "wrong number of lock entries")
    require({h["function"]: h["canonical_ir"] for h in hits} == expected, "wrong lift or control")
    us = lock["elapsed_us"]
    print(f"{lock_path}: {us} us ({us/1000:.3f} ms), {len(hits)} hits, "
          f"0 cache misses, {len(controls)} unclassified")
    for h in hits:
        name = h["function"]
        cert = certs[h["canonical_ir"]]
        require(h["axioms"] == cert["axioms"] == [], name)
        for field in ("symbol", "family", "bytes_sha256", "bridge_sha256"):
            require(h[field] == cert[field], f"{name} {field}")
        require(h["bytes"] == cert["bytes_len"], name)
        module = (lock_path.parent / f"{name}.rs").read_bytes()
        require(sha256(module).hexdigest() == h["emitted_sha256"], name)
        for field in ("antt_sha256", "antt_core_sha256"):
            require(cert[field].encode() in module, f"{name} {field}")
        print(f"  {name} -> {h['canonical_ir']}")
    for name in sorted(controls):
        require(not (lock_path.parent / f"{name}.rs").exists(), f"stale {name}.rs")
        print(f"  {name} -> native (unclassified)")
    return hits


def prepare():
    store = json.loads(Path("../../certs/pare_certs.json").read_text())
    certs = {c["cert_key"]: c for c in store["certificates"]}
    require(store["axioms"] == [] and store["count"] == len(certs) == 31, "certificate store")
    check_lock("pare", "kernels.rs", HITS, CONTROLS, certs)
    check_lock("probe", "saxpy_probe.rs", PROBE, set(), certs)
    # Keep all emitted files byte-identical, including their crate attributes.
    with (BUILD / "verified.rs").open("w") as out:
        for directory, names in (("pare", HITS), ("probe", PROBE)):
            for name in names:
                print(f'#[path = "{directory}/{name}.rs"] mod {name};', file=out)
                print(f"pub use {name}::{name};", file=out)


def inspect():
    elf = (BUILD / "tsvc").read_bytes()
    asm = (BUILD / "binary.asm").read_text()
    bodies = dict(re.findall(r"^[0-9a-f]+ <(.+?)>:\n(.*?)(?=\n\n|\Z)", asm, re.M | re.S))
    for directory in ("pare", "probe"):
        lock = json.loads((BUILD / directory / "pare.lock.json").read_text())
        for h in lock["kernels"]:
            name = h["function"]
            symbol = h["symbol"] + "__" + name
            entry = extract(elf, symbol.encode(), h["bytes"])
            require(sha256(entry.code).hexdigest() == h["bytes_sha256"], symbol)
            wrapper = bodies[f"verified::{name}::{name}"]
            require(re.search(rf"\b(?:jmp|call)\s+{entry.address:x}\b", wrapper),
                    f"no transfer from {name} to {symbol}")
    print("All 11 linked kernels match their certificate bytes and are called by their wrappers.")

    # Check packed integer arithmetic, not mere SIMD register use (moves,
    # zeroing, etc.). Keep the function bodies for manual review of each pass.
    vec = {}
    with (BUILD / "native.asm").open("w") as out:
        for name in sorted(set(HITS) | CONTROLS | PROBE.keys()):
            symbol = ("probe::" if name in PROBE else "native::") + name
            body = bodies[symbol]
            print(f"<{symbol}>:\n{body}\n", file=out)
            packed = sorted(set(re.findall(
                r"\b(vp(?:addd|mulld|minud|maxud|subd|andn?|or|xor|srld))\s+ymm\d+", body)))
            label = "avx2" if packed else "scalar"
            if name == "s_fusion_map_reduce":
                require({"vpmulld", "vpsrld"} <= set(packed) and "cmovb" in body,
                        "reinspect producer and reduction disassembly")
                label = "avx2_map_scalar_reduce"
            elif name == "s_fusion_3pass_pipeline":
                require({"vpmulld", "vpminud", "vpxor"} <= set(packed), "reinspect pipeline")
            elif not packed:
                require(not re.search(r"\b[xyz]mm\d+", body), f"reinspect {symbol}")
            vec[name] = label
            print(f"  {symbol}  {label}  {' '.join(packed)}")
    (BUILD / "vec.json").write_text(json.dumps(vec, indent=2) + "\n")


if __name__ == "__main__":
    {"prepare": prepare, "inspect": inspect}[sys.argv[1]]()

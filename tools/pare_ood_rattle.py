"""Shared linked verification and adversarial replay for the OOD kernels."""

import argparse
import json
import tarfile
import tempfile
from pathlib import Path
from urllib.request import urlopen

import kernel
import pare_bytes_rattle as checks
import pare_series_rattle as shared
from pare_fp_ai_rattle import assemble

import proof

ROOT = proof.ROOT / "target/ood-verify"


def arguments(kinds):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rattle", type=Path, default=shared.UPSTREAM)
    parser.add_argument("--out", type=Path, help="fresh artifact parent")
    parser.add_argument("kind", choices=(*kinds, "all"), default="all", nargs="?")
    args = parser.parse_args()
    if args.rattle.resolve() != shared.UPSTREAM.resolve():
        parser.error(f"use the pinned Rattle checkout {shared.UPSTREAM}")
    selected = kinds if args.kind == "all" else [args.kind]
    out = args.out or ROOT
    if args.out is None and any((out / k).exists() for k in selected):
        out = Path(tempfile.mkdtemp(prefix="ood-replay-", dir=ROOT.parent))
    print(f"Verification artifacts in {out.resolve()}", flush=True)
    return args.rattle, out.resolve(), selected


def crate_source(crate, path):
    """Compile upstream oracles without adding their dependency trees to Pare."""
    digests = {
        "png-0.18.0": "97baced388464909d42d89643fe4361939af9b7ce7a31ee32a168f832a70f2a0",
        "bio-3.0.0": "2169c40f17068bcf0563e5060ed6ccab694f68068133055f6e96bcdf987b3f32",
    }
    archive = proof.ROOT / "target/oracle" / (crate + ".crate")
    if not archive.exists():
        archive.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://static.crates.io/crates/{crate.split('-')[0]}/{archive.name}"
        with urlopen(url, timeout=30) as response:
            data = response.read()
        if checks.digest(data) != digests[crate]:
            raise ValueError(f"unexpected {crate} download")
        archive.write_bytes(data)
    if checks.digest(archive.read_bytes()) != digests[crate]:
        raise ValueError(f"invalid cached {crate}")
    with tarfile.open(archive) as source:
        return source.extractfile(f"{crate}/src/{path}").read().decode()


def disassemble(out, symbol):
    listing = checks.checked(
        out,
        out / f"{symbol}.asm",
        [
            "objdump",
            "-d",
            "-Mintel",
            "--no-show-raw-insn",
            "--disassemble=" + symbol,
            "bench",
        ],
    )
    if f"<{symbol}>:" not in listing:
        raise ValueError(f"missing {symbol} in ELF")
    return listing


def controls(out, symbol, found, ops, mutants):
    results = {}
    for name, target, old, new in mutants:
        if ops.count(old) != 1:
            raise AssertionError(f"ambiguous mutation {old}")
        changed = ops.copy()
        changed[ops.index(old)] = new
        detail = checks.reject(out, name, target, shared.code_module(changed), "Code")
        results[name] = dict(detail, edit=[old, new])
    damaged = bytearray((out / "bench").read_bytes())
    damaged[found.offset + len(found.code) - 1] ^= 1
    altered = kernel.extract(damaged, symbol.encode(), len(found.code)).code
    if altered == found.code:
        raise AssertionError("missed the linked symbol")
    results["elf"] = checks.reject(
        out, "elf", "encoding", shared.linked_module(altered), "Linked"
    )
    return results


def benchmark(out):
    log = checks.checked(
        out, out / "bench.log", ["taskset", "-c", "8", "./bench", "--bench"]
    )
    lines = [line for line in log.splitlines() if not line.startswith("sample ")]
    print("\n".join(lines), flush=True)
    if lines[0] != "cpu=8" or "guarded=1204" not in lines[1] or "speedup=" not in log:
        raise ValueError("missing differential tests or timings")
    return [dict(pair.split("=") for pair in line.split()) for line in lines]


def build(upstream, out, kind, abi, ops, modules, bridge, rust, mutants):
    if upstream.resolve() != shared.UPSTREAM.resolve():
        raise ValueError("expected the pinned upstream")
    # Never recycle a cache or mix metadata from two certification runs.
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError(f"expected an empty output directory: {out}")
    symbol = "pare_" + kind
    shared.project(
        upstream,
        out,
        {"Code": shared.code_module(ops), "Export": shared.EXPORT, **modules},
    )
    code = assemble(out)
    (out / "code.bin").write_bytes(code)
    (out / "generated.rs").write_text(f"""core::arch::global_asm!(r#"
.text
.p2align 6
.globl {symbol}
.hidden {symbol}
.type {symbol}, @function
{symbol}:
.byte {", ".join(map(str, code))}
.size {symbol}, .-{symbol}
"#);
unsafe extern "C" {{
    pub fn {symbol}{abi};
}}
""")
    (out / "main.rs").write_text(rust)
    checks.checked(
        out, out / "build.log", ["rustc", *shared.RUST_FLAGS, "main.rs", "-o", "bench"]
    )
    disassemble(out, symbol)
    disassemble(out, "native")
    found = shared.check_linked(out, upstream, symbol, code, bridge(code), both=True)
    path = out / "verification.json"
    meta = json.loads(path.read_text())
    meta["abi"] = abi
    meta["kernels"] = ["new", "proved"]
    meta["negative"] = controls(out, symbol, found, ops, mutants)
    meta["bench"] = benchmark(out)
    path.write_text(json.dumps(meta, indent=2) + "\n")
    print(
        f"{kind}: {len(meta['negative'])} mutations rejected by front end and both kernels"
    )
    return meta


def harvest(root, path):
    """Re-extract each linked symbol from a completed local verification run."""
    from pare_cert_store import _extract_beyond_cert
    from pare_fp_ai_rattle import RESTRICTED, U8
    from pare_iupac_lut_rattle import DNA, HAM
    from pare_prefix_bytes_rattle import KINDS as scans

    groups = {
        "scan": (scans, "ptr: *mut u8, len: usize", 8),
        "ai": ((U8, *RESTRICTED), "a: *const u8, b: *const i8, len: usize -> i32", 7),
        "bytes": ((HAM,), "a: *const u8, b: *const u8, len: usize -> usize", 6),
        "lut": ((DNA,), "src: *const u8, dst: *mut u8, len: usize", 6),
        "reduce": (("max",), "src: *const u32, len: usize, init: u32 -> u32", 7),
    }
    entries = []
    for family, (kinds, abi, count) in groups.items():
        for kind in kinds:
            out = root / kind
            key = f"{family}:{kind}"
            symbol = "pare_" + kind
            meta = json.loads((out / "verification.json").read_text())
            core = (out / "antt-core.log").read_text()
            if (
                meta["symbol"] != symbol
                or meta["rattle"] != proof.REV
                or meta["axioms"] != []
                or meta["kernels"] != ["new", "proved"]
                or not meta["bench"]
                or meta["proof_oantt_sha256"]
                != checks.digest((out / "cache/Rattle.Proof.oantt").read_bytes())
                or meta["elf_sha256"] != checks.digest((out / "bench").read_bytes())
                or meta["antt_sha256"]
                != checks.digest((checks.BINS / "antt").read_bytes())
                or meta["antt_core_sha256"]
                != checks.digest((checks.BINS / "antt-core").read_bytes())
                or not all(
                    line in core
                    for line in (
                        "kernel: new",
                        "kernel: proved",
                        "axioms: none",
                        "\npassed",
                        f'statement of "Rattle.Bridge.bridge": {meta["bridge_statement"]}',
                    )
                )
            ):
                raise ValueError(f"incomplete or mismatched verification for {key}")
            controls = meta["negative"]
            if len(controls) != count or "elf" not in controls:
                raise ValueError(f"missing controls for {key}")
            for control in controls.values():
                item = control.get("evidence", control)
                if (
                    not item["antt"]
                    or item["both"] != "TypeMismatch"
                    or item["proved"] != "TypeMismatch"
                ):
                    raise ValueError(f"failed mutation for {key}")
            cert = _extract_beyond_cert(key, family, abi, out, symbol)
            code = assemble(out)
            if (
                not cert
                or bytes.fromhex(cert["bytes_hex"]) != code
                or (out / "src/Linked.antt").read_text() != shared.linked_module(code)
            ):
                raise ValueError(f"assembly drift for {key}")
            entries.append(cert)
            print(
                key,
                cert["bytes_len"],
                cert["bridge_sha256"],
                len(controls),
                "rejections",
            )
    entries.sort(key=lambda c: c["cert_key"])
    data = {
        "schema_version": "pare.certs.v1",
        "rattle_commit": proof.REV,
        "axioms": [],
        "count": len(entries),
        "certificates": entries,
    }
    path.write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=harvest.__doc__)
    parser.add_argument("--artifacts", type=Path, default=ROOT)
    parser.add_argument(
        "--delta", type=Path, default=proof.ROOT / "certs/ood_certs_delta.json"
    )
    args = parser.parse_args()
    harvest(args.artifacts, args.delta)

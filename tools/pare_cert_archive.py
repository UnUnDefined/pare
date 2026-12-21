#!/usr/bin/env python3
"""Materialize the reviewed store as one static archive and audit live leaves."""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile

import kernel
from pare_wrap_gen import STORE, certificates, digest


def symbol(cert):
    return "__pare_" + cert["symbol"].removeprefix("pare_")


def checked(path=STORE):
    # Check every byte digest and axiom list, then bind the ABI, symbol and
    # both checker digests to the same independently embedded table as Rust.
    certs = certificates(path)
    fields = "cert_key family symbol abi_sig bytes_len bytes_sha256 bridge_sha256 antt_sha256 antt_core_sha256 bytes_hex"
    rows = {tuple(str(c[k]) for k in fields.split()) for c in certs.values()}
    table = {tuple(line.split("\t")) for line in STORE.with_suffix(".tsv").read_text().splitlines()}
    if rows != table or len({symbol(c) for c in certs.values()}) != len(rows):
        raise ValueError("certificate table or symbol mismatch")
    return certs


def source(c, *, weak=False):
    name = symbol(c)
    section = ".text.pare." + name.removeprefix("__pare_")
    raw = ",".join(map(str, bytes.fromhex(c["bytes_hex"])))
    if weak:
        # A no_mangle naked function would also emit .globl, overriding .weak.
        return f'''
core::arch::global_asm!(r#"
    .pushsection {section},"ax",@progbits
    .p2align 5
    .weak {name}
    .hidden {name}
    .type {name},@function
{name}:
    .byte {raw}
    .size {name}, .-{name}
    .popsection
"#);
'''
    sig, _, result = c["abi_sig"].partition(" -> ")
    return f'''
core::arch::global_asm!(".hidden {name}", ".pushsection {section},\\"ax\\",@progbits",
                        ".p2align 5", ".popsection");
#[unsafe(no_mangle)]
#[unsafe(naked)]
#[unsafe(link_section = "{section}")]
pub unsafe extern "C" fn {name}({sig}) -> {result or "()"} {{
    core::arch::naked_asm!(".byte {raw}");
}}
'''


def emit_object(certs, obj, rustc, *, weak):
    certs = tuple(certs)
    code = "#![no_std]\n" + "".join(source(c, weak=weak) for c in certs)
    subprocess.run([rustc, "--edition=2024", "--crate-type=lib",
                    "-Crelocation-model=pic", "--emit=obj", "-o", obj, "-"],
                   input=code.encode(), check=True, close_fds=False)
    data = obj.read_bytes()
    sections = subprocess.check_output(["readelf", "-SW", obj], text=True)
    by_name = {fields[0]: fields for line in sections.splitlines()
               if (fields := line.partition("]")[2].split()) and fields[0].startswith(".text.pare.")}
    for c in certs:
        fields = by_name[".text.pare." + symbol(c).removeprefix("__pare_")]
        start, size = (int(x, 16) for x in fields[3:5])
        if (int(fields[-1]) < 32 or size != c["bytes_len"]
                or digest(data[start:start + size]) != c["bytes_sha256"]):
            raise ValueError(f"bad leaf section {fields[0]}")


def emit_weak_leaf_obj(certs, used_cert_keys, out_obj, rustc="rustc"):
    leaves = [certs[key] for key in sorted(set(used_cert_keys))]
    emit_object(leaves, out_obj, rustc, weak=True)


def emit(certs, out, rustc="rustc"):
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as td:
        obj = Path(td) / "pare_certs.o"
        lib = Path(td) / "libpare_certs.a"
        emit_object(certs.values(), obj, rustc, weak=False)
        subprocess.run(["ar", "rcs", lib, obj], check=True)
        os.replace(obj, out.with_suffix(".o"))
        os.replace(lib, out)


def audit(binary, certs):
    data = binary.read_bytes()
    names = subprocess.check_output(["nm", "--defined-only", binary]).splitlines()
    if not any(line.strip() for line in names):
        raise ValueError("stripped or empty ELF")
    lookup = {symbol(c).encode(): c for c in certs.values()}
    evidence = {}
    for line in names:
        if not line.strip():
            continue
        name = line.split()[-1]
        if not name.startswith(b"__pare_"):
            continue
        if name not in lookup:
            raise ValueError(f"unknown Pare symbol {name!r}")
        c = lookup[name]
        found = kernel.extract(data, name, c["bytes_len"])
        if found.address % 32 or digest(found.code) != c["bytes_sha256"]:
            raise ValueError(f"linked bytes or alignment differ for {name!r}")
        evidence[c["cert_key"]] = dict(symbol=name.decode(), address=found.address, offset=found.offset,
                                        size=len(found.code), sha256=digest(found.code), axioms=[])
    return evidence


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--certs", type=Path, default=STORE)
    parser.add_argument("-o", type=Path, required=True)
    args = parser.parse_args()
    emit(checked(args.certs), args.o)

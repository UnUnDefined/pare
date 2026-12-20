"""Assemble, link and prove the three-byte search. Write a separate candidate store."""
import argparse
import json
from pathlib import Path
import subprocess

import kernel
import pare_bytes_rattle as scans
import pare_cert_store as store
import proof


HARNESS = r"""
unsafe extern "C" {
    fn find_first_delim3(p: *const u8, n: usize, a: u8, b: u8, c: u8) -> usize;
}
fn main() {
    assert!(is_x86_feature_detected!("avx2"));
    let mut buf = [0u8; 544];
    for n in 0..=512 {
        let s = &mut buf[n % 32..][..n];
        s.fill(0);
        for i in 0..=n {
            if i < n { s[i] = [1, 128, 255][i % 3]; }
            let got = unsafe { find_first_delim3(s.as_ptr(), n, 1, 128, 255) };
            assert_eq!(got, i);
            if i < n { s[i] = 0; }
        }
    }
}
"""


def verify(out: Path):
    out.mkdir(exist_ok=True, parents=True)
    if any(out.iterdir()):
        raise ValueError("expected an empty output directory")
    kind = scans.THREE
    code = scans.assemble(out / kind, kind)
    asm = scans.rust_module({kind: code}).removeprefix(scans.RUST_API)
    (out / "main.rs").write_text(asm + HARNESS)
    subprocess.run(["rustc", "--edition=2024", "-O", "main.rs", "-o", "bench"],
                   check=True, cwd=out)
    elf = (out / "bench").read_bytes()
    found = kernel.extract(elf, kind.encode(), len(code))
    if found.code != code:
        raise ValueError("linked bytes differ from Rattle assembly")
    result = scans.certify(out / kind, kind, found)
    result["controls"] = scans.controls(out / kind, kind, elf, found)
    subprocess.run([out / "bench"], check=True)
    meta = {
        "rattle": proof.REV,
        "elf_sha256": scans.digest(elf),
        "kernels": [result],
        "checkers": {k: scans.digest((scans.BINS / k).read_bytes())
                     for k in ("antt", "antt-core")},
    }
    (out / "verification.json").write_text(json.dumps(meta, indent=2) + "\n")
    bundled = json.loads((proof.ROOT / "certs/pare_certs.json").read_text())
    records = {c["cert_key"]: c for c in bundled["certificates"]}
    entry, = store._extract_bytes_certs(out)
    records[entry["cert_key"]] = entry
    store.write_store(out / "store", records)
    print(f"{kind}: {len(code)} bytes, both kernels, no axioms, "
          f"{len(result['controls'])} mutations rejected. Statement {result['statement']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rattle", type=Path, default=scans.shared.UPSTREAM)
    args = parser.parse_args()
    scans.shared.UPSTREAM = args.rattle.resolve()
    scans.BINS = scans.shared.UPSTREAM / "antt/target/release"
    verify(args.out.resolve())

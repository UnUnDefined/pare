#!/usr/bin/env python3
"""Merge a trusted OOD delta, preserving unrelated keys and rebuilding the TSV."""

import argparse
import json
import re
from hashlib import sha256
from pathlib import Path

import pare_cert_store as store

import proof

CERTS = store.ROOT / "certs"
# Only the two original dot kernels may be superseded, even after other merges.
UPGRADES = {
    "ai:dot_u7_i8_vpmaddubsw": "44ece2524a9d5f0115c2e8ff6774a1f295f32b0e6edeb9cfffef8d3410882233",
    "ai:dot_u8_i8_i32": "c6a2e11de6dfca0ec5a96ed02ef301c4ffec6fb720445a8f0945195796effd05",
}


def read(path):
    data = json.loads(path.read_text())
    if (
        data["schema_version"] != "pare.certs.v1"
        or data["axioms"] != []
        or data["rattle_commit"] != proof.REV
        or data["count"] != len(data["certificates"])
    ):
        raise ValueError(f"incompatible manifest {path}")
    entries = {}
    for cert in data["certificates"]:
        key = cert["cert_key"]
        raw = bytes.fromhex(cert["bytes_hex"])
        if (
            key in entries
            or not key.startswith(cert["family"] + ":")
            or cert["axioms"] != []
            or cert["rattle_commit"] != proof.REV
            or not raw
            or len(raw) != cert["bytes_len"]
            or sha256(raw).hexdigest() != cert["bytes_sha256"]
            or any(
                not re.fullmatch("[0-9a-f]{64}", cert[field])
                for field in ("bridge_sha256", "antt_sha256", "antt_core_sha256")
            )
        ):
            raise ValueError(f"invalid or duplicate certificate {key}")
        entries[key] = cert
    return entries


def merge(base, delta, out):
    entries = read(base)
    for key, new in read(delta).items():
        old = entries.get(key)
        if (
            old
            and old != new
            and (
                old["bytes_sha256"] != UPGRADES.get(key)
                or any(old[f] != new[f] for f in ("symbol", "abi_sig", "family"))
            )
        ):
            raise ValueError(f"conflicting certificate {key}")
        entries[key] = new
    return store.write_store(out, entries)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=CERTS / "pare_certs.json")
    parser.add_argument("--delta", type=Path, default=CERTS / "ood_certs_delta.json")
    parser.add_argument("--out", type=Path, default=CERTS)
    args = parser.parse_args()
    merge(args.base, args.delta, args.out)

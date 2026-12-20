"""Check the certificate and compiler artifacts using only the standard library."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
OUT = HERE / ".build"
STORE = Path("certs/pare_certs.tsv")
EXPECTED = {
    "find_delim4": "bytes:find_first_delim4",
    "find_non_ascii": "bytes:find_first_non_ascii",
    "count_byte": "bytes:count_byte",
}


def require(ok, detail):
    if not ok:
        raise SystemExit(f"Track 1 audit failed: {detail}")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def verify_store():
    manifest = json.loads(STORE.with_suffix(".json").read_bytes())
    require(manifest["count"] == len(manifest["certificates"]) == 31, "store size")
    require(manifest["axioms"] == [], "store axioms")
    records = {c["cert_key"]: c for c in manifest["certificates"]}
    lines = STORE.read_text().splitlines()
    require(len(lines) == len(records) == 31, "unique certificates")
    fields = ("cert_key", "family", "symbol", "abi_sig", "bytes_len", "bytes_sha256",
              "bridge_sha256", "antt_sha256", "antt_core_sha256", "bytes_hex")
    require(set(lines) == {"\t".join(str(c[k]) for k in fields)
                           for c in records.values()}, "manifest vs TSV")
    for key, c in records.items():
        raw = bytes.fromhex(c["bytes_hex"])
        require(c["axioms"] == [], f"{key} axioms")
        require(len(raw) == c["bytes_len"] and sha(raw) == c["bytes_sha256"], key)
    return records


def verify_lock(lock, records):
    require(lock["schema_version"] == "pare.fast.lock.v1", "unexpected lock format")
    require(lock["source_sha256"] == sha((HERE / "kernels.rs").read_bytes()), "source")
    require(lock["verified_hits"] == len(EXPECTED) and lock["cache_misses"] == 0,
            "expected three hits and zero misses")
    entries = lock["kernels"]
    require(len(entries) == len(EXPECTED) and
            {k["function"]: k["canonical_ir"] for k in entries} == EXPECTED,
            "function names or lifted IR")
    for k in entries:
        name = k["function"]
        c = records[k["canonical_ir"]]
        require(k["axioms"] == [] and k["bytes"] == c["bytes_len"], name)
        for field in ("bytes_sha256", "bridge_sha256", "family", "symbol"):
            require(k[field] == c[field], f"{name} {field}")
        require(sha((OUT / f"{name}.rs").read_bytes()) == k["emitted_sha256"],
                f"{name} emitted module")


def main():
    require(os.sched_getaffinity(0) == {int(os.environ["BENCH_CPU"])}, "CPU affinity")
    records = verify_store()
    if sys.argv[1:] == ["--linked"]:
        binary = (OUT / "bench").read_bytes()
        for key in EXPECTED.values():
            code = bytes.fromhex(records[key]["bytes_hex"])
            require(binary.count(code) == 1, f"{key} bytes in linked program")
        print("Linked executable contains all three exact certificate byte sequences.")
        return

    # The child inherits the single-CPU affinity of the pinned Python process.
    start = time.perf_counter_ns()
    result = subprocess.run(sys.argv[1:], check=True, stdout=subprocess.PIPE)
    ns = time.perf_counter_ns() - start
    lock = json.loads((OUT / "pare.lock.json").read_bytes())
    require(json.loads(result.stdout) == lock, "stdout vs pare.lock.json")
    verify_lock(lock, records)
    print(f"pare-fast: {lock['verified_hits']}/3 verified_hits, 0 cache_misses, "
          f"axioms=[] on all entries, lock {lock['elapsed_us']/1000:.3f} ms, "
          f"subprocess {ns/1e6:.6f} ms")


if __name__ == "__main__":
    main()

"""Check emission and the exact linked bytes against both certificate stores."""
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
import time

STORE = Path("../../certs/pare_certs")
SOURCE = Path("src/kernels.rs")
OUT = Path("target/emitted")
EXPECTED = {
    "pare_find_delim4": "bytes:find_first_delim4",
    "pare_find_non_ascii": "bytes:find_first_non_ascii",
    "pare_count_byte": "bytes:count_byte",
    "pare_count_bytes4": "lut:count_bytes4",
    "pare_index_delim2": "stage1:index_delim2_u32",
    "pare_index_delim4": "stage1:index_delim4_u32",
    "pare_ascii_to_upper": "lut:ascii_to_upper",
    "pare_dna_revcomp": "lut:dna_revcomp",
}


def require(condition, what):
    if not condition:
        raise SystemExit(f"Audit failed for {what}")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def store():
    manifest = json.loads(STORE.with_suffix(".json").read_bytes())
    records = manifest["certificates"]
    require(manifest["axioms"] == [] and manifest["count"] == len(records) == 41, "store")
    fields = ("cert_key", "family", "symbol", "abi_sig", "bytes_len", "bytes_sha256",
              "bridge_sha256", "antt_sha256", "antt_core_sha256", "bytes_hex")
    require(sorted(STORE.with_suffix(".tsv").read_text().splitlines()) ==
            sorted("\t".join(str(c[k]) for k in fields) for c in records), "TSV vs JSON")
    for c in records:
        raw = bytes.fromhex(c["bytes_hex"])
        require(c["axioms"] == [] and len(raw) == c["bytes_len"] and
                sha256(raw).hexdigest() == c["bytes_sha256"], c["cert_key"])
    return {c["cert_key"]: c for c in records}


def main():
    require(os.sched_getaffinity(0) == {int(os.environ["BENCH_CPU"])}, "CPU affinity")
    records = store()
    require(len(records) == 41, "distinct certificates")
    linked = sys.argv[1:] == ["--linked"]
    if linked:
        binary = Path("target/release/real-crates-shootout").read_bytes()
        require(b"__monstartup" not in binary, "profiling accidentally enabled")
    else:
        internal, wall = [], []
        with Path("target/compile.tsv").open("w") as f:
            print("invocation\telapsed_us\twall_ns", file=f)
            for i in range(15):
                start = time.perf_counter_ns()
                result = subprocess.check_output(
                    ["../../target/release/pare-fast", SOURCE, "--out", OUT, "--json"])
                wall.append(time.perf_counter_ns() - start)
                run = json.loads(result)
                internal.append(run.pop("elapsed_us"))
                if i == 0:
                    first = run
                require(run == first, "stable output across compiler invocations")
                print(i+1, internal[-1], wall[-1], sep="\t", file=f)
    lock = json.loads((OUT / "pare.lock.json").read_bytes())
    if not linked:
        require(json.loads(result) == lock, "stdout vs lock")
    require(lock["source_sha256"] == digest(SOURCE), "source hash")
    require(lock["verified_hits"] == len(EXPECTED) == len(lock["kernels"]) and
            lock["cache_misses"] == 0, "verified hits")
    require({k["function"]: k["canonical_ir"] for k in lock["kernels"]} == EXPECTED, "IR")
    for k in lock["kernels"]:
        name = k["function"]
        c = records[k["canonical_ir"]]
        require(k["gate"] == "promoted_rattle" and k["axioms"] == [] and
                k["bytes"] == c["bytes_len"], name)
        for key in ("bytes_sha256", "bridge_sha256", "family", "symbol"):
            require(k[key] == c[key], f"{name} {key}")
        require(digest(OUT / f"{name}.rs") == k["emitted_sha256"], name)
        if linked:
            require(binary.count(bytes.fromhex(c["bytes_hex"])) == 1, f"linked {name}")
    if linked:
        print("All 8 exact certificate byte sequences are present in the release executable.")
    else:
        print(f"Pare-Fast internal (ms) first {internal[0]/1000:.3f}, "
              f"median {median(internal)/1000:.3f}, linked run {internal[-1]/1000:.3f}. "
              f"Median subprocess {median(wall)/1e6:.3f} ms. "
              "8/8 verified hits, 0 misses, axioms=[]")


if __name__ == "__main__":
    main()

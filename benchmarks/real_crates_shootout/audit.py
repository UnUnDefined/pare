"""Check emission and the exact linked bytes against both certificate stores."""
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
import time

STORE = Path(__file__).resolve().parents[2] / "certs/pare_certs"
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
    require(manifest["axioms"] == [] and manifest["count"] == len(records) == 43, "store")
    fields = ("cert_key", "family", "symbol", "abi_sig", "bytes_len", "bytes_sha256",
              "bridge_sha256", "antt_sha256", "antt_core_sha256", "bytes_hex")
    require(sorted(STORE.with_suffix(".tsv").read_text().splitlines()) ==
            sorted("\t".join(str(c[k]) for k in fields) for c in records), "TSV vs JSON")
    for c in records:
        raw = bytes.fromhex(c["bytes_hex"])
        require(c["axioms"] == [] and len(raw) == c["bytes_len"] and
                sha256(raw).hexdigest() == c["bytes_sha256"], c["cert_key"])
    return {c["cert_key"]: c for c in records}


def check_linked(directory, source, name, key, binary, *, paired=False):
    """Check the source, generated module, and every leaf in a selected wrapper."""
    import kernel
    records = store()
    lock = json.loads((directory / "pare.lock.json").read_text())
    require(lock["source_sha256"] == digest(source), "source digest")
    row, = (r for r in lock["kernels"] if r["function"] == name)
    require(row["gate"] == "promoted_rattle", name)
    require(row["emitted_sha256"] == digest(directory / f"{name}.rs"), "wrapper digest")
    require(("large_input" in row) == paired, f"{name} dispatch policy")
    items = [(row, key)]
    if paired:
        require(row["large_input"]["min_len"] == 16384, "dispatch threshold")
        items.append((row["large_input"], "stage1:index_delim2_u32_wide"))
    for item, wanted in items:
        cert = records[wanted]
        require(item["canonical_ir"] == wanted and item["axioms"] == [], wanted)
        require(item["bytes"] == cert["bytes_len"], "size")
        for field in ("symbol", "bytes_sha256", "bridge_sha256"):
            require(item[field] == cert[field], f"{name} {field}")
        leaf = kernel.extract(binary, (cert["symbol"]+"__"+name).encode(), cert["bytes_len"])
        require(leaf.code == bytes.fromhex(cert["bytes_hex"]), f"linked {wanted}")


def main():
    require(os.sched_getaffinity(0) == {int(os.environ["BENCH_CPU"])}, "CPU affinity")
    records = store()
    require(len(records) == 43, "distinct certificates")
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
        sys.path.insert(0, "../../tools")
        check_linked(OUT, SOURCE, "pare_index_delim2", EXPECTED["pare_index_delim2"], binary, paired=True)
        print("All 9 exact certificate byte sequences are present in the release executable.")
    else:
        print(f"Pare-Fast internal (ms) first {internal[0]/1000:.3f}, "
              f"median {median(internal)/1000:.3f}, linked run {internal[-1]/1000:.3f}. "
              f"Median subprocess {median(wall)/1e6:.3f} ms. "
              "8/8 verified hits, 0 misses, axioms=[]")


if __name__ == "__main__":
    main()

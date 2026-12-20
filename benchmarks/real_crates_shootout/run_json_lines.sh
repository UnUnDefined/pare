#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
export PATH="$HOME/.cargo/bin:$PATH"
export RUSTUP_TOOLCHAIN=nightly-2026-08-15
export BENCH_CPU=${BENCH_CPU:-0}
[[ "$BENCH_CPU" =~ ^[0-9]+$ ]] || { echo "Use a single logical CPU" >&2; exit 2; }
pin=(taskset -c "$BENCH_CPU")
"${pin[@]}" true
export CARGO_TARGET_DIR="$PWD/target" CARGO_HOME="$PWD/target/cargo-home"
export RUSTFLAGS="-C target-cpu=native" TMPDIR="$PWD/target/tmp"
unset CARGO_ENCODED_RUSTFLAGS
dest=target/json-lines
mkdir -p "$dest" "$TMPDIR" "$CARGO_HOME"
exec 9>"$dest/run.lock"
flock -n 9 || { echo "JSON lines run in progress" >&2; exit 1; }
{
    date -Is
    git rev-parse HEAD
    echo "logical CPU $BENCH_CPU"
    rustc -vV
    sha256sum ../../target/release/pare-fast ../../certs/pare_certs.{tsv,json} Cargo.{toml,lock} src/{corpus,kernels,parsers}.rs examples/json_lines.rs
    ../../target/release/pare-fast src/kernels.rs --out "$dest/pare"
    sed 's/pare_index_delim2/index32/g' src/kernels.rs > "$dest/legacy.rs"
    ../../target/release/pare-fast "$dest/legacy.rs" --index-width 32 --out "$dest/narrow"
    cargo build --release --locked --example json_lines
    python3 -B - <<'PY'
from pathlib import Path
import sys, json
import audit
sys.path.insert(0, '../../tools')
import kernel
root=Path("target/json-lines/pare")
lock=json.loads((root/"pare.lock.json").read_text())
records=audit.store()
audit.require(lock["source_sha256"]==audit.digest(audit.SOURCE), "source hash")
audit.require(lock["verified_hits"]==len(audit.EXPECTED)==len(lock["kernels"]) and
              lock["cache_misses"]==0, "verified hits")
audit.require({k["function"]: k["canonical_ir"] for k in lock["kernels"]} == audit.EXPECTED,
              "exact IR selections")
for row in lock["kernels"]:
    name=row["function"]
    record=records[row["canonical_ir"]]
    audit.require(row["gate"]=="promoted_rattle" and row["axioms"]==record["axioms"]==[]
                  and row["bytes"]==record["bytes_len"],name)
    for field in ("bytes_sha256","bridge_sha256","family","symbol"):
        audit.require(row[field]==record[field],f"{name} {field}")
    module=root/(name+".rs")
    audit.require(row["emitted_sha256"]==audit.digest(module),f"{name} emitted module")
    for field in ("antt_sha256","antt_core_sha256"):
        audit.require(record[field].encode() in module.read_bytes(),f"{name} {field}")
f="pare_index_delim2"
binary=Path("target/release/examples/json_lines")
audit.check_linked(root, audit.SOURCE, f, audit.EXPECTED[f], binary.read_bytes(), paired=True)
audit.check_linked(root.parent/"narrow", root.parent/"legacy.rs", "index32", audit.EXPECTED[f], binary.read_bytes())
print("All linked Pare indexers match the certificate store.")
print("Benchmark SHA-256",audit.digest(binary))
PY
} 2>&1 | tee "$dest/build.log" >&2
if [[ ${1:-} == --check ]]; then
    "${pin[@]}" target/release/examples/json_lines --check 2>&1 | tee "$dest/check.log" >&2
    exit 0
fi
"${pin[@]}" target/release/examples/json_lines 2> >(tee "$dest/check.log" >&2) | tee "$dest/samples.csv"
python3 -B - <<'PY' | tee "$dest/summary.txt" >&2
import csv, statistics
from collections import defaultdict
times=defaultdict(list)
with open("target/json-lines/samples.csv") as f:
    for row in csv.DictReader(f):
        times[row["variant"]].append(int(row["ns"])/1e6)
pare=times["fast_pare"]
for key, ns in times.items():
    q1, med, q3=statistics.quantiles(ns,method="inclusive")
    ratio=med/statistics.median(pare)
    wins=sum(p<x for p,x in zip(pare, ns))
    print(f"{key:16} median {med:7.3f} ms   IQR {q1:7.3f}-{q3:7.3f}   ratio {ratio:.3f}x",
          "" if key=="fast_pare" else f" Pare faster {wins}/{len(ns)}")
PY

"""Sample parser hot spots separately via GNU libc's -pg timer on x86-64."""
import collections
import os
from pathlib import Path
import struct
import subprocess

binary = Path("target/release/real-crates-shootout").resolve()
profile = Path("target/profile")
profile.mkdir(exist_ok=True)
print("parser\tsamples\ttotal_samples\tpercent\tfunction")
for name in ("csv", "typed", "dom"):
    run = profile / name
    run.mkdir(exist_ok=True)
    output = run / "gmon.out"
    output.unlink(missing_ok=True)
    subprocess.run([binary], cwd=run, check=True, env=dict(os.environ, PROFILE_PARSER=name))
    # Read glibc's histogram directly. gprof's flat report can charge a local
    # function to an earlier global label, especially with Rust drop glue.
    data = output.read_bytes()
    low, high, n, rate = struct.unpack_from("<QQII", data, 21)
    if (data[:5] != b"gmon\x01" or data[20] != 0 or len(data) != 61 + 2*n
            or high-low != n*4 or rate != 100):
        raise SystemExit("unexpected glibc profile layout")
    hits = struct.unpack_from(f"<{n}H", data, 61)
    occupied = [(hex(low+4*i), k) for i, k in enumerate(hits) if k]
    table = subprocess.check_output(
        ["addr2line", "-f", "--demangle=rust", "-e", binary, *(pc for pc, _ in occupied)],
        text=True,
    ).splitlines()[::2]
    counts = collections.Counter()
    for fn, (_, k) in zip(table, occupied, strict=True):
        counts[fn] += k
    total = sum(counts.values())
    if total < 100:
        raise SystemExit(f"Insufficient in-binary samples for {name}")
    for fn, k in counts.most_common():
        print(f"{name}\t{k}\t{total}\t{100*k/total:.2f}\t{fn}")

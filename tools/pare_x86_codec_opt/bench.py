"""Paired wall-clock benchmark: LLVM 23 -O3 native IR against the same IR rewritten.

    python3 -m pare_x86_codec_opt.bench --out bench.json [--rounds 22] [--cpu 0]

Both libraries are built from one Rust source by `e2e.build`.  One C driver loads
both and times them in alternation inside one process pinned to one CPU, so the
two arms see the same machine state.  Per configuration: 22 rounds, each round one
measurement of each arm in ABBA order, the median of each arm reported.

The guest's vCPUs are not physical cores (WSL2); differences of a few percent are
not resolved by this harness.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
from typing import Dict, List

from . import e2e, shapes

DRIVER = r"""
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef void (*copy_fn)(uint8_t *, uint64_t, uint64_t);
typedef uint32_t (*b1_fn)(uint8_t *, const uint8_t *, uint64_t, uint32_t);
typedef uint32_t (*b2_fn)(uint8_t *, uint8_t, uint64_t, uint32_t);

static uint64_t now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000000ull + (uint64_t)t.tv_nsec;
}
static int cmp(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y;
}
static volatile uint32_t sink;
static uint8_t *buf, *other;

static double run(int kind, void *fn, uint64_t dist, uint64_t len, uint64_t reps) {
    uint64_t t0 = now();
    uint32_t acc = 0;
    if (kind == 0) {
        copy_fn f = (copy_fn)fn;
        for (uint64_t i = 0; i < reps; i++) f(buf + 8192, dist, len);
        acc = buf[8192 + len - 1];
    } else if (kind == 1) {
        b1_fn f = (b1_fn)fn;
        for (uint64_t i = 0; i < reps; i++) acc = f(other + 64, buf + 8192, len, acc ^ (uint32_t)i);
    } else {
        b2_fn f = (b2_fn)fn;
        for (uint64_t i = 0; i < reps; i++) acc = f(buf + 8192, (uint8_t)(i | 1), len, acc);
    }
    sink ^= acc;
    return (double)(now() - t0) / (double)reps;
}

int main(int argc, char **argv) {
    void *lib[2] = {dlopen(argv[1], RTLD_NOW), dlopen(argv[2], RTLD_NOW)};
    int rounds = atoi(argv[3]);
    if (!lib[0] || !lib[1]) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 2; }
    buf = aligned_alloc(4096, 1 << 21);
    other = aligned_alloc(4096, 1 << 21);
    for (int i = 0; i < (1 << 21); i++) { buf[i] = (uint8_t)(i * 131 + 7); other[i] = 0; }
    char name[64];
    uint64_t dist, len;
    while (scanf("%63s %llu %llu", name, (unsigned long long *)&dist, (unsigned long long *)&len) == 3) {
        int kind = name[0] == 'a' ? 0 : name[1] == '1' ? 1 : 2;
        void *fn[2] = {dlsym(lib[0], name), dlsym(lib[1], name)};
        if (!fn[0] || !fn[1]) { fprintf(stderr, "no symbol %s\n", name); return 2; }
        uint64_t reps = 16;
        while (run(kind, fn[0], dist, len, reps) * (double)reps < 2.0e6 && reps < (1ull << 30)) reps *= 2;
        double a[64], b[64];
        for (int r = 0; r < rounds; r++) {
            if (r & 1) { b[r] = run(kind, fn[1], dist, len, reps); a[r] = run(kind, fn[0], dist, len, reps); }
            else       { a[r] = run(kind, fn[0], dist, len, reps); b[r] = run(kind, fn[1], dist, len, reps); }
        }
        qsort(a, rounds, sizeof(double), cmp);
        qsort(b, rounds, sizeof(double), cmp);
        double ma = (a[(rounds - 1) / 2] + a[rounds / 2]) / 2, mb = (b[(rounds - 1) / 2] + b[rounds / 2]) / 2;
        printf("%s %llu %llu %.3f %.3f %.3f %.3f %.3f %.3f\n", name, (unsigned long long)dist,
               (unsigned long long)len, ma, mb, a[rounds / 4], a[3 * rounds / 4],
               b[rounds / 4], b[3 * rounds / 4]);
        fflush(stdout);
    }
    return 0;
}
"""

COPY_DISTS = (1, 2, 3, 4, 7, 8, 12, 16, 24, 32, 64)
COPY_LENS = (16, 64, 256, 4096)
CRC_LENS = (64, 256, 4096, 65536)


def configurations() -> List[str]:
    lines = [f"a_ptr {d} {n}" for d in COPY_DISTS for n in COPY_LENS]
    lines += [f"a_ptr {d} {n}" for d in (128, 4096) for n in COPY_LENS]
    for name in ("b1_ref", "b1_norm", "b2_ref", "b2_norm"):
        lines += [f"{name} 0 {n}" for n in CRC_LENS]
    return lines


def run(workdir: Path, rounds: int = 22, cpu: int = 0) -> Dict[str, object]:
    built = e2e.build(shapes.SHAPES, workdir, name="bench")
    driver = workdir / "driver"
    (workdir / "driver.c").write_text(DRIVER)
    e2e.run(["cc", "-O2", "-o", driver, workdir / "driver.c", "-ldl"])
    done = subprocess.run(["taskset", "-c", str(cpu), str(driver), str(built.original),
                           str(built.rewritten), str(rounds)],
                          input="\n".join(configurations()) + "\n", capture_output=True, text=True)
    if done.returncode:
        raise RuntimeError(done.stderr)
    rows = []
    for line in done.stdout.splitlines():
        name, dist, length, a, b, a25, a75, b25, b75 = line.split()
        rows.append(dict(function=name, dist=int(dist), len=int(length), native_ns=float(a),
                         pare_ns=float(b), speedup=round(float(a) / float(b), 3),
                         native_iqr=[float(a25), float(a75)], pare_iqr=[float(b25), float(b75)]))
    return dict(rounds=rounds, cpu=cpu, sites=[dict(function=s["function"], family=s["family"])
                                                 for s in built.sites], rows=rows)


def table(report: Dict[str, object]) -> str:
    out = ["| function | dist | len | native ns/call | pare ns/call | native -> pare |",
           "|---|---:|---:|---:|---:|---|"]
    for r in report["rows"]:
        out.append(f"| `{r['function']}` | {r['dist'] or ''} | {r['len']} | {r['native_ns']:.1f} | "
                   f"{r['pare_ns']:.1f} | {r['native_ns']:.1f} -> {r['pare_ns']:.1f} "
                   f"({r['speedup']:.2f}x) |")
    return "\n".join(out)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--work", default="target/codec_opt_bench")
    parser.add_argument("--rounds", type=int, default=22)
    parser.add_argument("--cpu", type=int, default=0)
    args = parser.parse_args()
    report = run(Path(args.work), args.rounds, args.cpu)
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n")
    print(table(report))


if __name__ == "__main__":
    sys.exit(main())

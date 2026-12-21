#!/usr/bin/env python3
"""Build fresh targets, reusing only the proof cache for the warm pass.

Point work/sources at scratch copies of the pinned Train-50 inputs prepared
by inline_vec_e2e_bench.prepare. No timing or output lives in a dependency.
"""

from concurrent.futures import ThreadPoolExecutor
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import inline_vec_e2e_bench as fixtures
from loopsynth_e2e_bench import summary

ROOT = Path(__file__).resolve().parents[1]
ARMS = ("native", "roundtrip", "pare-auto")
CASES = (
    "references",
    "xml",
    "yaml",
    "header",
    "nom",
    "formula",
    "be32",
    "base64",
    "deflate",
    "webp",
    "gff4096",
)
FLAGS = "-Ctarget-cpu=native -Ctarget-feature=-gfni,-avxvnni -Ccodegen-units=1"


def save(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def build(work, arm, phase):
    target = work / ("bench-" + arm + ("-cold" if phase == "cold" else ""))
    if target.exists():
        raise ValueError(f"fresh target required: {target}")
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("PARE_", "RUSTC_WRAPPER", "CARGO_ENCODED_RUSTFLAGS"))
    }
    env.update(CARGO_TARGET_DIR=str(target), RUSTFLAGS=FLAGS)
    if arm != "native":
        env.update(
            RUSTC_WRAPPER=str(ROOT / "tools/pare_x86_cegis_vec/bin/pare-rustc"),
            PARE_STRICT="1",
            PARE_CACHE=str(work / "cache"),
            PARE_PYTHON=sys.executable,
            PARE_CRATES=",".join([*fixtures.DEPENDENCIES, "ivbench"]),
        )
        if arm == "roundtrip":
            env.update(PARE_ROUNDTRIP="1", PARE_ENABLE="1", PARE_MODE="ir")
        else:
            env["PARE_AUTO"] = "1"
    start = time.monotonic()
    with (work / (target.name + ".log")).open("w") as log:
        subprocess.run(
            ["cargo", "build", "--release", "--locked", "--offline", "-j4"],
            cwd=work / "harness",
            env=env,
            check=True,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    elapsed = time.monotonic() - start
    elf = target / "release/ivbench"
    modules = [
        m for p in target.rglob("*.pare-ir.json") for m in json.loads(p.read_bytes())["modules"]
    ]
    if any(m.get("fallback_reason") for m in modules):
        raise ValueError("unexpected wrapper fallback")
    kernels = [k for m in modules for k in m.get("cegis_vec_kernels", [])]
    certs = {k["certificate_sha256"] for k in kernels if k["antt"]["axioms"] == "none"}
    linked = {
        sym: leaf
        for p in target.rglob("ivbench.pare-lock.json")
        for sym, leaf in json.loads(p.read_bytes())["leaves"].items()
    }
    sites = [s for m in modules for s in m.get("cegis_vec_sites", [])]
    if arm == "pare-auto" and (
        not sites or not certs or not any("cegis_vec" in l for l in linked.values())
    ):
        raise ValueError("missing live CEGIS evidence")
    result = dict(
        seconds=elapsed,
        flags=FLAGS,
        sha256=hashlib.sha256(elf.read_bytes()).hexdigest(),
        sites=sites,
        linked=linked,
        certificates=sorted(certs),
        cache_misses=sum(not k["cache_hit"] for k in kernels),
        loopsynth=sum(m.get("loopsynth_sites_count", 0) for m in modules),
        simd=sum(m["sites_count"] for m in modules),
    )
    save(work / (target.name + ".json"), result)
    print(phase, arm, elapsed, len(sites), len(certs), len(linked), flush=True)


def compile_all(work):
    if (work / "cache").exists():
        raise ValueError("use a fresh cache for cold compilation")
    if not (work / "sources").exists():
        fixtures.prepare(work)
    folder = work / "harness"
    (folder / "src").mkdir(parents=True, exist_ok=True)
    manifest = (
        '[workspace]\n[package]\nname="ivbench"\nversion="0.1.0"\nedition="2021"\n[dependencies]\n'
    )
    for name, directory in fixtures.DEPENDENCIES.items():
        manifest += f'{name}={{path="{work/"sources"/directory}"}}\n'
    (folder / "Cargo.toml").write_text(manifest)
    (folder / "src/main.rs").write_text(fixtures.MAIN)
    subprocess.run(["cargo", "generate-lockfile", "--offline"], cwd=folder, check=True)
    for phase in ("cold", "warm"):
        with ThreadPoolExecutor(3) as pool:
            list(pool.map(lambda a: build(work, a, phase), ARMS))


def instructions(work):
    rows = {}
    for case in CASES:
        n = fixtures.CASES[case]
        runs = [{a: fixtures.sample(work, a, case, n, True) for a in ARMS} for _ in range(2)]
        checks = {checksum for run in runs for _, checksum in run.values()}
        if runs[0] != runs[1] or len(checks) != 1 or min(v[0] for v in runs[0].values()) <= 0:
            raise ValueError((case, runs))
        counts = {a: v[0] for a, v in runs[0].items()}
        rows[case] = dict(
            count=n,
            checksum=checks.pop(),
            Ir=counts,
            delta_percent={a: 100 * (counts[ARMS[2]] / counts[a] - 1) for a in ARMS[:2]},
        )
        print(case, rows[case], flush=True)
        save(work / "ir.json", rows)


def wall(work):
    ir = json.loads((work / "ir.json").read_bytes())
    rows = {}
    for case in CASES:
        ns, _ = fixtures.sample(work, ARMS[0], case, ir[case]["count"], False)
        n = max(1, round(20_000_000 / ns))
        times = {a: [] for a in ARMS}
        for r in range(-2, 22):
            for arm in ARMS if r % 2 == 0 else reversed(ARMS):
                value, checksum = fixtures.sample(work, arm, case, n, False)
                if checksum != ir[case]["checksum"]:
                    raise ValueError((case, arm, checksum))
                if r >= 0:
                    times[arm].append(value)
        paired = {a: summary([x / y for x, y in zip(times[a], times[ARMS[-1]])]) for a in ARMS[:2]}
        rows[case] = dict(
            count=n, ns=times, summary={a: summary(xs) for a, xs in times.items()}, paired=paired
        )
        print(case, paired, flush=True)
        save(work / "wall.json", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("steps", nargs="*", default=["build", "ir", "wall"])
    args = parser.parse_args()
    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    for step in args.steps:
        {"build": compile_all, "ir": instructions, "wall": wall}[step](work)

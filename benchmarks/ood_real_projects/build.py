"""Build both consumers of the exact same locked, optimized upstream rlib."""

from __future__ import annotations

import gzip
import json
import subprocess
import urllib.request
from pathlib import Path
from time import perf_counter_ns

from gate import FLAGS, HERE, OUT, PROJECTS, TARGETS, build_env
from pare_wrap_gen import certificates, digest, discover, save
import pare_auto

FASTA = "https://hgdownload.soe.ucsc.edu/goldenPath/dm6/bigZips/dm6.fa.gz"
FASTA_SHA = "2fcace3b24c50300d8ced6ad8fb465ac51cb4820cc20ad6ff801aabd7046aa82"


def fasta():
    archive = OUT / "dm6.fa.gz"
    if not archive.exists():
        with urllib.request.urlopen(FASTA, timeout=90) as stream:
            archive.write_bytes(stream.read())
    if digest(archive.read_bytes()) != FASTA_SHA:
        raise ValueError("unexpected dm6 assembly")
    seq = {b"chr3L": bytearray(), b"chr3R": bytearray()}
    name = None
    with gzip.open(archive) as stream:
        for line in stream:
            if line.startswith(b">"):
                name = line[1:].split()[0]
            elif name in seq and len(seq[name]) < 25_000_000:
                seq[name].extend(line.strip())
                if all(len(b) >= 25_000_000 for b in seq.values()):
                    break
    path = OUT / "dm6-25M.fa"
    with path.open("wb") as f:
        for name, bases in seq.items():
            if len(bases) < 25_000_000:
                raise ValueError("missing dm6 record")
            f.write(b">" + name + b"\n")
            for i in range(0, 25_000_000, 100):
                f.write(bases[i : i + 100] + b"\n")
    return path


def work(project, features):
    return OUT / project / ("run-" + (features or "default").replace(",", "-"))


def library(project, features):
    pkg = PROJECTS[project]
    crate = pkg.replace("-", "_")
    target = work(project, features)
    target.mkdir(parents=True, exist_ok=True)
    args = ["cargo", "rustc", "--locked", "--release", "--lib", "-p", pkg, "--message-format=json"]
    if features:
        args.extend(["--features", features])
    args += ["--", "--emit=llvm-ir,link"]
    env = build_env(project)
    env.pop("RUSTC_WRAPPER")
    env.pop("PARE_ENABLE")
    begin = perf_counter_ns()
    with (target / "library.log").open("w") as log:
        raw = subprocess.check_output(args, env=env, cwd=TARGETS / project, stderr=log)
    records = [json.loads(line) for line in raw.splitlines()]
    libs = {
        r["target"]["name"]: Path(f)
        for r in records
        if r["reason"] == "compiler-artifact"
        for f in r["filenames"]
        if f.endswith((".rlib", ".so"))
    }
    lib = libs[crate]
    # Cargo can report the hard-linked top-level artifact instead of its
    # hashed build location. Locate the matching IR by inode in that case.
    if lib.parent.name == "release":
        lib = next(p for p in lib.parent.rglob(f"lib{crate}-*.rlib") if p.samefile(lib))
    ir = lib.with_name(lib.name[3:-5] + ".ll")
    dependency_dirs = {
        Path(f).parent for r in records if r["reason"] == "compiler-artifact" for f in r["filenames"]
    }
    search = [f"-Ldependency={p}" for p in sorted(dependency_dirs)]
    args = [f"--extern={crate}={lib}", *search]
    if project == "candle":
        args.append(f"--extern=half={libs['half']}")
    end = perf_counter_ns()
    entries = (
        pare_auto.discover(ir, certificates(), flags=["-Ctarget-cpu=native"])
        if project == "candle"
        else discover(crate, TARGETS / project / "src", ir.read_bytes(), certificates())
    )
    name = f"ood_{crate}"
    plan = {
        "schema": "pare.wrap.v1",
        "entries": entries,
        "crates": [name],
        "rlib_sha256": digest(lib.read_bytes()),
        "discovery_ns": perf_counter_ns() - end,
    }
    save(target / "pare_plan.json", plan)
    flags = [
        "--crate-name",
        name,
        "--edition=2021",
        "--crate-type=bin",
        *FLAGS.split(),
        *args,
        str(HERE / f"{crate}.rs"),
    ]
    save(
        target / "build.json",
        {
            "flags": flags,
            "ir": str(ir),
            "library_ns": end - begin,
            "fresh": next(
                r["fresh"]
                for r in records
                if r.get("reason") == "compiler-artifact" and r["target"]["name"] == crate
            ),
        },
    )
    return plan


def link(project, features, variant):
    target = work(project, features)
    flags = json.loads((target / "build.json").read_bytes())["flags"]
    env = build_env(project)
    cmd = ["rustc", *flags, f"--emit=llvm-ir={target}/{variant}.ll,link={target}/{variant}"]
    if variant != "baseline":
        env["PARE_PLAN"] = str(target / "pare_plan.json")
        cmd.insert(0, env["RUSTC_WRAPPER"])
    start = perf_counter_ns()
    subprocess.run(cmd, env=env, cwd=target, check=True)
    return perf_counter_ns() - start

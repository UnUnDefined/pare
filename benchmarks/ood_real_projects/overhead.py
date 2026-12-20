#!/usr/bin/env python3
"""Measure startup and the additional wall time of compiling a wrapped consumer."""

import json
import os
import subprocess
import tempfile
from pathlib import Path
from time import perf_counter_ns

from build import work
from gate import build_env
from pare_wrap_gen import save
from run_ood import stats


def timed(cmd, env):
    start = perf_counter_ns()
    subprocess.run(cmd, stdout=subprocess.DEVNULL, env=env, check=True)
    return perf_counter_ns() - start


def paired(cmd, wrapper, env, n):
    for i in range(n):
        t = {}
        for variant in [1, 0] if i % 2 else [0, 1]:
            t[variant] = timed([wrapper] * variant + cmd, env)
        yield t[0], t[1]


def main():
    cpu = int(os.getenv("BENCH_CPU", "0"))
    os.sched_setaffinity(0, {cpu})
    env = build_env("bstr")
    wrapper = env["RUSTC_WRAPPER"]
    target = work("bstr", "")
    results = {"cpu": cpu, "passthrough_ns": {}}
    for kind, probe in {
        "probe": ["-vV"],
        "dependency": ["--crate-name", "dependency", "--crate-type=lib"],
        "build_script": ["--crate-name", "build_script_build", "--crate-type=bin"],
        "macro": ["--crate-name", "bstr", "--crate-type=proc-macro"],
    }.items():
        times = [b - a for a, b in paired(["/bin/true", *probe], wrapper, env, 200)]
        results["passthrough_ns"][kind] = stats(times)
    flags = json.loads((target / "build.json").read_bytes())["flags"]
    env["PARE_PLAN"] = str(target / "pare_plan.json")
    compiler = subprocess.check_output(["rustup", "which", "rustc"], text=True).strip()
    with tempfile.TemporaryDirectory(dir=target) as td:
        env["PARE_CACHE"] = td
        cmd = [compiler, *flags, "--emit=link", "-o", Path(td) / "consumer"]
        lock = Path(td) / "consumer.pare-lock.json"
        timed(cmd, env)
        results["cold_ns"] = timed([wrapper, *cmd], env)
        cold = json.loads(lock.read_bytes())
        assert not cold["cache_hit"]
        results["cold_object_ns"] = cold["object_ns"]
        samples = []
        for a, b in paired(cmd, wrapper, env, 16):
            info = json.loads(lock.read_bytes())
            assert info["cache_hit"]
            samples.append(
                {
                    "baseline_ns": a,
                    "wrapped_ns": b,
                    "delta_ns": b - a,
                    **{k: info[k] for k in ("object_ns", "plan_ns", "audit_ns", "rustc_ns")},
                }
            )
        results["warm"] = {k: stats([s[k] for s in samples]) for k in samples[0]}
        results["samples"] = samples
    save(target / "overhead.json", results)
    for k in ("warm", "passthrough_ns"):
        print(k, {name: round(sample["median"] / 1e6, 6) for name, sample in results[k].items()})
    print("cold object ms", results["cold_object_ns"] / 1e6)


if __name__ == "__main__":
    main()

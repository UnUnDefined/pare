#!/usr/bin/env python3
"""Run Cargo with a separate build directory, without editing a manifest."""

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def build_wrapper():
    binary = ROOT / "target/release/pare-rustc"
    env = dict(os.environ, CARGO_TARGET_DIR=str(ROOT / "target"), PARE_ENABLE="0")
    env.pop("RUSTC_WRAPPER", None)
    subprocess.run(
        ["cargo", "build", "--quiet", "--release", "--locked", "--bin", "pare-rustc", "--bin", "pare-ir", "--bin", "pare-llvm"],
        cwd=ROOT,
        env=env,
        check=True,
    )
    return binary


def environment(binary, target):
    env = dict(
        os.environ,
        PARE_ENABLE="1",
        RUSTC_WRAPPER=str(binary),
        CARGO_TARGET_DIR=str(target),
        PARE_CACHE=str(target / "pare"),
    )
    if env.get("PARE_MODE") == "ir":
        flags = env.get("RUSTDOCFLAGS", "")
        env["RUSTDOCFLAGS"] = f"{flags} -Zunstable-options --test-builder-wrapper={binary}".strip()
    return env


if __name__ == "__main__":
    target = Path(os.environ.get("CARGO_TARGET_DIR", "target/pare-build")).resolve()
    args = sys.argv[1:]
    env = environment(build_wrapper(), target)
    if args[:1] in (["--auto"], ["--strict-pins"]):
        env["PARE_AUTO"] = "1" if args.pop(0) == "--auto" else "0"
    os.execvpe("cargo", ["cargo", *args], env)

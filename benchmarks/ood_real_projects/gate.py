"""Shared full release test gate and immutable upstream inputs."""

import hashlib
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from pare_cargo_wrap import environment

TARGETS = Path(os.getenv("PARE_TARGETS", ROOT.parent / "targets")).resolve()
OUT = ROOT / "target/ood"
FLAGS = "-C opt-level=3 -C target-cpu=native -Zmin-function-alignment=64"
PROJECTS = {"bstr": "bstr", "image-png": "png", "rust-bio": "bio", "candle": "candle-core"}
REPOS = [*PROJECTS, "arrow-rs", "lz4_flex"]


def clean():
    revisions = {}
    for name in REPOS:

        def git(*args, name=name):
            return subprocess.check_output(["git", "-C", TARGETS / name, *args], text=True).strip()

        if git("status", "--porcelain"):
            raise ValueError(f"dirty target {name}")
        revisions[name] = git("rev-parse", "HEAD")
    return revisions


def build_env(project):
    env = environment(ROOT / "target/release/pare-rustc", OUT / project)
    for name in ("PARE_PLAN", "PARE_CRATES", "CARGO_ENCODED_RUSTFLAGS", "RUSTC_WORKSPACE_WRAPPER"):
        env.pop(name, None)
    return dict(env, RUSTFLAGS=FLAGS, CARGO_BUILD_JOBS="8")


def test_dir(project):
    # Cargo does not fingerprint wrapper code. Never reuse an old wrapped
    # upstream binary after a generator, compiler front end or store change.
    h = hashlib.sha256()
    for f in ["src/bin/pare-rustc.rs", "tools/pare_wrap_gen.py", "tools/pare_auto.py", "certs/pare_certs.json"]:
        h.update((ROOT / f).read_bytes())
    return OUT / project / ("wrapped-" + h.hexdigest()[:16])


def test(project, features="", bench=False):
    env = build_env(project)
    target = OUT / project
    package = PROJECTS[project]
    cwd = TARGETS / project
    if project == "candle":
        cwd /= package
    # Several upstream tests create files relative to cwd. Compile in the real
    # checkout, run binaries and doctests with copies of their read fixtures.
    scratch = target / "test-cwd"
    (scratch / "target").mkdir(parents=True, exist_ok=True)
    shutil.copy2(cwd / "Cargo.toml", scratch)
    for item in ("tests", "src", "bench"):
        if (cwd / item).is_dir():
            shutil.copytree(cwd / item, scratch / item, dirs_exist_ok=True)
    runner = HERE / "fixture_runner.py"
    env.update(
        PARE_TEST_CWD=str(scratch), CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUNNER=str(runner), RUSTDOCFLAGS=""
    )
    if project == "bstr":
        env["RUSTDOCFLAGS"] = f"-Zunstable-options --test-builder-wrapper={env['RUSTC_WRAPPER']}"
        env["CARGO_TARGET_DIR"] = str(test_dir(project))
        env["PARE_CACHE"] = str(test_dir(project) / "pare")
    args = ["cargo", "test", "--release", "--locked", "-p", package]
    if bench:
        args = ["cargo", "test", "--release", "--locked", "-p", "bstr-bench", "--bench", "bstr"]
    if features:
        args += ["--features", features]
    log = target / ("bench-test.log" if bench else f"test-{features or 'default'}.log")
    with log.open("w") as f:
        status = subprocess.run(args, cwd=cwd, env=env, stdout=f, stderr=subprocess.STDOUT, check=False)
    if status.returncode:
        raise RuntimeError(f"{log}\n{log.read_text()[-1600:]}")
    return summary(log, bench)


def summary(log, bench=False):
    text = log.read_text()
    results = re.findall(r"test result: ok\. (\d+) passed; (\d+) failed; (\d+) ignored", text)
    if bench:
        count = text.count("Success")
        if not count:
            raise ValueError(f"no benchmark smoke checks in {log}")
        return {"success": count}
    if not results or any(int(f) for _, f, _ in results) or "FAILED" in text:
        raise ValueError(f"missing or failed tests in {log}")
    return {"passed": sum(int(p) for p, _, _ in results), "ignored": sum(int(i) for _, _, i in results)}

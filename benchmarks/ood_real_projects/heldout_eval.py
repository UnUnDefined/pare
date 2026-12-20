"""Cold, CPU-pinned scan of the three predeclared held-out checkouts."""
import hashlib
import json
import os
import re
from pathlib import Path
import shutil
import subprocess
from time import perf_counter_ns

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FREEZE = "58f6de4988d14d963120d2339e3ac5d34d43f388"
REPOS = {
    "rust-csv": ("05612e87e6e92910d40d7214b70952b8434fef9b", ["csv-core", "csv"]),
    "needletail": ("e91d6f1849829f23e4422c370f209d619017b025", ["needletail"]),
    "roaring-rs": ("59b856672f0b3745e37c40326e0ffc46f7a98a3c", ["roaring"]),
}
WORK = ROOT / "target/heldout"
CPU = os.getenv("BENCH_CPU", "0")
env = dict(os.environ, CARGO_BUILD_JOBS="8")
for var in ("RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS", "RUSTC_WRAPPER", "CARGO_TARGET_DIR",
            "PARE_PLAN", "PARE_AUTO", "PARE_ENABLE"):
    env.pop(var, None)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def clean(name):
    root = ROOT.parent / "heldout" / name
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=root, text=True).strip()
    if git("rev-parse", "HEAD") != REPOS[name][0] or git("status", "--porcelain"):
        raise ValueError(f"unexpected held-out checkout {name}")
    return root


def run(args, cwd, log):
    with log.open("w") as out:
        subprocess.run(args, cwd=cwd, env=env, check=True, stdout=out, stderr=subprocess.STDOUT)


def scan(project, package, src):
    out = WORK / package
    out.mkdir(exist_ok=True)
    pinned = ["taskset", "-c", CPU]
    run(["cargo", "rustc", "--release", "--locked", "--lib", "-p", package,
         "--target-dir", out / "artifacts", "--", "--emit=llvm-ir,link", "-Ctarget-cpu=native"],
        src, out / "build.log")
    files = sorted((out / "artifacts").rglob("*.ll"))
    if not files:
        raise ValueError(f"no IR for {package}")
    cache = out / "law-cache.json"
    report = out / "scan.json"
    if cache.exists() or report.exists():
        raise ValueError("cold scan requires a fresh output directory")
    start = perf_counter_ns()
    run([*pinned, "cargo", "pare", "scan", out / "artifacts", "--cache", cache,
         "--out", report, "--timeout-ms", "3000"], ROOT, out / "scan.log")
    elapsed = perf_counter_ns() - start
    data = json.loads(report.read_bytes())
    assert data["cache_hits"] == 0 and len(data["reports"]) == len(files)
    for i, (file, item) in enumerate(zip(files, data["reports"], strict=True)):
        assert file == Path(item["ll_file"]) and file.stat().st_size == item["ll_bytes"]
        assert item["total_loops"] == sum(item[k+"_loops"] for k in ("scalar", "sse2", "avx2"))
        plan = out / f"plan-{i}.json"
        run([*pinned, "python3", "tools/pare_wrap_gen.py", "--auto", file,
             "-Ctarget-cpu=native", "--out", plan], ROOT, out / f"auto-{i}.log")
        item["auto"] = json.loads(plan.read_bytes())["entries"]
        item["sha256"] = sha(file)
        item["ll_file"] = str(file.relative_to(out))
    data.update(project=project, package=package, commit=REPOS[project][0], freeze=FREEZE,
                source=project, cpu=int(CPU), wall_ns=elapsed, cargo_lock=sha(src / "Cargo.lock"))
    (out / "evidence.json").write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    print(package, (out / "scan.log").read_text(), "automatic entries",
          sum(len(r["auto"]) for r in data["reports"]), flush=True)


def test_upstream(project, package, src):
    """Run default-feature release tests separately from discovery."""
    out = WORK / package
    log = out / "tests.log"
    cmd = ["cargo", "test", "--release", "--locked", "-p", package]
    target = WORK / (project + "-tests")
    if package == "csv":
        # Upstream tests/tests.rs walks current_exe() looking for an ancestor
        # named debug, even in release. Keep every artifact in release mode.
        target /= "debug"
        target.mkdir(parents=True, exist_ok=True)
        examples = target / "examples"
        if not examples.is_symlink():
            examples.symlink_to("release/examples", target_is_directory=True)
    test_env = dict(env, CARGO_TARGET_DIR=str(target))
    with log.open("w") as f:
        status = subprocess.run(cmd, cwd=src, env=test_env, stdout=f, stderr=subprocess.STDOUT)
    counts = re.findall(r"test result: (?:ok|FAILED)\. (\d+) passed; (\d+) failed; (\d+) ignored",
                        log.read_text())
    totals = dict(zip(("passed", "failed", "ignored"),
                      [sum(int(row[i]) for row in counts) for i in range(3)]))
    totals.update(exit_code=status.returncode, command=cmd, summaries=counts)
    (out / "tests.json").write_text(json.dumps(totals, indent=2) + "\n")
    print(package, status.returncode, totals["passed"], "passed,", totals["ignored"], "ignored", flush=True)
    clean(project)
    return status.returncode == 0 and totals["passed"] > 0


def export():
    evidence = HERE / "heldout_evidence"
    evidence.mkdir(exist_ok=True)
    for project, (_, packages) in REPOS.items():
        clean(project)
        lock = WORK / (project + "-source") / "Cargo.lock"
        for package in packages:
            out = WORK / package
            data = json.loads((out / "evidence.json").read_bytes())
            data["tests"] = json.loads((out / "tests.json").read_bytes())
            if data["tests"]["exit_code"] or data["cargo_lock"] != sha(lock):
                raise ValueError(f"failed tests or dependency change in {package}")
            for report in data["reports"]:
                if report["sha256"] != sha(out / report["ll_file"]):
                    raise ValueError("IR changed after scan")
            (evidence / (package + ".json")).write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
        shutil.copyfile(lock, evidence / (project + ".lock"))


def main():
    subprocess.run(["git", "diff", "--exit-code", FREEZE, "--", "src", "tools", "certs"],
                   cwd=ROOT, check=True)
    WORK.mkdir(exist_ok=True)
    for name, (_, packages) in REPOS.items():
        root = clean(name)
        src = WORK / (name + "-source")
        if not src.exists():
            shutil.copytree(root, src, symlinks=True, ignore=shutil.ignore_patterns(".git", "target"))
            lock = HERE / "heldout_evidence" / (name + ".lock")
            if lock.exists():
                shutil.copyfile(lock, src / "Cargo.lock")
            else:
                run(["cargo", "generate-lockfile"], src, WORK / (name + "-lock.log"))
        for package in packages:
            if not (WORK / package / "evidence.json").exists():
                print("Building", package, flush=True)
                scan(name, package, src)
        clean(name)
    ok = True
    for name, (_, packages) in REPOS.items():
        for package in packages:
            ok &= test_upstream(name, package, WORK / (name + "-source"))
    if not ok:
        raise SystemExit("check test transcripts")
    export()


if __name__ == "__main__":
    main()

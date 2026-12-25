"""evis: loops made faster, with a proof for each.

    RUSTC_WRAPPER=evis cargo build --release      in the place of rustc
    evis build --release [--engines vec,seq] [--align64] [--strict] [--no-cache] [--report] [cargo options]
    evis plan-verify PLAN [--json]                are all digests of an evis.plan.v1 right?
    evis audit FILE [--json]                      what evis did to this program or library, by its lock
    evis bench --dev84 [options]                  the 84 development workloads
    evis census [--split train|val|both]          how much of the runtime layer 1 explains
    evis cache status | clear --proofs|--dev | prune --max-gb N
    evis version [--json]

EVIS_PYTHON names the Python that has the solvers, if it is not the one in PATH.
"""
import os
import re
import sys

COMMANDS = ("build", "bench", "census", "audit", "cache", "plan-verify", "version", "help", "-h", "--help", "--version", "-V")
VERSION = "0.1.0"  # as in Cargo.toml


def wraps(argv):
    """Is this Cargo that calls its RUSTC_WRAPPER? `argv` is without the name of this program."""
    if not argv or argv[0] in COMMANDS:
        return False
    return any(re.fullmatch(r"rustc([-.].*)?", os.path.basename(a)) for a in argv[:2]) or any(a in ("--crate-name", "--emit") or a.startswith(("--crate-name=", "--emit=")) for a in argv)


def main(argv):
    if wraps(argv):
        from evis_cli import driver
        return driver.wrap(argv)
    import ctypes
    if sys.platform == "linux":
        ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)  # PR_SET_DUMPABLE, 0: a crash writes nothing to disk, which can stall WSL
    if not argv or argv[0] in ("help", "-h", "--help"):
        print(__doc__.strip())
        return 0 if argv else 2
    what, rest = argv[0], argv[1:]
    if what in ("version", "--version", "-V"):
        return version(rest)
    if what == "cache":
        from evis_cli import cache_cmd
        return cache_cmd.main(rest)
    if what in ("plan-verify", "audit", "build", "bench", "census"):
        return globals()[what.replace("-", "_")](rest)
    print(f"evis: no command {what}. `evis help` lists them", file=sys.stderr)
    return 2


def _parser(name, about):
    import argparse
    return argparse.ArgumentParser(prog=f"evis {name}", description=about, allow_abbrev=False)


def version(argv):
    import json
    p = _parser("version", "What is installed")
    p.add_argument("--json", action="store_true")
    a = p.parse_args(argv)
    from evis_cli import driver
    from evis_opt import plan_schema
    so = driver.plugin_path()
    d = {"version": VERSION, "plan_schema": plan_schema.SCHEMA, "root": str(driver.ROOT), "plugin": str(so) if so.is_file() else None, "backend": os.environ.get("EVIS_BACKEND") or "auto"}
    if a.json:
        print(json.dumps(d))
    else:
        print(f"evis {VERSION}\nplans    {d['plan_schema']}\nplugin   {d['plugin'] or f'{so} is not built'}\nbackend  {d['backend']}")
    return 0


def plan_verify(argv):
    import json
    p = _parser("plan-verify", "Checks every digest of a plan. Exit status 0: libevis.so may act on it, if it was built from the same kernels")
    p.add_argument("plan")
    p.add_argument("--json", action="store_true")
    a = p.parse_args(argv)
    from evis_opt import arbiter, plan_schema
    problems, plan, notes = [], None, []
    try:
        with open(a.plan, "rb") as f:
            plan = plan_schema.parse_plan(f.read())
        problems = plan_schema.verify_plan(plan)[1]
    except (OSError, plan_schema.PlanError) as e:
        problems = [str(e)]
    ok = not problems
    if ok:
        for (function, hook, header), ids in plan_schema.crowded(plan).items():
            notes.append(f"{', '.join(ids)} want the same loop, {function} at block {header} ({hook}): the plugin takes the one with the highest priority")
        notes += _signature(arbiter.companion(a.plan), plan, plan_schema)
    if a.json:
        print(json.dumps({"ok": ok, "problems": problems, "notes": notes, "entries": {s: len(plan[s]) for s in plan_schema.SECTIONS} if ok else None}))
    elif ok:
        print("\n".join([f"{a.plan}: valid, " + ", ".join(f"{len(plan[s])} {s}" for s in plan_schema.SECTIONS), *(f"note: {n}" for n in notes)]))
    else:
        print("\n".join([f"{a.plan}: REFUSED", *(f"  {x}" for x in problems)]), file=sys.stderr)
    return 0 if ok else 1


def _signature(path, plan, plan_schema):
    import json
    try:
        mac = json.loads(path.read_text()).get("plan_hmac")
        key = plan_schema.read_key()
    except (OSError, ValueError, AttributeError):
        return ["no signature"]
    if not mac or not key:
        return ["no signature"]
    return ["signed with the key of this user" if plan_schema.check_hmac(plan, key, mac) else "THE SIGNATURE IS WRONG: this is not the plan that was signed with the key of this user"]


def audit(argv):
    import json
    p = _parser("audit", "Compares a file with its lock. Nothing is proved again")
    p.add_argument("file")
    p.add_argument("--json", action="store_true")
    a = p.parse_args(argv)
    from evis_cli import driver
    try:
        lock, bad = driver.audit(a.file)
    except (OSError, driver.Failed) as e:
        lock, bad = None, [str(e)]
    if a.json:
        print(json.dumps({"ok": lock is not None and not bad, "problems": bad, "lock": lock}))
    elif bad:
        print("\n".join([f"{a.file}: WRONG", *(f"  {x}" for x in bad)]), file=sys.stderr)
    elif lock is None:
        print(f"{a.file}: no lock. evis changed nothing in it, or did not build it. Libraries that were linked into it have locks of their own")
    else:
        print(f"{a.file}: as it was built, {lock['kind']}, {len(lock['applied'])} entries by {lock['backend']}")
        for x in lock["applied"]:
            print(f"  {x.get('kind', '')} {x.get('function', '')} {x.get('region', '')}")
    return 1 if bad or lock is None else 0


def build(argv):
    """cargo build with this program as the wrapper"""
    import subprocess
    import time
    p = _parser("build", "cargo build with evis. Everything that is not listed here goes to Cargo")
    p.add_argument("--engines", metavar="all|vec,seq,hints")
    p.add_argument("--align64", action="store_true", help="functions begin at a multiple of 64 bytes, for steadier timings")
    p.add_argument("--strict", action="store_true", help="fail where evis would otherwise fall back to plain rustc")
    p.add_argument("--no-cache", action="store_true", help="every proof anew")
    p.add_argument("--report", action="store_true", help="list what was changed")
    a, cargo = p.parse_known_args(argv)
    from evis_cli import driver
    env = {**os.environ, "RUSTC_WRAPPER": str(driver.ROOT / "bin/evis")}
    env.pop("EVIS_PYTHON_SET", None)  # Each wrapper invocation must select EVIS_PYTHON for itself.
    env.update({k: v for k, v in (("EVIS_ENGINES", a.engines), ("EVIS_STRICT", "1" if a.strict else None), ("EVIS_NO_PROOF_CACHE", "1" if a.no_cache else None)) if v})
    script = driver.ROOT / "llvm-plugin/build_evis.sh"
    if script.exists() and (env.get("EVIS_BACKEND") or "auto") in ("auto", "libevis") and not env.get("EVIS_PLUGIN"):
        if subprocess.run(["bash", str(script)], stdout=subprocess.DEVNULL).returncode:
            print("evis: libevis.so does not build", file=sys.stderr)
            return 1
    try:
        back = driver.backend()
    except driver.Unavailable as e:
        print(f"evis: {e}", file=sys.stderr)
        return 1
    # Cargo does not see that the wrapper or the plugin changed, and would keep what plain rustc made. It does look at the flags.
    mark = driver.hashlib.sha256("".join(map(driver.file_sha256, back.plugins)).encode()).hexdigest()[:12] if back else "off"
    flags = ["--cfg", f'evis_build="{mark}"'] + (["-C", "llvm-args=-align-all-functions=6"] if a.align64 else [])
    more = []
    if "CARGO_ENCODED_RUSTFLAGS" in env:
        env["CARGO_ENCODED_RUSTFLAGS"] = "\x1f".join([*filter(None, env["CARGO_ENCODED_RUSTFLAGS"].split("\x1f")), *flags])
    elif "RUSTFLAGS" in env:
        env["CARGO_ENCODED_RUSTFLAGS"] = "\x1f".join([*env["RUSTFLAGS"].split(), *flags])
    else:  # Either variable would hide the flags in the user's .cargo/config.toml. This is added to them. (`target.*.rustflags` hides it, though.)
        more = ["--config", "build.rustflags=" + driver.json.dumps(flags)]
    began = time.time()
    r = subprocess.run([env.get("CARGO", "cargo"), "build", *more, *cargo], env=env)
    if r.returncode == 0 and a.report:
        target = driver.Path(next(iter(driver.values(cargo, "--target-dir")), None) or env.get("CARGO_TARGET_DIR") or "target")
        locks = [f for f in sorted(target.rglob("*.evis-lock.json")) if f.stat().st_mtime >= began - 1]
        for f in locks:
            lock = driver.json.loads(f.read_text())
            print(f"{f.with_name(lock['file'])}: " + ", ".join(sorted(f"{x.get('kind')} in {x.get('function')}" for x in lock["applied"])))
        print(f"{len(locks)} file{'s' * (len(locks) != 1)} changed by evis")
    return r.returncode


def _tool(names, argv, missing):
    """Another program of this repository takes over."""
    from evis_cli import driver
    for name in names:
        if (driver.ROOT / "tools" / name).exists():
            return driver.execute([sys.executable, "-B", str(driver.ROOT / "tools" / name), *argv])
    print(f"evis: {missing}", file=sys.stderr)
    return 1


def bench(argv):
    splits = [v for a, v in zip(argv, argv[1:]) if a == "--split"] + [a[8:] for a in argv if a.startswith("--split=")]
    if any(s not in ("train", "val", "val2", "all") for s in splits):
        print("evis: --split takes train, val, val2 or all. The other splits are blind", file=sys.stderr)
        return 2
    return _tool(("evis_bench/dev84.py",), [a for a in argv if a != "--dev84"], "this checkout has no tools/evis_bench/dev84.py yet. The older benchmarks are tools/pare_bench/runtime_bench.py and val2_bench.py")


def census(argv):
    return _tool(("evis_bench/runtime_bench.py", "pare_bench/runtime_bench.py"), argv, "this checkout has no runtime_bench.py")


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

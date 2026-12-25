#!/usr/bin/env python3
"""Builds with and without the kernels: what is the same, and how long it takes.

    python3 -B tools/pare_opt_pixel/bench.py check               synthetic.rs, and all image files of jpeg-decoder and image-webp: same results
    python3 -B tools/pare_opt_pixel/bench.py time [--orders 24]  both decoders and the loops of synthetic.rs, pinned to CPU 0
    python3 -B tools/pare_opt_pixel/bench.py tests               the crates' own tests, by rustc alone and with kernels

    --only jpeg|webp|synthetic   one of them

The arms:

    plain      rustc alone. LLVM vectorizes what it can, for the same processor
    pixel      the plugin with a plan that was made from the survey of the same sources, with every proved kernel. For `check`
    tuned      the same without the kernels that are no faster than LLVM's code on this processor (profit.py). For `time`
    upstream   jpeg-decoder without its feature `platform_independent`: the SSSE3 code that its authors wrote, chosen at run time.
               This is what somebody gets who just uses the crate. The Val-1 workload switches it off

The order in which the linker places functions moves times by itself. So every program is linked `--orders` times with the
sections shuffled, every binary runs, and what is compared are medians over the orders. rustc runs once for each program: the first link
keeps its object files (`pare_thinlto/builds.py`), and lld alone makes the other orders. The sources are copies of the pinned commit.
"""
import argparse
import ctypes
import json
import os
import re
import resource
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "tools", ROOT / "tools/pare_bench"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import corpus  # noqa: E402
import runtime_bench as rb  # noqa: E402
from pare_opt_pixel import planner  # noqa: E402
from pare_thinlto import builds  # noqa: E402

OUT = ROOT / "target/pare-x86-pixel"
HERE = Path(__file__).resolve().parent
CPUS = {"v3": "x86-64-v3", "native": "native"}
EXPECTED = corpus.WORKLOADS["jpeg_decoder"]["result"]
resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def environment(**more):
    return {**{k: v for k, v in os.environ.items() if not k.startswith("PARE_") and k not in ("RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS")}, "CARGO_NET_OFFLINE": "true", "CARGO_BUILD_JOBS": "1", **more}


def run(args, **more):
    r = subprocess.run([str(a) for a in args], capture_output=True, text=True, stdin=subprocess.DEVNULL, **more)
    if r.returncode:
        raise SystemExit(f"{' '.join(map(str, args))[:400]}\n{r.stdout[-1500:]}\n{r.stderr[-4000:]}")
    return r


CRATES = {"jpeg": "jpeg-decoder", "webp": "image-webp"}
NEEDS = {"jpeg": {}, "webp": {"byteorder-lite-0.1.0": "2021", "quick-error-2.0.1": "2018"}}  # crate -> edition
FEATURES = {"jpeg": {"plain": ["--cfg", 'feature="platform_independent"'], "pixel": ["--cfg", 'feature="platform_independent"'], "upstream": []}, "webp": {"plain": [], "pixel": []}}


def sources(what="jpeg"):
    s = OUT / CRATES[what]
    if not (s / "Cargo.toml").exists():
        shutil.rmtree(s, ignore_errors=True)
        rb.export(CRATES[what], s)
    return s


def rustc(source, out, *more, cpu="native", env=None):
    run(["rustc", *(() if any(str(x).startswith("--edition") for x in more) else ("--edition=2021",)), "-Copt-level=3", "-Ccodegen-units=1", "-Cdebuginfo=1", f"-Ctarget-cpu={CPUS.get(cpu, cpu)}", "--cap-lints=allow", source, "-o", out, *more], env=environment(**(env or {})))
    return out


def twice(build, folder, tuned=None):
    """`build(folder, extra flags, environment)` with a survey, then with the plan made from it, for the processor `tuned` if there is one.
    Returns (survey, log, what got no kernel)."""
    folder.mkdir(parents=True, exist_ok=True)
    survey, plan, log = (folder / x for x in ("survey.jsonl", "plan.json", "log.jsonl"))
    for f in (survey, log):
        f.unlink(missing_ok=True)
    flag = f"-Zllvm-plugins={planner.plugin()}"
    build(folder, [flag], {"PARE_PIXEL_SURVEY": str(survey)})
    rows = planner.read(survey)
    _, left = planner.make([r["formula"] for r in rows if r["formula"]], plan, tuned)
    build(folder, [flag], {"PARE_PIXEL_PLAN": str(plan), "PARE_PIXEL_LOG": str(log)})
    return rows, planner.read(log), left


# -- the programs -----------------------------------------------------------------------------------------------------------

def synthetic(arm, cpu):
    """(path, survey, log, what got no kernel)"""
    folder = OUT / "synthetic" / cpu / arm

    def build(folder, flags, env):
        rustc(HERE / "synthetic.rs", folder / "synthetic", *flags, cpu=cpu, env=env)
    if arm == "plain":
        folder.mkdir(parents=True, exist_ok=True)
        build(folder, [], {})
        return folder / "synthetic", [], [], {}
    return folder / "synthetic", *twice(build, folder, CPUS[cpu] if arm == "tuned" else None)


LLD = Path.home() / ".cache/pare-llvm-23.1-headers/rust-dev/bin/lld"


def link(what, arm, cpu, flags=(), env=None):
    """The program around a decoder. What the linker got is kept for `relink`."""
    folder, name = OUT / what / cpu / arm, CRATES[what].replace("-", "_")
    out = rustc(HERE / f"{what}.rs", folder / what, "--extern", f"{name}={folder / f'lib{name}.rlib'}", "-L", folder, f"-Clinker={builds.script('keep_link.sh', builds.LINK)}", *flags,
                cpu=cpu, env={**(env or {}), "PARE_THINLTO_KEEP": str(folder / "relink")})
    if LLD.exists():  # `cc` looks for a program of this name in the first -B
        (OUT / "lld").mkdir(parents=True, exist_ok=True)
        if not (OUT / "lld/ld.lld").exists():
            new = OUT / f"lld/{os.getpid()}"
            new.symlink_to(LLD)
            new.replace(OUT / "lld/ld.lld")
        args = folder / "relink" / what / "args"
        args.write_text(f"-B{OUT / 'lld'}\n-fuse-ld=lld\n{args.read_text()}")
    return out


def relink(what, arm, cpu, order):
    """The same program with all its functions in another order. No compiler runs."""
    folder = OUT / what / cpu / arm
    return builds.relink(folder, what, folder / f"{what}{order}", f"-Wl,--shuffle-sections=.text*={order}")


def decoder(what, arm, cpu):
    """(path, survey, log, what got no kernel)"""
    folder, name = OUT / what / cpu / arm, CRATES[what].replace("-", "_")

    def build(folder, flags, env):
        extern = []
        for x, edition in NEEDS[what].items():
            found = sorted(Path.home().glob(f".cargo/registry/src/*/{x}/src/lib.rs"))  # the same in every registry
            if not found:
                raise SystemExit(f"{x} is not in Cargo's registry on this machine")
            source = found[0]
            part = x.rsplit("-", 1)[0].replace("-", "_")
            extern += ["--extern", f"{part}={rustc(source, folder / f'lib{part}.rlib', '--crate-type=rlib', f'--crate-name={part}', f'--edition={edition}', '--cfg', 'feature="std"', cpu=cpu)}"]
        rustc(sources(what) / "src/lib.rs", folder / f"lib{name}.rlib", "--crate-type=rlib", f"--crate-name={name}", *extern, *FEATURES[what]["pixel" if arm == "tuned" else arm], *flags, cpu=cpu, env=env)
        link(what, arm, cpu, flags, env)
    if arm not in ("pixel", "tuned"):
        folder.mkdir(parents=True, exist_ok=True)
        build(folder, [], {})
        return folder / what, [], [], {}
    return folder / what, *twice(build, folder, CPUS[cpu] if arm == "tuned" else None)


# -- the same results ----------------------------------------------------------------------------------------------------------

def lowered(log):
    return [r for r in log if r["action"] == "lowered"]


def name(r):
    return re.sub(r"^_R\w*?(?=\d)", "", r["function"])


def check(cpu="native", only=None):
    """Everything that has to be the same, and what was lowered on the way"""
    out = {}
    for arm in ("plain", "pixel") if only in (None, "synthetic") else ():
        path, _, log, left = synthetic(arm, cpu)
        text = run([path, "check"]).stdout
        assert text.endswith("all good\n")
        out[f"synthetic {arm}"] = {"checks": text.count("\n") - 1, "lowered": sorted({r["function"] for r in lowered(log)}), "no kernel": left}
    for what in CRATES if only is None else [only] if only in CRATES else []:
        texts = {}
        for arm in FEATURES[what]:
            path, _, log, left = decoder(what, arm, cpu)
            _, got = run([path, "bench", sources(what)]).stdout.split()
            texts[arm] = got, run([path, "files", sources(what)]).stdout.splitlines()
            same = texts["plain"]
            out[f"{what} {arm}"] = {"workload": got, "workload as plain": got == same[0], **({"as in Val-1": got == EXPECTED} if what == "jpeg" else {}), "files": len(same[1]), "files that differ from plain": sum(a != b for a, b in zip(texts[arm][1], same[1])),
                                    "lowered": sorted({r["function"] for r in lowered(log)}), "no kernel": left}
    return out


HOW = {  # what cargo gets: label -> which tests, with which features
    "jpeg": {"as in Val-1": ["--lib", "--tests", "--no-default-features", "--features", "platform_independent"], "with default features": ["--lib", "--tests"],
             "as in Val-1, one codegen unit": ["--lib", "--tests", "--no-default-features", "--features", "platform_independent"]},
    "webp": {"with default features": ["--test", "decode"]}}  # the others compare with libwebp, whose sources are not on this machine


def crate_tests(what, cpu="native"):
    """The crate's own tests: how many, whether each ends as it does without the plugin, and which loops got a kernel. Built by cargo,
    with its usual number of codegen units if the label does not say one. (Then the iterators of the colour loops in jpeg-decoder are not inlined.)"""
    import collections
    s, out = sources(what), {}
    if what == "webp":
        shutil.rmtree(OUT / "crate-tests/webp-source", ignore_errors=True)
        s = shutil.copytree(s, OUT / "crate-tests/webp-source")
        (s / "Cargo.toml").write_text(re.sub(r"(?m)^webp = .*\n", "", (s / "Cargo.toml").read_text()))
        (s / "Cargo.lock").unlink(missing_ok=True)
    folder = OUT / "crate-tests" / what
    folder.mkdir(parents=True, exist_ok=True)

    def cargo(arm, features, flags="", run_them=True, env=None):
        e = environment(CARGO_TARGET_DIR=str(folder / f"target-{arm}"), RUSTFLAGS=f"{flags} -Copt-level=3 -Ctarget-cpu={CPUS[cpu]} --cap-lints allow", CARGO_PROFILE_RELEASE_LTO="off", CARGO_INCREMENTAL="0", **(env or {}))
        return subprocess.run(["cargo", "test", "--release", "--offline", "-j1", "--target", rb.TRIPLE, *features, "--no-fail-fast", *(["--", "--test-threads=1"] if run_them else ["--no-run"])],
                              cwd=s, env=e, capture_output=True, text=True, stdin=subprocess.DEVNULL)
    outcome = lambda r: collections.Counter(re.findall(r"^test (.+?) \.\.\. (ok|FAILED|ignored)", r.stdout, re.M))  # noqa: E731
    for label, features in HOW[what].items():
        key, one = label.split()[-1], " -Ccodegen-units=1" if label.endswith("one codegen unit") else ""
        plain = cargo(f"plain-{key}", features, one)
        if not outcome(plain):
            out[label] = {"why": plain.stderr[-1500:]}
            continue
        flag, survey, plan, log = f"-Zllvm-plugins={planner.plugin()}{one}", *(folder / f"{x}-{key}" for x in ("survey.jsonl", "plan.json", "log.jsonl"))
        for f in (survey, log):
            f.unlink(missing_ok=True)
        for arm in ("survey", "pixel"):  # cargo does not know that the plugin and the plan are inputs
            shutil.rmtree(folder / f"target-{arm}-{key}", ignore_errors=True)
        r = cargo(f"survey-{key}", features, flag, False, {"PARE_PIXEL_SURVEY": str(survey)})
        if r.returncode:
            raise SystemExit(r.stderr[-3000:])
        planner.make([r["formula"] for r in planner.read(survey) if r["formula"]], plan)
        r = cargo(f"pixel-{key}", features, flag, True, {"PARE_PIXEL_PLAN": str(plan), "PARE_PIXEL_LOG": str(log)})
        a, b = outcome(plain), outcome(r)
        if not b:
            raise SystemExit(f"{label}: no test ran\n{r.stderr[-3000:]}")
        out[label] = {"tests": sum(a.values()), "passed": sum(n for (_, x), n in b.items() if x == "ok"), "same": a == b, "different": sorted(map(str, (a - b) + (b - a))), "lowered": sorted({r["function"] for r in lowered(planner.read(log))})}
    return out


# -- time -------------------------------------------------------------------------------------------------------------------------

def pinned(*args):
    return run(["taskset", "-c", "0", *args]).stdout


def summary(times):
    return {"median": statistics.median(times), "fastest": min(times), "slowest": max(times)}


def time_decoder(what, cpu, orders, rounds=3):
    paths, kernels = {}, {}
    for arm in ["tuned" if a == "pixel" else a for a in FEATURES[what]]:
        log = decoder(what, arm, cpu)[2]
        kernels[arm] = sorted({r["function"] for r in lowered(log)})
        paths[arm] = [relink(what, arm, cpu, i + 1) for i in range(orders)]
    best, hashes = {arm: [None] * orders for arm in paths}, set()
    for _ in range(rounds):
        for i in range(orders):
            for arm in paths:
                ns, got = pinned(paths[arm][i], "bench", sources(what)).split()
                hashes |= {got} if arm != "upstream" else set()
                best[arm][i] = min(best[arm][i] or 1 << 60, int(ns))
    assert len(hashes) == 1 and (what != "jpeg" or hashes == {EXPECTED}), hashes
    for arm in paths:
        for p in paths[arm]:
            p.unlink()
    out = {arm: {**summary([x / 1e6 for x in best[arm]]), **({"lowered": kernels[arm]} if kernels[arm] else {})} for arm in best}
    for arm in [a for a in paths if a != "plain"]:
        out[arm]["speedup"] = out["plain"]["median"] / out[arm]["median"]
        out[arm]["speedup, order by order"] = summary([a / b for a, b in zip(best["plain"], best[arm])])
    return out


def time_synthetic(cpu, n, rounds=3):
    rows = {}
    paths, found = {}, ""
    for arm in ("plain", "tuned"):
        paths[arm], _, log, _ = synthetic(arm, cpu)
        found += " ".join(r["function"] for r in lowered(log))
    for _ in range(rounds):
        for arm, p in paths.items():
            for line in pinned(p, "bench", n).splitlines():
                k, ns, h = line.split()
                r = rows.setdefault(k, {"hash": h})
                assert r["hash"] == h, k
                r[arm] = min(r.get(arm, 1e9), float(ns))
    return {k: {"plain": r["plain"], "tuned": r["tuned"], "speedup": r["plain"] / r["tuned"], "kernel": bool(re.search(rf"(?<!\d){len(k)}_?{k}", found))} for k, r in rows.items()}


def show(data):
    print(json.dumps(data, indent=1))
    return data


def main(argv):
    ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)  # PR_SET_DUMPABLE, 0
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("what", choices=["check", "time", "tests"])
    a.add_argument("--cpu", choices=list(CPUS), default="native")
    a.add_argument("--orders", type=int, default=24)
    a.add_argument("--only", choices=[*CRATES, "synthetic"])
    a = a.parse_args(argv)
    if a.what == "check":
        r = show(check(a.cpu, a.only))
    elif a.what == "tests":
        r = show({what: crate_tests(what, a.cpu) for what in CRATES if a.only in (None, what)})
    else:
        r = {}
        for what in CRATES:
            if a.only in (None, what):
                r[what] = show(time_decoder(what, a.cpu, a.orders))
        if a.only in (None, "synthetic"):
            for n in (1920, 64):
                r[f"synthetic {n}"] = show(time_synthetic(a.cpu, n))
    (OUT / f"{a.what}-{a.cpu}{'-' + a.only if a.only else ''}.json").write_text(json.dumps(r, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])

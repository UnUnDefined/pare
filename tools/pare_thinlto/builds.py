"""Builds of one Cargo program that differ in nothing but the kind of LTO and what is asked of rustc.

What a build asks for goes through a wrapper around rustc and not through RUSTFLAGS. Cargo hashes RUSTFLAGS into the names of symbols, so two builds with
other flags would have other names, another order of functions and another layout before any flag has done anything. With the wrapper all
arms of one LTO mode have the same names, and the same seed gives them the same order of functions.

The program is linked through `keep_link.sh`, which keeps the object files, so that `relink` can link it again in another order.
"""
import ctypes
import dataclasses
import functools
import json
import os
import resource
import shutil
import statistics
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
OUT = ROOT / "target/pare-thinlto"
TRIPLE = "x86_64-unknown-linux-gnu"
SLOT = Path("/home/micah/work/pare-ood/pare_slot.py")  # the gate for processors that all agents on this machine share

ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)  # PR_SET_DUMPABLE: a crash must not write a core file, that blocks WSL
resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


@dataclasses.dataclass(frozen=True)
class Mode:
    lto: str  # what Cargo is told
    args: tuple = ()  # what rustc is told besides
    units: int = 1


# `off` is how every published number of Pare was made. `release` is what a user gets who changes nothing: 16 units, and ThinLTO among these.
MODES = {
    "off": Mode("off"),
    "thin100": Mode("thin", ("-Cllvm-args=-import-instr-limit=100",)),
    "thin300": Mode("thin", ("-Cllvm-args=-import-instr-limit=300",)),
    "inline1": Mode("thin", ("-Cllvm-args=-import-instr-limit=300", "-Cllvm-args=-inline-threshold=750")),  # three times LLVM's limit for inlining
    "thin": Mode("thin"),
    "fat": Mode("fat"),
    "release": Mode("false", (), 16),
}
WRAP = """#!/bin/bash
# $1 is rustc. Code for the target gets the options of this build. Build scripts and macros run on this machine and do not.
# If PARE_THINLTO_ONLY names packages, all others are compiled without plugins.
for a in "$@"; do
  if [ "$a" = --target ]; then
    readarray -t more < "$PARE_THINLTO_ARGS"
    if [ -n "${PARE_THINLTO_ONLY-}" ] && [[ " $PARE_THINLTO_ONLY " != *" $CARGO_PKG_NAME "* ]]; then
      for i in "${!more[@]}"; do [[ ${more[i]} == -Zllvm-plugins=* ]] && unset "more[i]"; done
    fi
    exec "$@" "${more[@]}"
  fi
done
exec "$@"
"""
LINK = """#!/bin/bash
# The linker: `cc`, and next to the program a copy of all that is needed to link it once more. rustc deletes its object files.
set -euo pipefail
out=; last=
for a in "$@"; do
  [ "$last" = -o ] && out=$a
  last=$a
done
keep=$PARE_THINLTO_KEEP/$(basename "$out")
if [[ $out != *.so ]]; then
  mkdir -p "$keep"
  n=0
  for a in "$@"; do
    if [[ $a == *.o && -f $a ]]; then
      n=$((n + 1)) && cp "$a" "$keep/$n.o" && a=$keep/$n.o
    elif [[ $a == @* ]]; then
      echo "keep_link.sh: cannot follow $a" >&2 && exit 1
    fi
    printf '%s\\n' "$a"
  done > "$keep/args"
fi
exec cc "$@"
"""


def script(name, text):
    """The scripts are written where they are used, since a checkout does not always keep the permission to run them."""
    path = OUT / name
    if not path.exists() or path.read_text() != text:
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(f"{name}.{os.getpid()}")
        part.write_text(text)
        part.chmod(0o755)
        part.rename(path)
    return path


def clean():
    """The environment without anything that would steer the plugins, Cargo or rustc."""
    return {k: v for k, v in os.environ.items() if not k.startswith(("PARE_", "CARGO_PROFILE_")) and k not in ("RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS", "RUSTC_WRAPPER")}


def cargo(cwd, mode, target, options=(), verb=("build", "--release", "--locked"), more=(), jobs=1, **env):
    """Run Cargo and return (what it said, seconds, processor seconds). `options` go to rustc for all code of the target."""
    m, target = MODES[mode] if isinstance(mode, str) else mode, Path(target)
    target.mkdir(parents=True, exist_ok=True)
    args = target / "rustc.args"
    args.write_text("".join(f"{x}\n" for x in (*m.args, *options)))
    e = {**clean(), "CARGO_TARGET_DIR": str(target), "CARGO_INCREMENTAL": "0", "CARGO_BUILD_JOBS": str(jobs), "CARGO_NET_OFFLINE": "true", "RUSTC_WRAPPER": str(script("wrap.sh", WRAP)),
         "PARE_THINLTO_ARGS": str(args), "PARE_THINLTO_KEEP": str(target / "relink"), f"CARGO_TARGET_{TRIPLE.upper().replace('-', '_')}_LINKER": str(script("keep_link.sh", LINK)),
         "CARGO_PROFILE_RELEASE_LTO": m.lto, "CARGO_PROFILE_RELEASE_CODEGEN_UNITS": str(m.units), **{k: str(v) for k, v in env.items()}}
    before, start = resource.getrusage(resource.RUSAGE_CHILDREN), time.monotonic()
    r = subprocess.run(["cargo", *verb, "--offline", f"-j{jobs}", "--target", TRIPLE, *more], cwd=cwd, env=e, capture_output=True, text=True, stdin=subprocess.DEVNULL)
    wall, after = time.monotonic() - start, resource.getrusage(resource.RUSAGE_CHILDREN)
    return r, wall, after.ru_utime + after.ru_stime - before.ru_utime - before.ru_stime


def build(cwd, mode, target, options=(), jobs=1, main="", **env):
    """A release build from nothing. {wall, cpu} in seconds. `main` says what it was made from."""
    shutil.rmtree(target, ignore_errors=True)
    r, wall, cpu = cargo(cwd, mode, target, options, jobs=jobs, **env)
    if r.returncode:
        raise SystemExit(f"{target}: build failed\n{r.stderr[-6000:]}")
    row = {"wall": round(wall, 1), "cpu": round(cpu, 1), "said": [x for x in r.stderr.splitlines() if "pare_" in x][:20], "main": main}
    (Path(target) / "build.json").write_text(json.dumps(row))
    return row


def program(target, name):
    return Path(target) / TRIPLE / "release" / name


def relink(target, name, out, *flags):
    """Link the program `name` of a build once more, with more flags for the linker."""
    kept = [d for d in (Path(target) / "relink").iterdir() if d.name == name or d.name.startswith(name + "-")]
    if len(kept) != 1:
        raise SystemExit(f"{target}: {len(kept)} links of {name} were kept, one was expected")
    args = (kept[0] / "args").read_text().splitlines()
    args[args.index("-o") + 1] = str(out)
    r = subprocess.run(["cc", *args, *flags], capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(f"{target}: cannot link again\n{r.stderr[-3000:]}")
    return Path(out)


def pace():
    """How slow is this machine right now? The time of a fixed piece of work, relative to the best that was ever seen here: 1 is an idle machine, and
    1.5 to 3 is what it looks like if other programs use every core, also those outside WSL that no counter in here shows."""
    times = []
    for _ in range(25):
        start = time.perf_counter()
        sum(range(200_000))
        times.append(time.perf_counter() - start)
    path = OUT / "pace.json"
    best = min(min(times), json.loads(path.read_text()) if path.exists() else 1)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(best))
    return statistics.median(times) / best


def calm(limit=1.35, patience=300):
    """Wait until the machine is quiet enough to time something, but not longer than `patience` seconds. Returns the pace, to be kept with the result."""
    end = time.monotonic() + patience
    while (now := pace()) > limit and time.monotonic() < end:
        time.sleep(5)
    return round(now, 2)


@functools.lru_cache(None)
def plugin(which):
    """Path of a plugin, built if its source changed. contract, hints and x86_lower are used as they are."""
    if which != "probe":
        r = subprocess.run(["bash", ROOT / "llvm-plugin" / {"contract": "build.sh"}.get(which, f"build_{which}.sh")], capture_output=True, text=True)
        if r.returncode:
            raise SystemExit(r.stderr[-4000:])
        return str(Path(r.stdout.strip()).resolve())
    so, source = OUT / "probe/libpare_probe.so", HERE / "probe.cpp"
    if not so.exists() or so.stat().st_mtime < source.stat().st_mtime:
        so.parent.mkdir(parents=True, exist_ok=True)
        dev = subprocess.run(["bash", ROOT / "llvm-plugin/fetch_headers.sh"], capture_output=True, text=True, check=True).stdout.strip()
        root = subprocess.run(["rustc", "--print", "sysroot"], capture_output=True, text=True, check=True).stdout.strip()
        lib, = Path(root, "lib").glob("libLLVM.so.*")
        subprocess.run(["g++", "-std=c++17", "-O1", "-fPIC", "-shared", "-fno-exceptions", "-fno-rtti", "-fvisibility=hidden", "-D_GNU_SOURCE", "-D_GLIBCXX_USE_CXX11_ABI=1", "-D_GLIBCXX_ASSERTIONS",
                        "-D__STDC_CONSTANT_MACROS", "-D__STDC_FORMAT_MACROS", "-D__STDC_LIMIT_MACROS", "-Wall", "-Wextra", "-isystem", f"{dev}/include", source, "-o", f"{so}.tmp",
                        f"-L{root}/lib", f"-l:{lib.name}", "-Wl,--no-undefined", "-Wl,-z,now"], check=True)
        Path(f"{so}.tmp").rename(so)
    return str(so)


def load(*which):
    return tuple(f"-Zllvm-plugins={plugin(w)}" for w in which)

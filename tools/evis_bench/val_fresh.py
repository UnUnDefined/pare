#!/usr/bin/env python3
"""Val-Fresh: real programs in Rust, C and C++ that nobody has tuned anything for.

    python3 -B tools/evis_bench/val_fresh.py --plain-only                     plain builds: same results as in the manifest? Counts, shares and times again
    python3 -B tools/evis_bench/val_fresh.py --run-evis --mode final          THE SCORE. Once per release, see below
    python3 -B tools/evis_bench/val_fresh.py --run-evis --mode dev            the same with a quick clock

    --lang all|rust|cc      which half, --only a,b which workloads (a part of a name is enough if it fits only one), --json FILE the results for programs
                            With --only, evis sees just the selected C/C++ programs, Rust owners and workloads_fresh driver.
    --plugin SO             libevis.so, else target/evis/libevis.so of this checkout
    --workers N             compilers, provers and Callgrinds at once (EVIS_WORKERS, else 1), see `split`. The clock always runs alone
    --cpu N                 the processor for the clock. Else 0 with --mode final, and the quietest one in all other cases
    --freeze                with --plain-only: write what was measured into the manifest. Only for a new roster, never after --run-evis has seen it

THIS SPLIT IS BLIND. --run-evis is for a release that is finished. Look at the means, and do not change the compiler because of a single row: the split is worth
nothing after that, and has to be replaced. Every --run-evis is written down in ledger.jsonl in the cache, and the report says how many there were before.

What is compared. `plain` is rustc -O3 for this processor, or clang 23 -O3 -march=native. `evis` is the same command line through bin/evis, bin/evis-cc and
bin/evis-c++, for the libraries, all they depend on, and the harness. Every ratio is plain / evis, so more than 1 is better. A result that differs in one bit is wrong, and the return
code is 1. If evis could not do its work at all (no plugin, a refused plan, not a single change) the return code is 3.

    wall    what users get. For --mode final, 24 random orders of the functions
    wall64  functions at multiples of 64 bytes, for --mode dev. rustc does that itself. evis-cc does not know the option and would leave the file to clang alone, so
            objcopy raises the alignment of the finished sections, in both arms
    count   for Callgrind. Valgrind 3.22 cannot decode GFNI, AVX-VNNI, VPCLMULQDQ and SHA. rustc is told to leave these four out. evis-cc has no word for "no AVX-VNNI",
            so C and C++ are compiled for Skylake, which has AVX2, FMA and BMI2 and none of the four, but still scheduled for this processor
    admit   `count` with line numbers, only for the plain arm: they say in which library an instruction was written, also after inlining

Everything that is downloaded or built is in ~/.cache/evis-val-fresh (EVIS_VAL_FRESH_CACHE names another place):
    downloads/ vendor/ data/    archives with the hashes from the manifest, what is in them, and the inputs that are not generated
    cargo-home/                 the crates, with the hashes from Cargo.lock
    build/                      one folder per program, arm, flavour and key. The key has the sources, flags, compilers and, for evis, the plugin and all planner code in it
"""
import argparse
import collections
import contextlib
import datetime
import fcntl
import functools
import hashlib
import json
import math
import os
import re
import shlex
import shutil
import statistics
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

from evis_bench import dev84_timer  # noqa: E402
from pare_thinlto import adaptive_layout as al  # noqa: E402
from pare_thinlto import builds  # noqa: E402

HERE = Path(__file__).resolve().parent
MANIFEST, SOURCES = HERE / "val_fresh_manifest.json", HERE / "val_fresh_src"
TRIPLE = "x86_64-unknown-linux-gnu"
CLANG = Path.home() / ".cache/pare-clang/clang-23.1.0/bin"
LLD = Path.home() / ".cache/pare-llvm-23.1-headers/rust-dev/bin/lld"
LANGS = {"rust": ("rust",), "cc": ("c", "cpp"), "all": ("rust", "c", "cpp")}
RUST = {
    "wall": ("-Ctarget-cpu=native", "--cap-lints=allow"),
    "wall64": ("-Ctarget-cpu=native", "--cap-lints=allow", "-Cllvm-args=-align-all-functions=6"),
    "count": ("-Ctarget-cpu=native", "--cap-lints=allow", "-Ctarget-feature=-gfni,-avxvnni,-vpclmulqdq,-sha", "-Crelro-level=off"),
}
RUST["admit"] = (*RUST["count"], "-Cdebuginfo=line-tables-only", "-Cstrip=none")
CC = {"wall": ("-O3", "-march=native", "-ffunction-sections"), "count": ("-O3", "-march=skylake", "-mtune=native", "-ffunction-sections")}
CC |= {"wall64": CC["wall"], "admit": (*CC["count"], "-gline-tables-only", "-gdwarf-4")}  # addr2line 2.42 mixes up the files in DWARF 5 of clang
LINK = {"count": ("-Wl,-z,norelro",), "admit": ("-Wl,-z,norelro",)}  # else Valgrind finds no symbols if the relro segment ends where a page does
OWN_MIN, ALLOC_MAX, MS = 50.0, 20.0, (0.1, 20.0)  # what a workload needs to get in
FINAL = {"orders": 24, "rounds": 7, "seconds": 0.02}
DEV_SECONDS = 0.01

WRAP = """#!/bin/bash
# RUSTC_WRAPPER: $1 is rustc. Code for the target gets the options of the flavour, and evis in front of it if this is that arm. Build scripts and macros get neither.
for a in "$@"; do
  if [ "$a" = --target ]; then
    readarray -t base < "$VF_BASE"
    if [ -n "${VF_EVIS-}" ]; then exec "$VF_EVIS" "$@" "${base[@]}"; fi
    exec "$@" "${base[@]}"
  fi
done
exec "$@"
"""
EVIS = """#!/bin/bash
# Cargo passes rustc and all target flags as "$@". Unselected dependencies
# still build normally, including packages whose library has another name.
set -euo pipefail
last= crate=
for a in "$@"; do
  if [[ $last == --crate-name ]]; then crate=$a; break; fi
  if [[ $a == --crate-name=* ]]; then crate=${a#*=}; break; fi
  last=$a
done
package=${CARGO_PKG_NAME-}
if [[ -n ${EVIS_ONLY_CRATES-} && $crate != workloads_fresh &&
      ,$EVIS_ONLY_CRATES, != *",$crate,"* && ,$EVIS_ONLY_CRATES, != *",${package//-/_},"* ]]; then
  exec "$@"
fi

# Serialize registration and counting, never compilation. A live wrapper
# holds its own lock. Even SIGKILL leaves only an unlocked, reclaimable file.
state=${BASH_SOURCE[0]%/*}/.active-crates
mkdir -p "$state"
exec 9>"$state/lock"
flock 9
entry=$state/$$.active
exec 8>"$entry"
flock 8
trap 'rm -f "$entry"' EXIT
active=1
for file in "$state"/*.active; do
  [[ $file == "$entry" ]] && continue
  if flock -n "$file" true; then
    rm -f "$file"
  else
    active=$((active + 1))
  fi
done
flock -u 9
share=$((VF_WORKERS / active))
export EVIS_WORKERS=$((VF_WORKERS == 1 ? 1 : share < 2 ? 2 : share))
"$VF_EVIS_IS" "$@" 8>&- 9>&-
"""
KEEP = """#!/bin/bash
# The linker: `cc`, and all that is needed to link the program once more goes to $VF_KEEP/1. evis links twice, the second time into a folder of its own: that is $VF_KEEP/2.
set -euo pipefail
out=; last=
for a in "$@"; do
  [ "$last" = -o ] && out=$a
  last=$a
done
if [[ $(basename "$out") == workloads_fresh* ]]; then
  keep=$VF_KEEP/1
  [[ $out == */evis-workloads_fresh-*/out/* ]] && keep=$VF_KEEP/2
  rm -rf "$keep" && mkdir -p "$keep"
  n=0
  for a in "$@"; do
    if [[ $a == @* ]]; then
      echo "keep.sh: cannot follow $a" >&2 && exit 1
    elif [[ ( $a == *.o || $a == *.rlib || $a == *.a ) && -f $a && $a != */.rustup/* ]]; then
      n=$((n + 1)) k=$n-$(basename "$a")
      ln "$a" "$keep/$k" 2>/dev/null || cp "$a" "$keep/$k"
      a=@KEEP@/$k
    fi
    printf '%s\\n' "$a"
  done > "$keep/args"
fi
exec cc "$@"
"""


class Failed(RuntimeError):
    """Something that is not the fault of a workload."""


def cache():
    return Path(os.environ.get("EVIS_VAL_FRESH_CACHE") or Path.home() / ".cache/evis-val-fresh")


def digest(*parts):
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def run(command, **how):
    """Output of a command. Raises `Failed` with the end of what it said."""
    how = {"stdin": subprocess.DEVNULL, **how} if "input" not in how else how
    r = subprocess.run([str(x) for x in command], capture_output=True, text=True, errors="replace", **how)
    if r.returncode:
        raise Failed(f"{shlex.join(map(str, command))[:600]}\nended with {r.returncode}\n{(r.stdout + r.stderr)[-3000:]}")
    return r


@contextlib.contextmanager
def alone(name):
    """Nobody else does what has this name at the same time."""
    path = cache() / f"locks/{name}"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


def reserve(name, stack):
    """Keep the cache lock until the caller has finished building this entry."""
    out = cache() / name
    if not (out / ".ready").exists():
        stack.enter_context(alone(name.replace("/", "-")))
        if not (out / ".ready").exists():
            shutil.rmtree(out, ignore_errors=True)  # a run that was interrupted
            out.mkdir(parents=True)
            return out, True
    return out, False


def entry(name, make):
    """A folder in the cache that `make(folder)` fills. It is complete or not there."""
    with contextlib.ExitStack() as stack:
        out, needed = reserve(name, stack)
        if needed:
            make(out)
            (out / ".ready").touch()
        return out


# -- the manifest -------------------------------------------------------------------------------------------------------------

@functools.lru_cache(None)
def read_manifest(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def workloads(manifest, lang="all", only=()):
    """{name: its row}, those that were asked for"""
    rows, names = manifest["workloads"], set()
    for word in only:
        hits = [word] if word in rows else [n for n in rows if word in n]
        if len(hits) != 1:
            raise SystemExit(f"--only {word}: " + (f"fits {', '.join(hits)}" if hits else "there is no such workload"))
        names.add(hits[0])
    out = {n: w for n, w in rows.items() if w["lang"] in LANGS[lang] and (not only or n in names)}
    if not out:
        raise SystemExit("no workload is in all of what was asked for")
    return out


def harness_files(sources=SOURCES):
    """{path below val_fresh_src: hash}. `frozen` in the manifest has the same."""
    return {str(f.relative_to(sources)): sha256(f) for f in sorted(sources.rglob("*")) if f.is_file()}


# -- downloads ----------------------------------------------------------------------------------------------------------------

def archive(row):
    """The folder with the content of an archive. `row` has name, url and sha256, and maybe `copies`: files that upstream wants to be renamed."""
    file = cache() / "downloads" / f"{row['name']}.tar.gz"
    if not file.exists() or sha256(file) != row["sha256"]:
        file.parent.mkdir(parents=True, exist_ok=True)
        part = file.with_suffix(f".{os.getpid()}")
        with urllib.request.urlopen(row["url"], timeout=120) as r, open(part, "wb") as f:
            shutil.copyfileobj(r, f)
        if (got := sha256(part)) != row["sha256"]:
            part.unlink()
            raise Failed(f"{row['url']} has the hash {got}, the manifest says {row['sha256']}")
        os.replace(part, file)

    def make(out):
        with tarfile.open(file) as t:
            for m in t.getmembers():
                m.name = m.name.partition("/")[2]  # without the folder that everything is in
                if m.name and (m.isfile() or m.isdir()):
                    t.extract(m, out, filter="data")
        for old, new in row.get("copies", {}).items():
            shutil.copyfile(out / old, out / new)
    return entry(f"vendor/{row['name']}-{digest(row['sha256'], row.get('copies'))[:12]}", make)


def data(manifest):
    """The folder with the inputs that are not generated"""
    rows = manifest.get("data", [])

    def make(out):
        for row in rows:
            for f in row["files"]:
                shutil.copyfile(archive(row) / f["path"], out / Path(f["path"]).name)
                if sha256(out / Path(f["path"]).name) != f["sha256"]:
                    raise Failed(f"{f['path']} is another file than the manifest says")
    return entry(f"data/{digest(rows)[:12]}", make)


# -- compilers ----------------------------------------------------------------------------------------------------------------

def environment(**more):
    """Without variables that steer cargo, rustc, clang or evis"""
    env = {k: v for k, v in os.environ.items() if not k.startswith(("EVIS_", "PARE_", "CARGO_", "RUSTC", "RUSTFLAGS")) and k not in ("CC", "CXX", "CFLAGS", "CXXFLAGS", "LDFLAGS", "CPATH")}
    env["PATH"] = f"{Path.home() / '.cargo/bin'}:{env.get('PATH', '/usr/bin:/bin')}"
    for k in ("EVIS_CACHE", "EVIS_SLOT_TICKET", "EVIS_SLOT_DIR"):  # where proofs are kept, and the lease of the gate
        if k in os.environ:
            env[k] = os.environ[k]
    return {**env, "RUSTUP_TOOLCHAIN": read_manifest(MANIFEST)["toolchain"]["rust"], "CARGO_HOME": str(cache() / "cargo-home"), **{k: str(v) for k, v in more.items()}}


@functools.lru_cache(None)
def versions():
    """All that decides what plain compilers make of a source, and the processor that `native` stands for"""
    cpu = dict(re.findall(r"^(model name|flags)\s*: (.*)$", Path("/proc/cpuinfo").read_text(), re.M))
    return {"rustc": run(["rustc", "-vV"], env=environment()).stdout.split("\nhost")[0], "clang": run([CLANG / "clang", "--version"]).stdout.splitlines()[0], "cc": run(["cc", "--version"]).stdout.splitlines()[0],
            "lld": run([LLD, "-flavor", "gnu", "--version"]).stdout.strip(), "valgrind": run(["valgrind", "--version"]).stdout.strip(), "processor": f"{cpu['model name']} {digest(sorted(cpu['flags'].split()))[:16]}"}


def plugin_path(a=None):
    return Path(a.plugin).resolve() if a and a.plugin else ROOT / "target/evis/libevis.so"


@functools.lru_cache(None)
def evis_key(plugin):
    """The bytes of the plugin, and of all Python that plans with it"""
    code = {str(f.relative_to(ROOT)): sha256(f) for d in ("evis_cli", "evis_opt", "evis_contract", "evis_cache", "pare_contract", "pare_clang", "pare_opt_hints", "pare_opt_x86", "pare_opt_x86_ext", "pare_x86_core")
            for f in sorted((ROOT / "tools" / d).rglob("*.py"))}
    return digest(sha256(plugin), code)


def tools():
    """The two scripts for cargo, and `ld.lld`, which is what a compiler calls lld"""
    def make(out):
        for name, text in (("wrap.sh", WRAP), ("keep.sh", KEEP)):
            (out / name).write_text(text)
            (out / name).chmod(0o755)
        (out / "ld.lld").symlink_to(LLD)
    return entry(f"tools-{digest(WRAP, KEEP, str(LLD))[:12]}", make)


def evis_environment(plugin, workers):
    """evis has to use the plugin: with EVIS_BACKEND=auto it would say nothing if there was none, and the program would be the plain one."""
    return {"EVIS_BACKEND": "libevis", "EVIS_PLUGIN": plugin, "EVIS_WORKERS": workers, "EVIS_PYTHON": sys.executable}


def split(workers, jobs=None):
    """Allow one Cargo job per pair of workers. The wrapper divides workers at launch. For known file counts divide among the files."""
    workers = max(1, workers)
    if jobs is None:
        return max(1, workers // 2), min(2, workers)
    at_once = min(workers, max(1, jobs))
    return at_once, workers // at_once


class Program:
    """One program of one arm: all Rust workloads, or a single one in C or C++. `folder` has the program and what it takes to link it again."""

    def __init__(self, folder):
        self.folder = folder

    def about(self):
        return json.loads((self.folder / "about.json").read_text())

    def link(self, out, seed=None, threads=1):
        """The program, with its functions in the order that belongs to `seed`"""
        args = [x.replace("@KEEP@", str(self.folder / "keep")) for x in (self.folder / "keep/args").read_text().splitlines()]
        driver, args = args[0], args[1:]
        args[args.index("-o") + 1] = str(out)
        more = ["-Wl,--strip-debug", f"-Wl,--threads={threads}", f"-Wl,--shuffle-sections=.text*={seed}"] if seed is not None else []
        lld = [f"-B{tools()}", "-fuse-ld=lld"] if driver == "cc" else [f"--ld-path={tools() / 'ld.lld'}"]
        run([driver, *lld, *args, *more])
        return out

    def order_path(self, seed):
        return self.folder / f"orders/{seed:05}"

    def ordered(self, seed):
        """The same, kept"""
        out = self.order_path(seed)
        if not out.exists():
            out.parent.mkdir(exist_ok=True)
            os.replace(self.link(out.with_name(f"{out.name}.{os.getpid()}"), seed), out)
        return out


def clean_skips(lock):
    """Drop only the empty duplicate of a successful lowering. The prefix
    detail row loses its schema and applied flag when the CLI packs the lock.
    """
    def slot(row):
        return row.get("module"), row.get("function"), row.get("header")

    lowered = {(*slot(r), r.get("kind"), r.get("region")) for r in lock["applied"]
               if r.get("action") == "lowered" and r.get("function") and r.get("header") is not None}
    prefixes = {key[:3] for key in lowered if key[3] == "seq_vec_prefix"}

    def duplicate(r):
        if r.get("why") != [] or r.get("action") not in (None, "skipped"):
            return False
        if "kind" not in r and "region" not in r:
            return slot(r) in prefixes
        return (*slot(r), r.get("kind"), r.get("region")) in lowered

    return [r for r in lock.get("skipped", ()) if not duplicate(r)]


def locks(folder):
    """Normalize this build's diagnostics before publishing its cache entry."""
    out = {}
    for f in sorted(folder.rglob("*.evis-lock.json")):
        lock = json.loads(f.read_text())
        skipped = clean_skips(lock)
        if skipped != lock.get("skipped", []):
            from evis_opt import plan_schema
            plan_schema.write_text(f, json.dumps({**lock, "skipped": skipped}, indent=1) + "\n")
        out[f.name.removesuffix(".evis-lock.json")] = len(lock["applied"])
    return out


def rust_owners(rows):
    """Manifest package names (Cargo reports hyphens as underscores to rustc)."""
    owners = {name.replace("-", "_") for row in rows.values() if row["lang"] == "rust"
              for name in (row["library"], *row.get("own", ()))}
    return tuple(sorted(owners | {"workloads_fresh"})) if owners else ()


def rust_program(flavour, plugin=None, workers=1, package=SOURCES / "rust", *, only_crates=()):
    """All Rust workloads in one program, made by cargo. `plugin`: through evis, with this libevis.so."""
    files = {str(f.relative_to(package)): sha256(f) for f in sorted(package.rglob("*")) if f.is_file()}
    selected = ",".join(sorted(set(only_crates) | {"workloads_fresh"})) if plugin and only_crates else ""
    key = digest(files, RUST[flavour], versions(), WRAP, KEEP, (evis_key(plugin), EVIS, selected) if plugin else None)

    def make(out):
        shutil.copytree(package, out / "src")
        (out / "base").write_text("\n".join([*RUST[flavour], f"-Clinker={tools() / 'keep.sh'}"]) + "\n")
        jobs, each = split(workers) if plugin else (workers, None)  # a compiler with evis starts provers of its own
        if plugin:
            (out / "evis.sh").write_text(EVIS)
            (out / "evis.sh").chmod(0o755)
        env = environment(RUSTC_WRAPPER=tools() / "wrap.sh", VF_BASE=out / "base", VF_KEEP=out / "links", CARGO_TARGET_DIR=out / "target", CARGO_INCREMENTAL=0,
                          **({"VF_EVIS": out / "evis.sh", "VF_EVIS_IS": evis(), "VF_WORKERS": workers, **evis_environment(plugin, each)} if plugin else {}))
        if selected:
            env["EVIS_ONLY_CRATES"] = selected
        start = time.monotonic()
        r = run(["cargo", "build", "--release", "--locked", "--target", TRIPLE, "--jobs", jobs], cwd=out / "src", env=env)
        made = out / "target" / TRIPLE / "release"
        os.link(made / "workloads_fresh", out / "workloads")
        changed = locks(out / "target")
        last = "2" if any(n.startswith("workloads_fresh") for n in changed) else "1"  # evis keeps its second program only if something in it is new
        os.rename(out / "links" / last, out / "keep")
        (out / "keep/args").write_text("cc\n" + (out / "keep/args").read_text())
        finish(out, start, changed, r.stderr)
    return Program(entry(f"build/rust/{'evis' if plugin else 'pure'}-{flavour}-{key[:20]}", make))


def evis(name="evis"):
    return ROOT / "bin" / name


def finish(out, start, changed, said):
    said = [x for x in said.splitlines() if x.startswith("evis: ")]
    (out / "about.json").write_text(json.dumps({"seconds": round(time.monotonic() - start, 1), "sha256": sha256(out / "workloads"), "changed": changed, "said": said}, indent=1))


def cc_commands(name, row, flavour, folder, sources=SOURCES / "cc"):
    """[(is it C++, the arguments, the object)] for one workload. evis-cc knows every one of them, except in `admit`, which it never gets."""
    home, made = archive(row), folder / "include"
    flags = [*CC[flavour], *row["flags"], f"-I{sources}", *([f"-I{made}"] if row.get("generated") else []), *(f"-I{home / i}" for i in row["include"])]
    out = []
    for i, f in enumerate([sources / x for x in row["harness"]] + [home / x for x in row["sources"]]):
        cxx = f.suffix != ".c"
        std = [x for x in flags if not x.startswith("-std=") or ("++" in x) == cxx]
        out.append((cxx, ["-c", *std, str(f), "-o", str(folder / f"keep/{i:02}-{f.stem}.o")], folder / f"keep/{i:02}-{f.stem}.o"))
    return out


def cc_entry(name, row, flavour, plugin, sources):
    files = {f.name: sha256(f) for f in sorted(sources.iterdir()) if f.name in ("vf.h", *row["harness"], *row.get("generated", {}).values(), *row.get("headers", ()))}
    key = digest({k: row[k] for k in ("sha256", "flags", "include", "sources", "harness")}, row.get("generated"), files, CC[flavour], flavour, LINK.get(flavour), versions(), evis_key(plugin) if plugin else None)
    return f"build/cc/{name}/{'evis' if plugin else 'pure'}-{flavour}-{key[:20]}"


def cc_seconds(name, flavour, plugin):
    """The latest successful build of this arm and flavour, even under an older compiler key."""
    folder = cache() / "build/cc" / name
    prefix = "evis" if plugin else "pure"
    latest, seconds = -1, None
    for path in folder.glob(f"{prefix}-{flavour}-*/about.json"):
        try:
            stamp = path.stat().st_mtime_ns
            if stamp > latest:
                value = json.loads(path.read_text())["seconds"]
                if type(value) in (float, int) and math.isfinite(value) and value > 0:
                    latest, seconds = stamp, value
        except (OSError, ValueError, KeyError, TypeError, OverflowError):
            pass  # An interrupted build or concurrent eviction is no reason to stop a build.
    return seconds


def cc_bytes(files, includes):
    """Count project headers once, even for a header-only library hidden behind a tiny harness."""
    todo, seen, size = list(files), set(), 0
    while todo:
        file = todo.pop()
        if file in seen:
            continue
        seen.add(file)
        try:
            size += file.stat().st_size
            for match in re.finditer(rb'^\s*#\s*include\s*["<]([^">\n]+)[">]', file.read_bytes(), re.M):
                header = os.fsdecode(match[1])
                for folder in (file.parent, *includes):
                    path = folder / header
                    if path.is_file():
                        todo.append(path.resolve())
                        break
        except OSError:
            continue  # Size is only an estimate. Let the compiler diagnose missing inputs.
    return size


def cc_weight(seconds, size):
    # Measured jobs first. Within the unmeasured group order by descending bytes,
    # without ever comparing a byte count to a duration.
    return seconds or -1 / max(1, size)


def cc_ordered(jobs, plugin):
    """Count first, longest first within a flavour. Skip busy inputs instead of stalling unrelated wall work."""
    pending = sorted(jobs, key=lambda j: j[0])
    if not plugin or len({key[0] for key, _ in pending}) <= 1:
        return [task for _, task in pending]
    busy, changed = set(), threading.Condition()

    def ready():
        for i, (key, _) in enumerate(pending):
            identity = key[2:]  # workload (train_cc) or workload and source (Val-Fresh)
            if identity not in busy:
                return i, identity

    def take(each):
        with changed:
            i, identity = changed.wait_for(ready)
            _, task = pending.pop(i)
            busy.add(identity)
        try:
            return task(each)
        finally:
            with changed:
                busy.remove(identity)
                changed.notify_all()

    return [take] * len(pending)


def cc_tasks(name, row, flavour, plugin, sources, out):
    """One task per source. The last to finish links in the original object order, in its own slot."""
    (out / "keep").mkdir()
    for made, f in row.get("generated", {}).items():
        (out / "include").mkdir(exist_ok=True)
        shutil.copyfile(sources / f, out / "include" / made)
    jobs = cc_commands(name, row, flavour, out, sources)
    if not jobs:
        raise Failed(f"{name}: no files to compile")
    start, said, lock = time.monotonic(), [], threading.Lock()

    def one(job, each):
        cxx, args, obj = job
        compiler = evis("evis-c++" if cxx else "evis-cc") if plugin else CLANG / ("clang++" if cxx else "clang")
        message = run([compiler, *args], cwd=out, env=environment(**(evis_environment(plugin, each) if plugin else {}))).stderr
        if flavour == "wall64":
            run(["objcopy", "--set-section-alignment", ".text*=64", obj])
        with lock:
            said.append(message)
            if len(said) != len(jobs):
                return
        linker = CLANG / ("clang++" if any(cxx for cxx, _, _ in jobs) else "clang")
        (out / "keep/args").write_text("\n".join(map(str, [linker, *(f"@KEEP@/{obj.name}" for _, _, obj in jobs), *LINK.get(flavour, ()), "-lm", "-o", "workloads"])) + "\n")
        Program(out).link(out / "workloads")
        finish(out, start, locks(out / "keep"), "\n".join(said))
        (out / ".ready").touch()

    # A program time belongs to all its files together. Split it by estimated translation
    # unit size, so one library with many small files cannot monopolize the front of the queue.
    seconds = cc_seconds(name, flavour, plugin)
    files = [Path(args[-3]) for _, args, _ in jobs]  # cc_commands ends with SOURCE -o OBJECT
    includes = [Path(arg[2:]) for arg in jobs[0][1] if isinstance(arg, str) and arg.startswith("-I") and len(arg) > 2]
    sizes = [1] if seconds and len(files) == 1 else [cc_bytes([source], includes) for source in files]
    total = sum(sizes) or 1
    for job, source, size in zip(jobs, files, sizes):
        weight = cc_weight(seconds and seconds * size / total, size)
        yield (flavour != "count", -weight, name, source), functools.partial(one, job)


class CCPool:
    """Bound the sum of prover allocations, including concurrent calls from train_cc.programs."""
    def __init__(self, workers):
        self.pool = ThreadPoolExecutor(workers)
        self.workers = self.free = workers
        self.remaining = self.users = 0
        self.changed = threading.Condition()

    def run(self, tasks):
        futures, failed = [], threading.Event()

        def one(task, each):
            try:
                task(each)
            except BaseException:
                failed.set()
                raise
            finally:
                with self.changed:
                    self.free += each
                    self.remaining -= 1
                    self.changed.notify_all()

        try:
            with self.changed:
                self.remaining += len(tasks)
                for task in tasks:
                    self.changed.wait_for(lambda: self.free or failed.is_set())
                    if failed.is_set():
                        break
                    # Include running jobs. Their allocations cannot change once the compiler starts.
                    each = min(self.free, split(self.workers, self.remaining)[1])
                    futures.append(self.pool.submit(one, task, each))
                    self.free -= each
        finally:
            with self.changed:
                self.remaining -= len(tasks) - len(futures)
            # All writers must have stopped before an exception releases any cache locks.
            wait(futures)
        for future in futures:
            future.result()


_cc_pools, _cc_lock = {}, threading.Lock()


@contextlib.contextmanager
def cc_pool(workers):
    """train_cc gives each of several simultaneous cc_program calls the full budget for small selections."""
    with _cc_lock:
        if workers not in _cc_pools:
            _cc_pools[workers] = CCPool(workers)
        pool = _cc_pools[workers]
        pool.users += 1
    try:
        yield pool
    finally:
        with _cc_lock:
            pool.users -= 1
            if not pool.users:
                del _cc_pools[workers]
                pool.pool.shutdown()


def cc_programs(rows, flavours, plugin=None, workers=1, sources=SOURCES / "cc"):
    """All uncached C/C++ files across workloads and flavours in one longest-first queue."""
    out, tasks = {}, []
    with contextlib.ExitStack() as stack:
        # Take multiple cache locks in the same order even when two callers request different subsets.
        for name, flavour in sorted({(n, f) for n in rows for f in flavours}):
            row = rows[name]
            folder, needed = reserve(cc_entry(name, row, flavour, plugin, sources), stack)
            out[name, flavour] = Program(folder)
            if needed:
                tasks.extend(cc_tasks(name, row, flavour, plugin, sources, folder))
        # Only a compiler with a plugin can share proofs. For clang alone keep a flat
        # longest-first queue, with no dependency between flavours of the same source.
        if len({flavour for _, flavour in out}) <= 1:
            ordered = [task for _, task in sorted(tasks, key=lambda t: t[0])]
        elif plugin and Path(plugin).is_file():
            ordered = cc_ordered(tasks, plugin)
        else:
            ordered = [task for _, task in sorted(tasks, key=lambda t: (t[0][1:], t[0][0]))]
        if workers <= 1:  # train_cc already has a pool when it passes one worker per program
            for task in ordered:
                task(1)
        elif ordered:
            with cc_pool(workers) as pool:
                pool.run(ordered)
    return out


def cc_program(name, row, flavour, plugin=None, workers=1, sources=SOURCES / "cc"):
    """Single-program interface used by train_cc."""
    return cc_programs({name: row}, (flavour,), plugin, workers, sources)[name, flavour]


def programs(rows, flavours, plugin=None, workers=1, *, only_crates=()):
    """{(workload, flavour): Program}. Keep Cargo builds sequential so the next flavour can reuse proofs."""
    workers, flavours = max(1, workers), tuple(dict.fromkeys(flavours))
    rust = [n for n, w in rows.items() if w["lang"] == "rust"]
    cc = {n: w for n, w in rows.items() if w["lang"] != "rust"}
    out = {}

    def cargo(other=None, reserved=0):
        for flavour in flavours:
            if other is not None and other.done():
                other.result()  # surface C/C++ failures before starting another Cargo build
                reserved = 0
            p = rust_program(flavour, plugin, workers - reserved, **({"only_crates": only_crates} if only_crates else {}))
            out.update(((n, flavour), p) for n in rust)

    if rust and cc and workers >= 2:
        cc_w = max(1, workers // 3)
        with ThreadPoolExecutor(1) as lane:
            other = lane.submit(cc_programs, cc, flavours, plugin, cc_w)
            cargo(other, cc_w)
            out.update(other.result())
    else:
        if rust:
            cargo()
        if cc:
            out.update(cc_programs(cc, flavours, plugin, workers))
    return {(n, f): out[n, f] for f in flavours for n in rows}


# -- running ------------------------------------------------------------------------------------------------------------------

def result(program, name, inputs, reps=1):
    """What the program computes. It is started anew."""
    r = run([program, name, inputs], env={"PATH": "/usr/bin:/bin", "REPS": str(reps)}, timeout=120)
    said = r.stdout.split()
    if len(said) != 2 or said[0] != name:
        raise Failed(f"{program} {name} says {r.stdout[:200]!r}")
    return said[1]


ALLOC = re.compile(r"(__libc_|__)?(malloc|calloc|realloc|free|cfree|memalign|aligned_alloc|posix_memalign|reallocarray)|_Zn[wa].*|_Zd[la].*|.*___?rust_(no_alloc_shim|alloc|dealloc|realloc)\w*|.*___?r(dl|g|ust)_(alloc|dealloc|realloc)\w*")


def stacks(program, addresses):
    """{address: source files of the line there, from the innermost inlined function to the one that has the code}"""
    said = run(["addr2line", "-a", "-i", "-e", program], input="".join(f"{x:#x}\n" for x in addresses)).stdout
    out = {}
    for line in said.splitlines():
        if line.startswith("0x") and ":" not in line:
            out[int(line, 16)] = at = []
        else:
            at.append(re.sub(r":[\d?]+( \(discriminator \d+\))?$", "", line))
    return out


STD = re.compile(r"/rustc/|library/(core|alloc|std)/|.*/lib/rustlib/|.*/include/c\+\+/|.*/lib/(clang|gcc)/|\?\?|$")


def shares(text, own, files):
    """Who the instructions in a Callgrind file belong to. `own(path)`: is this source file a part of what is tested? `files(addresses)`: `stacks` of the program

    Inlined functions are followed from the inside to the outside, past the standard library, to the first that is not in it: a heap from std in the library's
    Dijkstra is the library's, and a closure of the harness is not, wherever they were inlined. A function of std that has code of its own is nobody's.
    An instruction is the allocator's if it runs in malloc or free or below it, whoever called."""
    names, where, costs, alloc = collections.defaultdict(dict), {}, collections.Counter(), 0
    by, functions, call = collections.Counter(), collections.Counter(), None

    def name(kind, x):
        m = re.fullmatch(r"\((\d+)\)(?: (.*))?", x)
        if not m:
            return x
        if m[2] is not None:
            names[kind][m[1]] = m[2]
        return names[kind][m[1]]
    for line in text.splitlines():
        m = re.match(r"(ob|cob|fl|fi|fe|cfi|cfl|fn|cfn)=(.*)", line)
        if m:
            where[m[1]] = name({"cob": "ob", "fi": "fl", "fe": "fl", "cfi": "fl", "cfl": "fl", "cfn": "fn"}.get(m[1], m[1]), m[2])
        elif line.startswith("calls="):
            call = where.get("cfn", "")
        elif line.startswith("0x"):
            address, _, cost = line.split()
            if call is not None:  # what this call cost, all that it called included
                if ALLOC.fullmatch(call.split("'")[0]) and not ALLOC.fullmatch(where["fn"].split("'")[0]):
                    alloc += int(cost)
                call = None
                continue
            lib = Path(where.get("ob", "")).name
            functions[where["fn"]] += int(cost)
            if lib == "workloads":
                costs[int(address, 16)] += int(cost)
            else:
                by["system libraries"] += int(cost)
    found = files(costs)
    for address, cost in costs.items():
        at = next((f for f in found[address] if not STD.match(f)), None)
        by["standard library" if at is None else "own" if own(at) else "other crates" if "/registry/src/" in at else "harness"] += cost
    total = sum(by.values())
    return {"ir": total, "own": by["own"] / total, "alloc": alloc / total, "by": {k: round(100 * v / total, 2) for k, v in by.most_common()}, "functions": functions.most_common(12)}


def stubs_named(text):
    """A Callgrind file in which the jumps to malloc and free inside libstdc++ have the name of malloc. They have none, only an address, so for `shares`
    `operator new` -> stub -> malloc would be two calls of the allocator from outside of it, and `operator delete` three: 17% instead of 7% for Clipper2."""
    names, callees, stub, callee = {}, collections.defaultdict(set), None, None
    for line in text.splitlines():
        if m := re.fullmatch(r"(c?fn)=\((\d+)\)(?: (.*))?", line):
            if m[3] is not None:
                names[m[2]] = m[3]
            if m[1] == "fn":
                stub = m[2] if names[m[2]].startswith("0x") else None
            else:
                callee = m[2]
        elif stub and line.startswith("calls="):
            callees[stub].add(callee)
    real = lambda x: names[x].split("'")[0]  # noqa: E731
    only = {i for i, to in callees.items() if all(ALLOC.fullmatch(real(x)) for x in to)}
    return re.sub(r"^(c?fn=\((\d+)\)) 0x\S+$", lambda m: f"{m[1]} malloc" if m[2] in only else m[0], text, flags=re.M)


def owner(row, sources=SOURCES / "cc"):
    """The test for `shares`"""
    if row["lang"] == "rust":
        return re.compile(r".*/registry/src/[^/]+/(" + "|".join(map(re.escape, row["own"])) + r")-\d[^/]*/").match
    home, made = str(archive(row)), {str(sources / f) for f in row.get("headers", ())}  # those only have calls of the library's macros in them
    return lambda path: os.path.normpath(path).startswith(home + "/") or os.path.normpath(path) in made


def callgrind(program, name, inputs, *more):
    """(the file that Callgrind writes, the result) of the work of one workload, without what comes before and after it"""
    with tempfile.TemporaryDirectory(prefix="count-", dir=cache()) as d:
        r = run(["valgrind", "--tool=callgrind", "--demangle=no", f"--callgrind-out-file={d}/out", f"--toggle-collect=work_{name}", *more, "./workloads", name, inputs], cwd=program.folder,
                env={"PATH": "/usr/bin:/bin", "LD_BIND_NOW": "1"}, timeout=900)
        return Path(d, "out").read_text(errors="replace"), r.stdout.split()[1]


def counted(program, name, inputs):
    """Instructions and result, looked up if this very program was counted before"""
    known = cache() / f"counts/{digest(program.about()['sha256'], str(inputs), versions()['valgrind'])[:32]}-{name}.json"
    if not known.exists():
        with alone(f"count-{known.stem}"):  # both arms ask at once, and if evis changed nothing it is about the same program
            if not known.exists():
                text, said = callgrind(program, name, inputs)
                known.parent.mkdir(parents=True, exist_ok=True)
                part = known.with_suffix(f".{os.getpid()}")
                part.write_text(json.dumps({"ir": int(re.search(r"^(?:summary|totals): (\d+)", text, re.M)[1]), "result": said}))
                os.replace(part, known)
    return json.loads(known.read_text())


# -- --plain-only -------------------------------------------------------------------------------------------------------------

def verdict(row):
    """Why a workload with these numbers does not get in: a list, empty if it does."""
    out = []
    if row["own_crate_ir_pct"] < OWN_MIN:
        out.append(f"own code is {row['own_crate_ir_pct']}% of the instructions, {OWN_MIN:g}% are needed")
    if row["alloc_ir_pct"] > ALLOC_MAX:
        out.append(f"the allocator is {row['alloc_ir_pct']}% of the instructions, {ALLOC_MAX:g}% are allowed")
    if not MS[0] <= row["plain_ms"] <= MS[1]:
        out.append(f"a run takes {row['plain_ms']} ms, and not {MS[0]:g} to {MS[1]:g}")
    return out


def plain(a, manifest, rows):
    built, inputs = programs(rows, ("wall", "admit"), workers=a.workers), data(manifest)

    def admit(name):
        program = built[name, "admit"]
        text, said = callgrind(program, name, inputs, "--dump-instr=yes", "--compress-pos=no")
        return name, shares(stubs_named(text), owner(rows[name]), functools.partial(stacks, program.folder / "workloads")), said
    with ThreadPoolExecutor(max(1, a.workers)) as pool:
        counts = {n: (s, said) for n, s, said in pool.map(admit, rows)}
    out, wrong = {}, []
    cpu = a.cpu if a.cpu is not None else al.quietest(0.5)
    for name, row in rows.items():
        program = built[name, "wall"].folder / "workloads"
        results = [result(program, name, inputs), result(program, name, inputs), result(program, name, inputs, reps=3)]
        share, said = counts[name]
        clock = al.Clock(name, inputs, expected=results[0], cpu=cpu, tries=8)
        clock.settle(program, DEV_SECONDS)
        ms = al.low([clock(program, (0, i)) for i in range(7)]) / 1e6
        new = {"plain_ir": share["ir"], "own_crate_ir_pct": round(100 * share["own"], 2), "alloc_ir_pct": round(100 * share["alloc"], 2), "plain_ms": round(ms, 3), "expected_checksum": results[0]}
        why = verdict(new)
        if len({*results, said}) != 1:
            why.append(f"results differ: {', '.join(results)}, and {said} under Callgrind")
        elif not a.freeze and results[0] != row.get("expected_checksum"):
            why.append(f"computes {results[0]}, the manifest says {row.get('expected_checksum')}")
        out[name] = {**new, "ir_by": share["by"], "functions": share["functions"], "refused": why}
        wrong += [f"{name}: {x}" for x in why]
        print(f"{name:20} {row['lang']:4} {new['plain_ir'] / 1e6:8.2f} M  own {new['own_crate_ir_pct']:6.2f}%  alloc {new['alloc_ir_pct']:5.2f}%  {ms:7.3f} ms  {results[0]}  " + ("NO: " + "; ".join(why) if why else "yes"), flush=True)
    if a.freeze:
        if wrong:
            raise SystemExit("nothing was frozen:\n" + "\n".join(wrong))
        for name, new in out.items():
            manifest["workloads"][name].update({k: v for k, v in new.items() if k not in ("functions", "refused")})
        manifest["frozen"] = {"date": datetime.date.today().isoformat(), "harness_sha256": harness_files()}
        manifest["toolchain"].update(versions())
        MANIFEST.write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{len(rows) - len({x.split(':')[0] for x in wrong})} of {len(rows)} workloads get in")
    return {"schema": "evis.val_fresh.plain.v1", "workloads": out, "wrong": wrong, "versions": versions()}


# -- --run-evis ---------------------------------------------------------------------------------------------------------------

def geomean(rows, value):
    """The mean of plain / evis with the 95% interval that comes from the clock, or None. The interval says nothing about which programs were chosen."""
    pairs = [value(r) for r in rows]
    pairs = [p for p in pairs if p]
    if not pairs:
        return None
    mean = math.exp(statistics.fmean(math.log(x) for x, _ in pairs))
    return {"x": mean, "half_width": mean * math.sqrt(sum((h / x) ** 2 for x, h in pairs)) / len(pairs), "workloads": len(pairs)}


def ir_gain(r):
    return (r["plain_ir"] / r["evis_ir"], 0.0) if r.get("evis_ir") else None


def time_gain(r):
    """`ratio` is evis / plain. Its inverse, to the first order"""
    t = r.get("time")
    return (1 / t["ratio"], t["half_width"] / t["ratio"] ** 2) if t else None


def means(rows):
    groups = {"overall": list(rows.values()), "rust": [r for r in rows.values() if r["lang"] == "rust"], "cc": [r for r in rows.values() if r["lang"] != "rust"]}
    domains = {d: [r for r in rows.values() if r["domain"] == d] for d in dict.fromkeys(r["domain"] for r in rows.values())}
    both = lambda some: {"instructions": geomean(some, ir_gain), "time": geomean(some, time_gain)}  # noqa: E731
    return {**{k: both(v) for k, v in groups.items() if v}, "domains": {d: both(v) for d, v in domains.items()}}


def looks():
    path = cache() / "ledger.jsonl"
    return [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []


def compare(mode, linkers, clock):
    """evis against plain over random orders of the functions, as in dev84.py"""
    if mode == "dev":
        return dev84_timer.compare_dev(linkers, clock)
    r = al.compare(linkers, clock, target=0.0, least=FINAL["orders"], most=FINAL["orders"], rounds=FINAL["rounds"])
    one = r["ratio"]["new"]
    return {"prev_ns": r["ns"]["old"], "new_ns": r["ns"]["new"], "ratio": one["mean"], "half_width": one["half_width"], "clear": abs(one["mean"] - 1) > one["half_width"], "ratios": r["ratios"]["new"], "orders": r["orders"]}


def prelink(rows, old, new, timed, orders, workers, place):
    """Link each missing layout once, even for the Rust program shared across rows. Stage all clock paths before calm()."""
    programs = {(n, side): built[n, timed] for n in rows for side, built in (("old", old), ("new", new))}
    unique = {p.folder: p for p in programs.values()}
    seeds = range(1, orders + 1)
    with ThreadPoolExecutor(max(1, workers)) as pool:
        pending = {(p.folder, seed): pool.submit(p.ordered, seed) for p in unique.values() for seed in seeds if not p.order_path(seed).exists()}

    def linker(n, side):
        p = programs[n, side]
        paths, failed = {}, {}
        for seed in seeds:
            future = pending.get((p.folder, seed))
            try:
                src = future.result() if future else p.order_path(seed)
            except (Failed, SystemExit) as e:
                failed[seed] = e  # As before, only report failures for orders the clock actually requests.
                continue
            paths[seed] = place / f"{side}-{n}-{seed:05}"  # equal-length names on the program stack
            os.link(src, paths[seed])

        def link(seed):
            if seed in failed:
                raise failed[seed]
            return paths[seed]
        return link

    return {n: {side: linker(n, side) for side in ("old", "new")} for n in rows}


def score(a, manifest, rows, build=programs):
    """`build` makes the programs. The test of this file has another one."""
    from evis_cli import driver
    plugin, before = plugin_path(a), looks()
    if not plugin.is_file():
        raise SystemExit(f"{plugin} is not built. Build it with: bash {ROOT / 'llvm-plugin/build_evis.sh'}")
    try:
        driver.verify_plugin_digests(plugin)
    except driver.Failed as e:
        raise SystemExit(f"nothing was compiled: {e}") from e
    git = lambda *x: subprocess.run(["git", "-C", str(ROOT), *x], capture_output=True, text=True).stdout.strip()  # noqa: E731
    about = {"at": datetime.datetime.now().isoformat(timespec="seconds"), "commit": git("rev-parse", "HEAD"), "changed_files": len(git("status", "--porcelain").splitlines()), "plugin": sha256(plugin),
             "mode": a.mode, "lang": a.lang, "only": a.only, "manifest": digest(manifest)[:16]}
    cache().mkdir(parents=True, exist_ok=True)
    with open(cache() / "ledger.jsonl", "a") as f:
        f.write(json.dumps(about) + "\n")
    print(f"Val-Fresh is a blind split. It was scored {len(before)} times before this" + "".join(f"\n  {x['at']} {x['commit'][:10]} {x['mode']} {x['lang']} {x['only']}" for x in before[-5:]), flush=True)
    timed, inputs, start = "wall" if a.mode == "final" else "wall64", data(manifest), time.monotonic()
    old = build(rows, ("count", timed), workers=a.workers)
    print(f"plain programs: {time.monotonic() - start:.0f} s", flush=True)
    # C/C++ already gets only the selected programs and their translation units.
    selected = rust_owners(rows) if a.only else ()
    new = build(rows, ("count", timed), plugin=plugin, workers=a.workers, **({"only_crates": selected} if selected else {}))
    print(f"evis programs: {time.monotonic() - start:.0f} s", flush=True)
    out, wrong, errors = {}, [], []
    with ThreadPoolExecutor(max(1, a.workers)) as pool:
        jobs = {(n, arm): pool.submit(counted, built[n, "count"], n, inputs) for n in rows for arm, built in (("plain", old), ("evis", new))}
    for n, w in rows.items():
        r = out[n] = {k: w[k] for k in ("lang", "domain")}
        try:
            x, y = jobs[n, "plain"].result(), jobs[n, "evis"].result()
        except (Failed, subprocess.TimeoutExpired) as e:
            wrong.append(f"{n}: {str(e)[-500:]} (count)")
            continue
        r.update(plain_ir=x["ir"], evis_ir=y["ir"], result=x["result"])
        if not x["result"] == y["result"] == w["expected_checksum"]:
            wrong.append(f"{n}: plain computes {x['result']}, evis {y['result']}, the manifest says {w['expected_checksum']} (count)")
    place = Path(tempfile.mkdtemp(prefix="run-", dir=cache()))
    clocks = []
    try:
        orders = FINAL["orders"] if a.mode == "final" else dev84_timer.MOST
        prepared = prelink(rows, old, new, timed, orders, a.workers, place)
        cpu = a.cpu if a.cpu is not None else 0 if a.mode == "final" else al.quietest(0.5)
        machine = {"cpu": cpu, "pace": builds.calm(patience=600 if a.mode == "final" else 0), "load": os.getloadavg()[0]}
        for i, (n, w) in enumerate(rows.items(), 1):
            linkers = prepared[n]
            clocks.append(clock := al.Clock(n, inputs, expected=w["expected_checksum"], cpu=cpu, tries=8))
            try:
                clock.settle(linkers["old"](1), FINAL["seconds"] if a.mode == "final" else DEV_SECONDS)
                out[n]["time"] = compare(a.mode, linkers, clock) | {"reps": clock.reps}
            except (SystemExit, Failed) as e:
                wrong.append(f"{n}: {str(e)[-500:]} (time)")
            if i % 5 == 0 or i == len(rows):
                print(f"  timed {i} of {len(rows)}: {time.monotonic() - start:.0f} s", flush=True)
    finally:
        shutil.rmtree(place, ignore_errors=True)
    machine.update(pace_after=round(builds.pace(), 2), processes=sum(c.runs for c in clocks), repeated=sum(c.repeated for c in clocks))
    changed, said = {}, []
    for p in {new[k].folder: new[k] for k in new}.values():
        changed |= {f"{p.folder.parent.name}/{p.folder.name.split('-')[1]}/{f}": k for f, k in p.about()["changed"].items()}
        said += p.about()["said"]
    if not changed:
        errors.append("evis changed nothing in any program, so these numbers are those of plain code")
    errors += sorted({x for x in said if "refused" in x})
    return {"schema": "evis.val_fresh.score.v1", "about": about, "looks_before": len(before), "versions": versions(), "machine": machine, "means": means(out), "workloads": out, "changed": changed, "said": sorted(set(said)),
            "wrong": wrong, "errors": errors, "seconds": round(time.monotonic() - start)}


def markdown(r):
    """The same for people"""
    def show(x):
        return f"x{x['x']:.4f}" + (f" +-{x['half_width']:.4f}" if x["half_width"] else "") if x else "-"

    def line(name, m):
        return f"| {name} | {(m['instructions'] or m['time'] or {'workloads': 0})['workloads']} | {show(m['instructions'])} | {show(m['time'])} |"
    m = r["means"]
    out = [f"# Val-Fresh: {len(r['workloads'])} workloads, mode {r['about']['mode']}", "", "Every number is plain / evis: more than 1 is better. The split was scored " + f"{r['looks_before']} times before.", ""]
    out += [f"> **ERROR:** {x}" for x in r["errors"]] + ([""] if r["errors"] else [])
    head = ["workloads | instructions | time (95%, from the clock) |", "---:|---:|---:|"]
    out += [f"| geometric mean | {head[0]}", f"|---|{head[1]}"] + [line(f"**{t}**", m[k]) for k, t in (("overall", "Overall OOD Geomean"), ("rust", "Rust OOD Geomean"), ("cc", "C/C++ OOD Geomean")) if k in m]
    out += ["", f"| Per-Domain Breakdown | {head[0]}", f"|---|{head[1]}"] + [line(d, x) for d, x in m["domains"].items()]
    out += ["", "| workload | language | instructions plain -> evis | ms plain -> evis | result |", "|---|---|---:|---:|---|"]
    for n, w in sorted(r["workloads"].items(), key=lambda kv: -(time_gain(kv[1]) or ir_gain(kv[1]) or (0, 0))[0]):
        ir = f"{w['plain_ir']:,} -> {w['evis_ir']:,} (x{w['plain_ir'] / w['evis_ir']:.3f})" if "evis_ir" in w else "-"
        t, g = w.get("time"), time_gain(w)
        clock = f"{t['prev_ns'] / 1e6:.3f} -> {t['new_ns'] / 1e6:.3f} (x{g[0]:.3f} +-{g[1]:.3f}{' faster' if g[0] - g[1] > 1 else ' slower' if g[0] + g[1] < 1 else ''})" if t else "-"
        out.append(f"| {n} | {w['lang']} | {ir} | {clock} | {'WRONG' if any(x.startswith(n + ': ') for x in r['wrong']) else 'same'} |")
    if r["wrong"]:
        out += ["", "**Wrong results:**", ""] + [f"- {x}" for x in r["wrong"]]
    out += ["", f"- {sum(r['changed'].values())} changes in {len(r['changed'])} files, over all builds", f"- {len(r['said'])} different messages of evis, see `said` in the JSON file",
            "- machine: " + ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in r["machine"].items()) + ". A pace of 1 is an idle machine", f"- {r['seconds']} s"]
    return "\n".join(out) + "\n"


def arguments(argv):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    what = p.add_mutually_exclusive_group(required=True)
    what.add_argument("--plain-only", action="store_true")
    what.add_argument("--run-evis", action="store_true")
    p.add_argument("--mode", choices=("dev", "final"), default="dev")
    p.add_argument("--lang", choices=tuple(LANGS), default="all")
    p.add_argument("--only", default="")
    p.add_argument("--json", type=Path)
    p.add_argument("--plugin", type=Path)
    p.add_argument("--workers", type=int, default=int(os.environ.get("EVIS_WORKERS") or 1))
    p.add_argument("--cpu", type=int)
    p.add_argument("--freeze", action="store_true")
    a = p.parse_args(argv)
    if a.freeze and (a.run_evis or a.only or a.lang != "all"):
        p.error("--freeze goes with --plain-only and all workloads")
    if a.freeze and looks():
        p.error("this split was scored already. A new roster needs an empty cache")
    return a


def main(argv):
    a = arguments(argv)
    manifest = read_manifest(MANIFEST)
    rows = workloads(manifest, a.lang, [x for x in a.only.split(",") if x])
    if "frozen" in manifest and not a.freeze and manifest["frozen"]["harness_sha256"] != harness_files():
        raise SystemExit("val_fresh_src is not what the manifest was frozen with")
    if a.run_evis and "frozen" not in manifest:
        raise SystemExit("the manifest is only a draft: --plain-only --freeze comes first")
    r = plain(a, manifest, rows) if a.plain_only else score(a, manifest, rows)
    if a.json:
        a.json.parent.mkdir(parents=True, exist_ok=True)
        a.json.write_text(json.dumps(r, indent=1) + "\n", encoding="utf-8")
    if a.run_evis:
        print("\n" + markdown(r))
    if r["wrong"]:
        print("WRONG:\n" + "\n".join(r["wrong"]), file=sys.stderr)
    return 1 if r["wrong"] else 3 if r.get("errors") else 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except Failed as e:
        sys.exit(f"val_fresh: {e}")

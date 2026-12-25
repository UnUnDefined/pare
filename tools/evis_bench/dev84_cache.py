"""What every checkout on this machine can share when it measures the 84 development workloads.

The cache is in ~/.cache/evis-dev84-cache (EVIS_DEV_CACHE names another place, EVIS_NO_DEV_CACHE=1 uses an empty one that is deleted at the end):

    sources/<split>/<key>/              L1  the program and its crates, exported from the pinned commits
    trees/<split>/<key>/                    which package uses which
    plain/<split>/<flavour>-<key>/      L2  the program without any plugin: binary, Cargo's target folder, and what it takes to link it again
    arms/<split>/<flavour>-<key>/           the same program with plugins, a plan or more flags
    callgrind/<split>/<sha256>/         L3  what Callgrind counted in the binary with this hash: instructions, functions, results
    counts/ and times/                      the same, and what the clock said, for one workload with this code (dev84_select.py), whatever else is in the binary
    surveys/<split>/<key>/              L4  contracts of layer 1
    lowered/<split>/<key>/                  what a lowering plugin writes down before there is a plan
    functions/<split>/<key>/                which functions are in which module, taken from the contracts
    plans/<key>/                        L5  what a planner made of the two: plan.json, plan.proofs.json, and in summary.txt what it said
    locks/                                  one lock per entry

An entry is made in a folder next to its place, gets a file `.ready`, and is renamed into its place. So it is complete or it is not there. Whoever wants
an entry that somebody is making waits for it, and nobody makes it twice (`Cache.entry`).

What the keys say. `sources` depends on the pinned commits, the program and the lock file. `plain` depends on `sources`, on what rustc says about its
version, on the processor (the builds are for the native one), on the flags and on the two scripts below. `arms` depends on `plain` and on the bytes
of the plugins and of the plan. With link-time optimization (`PROFILES`) the keys of `plain`, `surveys` and `lowered` also have the variables in them that Cargo gets for it.
Without, they are what they were before anybody could choose. `callgrind` depends on the bytes of the binary, on the data and on the version of Valgrind. `surveys` depends on the
extractor and not on the lowering plugins: for libevis.so on the file `libevis.so.extract_key` that its build script writes, for all
others on the bytes of libpare_contract.so. `plans` depends on what is in the contracts and in the survey, on the lowering part of the plugin and the
digests of its kernels, on every source file that has a say in planning, on both solvers, and on the variables that steer them. Not on the split, the
flavour or the names of files: whoever asks the same question gets the same plan. If a planner gave up a whole loop
for lack of time, the entry says so. If only one question to a solver took too long, nobody says so (see WATCHED).
With --only the planner may have seen just the functions of some packages (`part_of_survey`). Such a plan has the names of these packages in its key (`part_key`) and
in its entry (`only`), and nobody who asks for the plan of a whole split gets it. The other way round is fine: a plan for the split is good for any part of it.

An arm that only differs from an earlier one in its plan does not start with the plain program but with that arm (`Cache.seed`). For every split and flavour the newest arm
of the whole program and the newest of a part of it (--only) keep Cargo's target folder for this, and `seed.json` says what they were made from. Everything but the plan has to be the same, to the last bit of the
plugin: with EVIS_ANTI_SLP=auto a new plugin may change any function. Then only the packages whose part of the plan is another one are compiled.
With link-time optimization an arm always starts with the plain program: the code of all packages is made in the link, and the modules there belong to no package.
Nothing that was built with one kind of it is a seed for another kind.
`counts` and `times` have the hash of their content in them, and one that does not fit is not used.

How a build is told what to do. As in tools/pare_thinlto/builds.py, everything goes through a wrapper around rustc and nothing through RUSTFLAGS.
Cargo hashes RUSTFLAGS into the names of symbols. With the wrapper all arms have the same names, and the same seed gives them the same order of
functions. It also means that Cargo does not see a difference between the arms. `seed_cargo_target` therefore says which packages have to be compiled again.
"""
import collections
import contextlib
import ctypes
import dataclasses
import fcntl
import functools
import hashlib
import json
import os
import random
import re
import resource
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from evis_bench import dev84_select as ds

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "tools/pare_bench"
for _p in (ROOT / "tools", BENCH):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)  # PR_SET_DUMPABLE: a crash must not write a core file, that blocks WSL
resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

SCHEMA = 1  # part of every key. One more if the meaning of an entry changes
TRIPLE = "x86_64-unknown-linux-gnu"
SPLITS = {"train": 25, "val": 28, "val2": 31}  # the development splits and how many workloads each has. There are no others here
LLD = Path.home() / ".cache/pare-llvm-23.1-headers/rust-dev/bin/lld"
NATIVE = ("-Ctarget-cpu=native", "--cap-lints=allow")
# `wall64` and `wall` are timed. In the first one every function starts at a multiple of 64 bytes, which takes a third to three quarters of the
# luck out of the order of the functions. Valgrind 3.22 cannot decode GFNI, AVX-VNNI and VPCLMULQDQ, and finds no symbols if the relro segment ends
# where a page does, so `count` is built without those.
FLAVOURS = {
    "count": (*NATIVE, "-Ctarget-feature=-gfni,-avxvnni,-vpclmulqdq", "-Crelro-level=off"),
    "wall64": (*NATIVE, "-Cllvm-args=-align-all-functions=6"),
    "wall": NATIVE,
}
# The same three with link-time optimization, for `dev84.py --lto`. This goes to Cargo and not to rustc: Cargo then tells rustc which packages are to wait for the link.
PROFILES = {f"{f}_{lto}": {"CARGO_PROFILE_RELEASE_LTO": lto} for lto in ("fat", "thin") for f in FLAVOURS}
MODES = {"CALLS": "1", "UNDEF": "1", "FLOAT": "1", "BLOCKS": "1", "ACYCLIC": "400", "FUNCTION": "1", "LOCS": "1"}  # as in runtime_bench.py

# plugin -> the environment variables for (its plan, its log, its survey)
PLUGINS = {
    "libevis": ("EVIS_PLAN", "EVIS_LOG", "EVIS_SURVEY"),
    "libpare_x86_lower": ("PARE_X86_PLAN", "PARE_X86_LOG", "PARE_X86_SURVEY"),
    "libpare_x86_ext": ("PARE_X86_EXT_PLAN", "PARE_X86_EXT_LOG", "PARE_X86_EXT_SURVEY"),
    "libpare_x86_parsers": ("PARE_PARSERS_PLAN", "PARE_PARSERS_LOG", "PARE_PARSERS_SURVEY"),
    "libpare_x86_pixel": ("PARE_PIXEL_PLAN", "PARE_PIXEL_LOG", "PARE_PIXEL_SURVEY"),
    "libpare_hints": ("PARE_HINTS_FILE", "PARE_HINTS_STATS", "PARE_HINTS_RECORD"),
}

# libevis.so does what these say and does not listen to the names of the older plugins. `--env` can say something else.
LIBEVIS = {"EVIS_LEGACY_ENV": "0", "EVIS_ENGINES": "all"}
PART = 2  # of `part_key`. One more if `part_of_survey` leaves out something else
ENOUGH = 10  # entries of a plan. If not one of so many is carried out, something is wrong, see `carried_out`
LIBEVIS_PLAN = {"EVIS_ANTI_SLP": "auto"}  # as evis_cli/driver.py: SLP is tried on a copy before a function goes without it


def contract_env(plugin, modes=None):
    """What makes a plugin write contracts. None stands for the folder of the entry."""
    modes = modes or MODES
    if stem(plugin) != "libevis":
        return {"PARE_CONTRACT_OUT": None, **{f"PARE_CONTRACT_{k}": v for k, v in modes.items()}}
    flags = ",".join(k.lower() if v == "1" else f"{k.lower()}={v}" for k, v in modes.items() if v != "0")
    return {"EVIS_CONTRACT_OUT": None, "EVIS_CONTRACT_MODE": "full", "EVIS_CONTRACT_FLAGS": flags, **LIBEVIS}


def survey_env(plugin):
    """The same for the survey of a lowering plugin."""
    return {PLUGINS[stem(plugin)][2]: None, **({"EVIS_SURVEY_ENGINES": "all", **LIBEVIS} if stem(plugin) == "libevis" else {})}


WRAP = """#!/bin/bash
# $1 is rustc. Code for the target gets the options of the flavour, and those of the arm if the package is one that the arm is about.
# Build scripts and macros run on this machine and get neither.
for a in "$@"; do
  if [ "$a" = --target ]; then
    readarray -t base < "$EVIS_DEV84_BASE"
    more=()
    if [ -z "${EVIS_DEV84_ONLY-}" ] || [[ " $EVIS_DEV84_ONLY " == *" $CARGO_PKG_NAME "* ]]; then readarray -t more < "$EVIS_DEV84_MORE"; fi
    exec "$@" "${base[@]}" "${more[@]}"
  fi
done
exec "$@"
"""
LINK = """#!/bin/bash
# The linker: `cc`, and next to the program all that is needed to link it once more. rustc deletes its object files, Cargo may replace the libraries.
set -euo pipefail
out=; last=
for a in "$@"; do
  [ "$last" = -o ] && out=$a
  last=$a
done
if [[ $(basename "$out") == workloads* ]]; then
  keep=$EVIS_DEV84_KEEP
  mkdir -p "$keep"
  n=0
  for a in "$@"; do
    if [[ $a == @* ]]; then
      echo "keep_link.sh: cannot follow $a" >&2 && exit 1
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

# The clock of the programs. One run of a workload takes 0.05 to 20 ms, so the copies that are built here can repeat their work REPS times in one
# process. All of them then print the time of the first run and the median of the others. Without REPS they do what they always did.
ONCE = """            let start = std::time::Instant::now();
            let result = $work;
            eprintln!("{}", start.elapsed().as_nanos());
"""
OFTEN = """            let reps = std::env::var("REPS").map_or(1, |x| x.parse::<usize>().unwrap());
            let mut each: Vec<u128> = Vec::with_capacity(reps);
            let result = loop {
                let start = std::time::Instant::now();
                let result = $work;
                each.push(start.elapsed().as_nanos());
                if each.len() >= reps {
                    break result;
                }
            };
            let first = each[0];
            let rest = if reps > 1 { &mut each[1..] } else { &mut each[..] };
            rest.sort();
            eprintln!("{} {}", first, rest[rest.len() / 2]);
"""
VAL2_CLOCK = (
    ("    let mut first = None;\n    for _ in 0..rounds {", "    let mut first = None;\n    let mut each: Vec<u128> = Vec::with_capacity(rounds);\n    for _ in 0..rounds {"),
    ("        eprintln!(\"{time}\");\n    }\n", "        each.push(time);\n    }\n    let start = each[0];\n    let rest = if rounds > 1 { &mut each[1..] } else { &mut each[..] };\n    rest.sort();\n    eprintln!(\"{} {}\", start, rest[rest.len() / 2]);\n"),
    ("args.get(3).map_or(1, |r| r.parse().unwrap())", "args.get(3).cloned().or_else(|| std::env::var(\"REPS\").ok()).map_or(1, |r| r.parse().unwrap())"),
)


def digest(*parts):
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def said(*command):
    return subprocess.run(command, capture_output=True, text=True, check=True).stdout.strip()


# -- the 84 workloads ---------------------------------------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class Workload:
    name: str
    split: str
    crate: str
    result: str  # what the manifest says it computes


@functools.lru_cache(None)
def _bench():
    """corpus.py and runtime_bench.py, which know the third split after val2_bench.py was imported."""
    import corpus
    import runtime_bench
    import val2_bench
    return corpus, runtime_bench, val2_bench


@functools.lru_cache(None)
def catalog():
    """{name: Workload}, in the order of the manifests."""
    corpus, _, _ = _bench()
    out = {n: Workload(n, w["split"], w["crate"], w["result"]) for n, w in corpus.WORKLOADS.items()}
    counts = collections.Counter(w.split for w in out.values())
    if dict(counts) != SPLITS or len(out) != 84:
        raise SystemExit(f"the manifests have other workloads than expected: {dict(counts)}")
    strange = [c for c, e in corpus.CRATES.items() if e["split"] not in SPLITS]
    if strange:
        raise SystemExit(f"crates of another split: {strange}")
    return out


def workloads(split):
    return [w for w in catalog().values() if w.split == split]


def replaced(text, pairs):
    for old, new in pairs:
        if text.count(old) != 1:
            raise SystemExit(f"the clock of the program looks different: {old.strip()[:80]!r}")
        text = text.replace(old, new)
    return text


@functools.lru_cache(None)
def program(split):
    """{file of the Cargo package: text}"""
    _, bench, val2 = _bench()
    if split == "val2":
        main, lock = replaced(val2.RUST, VAL2_CLOCK), "\n".join(val2.MANIFEST["lock"]) + "\n"
    else:
        main, lock = replaced((BENCH / f"{split}.rs").read_text(encoding="utf-8"), [(ONCE, OFTEN)]), (BENCH / f"{split}.lock").read_text(encoding="utf-8")
    return {"src/main.rs": main, "Cargo.toml": bench.cargo_toml(split), "Cargo.lock": lock}


def crates(split):
    return list(dict.fromkeys(w.crate for w in workloads(split)))


def closure(split, names, needs):
    """The packages whose code the workloads `names` of a split can run: the program, their crates and everything these depend on. The program itself
    derives `serde` traits for some workloads. That code may call helpers in `serde`, also if the crate only depends on `serde_core`.
    `needs` is what `Cache.dependencies` says."""
    corpus, _, _ = _bench()
    todo, seen = [p["name"] for n in names for p in corpus.CRATES[catalog()[n].crate]["packages"]], {"workloads"}
    while todo:
        if (p := todo.pop()) not in seen:
            seen.add(p)
            todo += [*needs[p], *(["serde"] if p == "serde_core" else [])]
    return frozenset(seen)


# -- keys ---------------------------------------------------------------------------------------------------------------------

@functools.lru_cache(None)
def rustc_version():
    return said("rustc", "-vV")


@functools.lru_cache(None)
def valgrind_version():
    return said("valgrind", "--version")


@functools.lru_cache(None)
def processor():
    """What `native` means here."""
    rows = dict(re.findall(r"^(model name|flags)\s*: (.*)$", Path("/proc/cpuinfo").read_text(), re.M))
    return f"{rows['model name']} {digest(sorted(rows['flags'].split()))[:16]}"


@functools.lru_cache(None)
def linker_version():
    return said("cc", "--version").splitlines()[0]


@functools.lru_cache(None)
def sources_key(split):
    corpus, _, _ = _bench()
    return digest(SCHEMA, "sources", program(split), {c: corpus.CRATES[c]["commit"] for c in crates(split)})


def _profile(flavour):
    """What Cargo is told about link-time optimization. Nothing for the names in FLAVOURS, and then no key says anything about it."""
    return PROFILES.get(flavour, {})


def options(flavour):
    """What rustc gets for a flavour. That does not depend on link-time optimization."""
    return FLAVOURS[flavour.rpartition("_")[0] if flavour in PROFILES else flavour]


def plain_key(split, flavour):
    return digest(SCHEMA, "plain", sources_key(split), rustc_version(), linker_version(), TRIPLE, processor(), options(flavour), WRAP, LINK, *filter(None, [_profile(flavour)]))


def stem(path):
    return Path(path).name.split(".so")[0]


def beside(plugin, kind):
    """The key that the build script of libevis.so writes next to it, or None."""
    f = Path(f"{plugin}.{kind}")
    return f.read_text().strip() if f.exists() else None


def extract_key(split, flavour, extractor, modes=None):
    """Of the contracts. What the lowering part of the plugin looks like is not in it."""
    return digest(SCHEMA, "contracts", sources_key(split), rustc_version(), processor(), options(flavour), modes or MODES, beside(extractor, "extract_key") or sha256(extractor), *filter(None, [_profile(flavour)]))


def lower_key(split, flavour, plugin):
    """Of what a lowering plugin writes down about the code before there is a plan."""
    slices = [beside(plugin, "extract_key"), beside(plugin, "lower_key")]
    return digest(SCHEMA, "lowered", sources_key(split), rustc_version(), processor(), options(flavour), stem(plugin), slices if all(slices) else sha256(plugin), *filter(None, [_profile(flavour)]))


@dataclasses.dataclass(frozen=True)
class Arm:
    """What makes a build different from the plain one. `plans` has one path or None per plugin, and may contain {split} and {flavour}."""
    plugins: tuple = ()
    plans: tuple = ()
    env: tuple = ()  # pairs
    flags: tuple = ()
    only: frozenset | None = None  # the packages it is about. None: all of them

    def __bool__(self):
        return bool(self.plugins or self.flags or self.env)

    def plan(self, i, split, flavour):
        p = self.plans[i] if i < len(self.plans) else None
        return Path(str(p).replace("{split}", split).replace("{flavour}", flavour)) if p else None


def arm_key(split, flavour, arm):
    plans = [arm.plan(i, split, flavour) for i in range(len(arm.plugins))]
    env = [(k, v, sha256(v) if os.path.isfile(v) else None) for k, v in sorted(arm.env)]
    ours = [LIBEVIS, LIBEVIS_PLAN] if any(stem(p) == "libevis" for p in arm.plugins) else []
    return digest(SCHEMA, "arm", plain_key(split, flavour), [(stem(p), sha256(p)) for p in arm.plugins], [p and sha256(p) for p in plans], env, arm.flags, sorted(arm.only) if arm.only else None, *ours)


def arm_base(split, flavour, arm):
    """Everything an arm is made from but what its plans say. Two arms with the same base may share compiled packages."""
    env = [(k, v, sha256(v) if os.path.isfile(v) else None) for k, v in sorted(arm.env)]
    plugins = [(str(p), sha256(p), beside(p, "extract_key"), beside(p, "lower_key"), arm.plan(i, split, flavour) is not None) for i, p in enumerate(arm.plugins)]
    return digest(SCHEMA, ds.VERSION, "base", plain_key(split, flavour), plugins, env, arm.flags, sorted(arm.only) if arm.only else None, LIBEVIS, LIBEVIS_PLAN)


# Variables about where, how fast and how loudly a planner works. All others that begin with EVIS_ or PARE_ may change what it finds.
NEUTRAL = re.compile(r"(EVIS|PARE)_(WORKERS|JOBS|BUILD_JOBS|MAX_CPU_SLOTS|SLOT_\w+|TEST_\w+|DEV84_\w+|DEV_CACHE|NO_DEV_CACHE|PROOF_CACHE|CACHE_KEY|CONTRACT_CACHE|CONTRACT_CACHE_KEY|CPP_CACHE|PLUGIN|PYTHON|VERBOSE|KEEP)")


def contents(folder):
    """What is in a folder. The names of the files do not count, they have the number of a process in them."""
    files = sorted((str(f.parent.relative_to(folder)), sha256(f)) for f in Path(folder).rglob("*") if f.is_file())
    return digest(files)


@functools.lru_cache(None)
def planner_code():
    """Everything in this checkout that decides what a plan says: planners, provers and the arbiter, as far as evis_opt loads them, and the few things that they
    read from the sources of the plugins (evis_opt/_context.py: `sources`, `native`). A tool that no planner loads does not count, nor does a plugin
    of an earlier wave or a script. The benchmarks have no say, and the blind ones among them are not to be opened."""
    from evis_opt import _context
    return digest([(str(f.relative_to(ROOT)), sha256(f)) for f in _context.sources(root=ROOT)], _context.native())


def plan_key(command, contracts, survey, plugin, origin=None):
    """Of a plan. `command` with its {places} still open. `origin`: where the plugin was built, its digests are there."""
    from evis_cache import config
    from evis_opt import plan_schema
    base = Path(origin or plugin).resolve().parent
    primary = base / "obj/gen/evis_digests.cpp"
    digest_files = ([primary] if primary.is_file() else [f for f in sorted(base.rglob("evis_digests.cpp")) if "asan" not in f.relative_to(base).parts]) if stem(plugin) == "libevis" else []
    text = "".join(f.read_text() for f in digest_files)
    kernels = re.findall(r'(evisVecSourceKey|evisSeqKernelDigest)\W[^"]*"([0-9a-f]{64})"', text)
    signer = plan_schema.read_key()  # it signs the plans
    steer = sorted((k, v) for k, v in os.environ.items() if k.startswith(("EVIS_", "PARE_")) and not NEUTRAL.fullmatch(k))
    return digest(SCHEMA, "plan", command, WATCHED, contents(contracts), contents(survey), stem(plugin), beside(plugin, "lower_key") or sha256(plugin), kernels, planner_code(),
                  config.solver_fingerprint(), signer and hashlib.sha256(signer).hexdigest(), steer, sys.version)


def part_key(key, only):
    """Of a plan for the packages `only`, made from the same contracts and survey as the plan `key` of the whole split."""
    return digest(SCHEMA, PART, "plan of a part", key, sorted(only))


def part_of_survey(contracts, survey, modules, only, out):
    """What a planner has to see if only the packages `only` count: (contracts, survey), two folders in `out`. `modules`: {module: package}

    It keeps every row about a function that one of these packages has, and that in every module. The same `#[inline]` function can be in several, planners look
    things up by its name, and they leave it out if it is not the same everywhere. So they have to see all of them to say what they would say about the
    whole split. A module that no package is known for counts as one of them. Contracts and survey have to go together: planners ask the
    solvers about a loop in the survey that has no contract."""
    functions = {f for f, where in ds.functions_of(contracts).items() if any(modules.get(m) is None or modules[m] in only for m in where)}
    places = Path(out) / "contracts", Path(out) / "survey"
    for folder, copy in zip((Path(contracts), Path(survey)), places):
        copy.mkdir(parents=True)
        for f in sorted(x for x in folder.rglob("*") if x.is_file()):
            to = copy / f.relative_to(folder)
            to.parent.mkdir(parents=True, exist_ok=True)
            if f.suffix == ".jsonl":
                with open(f, "rb") as rows, open(to, "wb") as kept:
                    kept.writelines(x for x in rows if (name := _function(x)) is None or name in functions)
            elif f.suffix != ".json":
                shutil.copy(f, to)  # blocks of code. Who uses them is in the .json next to it
            else:
                m = json.loads(f.read_text(encoding="utf-8"))
                every = set(m.get("functions") or ())
                if m.get("functions"):
                    m["functions"] = {name: x for name, x in m["functions"].items() if name in functions}
                if m.get("holes"):  # these are about the constants of the module, and go by their names
                    m["holes"] = {name: x for name, x in m["holes"].items() if name in functions or name not in every}
                if m.get("loops"):
                    m["loops"] = [x for x in m["loops"] if x.get("function") is None or x["function"] in functions]
                    if m.get("turns"):
                        used = {x.get("turn") for x in m["loops"]}
                        m["turns"] = {k: x for k, x in m["turns"].items() if k in used}
                to.write_text(json.dumps(m), encoding="utf-8")
    return places


def _function(line):
    """The function that a row of a .jsonl file is about, or None"""
    if m := ds._ABOUT.search(line):
        return m[2].decode()
    row = json.loads(line) if line.strip() else {}
    return row.get("metadata", row).get("function")


# tools/evis_opt/plan.py with an eye on the clock. A planner that ran out of time leaves loops out and does not say so. Here <plan>.late says it. Such a plan is
# kept all the same: two of the three splits have such a loop every time, and the plans came out the same again and again.
# It does not see everything. All limits are of the real clock, and a single question that a solver does not answer in time counts as a "no" without a word.
# Of 23 plans for the 84 programs one, made on a busy machine without any proofs in the cache, lacked the hints of a few places in three functions, and had no
# mark. EVIS_FRESH=1 is the way to ask again.
WATCHED = """
import sys
from pathlib import Path
sys.path.insert(0, "tools")
from evis_opt import _context, plan
real, late = _context.remembered, []
def remembered(*a, **k):
    out = real(*a, **k)
    late.append(not k.get("whole", lambda: True)())
    return out
_context.remembered = remembered
code = plan.main(sys.argv[1:])
if any(late) or getattr(_context, "LATE", None):
    Path(sys.argv[3] + ".late").touch()
sys.exit(code)
"""


# -- Cargo --------------------------------------------------------------------------------------------------------------------

IMMUTABLE = {".rlib", ".rmeta", ".so", ".o", ".a"}  # rustc and the linkers replace these files, they never write into one that exists


def seed_cargo_target(src_target, dst_target, rebuild=None):
    """Start the target folder `dst_target` with what `src_target` has, as hard links, so that Cargo compiles only what is missing. Seconds it took.

    `rebuild`: names of packages. These are compiled again for the target, and with them everything that depends on them. None means every
    package: then only the build scripts and macros, which run on this machine and get no plugin, are taken over.

    Compiled code can be shared, but Cargo writes its notes in place, and through a hard link into the original too. So all other files are copied."""
    start, src, dst = time.monotonic(), Path(src_target), Path(dst_target)
    if dst.exists():
        raise FileExistsError(dst)
    dst.mkdir(parents=True)
    if rebuild is None:
        parts = [p for p in (src / "release", src / ".rustc_info.json", src / "CACHEDIR.TAG") if p.exists()]
    else:
        parts = [p for p in src.iterdir() if p.name != "relink" and not p.name.startswith("rustc.")]
    subprocess.run(["cp", "-al", *parts, dst], check=True)
    for folder, _, files in os.walk(dst):
        for name in files:
            f = os.path.join(folder, name)
            if os.path.splitext(name)[1] in IMMUTABLE or os.path.islink(f) or (os.access(f, os.X_OK) and os.path.getsize(f) > 65536):
                continue
            shutil.copy2(f, f + ".copy")  # with its time, which is what Cargo goes by
            os.replace(f + ".copy", f)
    if rebuild:
        done = set()
        for name, unit, notes in units(dst / TRIPLE / "release"):
            if name in rebuild and not any(notes.glob("run-build-script*")):  # what a build script wrote does not depend on the plugin
                shutil.rmtree(unit)
                done.add(name)
        if not done:  # Cargo would say that everything is up to date, and the arm would be the plain program
            raise SystemExit(f"{src}: none of the packages {', '.join(sorted(rebuild))} was compiled here. Does this Cargo keep its notes somewhere else?")
    return time.monotonic() - start


def units(release):
    """(package, folder, folder with Cargo's notes) for everything that was compiled or run. Deleting the folder makes Cargo do it again."""
    for notes in release.glob("build/*/*/fingerprint"):  # since the summer of 2026: build/<package>/<hash>/
        yield notes.parent.parent.name, notes.parent, notes
    for notes in release.glob(".fingerprint/*"):  # before: .fingerprint/<package>-<hash>/
        yield notes.name.rsplit("-", 1)[0], notes, notes


def clean():
    """The environment without anything that would steer the plugins, Cargo or rustc."""
    return {k: v for k, v in os.environ.items() if not k.startswith(("PARE_", "EVIS_", "CARGO_PROFILE_", "CARGO_TARGET_")) and k not in ("RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS", "RUSTC_WRAPPER")}


def cargo(cwd, target, tools, base, more=(), only=None, keep=None, workers=1, env=None, pool=None):
    """`cargo build --release` for the target. `base` goes to rustc for all of its code, `more` only for the packages `only`. (stderr, seconds)
    `pool`: the `Tokens` that this Cargo shares with others. Then `workers` does not count."""
    target = Path(target)
    target.mkdir(parents=True, exist_ok=True)
    for name, words in (("base", (*base, f"--remap-path-prefix={target}=/evis-target")), ("more", more)):  # without the remapping the place of a build would be in its panic messages
        (target / f"rustc.{name}").write_text("".join(f"{x}\n" for x in words))
    e = {**clean(), "CARGO_TARGET_DIR": str(target), "CARGO_INCREMENTAL": "0", "CARGO_BUILD_JOBS": str(workers), "CARGO_NET_OFFLINE": "true", "RUSTC_WRAPPER": str(tools / "wrap.sh"),
         f"CARGO_TARGET_{TRIPLE.upper().replace('-', '_')}_LINKER": str(tools / "keep_link.sh"), "EVIS_DEV84_BASE": str(target / "rustc.base"), "EVIS_DEV84_MORE": str(target / "rustc.more"),
         "EVIS_DEV84_KEEP": str(keep or target / "relink"), "EVIS_DEV84_ONLY": " ".join(sorted(only)) if only else "", **(env or {}), **(pool.env if pool else {})}
    with pool.one() if pool else contextlib.nullcontext():
        start = time.monotonic()
        r = subprocess.run(["cargo", "build", "--release", "--locked", "--offline", *([] if pool else [f"-j{workers}"]), "--target", TRIPLE], cwd=cwd, env=e, capture_output=True, text=True,
                           stdin=subprocess.DEVNULL, pass_fds=(pool.read, pool.write) if pool else ())
    if r.returncode:
        why = [x[:400] for x in r.stderr.splitlines() if re.match(r"error\b|rustc-LLVM ERROR", x)][:8]  # the command line of a program with many crates is longer than all that is shown below
        raise SystemExit("\n".join([f"{cwd}: build failed", *why, r.stderr[-6000:]]))
    return r.stderr, time.monotonic() - start


# -- the cache ----------------------------------------------------------------------------------------------------------------

def by_function(text):
    """{function: its own instructions} from a file of Callgrind."""
    names, cost, fn, callee = {}, collections.Counter(), None, False
    for line in text.splitlines():
        if line.startswith(("fn=", "cfn=")):
            number, _, name = line.partition("=")[2].partition(" ")
            if name:
                names[number] = name
            if line[0] == "f":
                fn = names[number]
        elif line.startswith("calls="):
            callee = True  # the next line is what the callee cost, and that is counted there
        elif line and line[0] in "+-*0123456789" and fn:
            if not callee:
                cost[fn] += int((line.split() + ["0"])[1])
            callee = False
    return {f: n for f, n in cost.most_common() if n}


class Cache:
    def __init__(self, root=None, fresh=False):
        """`fresh`, or EVIS_NO_DEV_CACHE=1: an empty cache of its own, deleted by `close`."""
        self.private = fresh or os.environ.get("EVIS_NO_DEV_CACHE") == "1"
        if self.private:
            (ROOT / "target/evis-dev84").mkdir(parents=True, exist_ok=True)
            root = tempfile.mkdtemp(prefix="fresh-", dir=ROOT / "target/evis-dev84")
        self.root = Path(root or os.environ.get("EVIS_DEV_CACHE") or Path.home() / ".cache/evis-dev84-cache").absolute()
        self.known = set()  # entries that this process already looked at and holds
        self.held = []  # locks of the entries in use, so that `prune` of another process leaves them alone
        self.log = []  # (kind, name, hit or made, seconds)

    def close(self):
        for f in self.held:
            f.close()
        self.held.clear()
        self.known.clear()
        if self.private:
            shutil.rmtree(self.root, ignore_errors=True)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def lock(self, name):
        path = self.root / "locks" / (name.replace("/", "-") + ".lock")
        path.parent.mkdir(parents=True, exist_ok=True)
        return open(path, "a")

    @contextlib.contextmanager
    def alone(self, name):
        with self.lock(name) as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            yield

    def entry(self, name, make, check=None):
        """The folder `name`, complete. If it is not there, `make(folder)` fills it, in exactly one thread of one process while all others wait.

        Users of an entry hold its lock together until `close`. Whoever finds nothing tries to get the lock alone. If that fails, somebody is making
        the entry or looking at it, and waiting for the shared lock is waiting for that. `check(folder)` False: the entry is damaged and made again."""
        final, start, waited = self.root / name, time.monotonic(), False
        if name in self.known:
            return final
        f = self.lock(name)

        def good():
            return (final / ".ready").exists() and (check is None or check(final))
        while True:
            fcntl.flock(f, fcntl.LOCK_SH)
            if good():
                self.held.append(f)
                self.known.add(name)
                self.log.append((name, "waited" if waited else "hit", round(time.monotonic() - start, 2)))
                return final
            fcntl.flock(f, fcntl.LOCK_UN)
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                waited = True
                time.sleep(random.uniform(0.01, 0.05))
                continue
            if good():
                continue  # somebody was faster. The next turn takes the shared lock
            for old in final.parent.glob(final.name + ".part-*"):  # of a process that died. Only the holder of this lock makes one
                shutil.rmtree(old, ignore_errors=True)
            if final.exists():
                os.rename(final, final.with_name(f"{final.name}.part-bad"))
            part = final.with_name(f"{final.name}.part-{os.getpid()}")
            part.mkdir(parents=True)
            try:
                about = make(part) or {}
                (part / ".ready").write_text(json.dumps({**about, "seconds": round(time.monotonic() - start, 2)}))
                os.rename(part, final)
            except BaseException:
                shutil.rmtree(part, ignore_errors=True)
                f.close()
                raise
            self.log.append((name, "made", round(time.monotonic() - start, 2)))
            fcntl.flock(f, fcntl.LOCK_SH)
            self.held.append(f)
            self.known.add(name)
            return final

    def about(self, entry):
        return json.loads((entry / ".ready").read_text())

    # L1

    def sources(self, split):
        """bin/ is the Cargo package, src/<crate>/ are the crates, and where the workloads read their data."""
        _, bench, _ = _bench()

        def make(part):
            for crate in crates(split):
                bench.export(crate, part / "src" / crate)
            for name, text in program(split).items():
                f = part / "bin" / name
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_text(text, encoding="utf-8")
                os.utime(f, (1_000_000_000, 1_000_000_000))
        return self.entry(f"sources/{split}/{sources_key(split)}", make)

    def dependencies(self, split):
        """{package: packages it uses}, with the features that are on here. The lock file would also name the optional ones that are off."""
        src = self.sources(split)

        def make(part):
            command = ["cargo", "tree", "--offline", "--locked", "--target", TRIPLE, "-e", "normal", "--prefix", "depth", "--no-dedupe", "-f", " {p}"]
            r = subprocess.run(command, cwd=src / "bin", env=clean(), capture_output=True, text=True)
            if r.returncode:
                raise SystemExit(f"cargo tree: {r.stderr[-2000:]}")
            needs, above = {}, []
            for line in r.stdout.splitlines():
                depth, name = line.split()[:2]
                del above[int(depth):]
                needs.setdefault(name, set())
                if above:
                    needs[above[-1]].add(name)
                above.append(name)
            (part / "needs.json").write_text(json.dumps({k: sorted(v) for k, v in needs.items()}, indent=1))
        return json.loads((self.entry(f"trees/{split}/{digest(sources_key(split), rustc_version())[:24]}", make) / "needs.json").read_text())

    # L2, and the arms

    def tools(self):
        """The two scripts, and `ld.lld`, which is what a compiler calls lld."""
        def make(part):
            for name, text in (("wrap.sh", WRAP), ("keep_link.sh", LINK)):
                (part / name).write_text(text)
                (part / name).chmod(0o755)
            if LLD.exists():
                (part / "ld.lld").symlink_to(LLD)
        return self.entry(f"tools/{digest(WRAP, LINK, str(LLD), LLD.exists())[:24]}", make)

    def _intact(self, folder):
        return sha256(folder / "workloads") == self.about(folder)["sha256"]

    def _finish(self, part, target, stderr, seconds, **more):
        os.link(target / TRIPLE / "release/workloads", part / "workloads")
        refused = sorted(set(re.findall(r"evis: .*plan refused.*", stderr)))  # the plugin says this once, to stderr, and compiles plain code
        return {"sha256": sha256(part / "workloads"), "cargo_seconds": round(seconds, 1), "compiled": len(re.findall(r"^\s+Compiling ", stderr, re.M)), **({"refused": refused} if refused else {}), **more}

    def plain(self, split, flavour, workers=1, pool=None):
        """The program without a plugin. Its target folder stays, as a seed for the arms."""
        src, tools = self.sources(split), self.tools()

        def make(part):
            target, others = part / "target", [self.root / f"plain/{split}/{f}-{plain_key(split, f)}" for f in (*FLAVOURS, *PROFILES) if f != flavour and _profile(f) == _profile(flavour)]
            for o in others:  # build scripts and macros do not depend on the flavour
                if (o / ".ready").exists():
                    seed_cargo_target(o / "target", target)
                    break
            return self._finish(part, target, *cargo(src / "bin", target, tools, options(flavour), keep=part / "relink", workers=workers, env=_profile(flavour), pool=pool), flavour=flavour, rustc=rustc_version().splitlines()[0])
        return self.entry(f"plain/{split}/{flavour}-{plain_key(split, flavour)}", make, self._intact)

    def keep(self, path):
        """A copy of a plugin that nobody replaces while it is in use, with the keys next to it."""
        path = Path(path).resolve()

        def make(part):
            for f in (path, *(Path(f"{path}.{k}") for k in ("extract_key", "lower_key"))):
                if f.exists():
                    shutil.copy(f, part / f.name)
        sides = [beside(path, k) for k in ("extract_key", "lower_key")]
        return self.entry(f"plugins/{digest(path.name, sha256(path), sides)[:24]}", make) / path.name

    def arm(self, split, flavour, arm, workers=1, pool=None, fresh=False):
        """The program with the plugins, plans and flags of `arm`. `fresh`: made now and from the plain program, also if it is here already. If the one that is
        here is another program, the new one `differs`: then something was taken over that should have been compiled."""
        if not arm:
            return self.plain(split, flavour, workers, pool)
        plain, src, tools = self.plain(split, flavour, workers, pool), self.sources(split), self.tools()
        base, plans = arm_base(split, flavour, arm), self.plan_digests(split, flavour, arm)

        def make(part):
            target, env, more = part / "target", dict(arm.env), []
            for i, p in enumerate(arm.plugins):
                names, plan = PLUGINS.get(stem(p)), arm.plan(i, split, flavour)
                more.append(f"-Zllvm-plugins={p}")
                if stem(p) == "libevis":
                    env = {**LIBEVIS, **(LIBEVIS_PLAN if plan else {}), **env}
                if plan:
                    if not names:
                        raise SystemExit(f"{p}: who takes a plan? Known are {', '.join(PLUGINS)}")
                    shutil.copy(plan, part / f"plan{i}.json")
                    env[names[0]] = str(part / f"plan{i}.json")
                if names:
                    env[names[1]] = str(part / f"log{i}.jsonl")
            with self.seed(split, flavour, base, plans, arm.only) if not fresh and not _profile(flavour) else contextlib.nullcontext((None, None)) as (seed, changed):
                origin, start = seed or plain, time.monotonic()
                if seed and not changed:  # another plan that says the same
                    row = self._copy(seed, part)
                else:
                    took = seed_cargo_target(origin / "target", target, changed | {"workloads"} if seed else arm.only)
                    row = self._finish(part, target, *cargo(src / "bin", target, tools, options(flavour), (*more, *arm.flags), arm.only, part / "relink", workers, {**_profile(flavour), **env}, **({"pool": pool} if pool else {})), flavour=flavour, seed_seconds=round(took, 2))
                rebuilt = self._after(part, origin, plain, copied=bool(seed) and not changed)
                name = f"{seed.name}" if seed else "plain"
            (part / "seed.json").write_text(json.dumps({"base": base, "part": bool(arm.only), "plans": plans, "files": self._compiled(target)}))
            differs = fresh and here.exists() and json.loads(here.read_text())["sha256"] != row["sha256"]
            return {**row, "seed": name, "rebuilt": rebuilt, "build_seconds": round(time.monotonic() - start, 2), "differs": differs}
        name = f"arms/{split}/{flavour}-{arm_key(split, flavour, arm)}"
        here = self.root / name / ".ready"
        if fresh and here.exists():
            # A name of the same length: Valgrind puts the path of the program on its stack, and 25 letters more made memcpy take another way for 246 instructions.
            name = f"arms/{split}/{flavour}-{digest(name, time.time_ns(), os.getpid())}"
        return self.entry(name, make, self._intact)

    @staticmethod
    def _compiled(target):
        """{file: hash} of all compiled code in a target folder."""
        return {str(f.relative_to(target)): sha256(f) for f in sorted((target / TRIPLE / "release/build").glob("*/*/out/*")) if f.suffix in (".rlib", ".rmeta")}

    def _copy(self, seed, part):
        """The arm `seed` once more, as hard links."""
        seed_cargo_target(seed / "target", part / "target", set())
        subprocess.run(["cp", "-al", seed / "relink", seed / "workloads", part], check=True)
        for f in (seed / "orders").glob("[0-9]" * 5):  # the same files in the same orders give the same programs
            (part / "orders").mkdir(exist_ok=True)
            os.link(f, part / "orders" / f.name)
        about = self.about(seed)
        return {"sha256": about["sha256"], "cargo_seconds": 0.0, "compiled": 0, "flavour": about["flavour"], **({"refused": about["refused"]} if about.get("refused") else {})}

    def _after(self, part, origin, plain, copied):
        """The packages that were compiled for the arm in `part`. Of all others the plugins say nothing this time, so what they said before is taken over."""
        packages = ds.packages_of(plain / "target", TRIPLE)
        old, new = ({ds.plain_name(f.name): f for f in (d / "relink").glob("*.rlib")} for d in (origin, part))
        kept = {n for n, f in new.items() if n in old and f.samefile(old[n])}
        rebuilt = set() if copied else {packages.get(n, n) for n in new if n not in kept} | {"workloads"}
        if origin != plain:
            silent = {m for m, p in ds.modules_of(part / "relink", packages).items() if p not in rebuilt}
            for log in origin.glob("log*.jsonl"):
                rows = [json.loads(x) for x in log.read_text(errors="replace").splitlines() if x.startswith("{")]
                with open(part / log.name, "a") as f:  # `from_seed`: the ids in it are those of the older plan
                    f.writelines(json.dumps({**r, "from_seed": True}, sort_keys=True) + "\n" for r in rows if r.get("module") in silent)
        return sorted(rebuilt)

    # what an arm can be made from

    def functions(self, split, flavour, extractor):
        """`dev84_select.functions_of` the contracts of a survey, or None if there was no survey with this extractor."""
        key = extract_key(split, flavour, extractor)
        contracts = self.root / f"surveys/{split}/{key}"
        if not (contracts / ".ready").exists():
            return None

        def make(part):
            (part / "functions.json").write_text(json.dumps(ds.functions_of(contracts / "out")))
            return {"sha256": sha256(part / "functions.json")}
        entry = self.entry(f"functions/{split}/{digest(key, ds.VERSION)}", make, lambda f: sha256(f / "functions.json") == self.about(f)["sha256"])
        return json.loads((entry / "functions.json").read_text())

    def modules(self, split, flavour):
        """{module: package}, from the plain program"""
        plain = self.plain(split, flavour)
        return ds.modules_of(plain / "relink", ds.packages_of(plain / "target", TRIPLE))

    def plan_digests(self, split, flavour, arm):
        """For every plugin what its plan says about which package, with the ids of the entries and without. None if nobody can tell."""
        from evis_opt import plan_schema
        out = []
        for i, p in enumerate(arm.plugins):
            path = arm.plan(i, split, flavour)
            if not path:
                out.append({"plain": {}, "ids": {}})
                continue
            out.append(None)
            if stem(p) == "libevis":
                with contextlib.suppress(plan_schema.PlanError, ds.Unclear, OSError, KeyError, ValueError):
                    if (functions := self.functions(split, flavour, p)) is None:
                        continue
                    plan, modules = plan_schema.read_plan(path), self.modules(split, flavour)
                    out[-1] = {k: ds.plan_packages(plan, functions, modules, ids=k == "ids") for k in ("plain", "ids")}
        return out

    @contextlib.contextmanager
    def seed(self, split, flavour, base, plans, only=None):
        """(an arm that was made from the same but for its plans, the packages to compile again). (None, None) if there is none that is surely right.
        Nobody deletes it while it is in use here."""
        from evis_opt import plan_schema
        best = None
        if None not in plans:
            for f in sorted((self.root / f"arms/{split}").glob(f"{flavour}-*/seed.json"), key=lambda f: -f.stat().st_mtime):
                with contextlib.suppress(OSError, ValueError, KeyError, TypeError, AttributeError):
                    about = json.loads(f.read_text())
                    if ".part-" in f.parent.name or about["base"] != base or None in about["plans"]:
                        continue
                    changed, strictly = (ds.moved([x[k] for x in about["plans"]], [x[k] for x in plans]) for k in ("plain", "ids"))
                    if changed is not None and (best is None or len(changed) < len(best[2])):
                        best = f.parent, about, changed, strictly
        if not best:
            yield None, None
            return
        folder, about, changed, strictly = best
        with self.lock(str(folder.relative_to(self.root))) as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
                good = (folder / ".ready").exists() and self._intact(folder) and about["files"] and self._compiled(folder / "target") == about["files"]
                if good and strictly != changed:  # only the numbers of some entries are new. Is it still true that nobody sees them?
                    if any(ds.ids_show(plan_schema.read_plan(p), folder / "workloads") for p in folder.glob("plan*.json")):
                        changed = strictly
            except (OSError, ValueError, KeyError):
                good = False
            if good and changed is not None:
                yield folder, frozenset(changed if only is None else changed & only)
            else:
                yield None, None

    def said_by_plugins(self, entry):
        """{plugin number: {"kind action: why": how often}} from the logs of an arm."""
        out = {}
        for f in sorted(entry.glob("log*.jsonl")):
            rows = [json.loads(x) for x in f.read_text(errors="replace").splitlines() if x.startswith("{")]
            out[f.stem] = dict(collections.Counter(f"{r.get('kind', '?')} {r.get('action', '?')}" + (f": {r['why']}" if r.get("why") else "") for r in rows).most_common())
        return out

    def carried_out(self, split, flavour, arm, entry):
        """[what is wrong] with an arm whose plan did nothing. A plugin that refuses a plan says so on stderr and compiles plain code, and such an arm looks like
        one that wins nothing. It is asked about the arm as it lies there, so also about one that an earlier run has made.

        Only entries for packages that get the plugin count. What the plugin says about SLP does not: with EVIS_ANTI_SLP=auto it says that without any plan."""
        from evis_cli import driver
        from evis_opt import plan_schema
        out = [f"{split} {flavour}: {x}" for x in self.about(entry).get("refused", ())]
        for i, p in enumerate(arm.plugins):
            path = entry / f"plan{i}.json"
            if stem(p) != "libevis" or not path.exists():
                continue
            plan = plan_schema.read_plan(path)
            entries = [e for section, _, e in plan_schema.entries_of(plan) if section != "stage3_anti_slp"]
            if arm.only is not None:
                functions, modules = self.functions(split, flavour, p), self.modules(split, flavour)
                if functions is None:
                    continue  # nobody can tell which of them are about these packages
                inside = lambda e: any(modules.get(m) is None or modules[m] in arm.only for m in ([e["module"]] if "module" in e else functions.get(e.get("function"), ())))  # noqa: E731
                entries = [e for e in entries if inside(e)]
            log = entry / f"log{i}.jsonl"
            rows = [json.loads(x) for x in log.read_text(errors="replace").splitlines() if x.startswith("{")] if log.exists() else []
            done = sum(r.get("engine") != "anti_slp" and r.get("action") in driver.DONE for r in rows)
            done += sum(what == "applied" for r in rows if isinstance(r.get("hints"), list) for _, what in r["hints"])
            if len(entries) >= ENOUGH and not done:
                out.append(f"{split} {flavour}: {Path(p).name} carried out 0 of {len(entries)} entries of its plan, so these numbers are those of plain code")
        return out

    def relink(self, entry, seed, threads=1):
        """The program of an entry with its functions in the order that belongs to `seed`. Kept, so a second time costs nothing. (path, seconds)"""
        out, start = entry / f"orders/{seed:05}", time.monotonic()
        if not out.exists():
            out.parent.mkdir(exist_ok=True)
            args = [a.replace("@KEEP@", str(entry / "relink")) for a in (entry / "relink/args").read_text().splitlines()]
            part = out.with_name(f"{out.name}.{os.getpid()}.{random.randrange(1 << 32)}")
            args[args.index("-o") + 1] = str(part)
            lld = [f"-B{self.tools()}", "-fuse-ld=lld"] if LLD.exists() else []
            r = subprocess.run(["cc", *lld, *args, "-Wl,--strip-debug", f"-Wl,--threads={threads}", f"-Wl,--shuffle-sections=.text*={seed}"], capture_output=True, text=True)
            if r.returncode:
                raise SystemExit(f"{entry}: cannot link again\n{r.stderr[-3000:]}")
            os.replace(part, out)
        return out, time.monotonic() - start

    # L3

    def codes(self, split, flavour, entry, names):
        """({workload: digest of all the code it can reach, or None}, {workload: why there is none}) for a build. See dev84_select.py"""
        plain, needs = self.plain(split, flavour), self.dependencies(split)
        return ds.code_digests(entry / "relink", names, ds.packages_of(plain / "target", TRIPLE), {n: closure(split, [n], needs) for n in names}, [plain_key(split, flavour)])

    def recall(self, kind, *key):
        """What `remember` was told, if it is whole and about exactly this."""
        with contextlib.suppress(OSError, ValueError, KeyError, TypeError):
            said = json.loads((self.root / kind / f"{digest(*key)}.json").read_text())
            if said["key"] == json.loads(json.dumps(key)) and said["sha256"] == digest(said["key"], said["row"]):
                return said["row"]
        return None

    def remember(self, kind, row, *key):
        path = self.root / kind / f"{digest(*key)}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        key, row = json.loads(json.dumps([key, row]))  # as they come back
        part = path.with_suffix(f".{os.getpid()}.{random.randrange(1 << 32)}")
        part.write_text(json.dumps({"key": key, "row": row, "sha256": digest(key, row)}))
        os.replace(part, path)

    def counted(self, split, entry, name, fresh=False):
        """What Callgrind counts in one workload of a `count` build: {ir, result, stdout_sha256, functions, seconds}, and if it was known before.
        `fresh`: count, whatever is known."""
        sha, data = self.about(entry)["sha256"], self.sources(split) / "src"
        out, what = self.root / f"callgrind/{split}/{sha}/{name}.json", digest(SCHEMA, valgrind_version(), sources_key(split))

        def known():
            with contextlib.suppress(OSError, ValueError, KeyError, TypeError):
                row = json.loads(out.read_text())
                return row if not fresh and row["what"] == what else None
        if row := known():
            return row, True
        with self.alone(f"callgrind-{sha[:24]}-{name}"):
            if row := known():
                return row, True
            out.parent.mkdir(parents=True, exist_ok=True)
            start, raw = time.monotonic(), out.with_suffix(f".{os.getpid()}.callgrind")
            # The same command line and environment everywhere: both are on the stack of the program, and `strlen` of a longer path costs more.
            r = subprocess.run(["valgrind", "--tool=callgrind", "--demangle=no", f"--callgrind-out-file={raw}", f"--toggle-collect=*work_{name}*", "./workloads", name, data],
                               cwd=entry, env={"PATH": "/usr/bin:/bin"}, capture_output=True, text=True)
            if r.returncode:
                raw.unlink(missing_ok=True)
                raise SystemExit(f"callgrind {split} {name}: {r.stderr[-900:]}")
            text = raw.read_text(errors="replace")
            raw.unlink()
            total = int(re.search(r"^(?:summary|totals): (\d+)", text, re.M).group(1))
            if not total:
                raise SystemExit(f"callgrind {split} {name}: nothing was counted. Does Valgrind see the function work_{name}?")
            row = {"what": what, "ir": total, "result": r.stdout.split()[1], "stdout_sha256": hashlib.sha256(r.stdout.encode()).hexdigest(), "functions": by_function(text), "seconds": round(time.monotonic() - start, 2)}
            part = out.with_suffix(f".{os.getpid()}.part")
            part.write_text(json.dumps(row))
            os.replace(part, out)
        self.durations({name: row["seconds"]})
        return row, False

    def durations(self, more=None):
        """{workload: seconds under Callgrind the last time}, to start the longest first."""
        path = self.root / "callgrind/seconds.json"
        with self.alone("callgrind-seconds"):
            try:
                known = json.loads(path.read_text())
            except (OSError, ValueError):
                known = {}
            if more:
                known.update(more)
                path.parent.mkdir(parents=True, exist_ok=True)
                part = path.with_suffix(".part")
                part.write_text(json.dumps(known, indent=1, sort_keys=True))
                os.replace(part, path)
        return known

    # L4

    def _record(self, name, split, flavour, plugins, variables, workers):
        """A build that changes nothing and writes something down in the folder `out` of its entry."""
        plain, src, tools = self.plain(split, flavour, workers), self.sources(split), self.tools()

        def make(part):
            (part / "out").mkdir()
            env = {k: str(part / "out") if v is None else v for k, v in variables.items()}
            seed_cargo_target(plain / "target", part / "target")
            _, seconds = cargo(src / "bin", part / "target", tools, options(flavour), [f"-Zllvm-plugins={p}" for p in plugins], keep=part / "relink", workers=workers, env={**_profile(flavour), **env})
            shutil.rmtree(part / "target"), shutil.rmtree(part / "relink")
            return {"cargo_seconds": round(seconds, 1), "files": sum(1 for _ in (part / "out").iterdir())}
        return self.entry(name, make) / "out"

    def contracts(self, split, flavour, extractor, workers=1, modes=None):
        """The folder with the contracts of layer 1. A new lowering plugin does not change it."""
        return self._record(f"surveys/{split}/{extract_key(split, flavour, extractor, modes)}", split, flavour, [extractor], contract_env(extractor, modes), workers)

    def lowered(self, split, flavour, plugin, workers=1):
        """The folder with the survey of a lowering plugin: fingerprints or turns of loops, whatever its planner wants besides the contracts."""
        return self._record(f"lowered/{split}/{lower_key(split, flavour, plugin)}", split, flavour, [plugin], survey_env(plugin), workers)

    # L5

    def planned(self, key, make, only=None):
        """The folder with a plan. `make(folder)` writes plan.json into it. One that is damaged is made again. `about` says `late` if a planner ran out of time.
        `only`: the packages that it is about, None for all. An entry that says something else about this is not used, whatever its key is."""
        def whole(part):
            about = make(part) or {}
            return {**about, "sha256": sha256(part / "plan.json"), "late": (part / "plan.json.late").exists(), "only": only and sorted(only)}
        return self.entry(f"plans/{key}", whole, lambda folder: self._good_plan(folder, only))

    def _good_plan(self, folder, only):
        about = self.about(folder)
        return (folder / "plan.json").exists() and sha256(folder / "plan.json") == about["sha256"] and about.get("only") == (only and sorted(only))

    def has_plan(self, key, only=None):
        """Would `planned` find it without making anything? Then it stays here until `close`. A plan that somebody is making now does not count."""
        name, folder = f"plans/{key}", self.root / f"plans/{key}"
        if name in self.known:
            return True
        if not (folder / ".ready").exists():
            return False
        f = self.lock(name)
        with contextlib.suppress(OSError, ValueError, KeyError):
            fcntl.flock(f, fcntl.LOCK_SH | fcntl.LOCK_NB)
            if (folder / ".ready").exists() and self._good_plan(folder, only):
                self.held.append(f)
                self.known.add(name)
                self.log.append((name, "hit", 0.0))
                return True
        f.close()
        return False

    # housekeeping

    def prune(self, arms=12, plans=60, rows=6000):
        """Delete all but the newest `arms` arms per split and flavour and the newest `plans` plans, unless somebody uses them. The names of what went.
        Plans for a part of a split are counted for themselves, so that many quick looks do not push out the plans of the whole splits.
        Of the arms that stay only two keep Cargo's folder, as a seed: the newest of the whole program, and the newest of a part of it. A quick look at one workload
        would else take the place of the seed for all. Of `counts` and `times` the newest `rows` stay."""
        gone, groups = [], collections.defaultdict(list)
        for f in (self.root / "arms").glob("*/*/.ready"):
            groups[f.parent.parent.name, f.parent.name.split("-")[0]].append(f)
        for f in (self.root / "plans").glob("*/.ready"):
            with contextlib.suppress(OSError, ValueError):
                groups["parts" if json.loads(f.read_text()).get("only") else "plans"].append(f)
        for group, files in groups.items():
            files.sort(key=lambda f: -f.stat().st_mtime)
            kept = set()
            for f in [] if group in ("plans", "parts") else [f for f in files if (f.parent / "target").exists()]:
                with contextlib.suppress(OSError, ValueError, KeyError, TypeError):
                    if (part := json.loads((f.parent / "seed.json").read_text())["part"]) not in kept:
                        kept.add(part)
                        continue
                with self.lock(str(f.parent.relative_to(self.root))) as lock, contextlib.suppress(BlockingIOError):
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    (f.parent / "seed.json").unlink(missing_ok=True)
                    shutil.rmtree(f.parent / "target")
            for f in files[plans if group in ("plans", "parts") else arms:]:
                name = str(f.parent.relative_to(self.root))
                with self.lock(name) as lock:
                    with contextlib.suppress(BlockingIOError):
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        trash = f.parent.with_name(f"{f.parent.name}.part-old")
                        os.rename(f.parent, trash)
                        shutil.rmtree(trash)
                        gone.append(name)
        for kind in ("counts", "times"):
            for f in sorted((self.root / kind).glob("*.json"), key=lambda f: -f.stat().st_mtime)[rows:]:
                f.unlink(missing_ok=True)
        return gone

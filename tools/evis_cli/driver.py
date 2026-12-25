"""One rustc of Cargo as one, two or three of ours.

    not eligible, or no plugin       exec rustc with the very same arguments
    pass 1, survey                   rustc with the plugin, which changes nothing and writes down what the loops do
    plan                             the engines prove candidates, the arbiter picks, evis_plan.json is written and verified
    no entries                       done: what pass 1 made stays, byte for byte
    pass 2, apply                    the same command line into a folder of its own. Only the finished library or program is moved over
    audit                            the file is an ELF file for x86-64 or an archive, and <file>.evis-lock.json says what is in it

Whatever goes wrong on our side ends with what plain rustc would have made. EVIS_STRICT=1 makes it an error instead.

Pass 2 has the same command line because the options of rustc become part of the metadata that other crates are checked against, and it goes
into another folder because Cargo starts those crates as soon as pass 1 has written the .rmeta file. That file is never touched again.

    EVIS_BACKEND   auto (default)  libevis.so if it is built, else plain rustc
                   libevis         libevis.so or an error
                   legacy          the plugins and planners in tools/pare_opt_x86*. The first run proves their kernels, which takes 20 minutes
                   off             plain rustc
    EVIS_PLUGIN    another libevis.so than target/evis/libevis.so
    EVIS_ENGINES   all, or some of vec,seq,hints,anti_slp,clang_guard
    EVIS_WORKERS   processes that prove at the same time, for each rustc. 1 if nothing is said
    EVIS_CRATES    only these libraries (programs and tests always)
    EVIS_KEEP      a folder that receives the plan, the logs and the contracts of every crate
"""
import contextlib
import hashlib
import importlib
import importlib.util
import json
import os
import platform
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

TARGET = "x86_64-unknown-linux-gnu"
ENGINES = ("evis_opt.vec", "evis_opt.seq", "evis_opt.hints")  # each has candidates(contracts, survey, workers) -> [OptCandidate]
MAKES = {"evis_opt.vec": ("vec", "clang_guard"), "evis_opt.seq": ("seq",), "evis_opt.hints": ("hints", "anti_slp")}  # words of EVIS_ENGINES for each
CONTRACT = {"CALLS": "1", "UNDEF": "1", "FLOAT": "1", "BLOCKS": "1", "ACYCLIC": "400", "FUNCTION": "1", "LOCS": "1"}  # as tools/pare_bench asks for them
DONE = ("lowered", "applied", "guarded")  # what the plugins call an entry that they carried out
OWN = ("PARE_", "EVIS_")  # nobody outside steers the plugins


class Unavailable(RuntimeError):
    """There is nothing to optimize with, and what to do about it."""


class Failed(RuntimeError):
    """Our part went wrong. The program that is compiled is not to blame."""


# -- arguments of rustc -------------------------------------------------------------------------------------------------------

def values(args, *names):
    """Every value of an option, spelled `--x v`, `--x=v`, `-C v` or `-Cv`"""
    out, it = [], iter(args)
    for a in it:
        for n in names:
            if a == n:
                out.append(next(it, ""))
            elif n.startswith("--") and a.startswith(n + "="):
                out.append(a[len(n) + 1:])
            elif not n.startswith("--") and a.startswith(n):
                out.append(a[len(n):])
            else:
                continue
            break
    return out


def codegen(args):
    """The -C options, the last one of each name"""
    return {k.replace("_", "-"): v if eq else "yes" for k, eq, v in (x.partition("=") for x in values(args, "-C", "--codegen"))}


def not_eligible(args, crates=None):
    """Why this command goes to rustc as it is, or None. The rules of the old pare-rustc, and three more of pass 2."""
    name, emits, c = next(iter(values(args, "--crate-name")), ""), values(args, "--emit"), codegen(args)
    kinds = [k for v in values(args, "--crate-type") for k in v.split(",")]
    if any(a in ("-vV", "-V", "--version", "--print", "-") or a.startswith(("--print=", "@")) for a in args):
        return "a question to rustc, not a compilation"
    if not name or name.startswith("build_script_") or "proc-macro" in kinds:
        return "a build script, a macro or no crate"
    if platform.system() != "Linux" or platform.machine() != "x86_64" or any(t != TARGET for t in values(args, "--target")):
        return "another platform than " + TARGET
    if any("=" in e for v in emits for e in v.split(",")):
        return "an output with a path of its own"
    if emits and not any(e == "link" for v in emits for e in v.split(",")):
        return "nothing is linked"
    opt = "3" if "-O" in args and "opt-level" not in c else c.get("opt-level", "0")
    if opt not in ("2", "3"):
        return f"opt-level={opt}"
    if "incremental" in c:
        return "incremental: rustc would take the code of pass 1 for pass 2"
    kind = kinds[0] if kinds else "bin"
    if kind == "bin" or "--test" in args:
        return None
    if kind not in ("lib", "rlib"):
        return f"crate type {kind}"
    off = ("no", "off", "false", "n")
    if any(c.get(k, "no") not in off for k in ("lto", "linker-plugin-lto", "embed-bitcode")):
        return "a library that is optimized when the program is linked"
    if crates is not None and name not in {x.strip().replace("-", "_") for x in crates.split(",")}:
        return "not in EVIS_CRATES"
    return None


def moved(args, folder):
    """(the same command with its output in `folder`, the place where the output belongs)"""
    out, home, it = [], None, iter(args)
    for a in it:
        if a == "--out-dir" or a.startswith("--out-dir="):
            home = Path(a.partition("=")[2] or next(it))
            out += ["--out-dir", str(folder)]
        elif a == "-o" or a.startswith("-o") and not a.startswith("--") and len(a) > 2:
            to = Path(a[2:] or next(it))
            home = to.parent
            out += ["-o", str(folder / to.name)]
        else:
            out.append(a)
    if home is None:
        home = Path()
        out += ["--out-dir", str(folder)]
    return out, home


# -- what optimizes --------------------------------------------------------------------------------------------------------------

def clean(**more):
    return {**{k: v for k, v in os.environ.items() if not k.startswith(OWN)}, **{k: str(v) for k, v in more.items()}}


def rows(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines()] if Path(path).exists() else []


def plugin_path():
    return Path(os.environ.get("EVIS_PLUGIN") or ROOT / "target/evis/libevis.so")


DIGESTS = ("evisVecSourceKey", "evisSeqKernelDigest")


def verify_plugin_digests(plugin, plan=None, origin=None):
    """(vec_source, seq_kernels) as they stand in the bytes of a libevis.so, or None if no evis_digests.cpp lies near it. Raises `Failed` if that file is about
    another build, or if `plan`, a file, was made for one: the plugin would refuse the plan with one line on stderr and compile plain code. This reads the
    library once and loads nothing. `origin`: where the plugin was built, if `plugin` is a copy."""
    from evis_opt import plan_schema
    data, home, found = Path(plugin).read_bytes(), Path(origin or plugin).resolve().parent, None
    source = home / "obj/gen/evis_digests.cpp"
    build = f"build it again with: bash {ROOT / 'llvm-plugin/build_evis.sh'}"
    if source.is_file():
        text = source.read_text()
        said = [re.search(name + r'\s*\(\s*(?:void)?\s*\)[^"]*"([0-9a-f]{64})"', text) for name in DIGESTS]
        if not all(said):
            raise Failed(f"{source} does not have both kernel digests; {build}")
        for name, x in zip(DIGESTS, said):
            if x[1].encode() not in data:
                raise Failed(f"{plugin} and {source} are not from the same build: {name} is {x[1][:16]}... in the file, and the library does not have that. Every plan would be made "
                             f"for kernels that this plugin does not have; {build}")
        found = said[0][1], said[1][1]
    if plan is not None:
        try:
            made = plan_schema.read_plan(plan)
        except (plan_schema.PlanError, OSError) as e:
            raise Failed(f"{plan} is no plan that the plugin would take: {e}") from e
        if plan_schema.entries_of(made):
            for key, name in zip(("vec_source", "seq_kernels"), DIGESTS):
                if made["digests"][key].encode() not in data:
                    raise Failed(f"{plan} was made for another plugin: its {key} is {made['digests'][key][:16]}..., and {plugin} has "
                                 f"{found[DIGESTS.index(name)][:16] + '...' if found else 'another one'}. The plugin would refuse all of it. Plan again (--steps plan,...), or use the plugin that it was made for")
    return found


class Libevis:
    """The one plugin. Names of variables: section 4.2 of the C++ blueprint."""
    name = "libevis"

    def __init__(self):
        self.so = plugin_path()
        if not self.so.is_file():
            build = ROOT / "llvm-plugin/build_evis.sh"
            how = f"build it with: bash {build}" if build.exists() else "this checkout has no llvm-plugin/build_evis.sh yet"
            raise Unavailable(f"{self.so} is not built; {how}. EVIS_BACKEND=legacy uses the older plugins, EVIS_BACKEND=off none")
        self.flags = [f"-Zllvm-plugins={self.so.resolve()}"]
        self.plugins = [self.so]

    def survey_env(self, work):
        return {"EVIS_SURVEY": work / "survey", "EVIS_SURVEY_ENGINES": "all", "EVIS_CONTRACT_OUT": work / "contracts", "EVIS_CONTRACT_MODE": "full",
                "EVIS_CONTRACT_FLAGS": "calls,undef,float,blocks,function,locs,acyclic=400", "EVIS_LEGACY_ENV": "0", "EVIS_ENGINES": "all"}

    def digests(self):
        """What evisVecSourceKey() and evisSeqKernelDigest() return, from the file that build_evis.sh generates."""
        primary = self.so.parent / "obj/gen/evis_digests.cpp"
        order = ([primary] if primary.is_file() else []) + [
            f for f in sorted(self.so.parent.rglob("evis_digests.cpp"))
            if f != primary and "asan" not in f.relative_to(self.so.parent).parts
        ]
        for f in order:
            text = f.read_text()
            found = [re.search(name + r'\s*\(\s*(?:void)?\s*\)[^"]*"([0-9a-f]{64})"', text) for name in ("evisVecSourceKey", "evisSeqKernelDigest")]
            if all(found):
                return found[0][1], found[1][1]
        raise Failed(f"no evis_digests.cpp with both kernel digests below {self.so.parent}")

    def candidates(self, work):
        return candidates(work / "contracts", work / "survey", int(os.environ.get("EVIS_WORKERS") or 1))

    def apply_env(self, work, result):
        # EVIS_ENGINES has already done its work in `wanted`. In the plugin, "vec" would switch the contracts off.
        # anti_slp=auto: the plugin tries SLP on a copy of a function and leaves it out only where it would slow the function down.
        env = {"EVIS_PLAN": work / "evis_plan.json", "EVIS_LOG": work / "apply.jsonl", "EVIS_LEGACY_ENV": "0", "EVIS_ENGINES": "all",
               "EVIS_ANTI_SLP": "auto" if engines() & {"all", "anti_slp"} else "off"}
        return {**env, **({"EVIS_CLANG_GUARD": "plan"} if any(d.candidate.section == "stage0_clang_guards" for d in result.accepted) else {})}

    def log(self, work):
        """What the plugin did, one row for each entry. Hints come as one row for a module, and the row about SLP has other words."""
        out = []
        for x in rows(work / "apply.jsonl"):
            if x.get("engine") == "hints" and isinstance(x.get("hints"), list):
                out += [{"module": x.get("module"), "kind": "hint", "region": name, **({"action": "applied"} if what == "applied" else {"action": "skipped", "why": what})} for name, what in x["hints"]]
            elif x.get("engine") == "anti_slp" and "action" not in x:
                out.append({**x, "kind": "anti_slp", **({"action": "applied"} if x.get("what") == "without SLP" else {"action": "skipped", "why": x.get("what")})})
            else:
                out.append(x)
        return out


class Legacy:
    """The plugins of Wave D, two of them: seq kernels (pare_x86_lower) and loops as vectors (pare_x86_ext). Hints change the code that the
    others have a fingerprint of, pixels need a benchmark for every formula, and parsers wait for proofs of their own, so these three are not here."""
    name = "legacy"
    PARTS = (("build_x86_lower.sh", "PARE_X86", "x86"), ("build_x86_ext.sh", "PARE_X86_EXT", "x86_ext"))

    def __init__(self):
        build = lambda s: subprocess.run(["bash", str(ROOT / "llvm-plugin" / s)], capture_output=True, text=True, stdin=subprocess.DEVNULL)  # noqa: E731
        self.plugins = []
        for r in map(build, ("build.sh", *(p[0] for p in self.PARTS))):
            if r.returncode:
                raise Unavailable(f"the older plugins do not build here:\n{r.stderr[-2000:]}")
            self.plugins.append(Path(r.stdout.strip().splitlines()[-1]).resolve())
        self.flags = [f"-Zllvm-plugins={p}" for p in self.plugins]

    def survey_env(self, work):
        return {"PARE_CONTRACT_OUT": work / "contracts", **{f"PARE_CONTRACT_{k}": v for k, v in CONTRACT.items()}, **{f"{env}_SURVEY": work / f"survey-{part}" for _, env, part in self.PARTS}}

    def digests(self):
        return self._digests

    def candidates(self, work):
        from evis_opt import adapters
        from pare_opt_x86 import kernels, planner, proofs
        from pare_opt_x86_ext import kernels as wide, planner as lanes
        proofs.JOBS = 1
        paths = {part: work / f"{part}.json" for _, _, part in self.PARTS}
        with kernels.old_plugin():
            entries, evidence, _ = planner.make(work / "contracts", work / "survey-x86", workers=1)
        kernels.write_plan(paths["x86"], entries)
        paths["x86"].with_suffix(".proofs.json").write_text(json.dumps(evidence))
        entries, evidence, loops = lanes.make(work / "contracts", work / "survey-x86_ext", workers=1)
        wide.write_plan(paths["x86_ext"], entries)
        paths["x86_ext"].with_suffix(".proofs.json").write_text(json.dumps({"entries": evidence, "loops": loops}))
        self._digests = adapters.kernel_digests(**paths)
        return adapters.collect(**paths, contracts=work / "contracts")

    def apply_env(self, work, result):
        from evis_opt import adapters
        from pare_opt_x86 import kernels
        from pare_opt_x86_ext import kernels as wide
        out = {}
        for (_, env, part), write in zip(self.PARTS, (kernels.write_plan, wide.write_plan)):
            write(work / f"{part}.won.json", adapters.survivors(work / f"{part}.json", result))
            out.update({f"{env}_PLAN": work / f"{part}.won.json", f"{env}_LOG": work / f"{part}.log.jsonl"})
        return out

    def log(self, work):
        return [x for _, _, part in self.PARTS for x in rows(work / f"{part}.log.jsonl")]


def backend(want=None):
    """What there is to optimize with. None: nothing, on purpose. Raises `Unavailable`."""
    want = want or os.environ.get("EVIS_BACKEND") or "auto"
    if want not in ("auto", "libevis", "legacy", "off"):
        raise Unavailable(f"EVIS_BACKEND={want}: auto, libevis, legacy or off")
    return None if want == "off" else Legacy() if want == "legacy" else Libevis()


def engines():
    """The names in EVIS_ENGINES"""
    names = {x.strip() for x in (os.environ.get("EVIS_ENGINES") or "all").split(",") if x.strip()}
    if unknown := names - {"all", "vec", "seq", "hints", "anti_slp", "clang_guard", "contract"}:
        raise Failed(f"EVIS_ENGINES: no engine {', '.join(sorted(unknown))}")
    return names


def candidates(contracts, survey, workers=1):
    """What the engines in tools/evis_opt have to offer for one compilation. One that nobody asked for proves nothing. Somebody waits for this, so
    regions that cannot end in faster code are not looked into (hacks.mode_of), unless EVIS_DISCOVERY_MODE says otherwise. After a link with fat LTO they
    get the functions as they are now, and not as they were before it (_context.after_link)."""
    from evis_opt import _context
    out = []
    with tempfile.TemporaryDirectory(prefix="evis-linked-") as d, _context.environment(EVIS_DISCOVERY_MODE=os.environ.get("EVIS_DISCOVERY_MODE") or "compile"):
        contracts, survey = _context.after_link(contracts, survey, d)
        for name in ENGINES:
            try:
                found = importlib.util.find_spec(name)
            except ModuleNotFoundError:
                found = None
            if found and engines() & {"all", *MAKES[name]} and hasattr(engine := importlib.import_module(name), "candidates"):
                out += engine.candidates(contracts, survey, workers)
    return out


def wanted(candidates):
    """Those of the engines in EVIS_ENGINES"""
    names = engines()
    of = lambda c: {"stage0_clang_guards": "clang_guard", "stage3_anti_slp": "anti_slp"}.get(c.section, c.plan_engine)  # noqa: E731
    return [c for c in candidates if "all" in names or of(c) in names]


def plan(back, work):
    """Pass 1 is over: evis_plan.json from what it wrote. Returns (number of entries, plan, result)."""
    from evis_opt import arbiter, plan_schema
    found = wanted(back.candidates(work))
    if not found:
        return 0, None, None
    result = arbiter.arbitrate(found)
    made = arbiter.write(work / "evis_plan.json", result, *back.digests(), plan_schema.read_key())
    return len(plan_schema.entries_of(plan_schema.read_plan(work / "evis_plan.json"))), made, result


# -- the finished file ------------------------------------------------------------------------------------------------------------

def file_sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def binary_kind(path):
    """"program", "shared", "object" or "archive". Raises `Failed` for a file that no linker or loader would take."""
    size = Path(path).stat().st_size
    with open(path, "rb") as f:
        head = f.read(64)
    if head[:8] == b"!<arch>\n":
        return "archive"
    if len(head) < 64 or head[:4] != b"\x7fELF":
        raise Failed(f"{path} is neither ELF nor an archive")
    kind, machine = struct.unpack_from("<HH", head, 16)
    programs, sections = struct.unpack_from("<QQ", head, 32)
    psize, pcount, ssize, scount = struct.unpack_from("<HHHH", head, 54)
    if head[4] != 2 or head[5] != 1 or machine != 62 or kind not in (1, 2, 3):
        raise Failed(f"{path} is no ELF file for x86-64")
    if programs + psize * pcount > size or sections + ssize * scount > size:
        raise Failed(f"{path} is cut off")
    return {1: "object", 2: "program", 3: "program" if pcount and _has_interpreter(path, programs, psize, pcount) else "shared"}[kind]


def _has_interpreter(path, at, size, count):
    with open(path, "rb") as f:
        f.seek(at)
        table = f.read(size * count)
    return any(struct.unpack_from("<I", table, i * size)[0] == 3 for i in range(count))


def lock_path(path):
    return Path(f"{path}.evis-lock.json")


def write_lock(path, back, made, log):
    from evis_opt import plan_schema
    keep = lambda x: {k: x[k] for k in ("module", "function", "region", "header", "kind", "action", "why") if k in x}  # noqa: E731
    lock = {"schema": "evis.lock.v1", "file": Path(path).name, "kind": binary_kind(path), "sha256": file_sha256(path), "backend": back.name,
            "plugins": {p.name: file_sha256(p) for p in back.plugins}, "applied": [keep(x) for x in log if x.get("action") in DONE],
            "skipped": [keep(x) for x in log if x.get("action") not in DONE], "plan": made}
    plan_schema.write_text(lock_path(path), json.dumps(lock, indent=1) + "\n")
    return lock


def find_lock(path):
    """The lock of a file. Cargo links target/release/app to deps/app-<hash>, and the lock stays with the latter."""
    path = Path(path)
    if lock_path(path).exists():
        return lock_path(path)
    digest = file_sha256(path)
    for f in sorted(f for where in ("deps", "build/*/*/out") for f in path.parent.glob(f"{where}/*.evis-lock.json")):  # Cargo's old and new layout
        with contextlib.suppress(ValueError, OSError):
            if json.loads(f.read_text()).get("sha256") == digest:
                return f
    return None


def audit(path):
    """(the lock or None, [what is wrong]). This compares bytes and digests. It proves nothing anew."""
    from evis_opt import plan_schema
    kind = binary_kind(path)
    f = find_lock(path)
    if f is None:
        return None, []
    try:
        lock = json.loads(f.read_text())
    except ValueError as e:
        return None, [f"{f} is damaged: {e}"]
    if type(lock) is not dict or lock.get("schema") != "evis.lock.v1":
        return None, [f"{f} is no lock"]
    bad = [] if lock.get("sha256") == file_sha256(path) else ["the file was changed after it was built"]
    bad += [] if lock.get("kind") == kind else [f"it is a {kind}, the lock says {lock.get('kind')}"]
    bad += plan_schema.verify_plan(lock.get("plan"))[1]
    if not lock.get("applied"):
        bad.append("the lock names no entry that was carried out")
    return lock, bad


# -- the wrapper --------------------------------------------------------------------------------------------------------------------

def execute(command):
    """Become this program."""
    try:
        os.execvp(command[0], command)
    except OSError as e:
        print(f"evis: cannot run {command[0]}: {e.strerror}", file=sys.stderr)
        return 127


def strict():
    return os.environ.get("EVIS_STRICT") == "1"


def say(text):
    print(f"evis: {text}", file=sys.stderr)


def two_pass(compiler, args, back, run=subprocess.run, make_plan=plan):
    """Exit status of the compilation. `run` and `make_plan` can be replaced in tests."""
    crate = next(iter(values(args, "--crate-name")), "crate")
    keep = os.environ.get("EVIS_KEEP")
    if keep:
        Path(keep).mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=f"evis-{crate}-", dir=keep)).resolve()
    try:
        env = back.survey_env(work)
        for p in env.values():
            if isinstance(p, Path):
                p.mkdir(parents=True)
        command = [compiler, *args, *back.flags]
        first = run(command, env=clean(**env), capture_output=True, stdin=subprocess.DEVNULL, close_fds=False)  # Cargo's jobserver is two open files
        if first.returncode:
            # Is it the program or the plugin? Plain rustc knows, and says it in its own words.
            again = run([compiler, *args], env=clean(), stdin=subprocess.DEVNULL, close_fds=False)
            if again.returncode == 0:
                say(f"{crate}: the survey failed, compiled without it. {first.stderr.decode(errors='replace')[-600:]}")
                return 1 if strict() else 0
            return again.returncode
        sys.stdout.buffer.write(first.stdout)
        sys.stderr.buffer.write(first.stderr)
        sys.stdout.flush(), sys.stderr.flush()
        try:
            count, made, result = make_plan(back, work)
            if count:
                apply(command, back, work, made, result, crate, run)
        except (Exception, SystemExit) as e:  # noqa: BLE001  (the older planners end with SystemExit)
            say(f"{crate}: unchanged. {type(e).__name__}: {e}"[:900])
            return 1 if strict() else 0
        return 0
    finally:
        if not keep:
            shutil.rmtree(work, ignore_errors=True)


def apply(command, back, work, made, result, crate, run):
    """Pass 2. Raises, and has changed nothing then."""
    out = work / "out"
    out.mkdir()
    again, home = moved(command[1:], out)
    r = run([command[0], *again], env=clean(**back.apply_env(work, result)), capture_output=True, stdin=subprocess.DEVNULL, close_fds=False)
    if r.returncode:
        raise Failed(f"pass 2 failed: {r.stderr.decode(errors='replace')[-600:]}")
    log = back.log(work)
    done = [x for x in log if x.get("action") in DONE]
    if not done:
        say(f"{crate}: the plugin carried out none of the entries: " + "; ".join(sorted({str(x.get("why")) for x in log})[:3]))
        return
    files = [f for f in out.iterdir() if f.is_file()]
    for f in files:
        if f.suffix == ".rmeta" and (home / f.name).exists() and f.read_bytes() != (home / f.name).read_bytes():
            raise Failed("pass 2 has other metadata than pass 1")
    linked = [f for f in files if f.suffix not in (".rmeta", ".d")]
    kinds = {f: binary_kind(f) for f in linked}
    if not kinds:
        raise Failed("pass 2 linked nothing")
    for f in linked:
        near = home / f".{f.name}.evis-{os.getpid()}"  # the two folders may be on different disks, and only a rename is atomic
        shutil.copy2(f, near)
        os.replace(near, home / f.name)
        write_lock(home / f.name, back, made, log)


def wrap(command):
    """`evis rustc ARGS`, as Cargo calls a RUSTC_WRAPPER"""
    # With clippy or another RUSTC_WORKSPACE_WRAPPER that one comes first, and what it runs is not ours to repeat.
    compiler, args = command[0], command[1:]
    if not re.match(r"rustc\b", Path(compiler).name) or not_eligible(args, os.environ.get("EVIS_CRATES")):
        return execute(command)
    try:
        back = backend()
    except Unavailable as e:
        if strict() or (os.environ.get("EVIS_BACKEND") or "auto") != "auto":
            say(str(e))
            return 1
        if os.environ.get("CARGO_PRIMARY_PACKAGE"):  # once for each crate that the user named, and not for all below it
            say(f"compiled without optimizations of evis: {e}")
        return execute(command)
    return two_pass(compiler, args, back) if back else execute(command)

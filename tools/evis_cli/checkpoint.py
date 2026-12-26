"""Pass 2 of rustc without its front end.

The classic way (driver.two_pass) runs all of rustc twice: once so that the plugin can describe the loops, and, if the plan has entries, once more so that it can act on them. The second
run repeats the parser, the borrow checker, all of LLVM before OptimizerEarly, and every codegen unit that no entry is about. Here pass 1 leaves a checkpoint for each module and does not
link. After the plan only the modules that it is about go on from there:

    pass 1     the same command with -Zno-link. checkpoint.cpp, a plugin of its own, writes each module down when it arrives at OptimizerEarly. The objects stay in the working folder
    link       rustc -Zlink-only: the file that classic pass 1 leaves behind, while the plan is made
    replay     for each module that the plan is about: this rustc with these options compiles a crate with nothing in it, and at OptimizerEarly gets the module instead. From there on
               it is the same compiler with the same passes, the same libevis.so and the same plan, so the object is the one of a second pass, byte for byte
    link       once more, with those objects in the place of the first ones. The file is moved over as always

Nothing is guessed. A command with an option that is not listed below goes the classic way (`unfit` says why), and so does everything if the helper does not build. The helper compares
what it reads with what it wrote. If that or anything else about a replay fails, there is a full second pass with the same options. EVIS_SINGLE_FRONTEND=0 switches all of this off.

What differs from the classic way is the metadata of a library (lib.rmeta in the .rlib, and the .rmeta file): rustc hashes its options into them, and there are two more options. The
objects and the linked programs are the same.
"""
import contextlib
import fcntl
import hashlib
import json
import os
import re
import select
import shlex
import shutil
import subprocess
import sys
import tempfile
from collections import deque
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "checkpoint.cpp"
DEV = Path.home() / ".cache/pare-llvm-23.1-headers/rust-dev"  # where llvm-plugin/fetch_headers.sh puts what build_evis.sh compiles against
FLAGS = """-std=c++17 -O2 -fPIC -fno-exceptions -fno-rtti -fvisibility=hidden -D_GNU_SOURCE -D_GLIBCXX_USE_CXX11_ABI=1 -D_GLIBCXX_ASSERTIONS -D__STDC_CONSTANT_MACROS
-D__STDC_FORMAT_MACROS -D__STDC_LIMIT_MACROS -Wall -Wextra -Werror""".split()  # those of build_evis.sh

STUB = """#![feature(no_core, lang_items)]
#![allow(internal_features)]
#![no_core]
#![no_main]
#[lang = "pointee_sized"] trait PointeeSized {}
#[lang = "meta_sized"] trait MetaSized: PointeeSized {}
#[lang = "sized"] trait Sized: MetaSized {}
#[lang = "copy"] trait Copy {}
#[no_mangle] pub extern "C" fn evis_checkpoint_stub() {}
"""


class Lost(RuntimeError):
    """The checkpoints are of no use here. A full second pass can do it."""


def off():
    return os.environ.get("EVIS_SINGLE_FRONTEND") == "0"


# -- the helper -------------------------------------------------------------------------------------------------------------------

def helper(root):
    """The plugin that writes and reads checkpoints, built if it has to be. Raises OSError or `Lost`. It lies near libevis.so and has its key in its name: rustc hashes the path into the
    metadata of a library, and another one there means another build."""
    cxx = os.environ.get("CXX") or "g++"
    config, = DEV.glob("include/llvm/Config/llvm-config.h")
    key = hashlib.sha256("\0".join([SOURCE.read_text(), config.read_text(), str(DEV), cxx, *FLAGS]).encode()).hexdigest()
    so = root / "target/evis/checkpoint" / f"libevis_checkpoint-{key[:16]}.so"
    if so.exists():
        return so
    so.parent.mkdir(parents=True, exist_ok=True)
    with open(so.parent / "lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)  # Cargo starts many of us at once
        if not so.exists():
            near = so.with_suffix(f".{os.getpid()}")
            llvm, = (DEV / "lib").glob("libLLVM.so.*")
            r = subprocess.run([*shlex.split(cxx), *FLAGS, f"-ffile-prefix-map={HERE}=evis_cli", "-isystem", DEV / "include", SOURCE, "-shared", "-o", near, f"-L{llvm.parent}", f"-l:{llvm.name}",
                                "-Wl,--no-undefined", "-Wl,-z,now"], capture_output=True, text=True, stdin=subprocess.DEVNULL)
            if r.returncode:
                near.unlink(missing_ok=True)
                raise Lost(f"{SOURCE.name} does not compile: {r.stderr[-600:]}")
            os.replace(near, so)
    return so


# -- which commands ---------------------------------------------------------------------------------------------------------------

# Options of rustc with a value, and without one. What is not here is not known to leave a replay as it is.
TAKES = {"--crate-name", "--crate-type", "--edition", "--emit", "--out-dir", "--cfg", "--check-cfg", "--extern", "--target", "--sysroot", "--error-format", "--json", "--color", "--diagnostic-width",
         "--cap-lints", "--remap-path-prefix", "--allow", "--warn", "--deny", "--forbid", "--force-warn", "--codegen", "-L", "-l", "-A", "-W", "-D", "-F", "-C", "-Z"}
ALONE = {"-O", "-g", "-v", "--verbose", "--test"}
# -C options that a replay has as well, and does the same with
CODEGEN = {"opt-level", "debuginfo", "codegen-units", "metadata", "extra-filename", "panic", "overflow-checks", "debug-assertions", "strip", "target-cpu", "target-feature", "relocation-model",
           "code-model", "relro-level", "force-frame-pointers", "force-unwind-tables", "no-vectorize-loops", "no-vectorize-slp", "no-redzone", "symbol-mangling-version", "dwarf-version", "linker",
           "linker-flavor", "link-arg", "link-args", "link-self-contained", "link-dead-code", "default-linker-libraries", "rpath", "prefer-dynamic", "embed-bitcode", "lto", "llvm-args"}
NO = {"no", "off", "n", "false"}
COUNTS = re.compile(r"bisect|counter|stats|print|time|debug|pgo|profile|remark|seed|rng")  # -C llvm-args about LLVM as a whole, and not about one module
KINDS = {"lib", "rlib", "bin", "cdylib", "staticlib"}


def options(args):
    """[(name, value or None)] with one spelling for each option, and files as ("", path). Raises `Lost` for an option that is not in the lists above."""
    out, it = [], iter(args)
    for a in it:
        if not a.startswith("-"):
            out.append(("", a))
        elif a in ALONE:
            out.append((a, None))
        elif a in TAKES:
            out.append((a, next(it, "")))
        elif a.startswith("--") and a.partition("=")[0] in TAKES:
            out.append((a.partition("=")[0], a.partition("=")[2]))
        elif not a.startswith("--") and a[:2] in TAKES:
            out.append((a[:2], a[2:]))
        else:
            raise Lost(f"the option {a}")
    return [("-C" if n == "--codegen" else n, v) for n, v in out]


def unfit(args):
    """Why this command needs the classic way, or None. driver.not_eligible has let it through."""
    try:
        known = options(args)
    except Lost as e:
        return str(e)
    of = lambda name: [v for n, v in known if n == name]  # noqa: E731
    files, homes, kinds = of(""), of("--out-dir"), {k for v in of("--crate-type") for k in v.split(",")}
    if len(files) != 1 or not files[0].endswith(".rs"):
        return "not one source file"
    if len(homes) != 1 or not os.path.isabs(homes[0]):
        return "no --out-dir with a full path"
    if not kinds and not of("--test") or kinds - KINDS:
        return "the crate type"
    if {e for v in of("--emit") for e in v.split(",")} - {"dep-info", "metadata", "link"}:
        return "an output that only a second pass makes"
    if any(z != "unstable-options" for z in of("-Z")):
        return "a -Z option"
    last = {}
    for x in of("-C"):
        name, eq, value = x.partition("=")
        name = name.replace("_", "-")
        if name not in CODEGEN:
            return f"-C {name}"
        if name == "llvm-args" and COUNTS.search(value):
            return f"-C {x}"
        last[name] = value if eq else "yes"
    if last.get("embed-bitcode") not in NO:  # the objects then have a copy of the module from before the checkpoint
        return "bitcode in the objects"
    if last.get("lto", "no") not in NO:
        return "link-time optimization"
    return None


def fit(compiler, args, back):
    """A `SingleFrontend` for this command, or None"""
    from evis_cli import driver
    if off() or type(back) is not driver.Libevis or unfit(args):
        return None
    try:
        so = helper(driver.ROOT)
    except (Lost, OSError, ValueError) as e:  # ValueError: no headers of LLVM, or two
        if os.environ.get("CARGO_PRIMARY_PACKAGE"):
            driver.say(f"every crate with a plan is compiled twice as a whole, because the helper is missing: {e}")
        return None
    if re.search(r"\s", f"{so}{back.so.resolve()}"):  # rustc splits the list there
        return None
    return SingleFrontend(compiler, args, back, so)


# -- one compilation ----------------------------------------------------------------------------------------------------------------

class SingleFrontend:
    def __init__(self, compiler, args, back, so):
        self.compiler, self.args, self.back = compiler, args, back
        self.known = options(args)
        self.home = Path(next(v for n, v in self.known if n == "--out-dir"))
        self.source = next(v for n, v in self.known if n == "")
        self.flags = [f"-Zllvm-plugins={so} {back.so.resolve()}", "-Zno-link"]  # ours first: its passes run before those of libevis.so at the same place
        self.announced = False  # Cargo has been told that the metadata is there
        self.linking = None

    def begin(self, work):
        self.work = work
        self.saved, self.objects, self.kept = (work / x for x in ("modules", "objects", "kept"))
        for d in (self.saved, self.objects, self.kept):
            d.mkdir()
        self.command = [self.compiler, *self.args, *self.flags, f"-Ztemps-dir={self.objects}"]

    # -- pass 1

    def first(self, env):
        """Pass 1. A CompletedProcess, with what has not been printed yet. Cargo may go on with the crates above this one as soon as the metadata is written, so that line, and all before
        it, is passed on when it comes. The classic way says it when the code is finished."""
        from evis_cli import driver
        with tempfile.TemporaryFile() as out:
            p = subprocess.Popen(self.command, env=driver.clean(**env, EVIS_CHECKPOINT_SAVE=self.saved), stdout=out, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL, close_fds=False)
            held = b""
            for line in p.stderr:
                held += line
                if not self.announced and b'"artifact"' in line and _emits(line) == "metadata":
                    _print(held)
                    held, self.announced = b"", True
            code = p.wait()
            out.seek(0)
            return subprocess.CompletedProcess(self.command, code, out.read(), held)

    def again(self):
        """Pass 1 failed after Cargo was told about the metadata, so the program is in order and we are not. The crates above this one know its hash: the same options once more, and nothing
        in the environment that would wake the plugins. Exit status"""
        from evis_cli import driver
        self._empty()
        r = subprocess.run(self.command, env=driver.clean(), stdin=subprocess.DEVNULL, capture_output=True, close_fds=False)
        if r.returncode:
            _print(r.stderr)
            return r.returncode
        self.link()
        return self.linked()

    def _empty(self):
        for f in self.objects.iterdir():
            f.unlink()

    def rlink(self):
        name = next(v for n, v in self.known if n == "--crate-name")
        extra = [v.partition("=")[2] for n, v in self.known if n == "-C" and v.replace("_", "-").startswith("extra-filename=")]
        return self.home / f"{name}{extra[-1] if extra else ''}.rlink"

    # -- the linker. It takes the objects away when it is done, so what comes later uses `kept`

    def _link(self, rlink):
        from evis_cli import driver
        args = [str(rlink) if a == self.source else a for a in self.args]
        return subprocess.Popen([self.compiler, *args, "-Zlink-only", f"-Ztemps-dir={self.objects}"], env=driver.clean(), stdin=subprocess.DEVNULL, stderr=subprocess.PIPE, close_fds=False)

    def link(self):
        """What plain rustc makes goes to its place now. An archive is put together while the plan is made. A program may be waiting for a library that is not there, and nobody should have to
        wait for proofs to hear of that. Exit status"""
        for f in self.objects.iterdir():
            os.link(f, self.kept / f.name)
        self.linking, self.said = self._link(self.rlink()), None
        kinds = {k for n, v in self.known if n == "--crate-type" for k in v.split(",")}
        return 0 if kinds and kinds <= {"lib", "rlib"} and ("--test", None) not in self.known else self.wait()

    def wait(self):
        if self.said is None:
            self.said = self.linking.communicate()[1]
        return self.linking.returncode

    def linked(self):
        """Waits for it, and passes on what it said. Exit status. If it fails and Cargo knows nothing of this crate yet, plain rustc will say why, and this is silent"""
        status = self.wait()
        if self.announced or not status:
            _print(self.said)
            self.said = b""
        return status

    # -- pass 2

    def second(self, made, env):
        """All files of the crate as the plan wants them, in work/out, and what the plugin did, in work/apply.jsonl. Raises driver.Failed"""
        from evis_cli import driver
        if self.linked():  # it reads the objects that are about to change, so this waits for it in any case
            raise driver.Failed("the objects of pass 1 cannot be linked")
        out = self.work / "out"
        out.mkdir()
        why = None
        try:
            new = self.replay(made, env)
            self._empty()
            for f in self.kept.iterdir():
                os.link(new.get(f.name, f), self.objects / f.name)
            moved = self.work / "changed.rlink"
            moved.write_bytes(redirect(self.rlink().read_bytes(), str(self.home), str(out)))
        except Lost as e:
            why = str(e)
        if why:
            driver.say(f"{self.back.crate}: a full second pass, because {why}"[:900])
            Path(env["EVIS_LOG"]).unlink(missing_ok=True)
            self._empty()
            args, _ = driver.moved(self.args, out)
            r = subprocess.run([self.compiler, *args, *self.flags, f"-Ztemps-dir={self.objects}"], env=driver.clean(**env), capture_output=True, stdin=subprocess.DEVNULL, close_fds=False)
            if r.returncode:
                raise driver.Failed(f"pass 2 failed: {driver.filter_stderr(r.stderr)}")
            moved = out / self.rlink().name
        p = self._link(moved)
        said = p.communicate()[1]
        if p.returncode:
            raise driver.Failed(f"the changed objects cannot be linked: {driver.filter_stderr(said)}")
        (out / self.rlink().name).unlink(missing_ok=True)
        if os.environ.get("EVIS_KEEP") and not why:  # a second pass leaves these there too
            stem = self.rlink().stem
            for f in (self.home / f"{stem}.d", self.home / f"lib{stem}.rmeta"):
                if f.exists():
                    (out / f.name).write_bytes(f.read_bytes().replace(f"{self.home}/".encode(), f"{out}/".encode()) if f.suffix == ".d" else f.read_bytes())
        return out

    def modules(self):
        """What pass 1 wrote about each module, by its name"""
        found = {}
        for f in sorted(self.saved.glob("*.json")):
            try:
                x = json.loads(f.read_text())
            except ValueError:
                raise Lost(f"{f.name} is damaged") from None
            found[x["module"]] = {**x, "stem": f.with_suffix(""), "slp": f.with_suffix(".slp").exists(), "names": f.with_suffix(".names").exists()}
        if not found:
            raise Lost("pass 1 left no checkpoint")
        return found

    def replay(self, made, env):
        """{name of an object: the new one} for each module that this plan can change"""
        from evis_cli import driver
        modules = self.modules()
        todo = touched(made, modules, env.get("EVIS_ANTI_SLP") != "off")
        for m in todo:
            if not modules[m]["replayable"]:
                raise Lost(f"{m} cannot be compiled from its checkpoint")
        stub = self.work / "stub.rs"
        stub.write_text(STUB)
        jobs = []
        for i, m in enumerate(todo):
            to = self.work / "replay" / str(i)
            to.mkdir(parents=True)
            jobs.append((m, to, [self.compiler, *stub_args(self.known), *self.flags, str(stub), "--out-dir", str(to)],
                         driver.clean(**{**env, "EVIS_LOG": to / "apply.jsonl", "EVIS_CHECKPOINT_LOAD": modules[m]["stem"]})))
        run_all(jobs)
        new, log = {}, []
        for m, to, *_ in jobs:
            objects, places = list(to.glob("*.rcgu.o")), [f.name for f in self.kept.iterdir() if f.name.endswith(f".{m}.rcgu.o")]
            if len(objects) != 1 or len(places) != 1 or not Path(f"{modules[m]['stem']}.loaded").exists():  # else it is the code of the empty crate
                raise Lost(f"nothing came of the checkpoint of {m}")
            new[places[0]] = objects[0]
            log += (to / "apply.jsonl").read_text().splitlines(True) if (to / "apply.jsonl").exists() else []
        Path(env["EVIS_LOG"]).write_text("".join(log))
        return new

    def close(self):
        """Nothing of this is left behind, also not under EVIS_KEEP"""
        if self.linking is not None and self.linking.poll() is None:
            self.linking.kill()
            self.linking.wait()
        with contextlib.suppress(OSError):
            self.rlink().unlink(missing_ok=True)
        for x in ("modules", "objects", "kept", "replay"):
            shutil.rmtree(self.work / x, ignore_errors=True)
        for x in ("stub.rs", "changed.rlink"):
            (self.work / x).unlink(missing_ok=True)


def _print(raw):
    sys.stderr.buffer.write(raw)
    sys.stderr.flush()


def _emits(line):
    try:
        return json.loads(line).get("emit")
    except (ValueError, AttributeError):
        return None


def touched(made, modules, slp):
    """The modules, in the order of their names, whose object can come out differently with this plan. Everything that the plugin does with a plan has to be here:
        hints                 the module is named in the entry (EvisHintsPass)
        lowering, anti-SLP    any function of that name, wherever there is one (EvisLowerPass, AntiSlpVeto)
        EVIS_ANTI_SLP=auto    the plugin also tries functions that no entry names. The helper has marked the modules where it could find something
        the survey            it changes no code, but it can use up numbers for names, and a table for a `switch` then has another label than after a second pass. Marked too
    An entry that has no module here, or a section that this does not know, makes it all of them."""
    known = {"stage1_hints", "stage2_lowering", "stage3_anti_slp"}
    entries = {k: v for k, v in made.items() if isinstance(v, list) and v and (k.startswith("stage") or k == "pixel_kernels")}
    if set(entries) - known:
        return sorted(modules)
    named = {x["module"] for x in entries.get("stage1_hints", ())}
    functions = {x["function"] for k in ("stage2_lowering", "stage3_anti_slp") for x in entries.get(k, ())}
    if named - set(modules) or functions - {f for x in modules.values() for f in x["functions"]}:
        return sorted(modules)
    return sorted(m for m, x in modules.items() if m in named or functions & set(x["functions"]) or slp and x["slp"] or x["names"])


def stub_args(known):
    """The options that decide how code is made, for a crate with nothing in it"""
    out = []
    for n, v in known:
        if n in ("-C", "-Z", "--target", "--sysroot", "--crate-type", "--crate-name"):
            out += [n, v]
        elif n in ("-O", "-g"):
            out.append(n)
        elif n == "--test":  # a program with a main function that rustc writes
            out += ["--crate-type", "bin"]
    return [*out, "--edition", "2021", "--cap-lints", "allow", "--emit", "link"]


def redirect(rlink, old, new):
    """The .rlink file with another output folder. rustc writes a string as its length in LEB128, its bytes, and 0xc1. Raises `Lost`"""
    def text(s):
        b, n, size = s.encode(), len(s.encode()), b""
        while n > 127:
            size, n = size + bytes([n & 127 | 128]), n >> 7
        return size + bytes([n]) + b + b"\xc1"
    if rlink.count(text(old)) != 1:
        raise Lost("rustc writes its .rlink files in another way")
    return rlink.replace(text(old), text(new))


# -- several at once ------------------------------------------------------------------------------------------------------------------

class Tokens:
    """The jobserver of Cargo. One job is free, every other one needs a token. This never waits for one."""

    def __init__(self):
        self.get = self.put = None
        said = " ".join(os.environ.get(x, "") for x in ("CARGO_MAKEFLAGS", "MAKEFLAGS", "MFLAGS"))
        m = re.search(r"--jobserver-(?:auth|fds)=(?:fifo:(\S+)|(\d+),(\d+))", said)
        self.free = 0 if m else max(1, len(os.sched_getaffinity(0))) - 1
        self.held = []
        if m:
            with contextlib.suppress(OSError):  # not handed on to us: one job at a time
                # A file of our own: O_NONBLOCK on the one that we were given would be seen by everybody who shares it.
                self.get = os.open(m[1] or f"/proc/self/fd/{m[2]}", os.O_RDONLY | os.O_NONBLOCK | os.O_CLOEXEC)
                self.put = os.open(m[1] or f"/proc/self/fd/{m[3]}", os.O_WRONLY | os.O_CLOEXEC)

    def take(self):
        if self.free:
            self.free -= 1
            self.held.append(None)
            return True
        if self.put is not None:
            with contextlib.suppress(BlockingIOError):
                if x := os.read(self.get, 1):
                    self.held.append(x)
                    return True
        return False

    def give(self):
        x = self.held.pop()
        if x is None:
            self.free += 1
        else:
            os.write(self.put, x)

    def close(self):
        while self.held:
            self.give()
        for f in (self.get, self.put):
            if f is not None:
                os.close(f)


def run_all(jobs):
    """Runs (name, folder, command, environment), as many at a time as the jobserver allows. Raises `Lost` if one fails"""
    from evis_cli import driver
    tokens, waiting, running = Tokens(), deque(jobs), {}
    try:
        while waiting or running:
            while waiting and (not running or tokens.take()):
                name, to, command, env = waiting.popleft()
                with open(to / "stderr", "wb") as err:
                    p = subprocess.Popen(command, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=err, close_fds=False)
                running[os.pidfd_open(p.pid)] = p, name, to
            ends = select.poll()
            for fd in running:
                ends.register(fd, select.POLLIN)
            for fd, _ in ends.poll(20 if waiting else None):  # ms. There may be a token by then
                p, name, to = running.pop(fd)
                os.close(fd)
                if p.wait():
                    raise Lost(f"{name} could not be compiled from its checkpoint: {driver.filter_stderr((to / 'stderr').read_bytes())}")
            while len(tokens.held) > max(0, len(running) - 1):
                tokens.give()
    finally:
        for fd, (p, *_) in running.items():
            p.kill()
            p.wait()
            os.close(fd)
        tokens.close()
